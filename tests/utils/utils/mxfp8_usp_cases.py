#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from unittest.mock import patch

import torch
import torch.distributed as dist


def _fia_inputs(call):
    options = {name: value for name, value in call.kwargs.items() if not isinstance(value, torch.Tensor)}
    q, k, v = call.args
    q_scale, k_scale, v_scale = (call.kwargs[f"dequant_scale_{name}"] for name in ("query", "key", "value"))
    # The last E8M0 pair can contain an unused padding byte.
    valid = (v.shape[0] + 31) // 32
    scales = v_scale.view(torch.uint8).cpu().movedim(-1, 1).flatten(0, 1)[:valid]
    return options, [x.contiguous().view(torch.uint8).cpu() for x in (q, k, v, q_scale, k_scale, scales)]


def _check_collectives(q, exchange, reduce):
    batch, tokens, heads, width = q.shape
    # Each E4M3 element takes one byte. E8M0 scales group Q/K along D and V along tokens.
    qk_scales = 2 * q.numel() // 32
    v_scales = batch * ((tokens + 31) // 32) * heads * width
    packed_bytes = 3 * q.numel() + qk_scales + v_scales
    sizes = [call.args[1].nbytes for call in exchange.call_args_list]
    assert sizes == [q.nbytes] * 4 + [packed_bytes, q.nbytes], f"All-to-All bytes: {sizes}"
    # One FP32 maximum per channel for each shard boundary inside a V block.
    cuts = sum(i * tokens % 32 != 0 for i in range(1, dist.get_world_size()))
    maxima = [(call.kwargs["op"], call.args[0].nbytes) for call in reduce.call_args_list]
    expected = [(dist.ReduceOp.MAX, cuts * heads * width * 4)] if cuts else []
    assert maxima == expected, f"All-Reduce: {maxima}, expected {expected}"
    return sizes


def check_mxfp8_exchange(local, *, head_chunks=(2, 1), **kwargs):
    import torch_npu
    from mindiesd.parallel import ParallelState, distributed_mxfp8_attention, supports_mxfp8_usp_reuse

    packed_state = ParallelState(group=dist.group.WORLD, quantized_comm=True)
    eligible = supports_mxfp8_usp_reuse(*local, state=packed_state)
    votes = torch.empty(dist.get_world_size(), dtype=torch.int32, device=local[0].device)
    dist.all_gather_into_tensor(votes, votes.new_tensor([eligible]))
    assert all(votes.tolist()), f"reuse unavailable: {votes.tolist()}"
    op = torch_npu.npu_fused_infer_attention_score_v2
    options = dict(scale=0.25, fia_head_chunk_size=head_chunks[0], **kwargs)
    with (
        patch.object(torch_npu, "npu_fused_infer_attention_score_v2", wraps=op) as fia,
        patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
        patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
    ):
        baseline = distributed_mxfp8_attention(*local, state=ParallelState(group=dist.group.WORLD), **options)
        assert exchange.call_count == 4 and not reduce.called
        reference = [_fia_inputs(call) for call in fia.call_args_list]
        fia.reset_mock()
        actual = distributed_mxfp8_attention(*local, state=packed_state, **options)
        sizes = _check_collectives(local[0], exchange, reduce)
        packed, output = (call.args[1] for call in exchange.call_args_list[4:])
        assert packed.dtype == torch.uint8 and output.dtype == local[0].dtype
        assert tuple(call.args[0].shape[1] for call in fia.call_args_list) == head_chunks
        for (options_ref, expected), call in zip(reference, fia.call_args_list, strict=True):
            actual_options, tensors = _fia_inputs(call)
            assert actual_options == options_ref, f"rank {dist.get_rank()} FIA options"
            for index, (lhs, rhs) in enumerate(zip(expected, tensors, strict=True)):
                assert torch.equal(lhs, rhs), f"rank {dist.get_rank()} FIA input {index}"
    assert isinstance(actual, torch.Tensor) and isinstance(baseline, torch.Tensor)
    assert actual.shape == baseline.shape == local[0].shape
    assert actual.dtype == baseline.dtype == local[0].dtype
    assert torch.equal(actual.cpu().view(torch.uint8), baseline.cpu().view(torch.uint8))
    return baseline, sizes

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-License-Identifier: MulanPSL-2.0

import importlib
import weakref
from datetime import timedelta
from unittest.mock import patch
from types import SimpleNamespace
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.utils.utils.mxfp8_usp_cases import check_mxfp8_exchange


@pytest.mark.parametrize("phase,rank", [(0, 0), (1, 1)])
def test_global_mix_packets_refresh_values_and_reuse_geometry(producer, phase, rank):
    wire = importlib.import_module(producer.package.__name__ + ".quantized_attention_wire")
    mapping = SimpleNamespace(world=2, rank=rank, hc=4, hs=128, chunking=2, used_len=264)

    def chain(enabled):
        return SimpleNamespace(
            reorder_mapping=mapping,
            pre_rearranged=True,
            precision="mix",
            group=producer.group,
            optimize_attention_pipeline=enabled,
            retained_blocks={},
        )

    actual, reference = chain(True), chain(False)
    torch.manual_seed(72)
    values = [torch.randn(1, 68, 4, 128).bfloat16() for _ in range(3)]
    pointer = None
    for repeat in range(2):
        values_now = [v * (repeat + 1) for v in values]
        counts = {"allreduce": 0}
        got = wire.prepare_quantized_wire(actual, *values_now, kv_group=None, phase=phase, counts=counts)
        wanted = wire.prepare_quantized_wire(
            reference, *values_now, kv_group=None, phase=phase, counts={"allreduce": 0}
        )
        assert counts["allreduce"] == 2
        assert all(torch.equal(x, y) for aa, bb in zip(got, wanted) for x, y in zip(aa, bb))
        positions = next(iter(actual.retained_blocks["mix_wire_geometry"].values()))["positions"]
        if pointer is not None:
            assert positions.data_ptr() == pointer
        pointer = positions.data_ptr()


def _quantize(x, *, axis, dst_type):
    # Model 32-value MX groups and the paired scale layout at the TorchNPU boundary.
    moved = x.float().movedim(axis, -1)
    length = moved.shape[-1]
    blocks = F.pad(moved, (0, -length % 64)).unflatten(-1, (-1, 2, 32))
    exponent = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-20) / 448))
    values = (blocks / torch.exp2(exponent[..., None])).flatten(-3)[..., :length]
    scales = (exponent + 127).to(torch.uint8).movedim(-2, axis if axis == 0 else -2)
    return values.movedim(-1, axis).contiguous().to(dst_type), scales.contiguous()


def _worker(rank, rendezvous):
    from tests.utils.utils.torch_npu_mock import mock_torch_npu

    mock_torch_npu()
    import torch_npu

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60))

    def dense(q, k, v, **kwargs):
        return ((q.float() + k.float() + v.float()).to(kwargs["out_dtype"]),)

    try:
        with (
            patch("mindiesd.parallel._layers.require_dense_mxfp8_runtime"),
            patch.object(torch.npu, "current_stream"),
            patch.object(torch.npu, "Event"),
            patch.object(torch.npu, "is_current_stream_capturing", return_value=False),
            patch.object(torch_npu, "npu_dynamic_mx_quant", _quantize),
            patch.object(torch_npu, "npu_fused_infer_attention_score_v2", dense),
        ):
            with (
                patch.object(torch.npu, "is_current_stream_capturing", return_value=rank == 2),
                patch.object(dist, "all_to_all_single", side_effect=RuntimeError("unexpected exchange")),
                pytest.raises(AssertionError, match=r"reuse unavailable: \[1, 1, 0, 1\]"),
            ):
                check_mxfp8_exchange(torch.ones(3, 1, 128, 12, 64, dtype=torch.bfloat16))
            generator = torch.Generator().manual_seed(42 + rank)
            for batch, tokens, width, chunks in (
                (2, 128, 64, (2, 1)),
                (2, 128, 128, (4, 4, 2)),
                (1, 137, 128, (4, 1)),
                (1, 160, 128, (4,)),
            ):
                shape = (3, batch, tokens, dist.get_world_size() * sum(chunks), width)
                check_mxfp8_exchange(torch.randn(shape, generator=generator).bfloat16(), head_chunks=chunks)
            rotation = torch.eye(128, dtype=torch.float16)
            for tokens in (137, 160, 144, 129, 191):
                # Alternate maxima on either side of successive shard boundaries.
                local = torch.randn((3, 1, tokens, 12, 128), generator=generator).to(torch.float16)
                local[2, 0, 0] = 1024 if rank % 2 else 8
                local[2, 0, -1] = -8 if rank % 2 == 0 else -512
                check_mxfp8_exchange(local, q_rot=-rotation, k_rot=2 * rotation)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires four Gloo ranks")
def test_mxfp8_ulysses_exchange(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=4)


@pytest.mark.parametrize("tokens,shared_blocks", [(128, 0), (160, 0), (137, 3), (144, 2)])
def test_mxfp8_exchange_reduces_only_split_v_blocks(tokens, shared_blocks):
    from mindiesd.parallel import ParallelState, distributed_mxfp8_attention

    size, heads, width = 4, 8, 64
    x = torch.ones(1, tokens, heads, width, dtype=torch.bfloat16)
    fia_output = x.new_full((tokens * size, heads // size, width), 2)
    temporary: list[weakref.ReferenceType] = []

    def quantize(t, *, axis, dst_type):
        pair = _quantize(t, axis=axis, dst_type=dst_type)
        temporary.extend(weakref.ref(field) for field in pair)
        if axis == 0 and shared_blocks:
            temporary.append(weakref.ref(t))
        return pair

    def exchange(output, packet, **kwargs):
        # Padding and source fields should have left scope before the input exchange.
        if packet.dtype == torch.uint8:
            assert temporary and all(ref() is None for ref in temporary)
        else:
            # A single-batch dense result already contains consecutive destination shards.
            assert packet.is_contiguous() and packet.data_ptr() == fia_output.data_ptr()
        output.copy_(packet)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("mindiesd.parallel._layers.require_dense_mxfp8_runtime"),
        patch("torch.npu.current_stream"),
        patch("torch.npu.Event"),
        patch("torch.npu.is_current_stream_capturing", return_value=False, create=True),
        patch("torch.distributed.get_world_size", return_value=size) as world_size,
        patch("torch.distributed.get_rank", return_value=0) as rank,
        patch("torch.distributed.all_reduce") as reduce_max,
        patch("torch.distributed.all_to_all_single", side_effect=exchange) as collective,
        patch("torch_npu.npu_dynamic_mx_quant", quantize),
        patch("torch_npu.npu_fused_infer_attention_score_v2", return_value=(fia_output,)),
    ):
        state = ParallelState(group=object(), quantized_comm=True)
        output = distributed_mxfp8_attention(x, x, x, state=state)
    torch.testing.assert_close(output, 2 * x, rtol=0, atol=0)
    world_size.assert_called_once_with(state.group)
    rank.assert_called_once_with(state.group)
    assert state.stats()["a2a_total"] == 2
    assert state.last_call_stats["allreduce"] == int(shared_blocks > 0)
    assert [call.args[1].dtype for call in collective.call_args_list] == [torch.uint8, x.dtype]
    maxima = [(call.kwargs["op"], call.args[0].numel()) for call in reduce_max.call_args_list]
    assert maxima == ([(dist.ReduceOp.MAX, shared_blocks * heads * width)] if shared_blocks else [])


@pytest.mark.parametrize(
    "batch,tokens,dtype,chunk",
    [
        (2, 128, torch.bfloat16, 2),
        (1, 137, torch.float16, 2),
        (1, 128, torch.bfloat16, None),
        (1, 128, torch.bfloat16, 3),
        (1, 128, torch.float16, 4),
    ],
)
def test_dense_shard_matches_global_fia(producer, batch, tokens, dtype, chunk):
    from mindiesd.parallel import ParallelState, distributed_mxfp8_attention

    # Simulate rank 1 of 2: last three heads after input exchange, last shard on return.
    qkv = torch.randn(3, batch, 2 * tokens, 6, 64, dtype=dtype)
    q, k, v = qkv
    expected = 2 * q - k + v
    sources = iter((*qkv, expected) * 2)

    def exchange(received, sent, **kwargs):
        source = next(sources)
        if source is expected:
            returned = torch.stack(expected[:, tokens:].chunk(2, dim=2))
            if batch == 1:
                assert torch.equal(sent.view_as(expected[:, :, 3:]), expected[:, :, 3:])
                received.copy_(returned.reshape_as(received))
            else:
                torch.testing.assert_close(sent.permute(3, 0, 2, 1, 4).flatten(1, 2), expected[:, :, 3:])
                received.copy_(returned.permute(0, 3, 2, 1, 4))
        else:
            assert torch.equal(torch.cat(sent.unbind(), dim=2), source[:, tokens:])
            received.copy_(torch.stack(source[:, :, 3:].chunk(2, dim=1)))

    def dense(q, k, v, **kwargs):
        assert kwargs["softmax_scale"] == 0.25 and kwargs["input_layout"] == "TND"
        assert [kwargs[f"{name}_quant_mode"] for name in ("query", "key", "value")] == [6, 6, 8]
        assert kwargs["actual_seq_qlen"] == kwargs["actual_seq_kvlen"] == [2 * tokens * (i + 1) for i in range(batch)]
        result = q + k + v
        if chunk is None:
            # A strided FIA result must still use the same token-major send order.
            result = result.transpose(0, 1).contiguous().transpose(0, 1)
        return (result,)

    producer.group.rank = 1
    state = ParallelState(group=producer.group)
    with (
        patch("torch.distributed.all_to_all_single", side_effect=exchange),
        patch("mindiesd.parallel._layers.require_dense_mxfp8_runtime"),
        patch("torch.npu.current_stream") as stream,
        patch("torch.npu.Event") as event,
        patch("torch_npu.npu_dynamic_mx_quant", side_effect=lambda x, **kw: (x, torch.ones(1))),
        patch("torch_npu.npu_fused_infer_attention_score_v2", side_effect=dense) as fia,
    ):
        for _ in range(2):
            result = distributed_mxfp8_attention(
                *qkv[:, :, tokens:],
                state=state,
                scale=0.25,
                q_rot=2 * torch.eye(64),
                k_rot=-torch.eye(64),
                fia_head_chunk_size=chunk,
            )
            assert torch.equal(result, expected[:, tokens:])
        stream.return_value.wait_event.assert_called_once_with(event.return_value)
        assert state.stats()["a2a_total"] == 8
        expected_heads = [2, 1] if chunk == 2 else [3]
        assert [call.kwargs["num_query_heads"] for call in fia.call_args_list] == expected_heads * 2

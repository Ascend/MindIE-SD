# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wan 97% fine sparsity with count-corrected block-mean compensation.

Every step retains two 128-token key blocks per query block. The full mean
branch costs O(N * ceil(N/128)) and is blended equally with fine attention;
reported fine sparsity does not subtract this additional coarse work.
"""

import math
import torch
from .policies import WAN
from ..vsa_backend import fine_paged, tile_scores, select_tiles


def chain(q, k, v, *, return_mask=False):
    import torch_npu
    from .kernels import wan_pool, wan_combine

    if any(
        (
            tuple(x.shape) != WAN.shape
            or x.dtype != torch.bfloat16
            or x.device != q.device
            or (x.device.type != 'npu')
            or x.requires_grad
            for x in (q, k, v)
        )
    ):
        raise ValueError('Fixed Wan BF16 NPU inference shape required')
    sparsity = WAN.sparsity
    mix = WAN.fine_weight
    q, k, v = [x.contiguous() for x in [q, k, v]]
    b, h, n, d = q.shape
    block = WAN.key_block
    keep = math.floor(n * (1 - sparsity) / block)
    if keep < 1:
        raise ValueError('Requested budget cannot retain one128-token key block')
    qm, km, vm = wan_pool(q, k, v, block)
    scores = tile_scores(qm, km)
    selected = select_tiles(scores, keep)
    fine = fine_paged(q, k, v, selected, WAN.query_block, block)
    tail = n % block
    full = n // block
    coarse, lse = torch_npu.npu_fused_infer_attention_score(
        q,
        km[..., :full, :].contiguous(),
        vm[..., :full, :].contiguous(),
        num_heads=h,
        num_key_value_heads=h,
        input_layout='BNSD',
        scale=d ** (-0.5),
        softmax_lse_flag=True,
    )
    assert fine.shape == coarse.shape == q.shape and lse.numel() == b * h * n
    out = wan_combine(q, km[..., -1, :], vm[..., -1, :], fine, coarse, lse, tail, block, mix)
    if return_mask:
        mask = torch.zeros_like(scores, dtype=torch.int8).scatter_(-1, selected, 1)
        return (out, mask)
    return out


def scheduled_chain(q, k, v, *, step_index, num_inference_steps=50, return_mask=False):
    """Measured 50-step schedule. Pass a zero-based index; no hidden state."""
    if (
        isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int)
    ) or num_inference_steps != WAN.steps:
        raise ValueError('only the validated 50-step schedule is supported')
    if (isinstance(step_index, bool) or not isinstance(step_index, int)) or not 0 <= step_index < num_inference_steps:
        raise ValueError('step_index must be an integer in [0, 50)')
    return chain(q, k, v, return_mask=return_mask)

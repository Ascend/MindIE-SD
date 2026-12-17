# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Qwen 95% fine sparsity, exact text edges and 5% image-value compensation.

Spatial 4x4 image pages use 32-token query groups and 16-token key pages.
The budget counts all dense text edges. Compensation pools image values only;
text outputs remain exact dense attention. Original weights are unchanged.
"""

import torch
from .policies import QWEN
from ..vsa_backend import paged_tile_attention, tile_scores, select_tiles
from .paged import qwen_metadata, qwen_page_table


def image_budget(text_length):
    """Largest whole image-page budget fitting 5% of all valid token pairs."""
    if text_length <= 0:
        return 0
    n = QWEN.image_tokens + text_length
    return max(
        0,
        (n * n - QWEN.retained_pair_divisor * (text_length * n + QWEN.image_tokens * text_length))
        // (QWEN.retained_pair_divisor * QWEN.image_tokens * QWEN.key_block),
    )


def chain(q, k, v, *, text_length, return_mask=False):
    from .kernels import qwen_pool

    if (isinstance(text_length, bool) or not isinstance(text_length, int)) or text_length < 1:
        raise ValueError('Positive text prefix required')
    if (
        q.ndim != 4
        or q.shape != k.shape
        or k.shape != v.shape
        or (tuple(q.shape[1:]) != (QWEN.heads, QWEN.image_tokens + text_length, QWEN.head_dim))
    ):
        raise ValueError('Qwen requires BNSD self attention with 24 heads and 2304 image tokens')
    if any(
        (
            x.device != q.device or x.device.type != 'npu' or x.dtype != torch.bfloat16 or x.requires_grad
            for x in (q, k, v)
        )
    ):
        raise ValueError('Colocated NPU BF16 inference inputs required')
    b, h, n, d = q.shape
    t = text_length
    query_block = QWEN.query_block
    keep = image_budget(t)
    if keep < 1:
        raise ValueError('Dense text edges leave no image block in the 5% token-pair budget')
    meta = qwen_metadata(q.device, b, h, t, keep)
    orderq, orderk, restore, *_ = meta
    qp = q.index_select(-2, orderq)
    kp = k.index_select(-2, orderk)
    vp = v.index_select(-2, orderk)
    qm, km, vm = qwen_pool(qp, kp, vp, query_block)
    scores = tile_scores(qm, km)
    selected = select_tiles(scores, keep)
    table = qwen_page_table(selected, meta)
    lengths, qlengths = meta[-2:]
    fine = paged_tile_attention(
        qp.reshape(-1, query_block, d),
        kp.reshape(-1, QWEN.key_block, d),
        vp.reshape(-1, QWEN.key_block, d),
        table,
        QWEN.key_block,
        lengths,
        d ** (-0.5),
        query_lengths=qlengths,
    )
    out = fine.reshape(b, h, -1, d).index_select(-2, restore)
    out[..., t:, :].lerp_(vm.mean(-2, keepdim=True), QWEN.mean_weight)
    if return_mask:
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
        return (out, mask)
    return out


def scheduled_chain(q, k, v, *, text_length, step_index, num_inference_steps=50, return_mask=False):
    """Explicit 50-step policy with query32/key16 routing at every step."""
    if (
        isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int)
    ) or num_inference_steps != QWEN.steps:
        raise ValueError('only the validated 50-step schedule is supported')
    if (isinstance(step_index, bool) or not isinstance(step_index, int)) or not 0 <= step_index < num_inference_steps:
        raise ValueError('step_index must be an integer in [0, 50)')
    return chain(q, k, v, text_length=text_length, return_mask=return_mask)

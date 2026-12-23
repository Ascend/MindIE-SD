#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Standalone HiF4 attention entry for QFA quant_mode=10."""

import torch
import torch.nn.functional as F

HIF4_FA_SEQ_PAD_BASE = 64
HIF4_FA_HEAD_DIM = 128
HIF4_FA_QUANT_MODE = 10


def _v_descale_from_planes(scale: torch.Tensor) -> torch.Tensor:
    """Repack the two-plane V descale container into one float32 word per column.

    ``dynamic_hi_f4_quant(v, axis=-2)`` returns the V descale in a (B,N,g,D)
    float32 container, but the underlying memory holds two uint16 planes. QFA
    expects one float32 word per (group, column), so interleave the planes and
    view the result as float32 before transposing to (B,N,D,g).
    """
    if scale.ndim != 4:
        raise ValueError(f"Expected a 4D V descale container, got shape {tuple(scale.shape)}.")
    batch, heads, groups, head_dim = scale.shape
    planes = scale.contiguous().view(torch.uint16).reshape(batch, heads, groups, 2, head_dim)
    words = torch.stack((planes[:, :, :, 0], planes[:, :, :, 1]), dim=-1)
    words = words.reshape(batch, heads, groups, 2 * head_dim).view(torch.float32)
    return words.transpose(-1, -2).contiguous()


@torch._dynamo.disable
def hif4_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    layout: str = "BNSD",
    q_rot: torch.Tensor | None = None,
    k_rot: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Compute HiF4 quantized attention from BNSD floating-point Q/K/V."""
    # Lazy import avoids initializing mindiesd.quantization during package import.
    from mindiesd.quantization.utils import (
        ensure_hif4_fa_available,
        get_dynamic_hi_f4_quant,
        get_quant_flash_attn_ops,
    )

    if layout != "BNSD":
        raise ValueError(f"Unsupported layout: {layout!r}, expected 'BNSD'.")
    if query.ndim != 4:
        raise ValueError("HiF4 attention requires four-dimensional BNSD Q/K/V tensors.")
    batch, heads, q_len, head_dim = query.shape
    if key.shape != value.shape:
        raise ValueError("HiF4 attention requires K and V to have identical shapes.")
    _, kv_heads, kv_len, _ = key.shape
    for tensor in (query, key, value):
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("HiF4 Q/K/V must be floating-point inputs, not pre-quantized tensors.")
    if query.device != key.device or key.device != value.device:
        raise ValueError("HiF4 Q/K/V must be on the same device.")
    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError("HiF4 Q/K/V must have the same dtype.")
    if key.shape[0] != batch or key.shape[-1] != head_dim or heads % kv_heads:
        raise ValueError("HiF4 Q/K/V batch, head dimension, or GQA heads are incompatible.")
    if head_dim != HIF4_FA_HEAD_DIM:
        raise ValueError(
            f"HiF4 FA requires head_dim={HIF4_FA_HEAD_DIM} for the QFA HiF4 path, got head_dim={head_dim}."
        )

    ensure_hif4_fa_available("HIFP4_DYNAMIC FA quantization")
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    if q_rot is not None:
        query = torch.matmul(query, q_rot)
    if k_rot is not None:
        key = torch.matmul(key, k_rot)
    out_dtype = query.dtype

    hi_f4_quant = get_dynamic_hi_f4_quant()
    q, q_scale = hi_f4_quant(query, axis=-1)
    k, k_scale = hi_f4_quant(key, axis=-1)
    # V quantizes along the sequence axis; pad unaligned sequences to a 64-multiple and crop back.
    pad_len = (-kv_len) % HIF4_FA_SEQ_PAD_BASE
    if pad_len:
        value = F.pad(value, (0, 0, 0, pad_len))
    v, v_scale = hi_f4_quant(value, axis=-2)
    if pad_len:
        v = v[:, :, :kv_len].contiguous()

    # QFA HiF4 descale is 4D: Q/K drop the trailing singleton, V becomes [B,N,D,S/64].
    ds_q = q_scale.squeeze(-1).contiguous()
    ds_k = k_scale.squeeze(-1).contiguous()
    ds_v = _v_descale_from_planes(v_scale.squeeze(-1))

    qfa_metadata, qfa = get_quant_flash_attn_ops()
    layouts = dict(
        layout_q="BNSD",
        layout_q_descale="BNSD",
        layout_kv="BNSD",
        layout_out="BNSD",
    )
    metadata = qfa_metadata(
        heads,
        kv_heads,
        head_dim,
        HIF4_FA_QUANT_MODE,
        batch_size=batch,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_len,
        mask_mode=0,
        **layouts,
    )
    output = qfa(
        q,
        k,
        v,
        ds_q,
        ds_k,
        ds_v,
        HIF4_FA_QUANT_MODE,
        metadata=metadata,
        softmax_scale=scale,
        mask_mode=0,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_len,
        **layouts,
    )[0]

    return output.to(out_dtype)

#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend 950 multi-head MoE (MH-MoE) local FFN operators (BF16 and Mixed W4A4/W8A8)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...utils import ParametersInvalid
from .._custom_ops import (
    local_moe_ffn_bf16 as _local_moe_ffn_bf16_op,
    local_moe_ffn_mixed_w4a4_w8a8 as _local_moe_ffn_mixed_w4a4_w8a8_op,
    validate_local_moe_ffn_bf16_meta as _validate_bf16_meta,
    validate_local_moe_ffn_mixed_w4a4_w8a8_meta as _validate_mixed_meta,
)
from .mhmoe_common import (
    is_op_backend_available,
    normalize_group_sizes,
    require_op_backend_available,
    resolve_num_aic,
    validate_bf16_weight_tensors,
    validate_mixed_weight_tensors,
)

_BF16_OP_NAME = "local_moe_ffn_bf16"
_BF16_ACLNN_SYMBOL = "aclnnLocalMoeFfnBf16"
_MIXED_OP_NAME = "local_moe_ffn_mixed_w4a4_w8a8"
_MIXED_ACLNN_SYMBOL = "aclnnLocalMoeFfnMixedW4a4W8a8"


def is_local_moe_ffn_bf16_supported(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    num_aic: int | None = None,
) -> bool:
    """Return whether Ascend 950 BF16 ``local_moe_ffn_bf16`` supports this call (zero allocation)."""
    if not is_op_backend_available(_BF16_OP_NAME, _BF16_ACLNN_SYMBOL):
        return False
    try:
        validate_bf16_weight_tensors(
            _BF16_OP_NAME,
            w_gate,
            w_up,
            w_down,
            w_shared_fc1=w_shared_fc1,
            w_shared_fc2=w_shared_fc2,
        )
        resolved_aic = resolve_num_aic(_BF16_OP_NAME, x, num_experts, num_aic)
        group_sizes_list = normalize_group_sizes(shared_group_sizes)
        _validate_bf16_meta(
            x,
            topk_probs,
            topk_indices,
            int(num_experts),
            w_gate,
            w_up,
            w_down,
            x_shared,
            w_shared_fc1,
            w_shared_fc2,
            group_sizes_list,
            resolved_aic,
            strict_routing_dtypes=False,
        )
    except (ParametersInvalid, RuntimeError):
        return False
    return True


def local_moe_ffn_bf16(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    num_aic: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascend 950 BF16 local multi-head MoE FFN operator (no fallback).

    Fixed hidden dimensions enforced by the C++ plugin and fake op:
    - Routed experts: ``256 -> 1280 -> 256`` (``top_k = 6``), ``x`` is BF16 ``[S, H, 256]`` or ``[S, 256]``.
    - Shared/modality experts: ``3072 -> 1280 -> 3072`` (``1 <= N <= 4``), ``x_shared`` is BF16 ``[M_sh, 3072]``.
    - ``w_shared_fc1`` (``[N, 2560, 3072]``) uses **row-interleaved** gate/up layout
      ``[g0, u0, g1, u1, ...]`` along axis 1 (even rows ``0::2`` = gate, odd rows ``1::2`` = up),
      NOT concatenated ``[gate; up]``.
    """
    validate_bf16_weight_tensors(
        _BF16_OP_NAME,
        w_gate,
        w_up,
        w_down,
        w_shared_fc1=w_shared_fc1,
        w_shared_fc2=w_shared_fc2,
    )
    resolved_aic = resolve_num_aic(_BF16_OP_NAME, x, num_experts, num_aic)
    require_op_backend_available(_BF16_OP_NAME, _BF16_ACLNN_SYMBOL)
    group_sizes_list = normalize_group_sizes(shared_group_sizes)
    return _local_moe_ffn_bf16_op(
        x.contiguous(),
        topk_probs.to(torch.float32).contiguous(),
        topk_indices.to(torch.int32).contiguous(),
        int(num_experts),
        w_gate,
        w_up,
        w_down,
        None if x_shared is None else x_shared.contiguous(),
        w_shared_fc1,
        w_shared_fc2,
        group_sizes_list,
        resolved_aic,
    )


def is_local_moe_ffn_mixed_w4a4_w8a8_supported(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc1_scale: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    w_shared_fc2_scale: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    num_aic: int | None = None,
) -> bool:
    """Return whether Ascend 950 W4A4/W8A8 ``local_moe_ffn_mixed_w4a4_w8a8`` supports this call (zero allocation)."""
    if not is_op_backend_available(_MIXED_OP_NAME, _MIXED_ACLNN_SYMBOL):
        return False
    try:
        validate_mixed_weight_tensors(
            _MIXED_OP_NAME,
            w_gate,
            w_gate_scale,
            w_up,
            w_up_scale,
            w_down,
            w_down_scale,
            w_shared_fc1=w_shared_fc1,
            w_shared_fc1_scale=w_shared_fc1_scale,
            w_shared_fc2=w_shared_fc2,
            w_shared_fc2_scale=w_shared_fc2_scale,
        )
        resolved_aic = resolve_num_aic(_MIXED_OP_NAME, x, num_experts, num_aic)
        group_sizes_list = normalize_group_sizes(shared_group_sizes)
        _validate_mixed_meta(
            x,
            topk_probs,
            topk_indices,
            int(num_experts),
            w_gate,
            w_gate_scale,
            w_up,
            w_up_scale,
            w_down,
            w_down_scale,
            x_shared,
            w_shared_fc1,
            w_shared_fc1_scale,
            w_shared_fc2,
            w_shared_fc2_scale,
            group_sizes_list,
            resolved_aic,
            strict_routing_dtypes=False,
        )
    except (ParametersInvalid, RuntimeError):
        return False
    return True


def local_moe_ffn_mixed_w4a4_w8a8(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc1_scale: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    w_shared_fc2_scale: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    num_aic: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Ascend 950 W4A4/W8A8 local multi-head MoE FFN operator (no fallback).

    Fixed hidden dimensions enforced by the C++ plugin and fake op:
    - Routed experts (MXFP4 ``uint8`` + E8M0 scale): ``256 -> 1280 -> 256`` (``top_k = 6``).
    - Shared/modality experts (OCP MXFP8 ``uint8`` + E8M0 scale, stacked ``[gate; up]``):
      ``3072 -> 1280 -> 3072`` (``1 <= N <= 4``). When ``x_shared`` is ``None``, runs native
      pure-routed mode and returns ``(out_routed, None)``.
    """
    validate_mixed_weight_tensors(
        _MIXED_OP_NAME,
        w_gate,
        w_gate_scale,
        w_up,
        w_up_scale,
        w_down,
        w_down_scale,
        w_shared_fc1=w_shared_fc1,
        w_shared_fc1_scale=w_shared_fc1_scale,
        w_shared_fc2=w_shared_fc2,
        w_shared_fc2_scale=w_shared_fc2_scale,
    )
    resolved_aic = resolve_num_aic(_MIXED_OP_NAME, x, num_experts, num_aic)
    require_op_backend_available(_MIXED_OP_NAME, _MIXED_ACLNN_SYMBOL)
    group_sizes_list = normalize_group_sizes(shared_group_sizes)
    out_routed, out_shared = _local_moe_ffn_mixed_w4a4_w8a8_op(
        x.contiguous(),
        topk_probs.to(torch.float32).contiguous(),
        topk_indices.to(torch.int32).contiguous(),
        int(num_experts),
        w_gate,
        w_gate_scale,
        w_up,
        w_up_scale,
        w_down,
        w_down_scale,
        None if x_shared is None else x_shared.contiguous(),
        w_shared_fc1,
        w_shared_fc1_scale,
        w_shared_fc2,
        w_shared_fc2_scale,
        group_sizes_list,
        resolved_aic,
    )
    return out_routed, (None if x_shared is None else out_shared)

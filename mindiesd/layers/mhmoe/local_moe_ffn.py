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

"""Ascend 950 multi-head MoE (MH-MoE) local FFN operators (BF16, Mixed W4A4/W8A8, W8A8, and W4A4)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ...utils import ParametersInvalid
from .._custom_ops import (
    local_moe_ffn_bf16 as _local_moe_ffn_bf16_op,
    local_moe_ffn_mixed_w4a4_w8a8 as _local_moe_ffn_mixed_w4a4_w8a8_op,
    local_moe_ffn_w4a4 as _local_moe_ffn_w4a4_op,
    local_moe_ffn_w8a8 as _local_moe_ffn_w8a8_op,
    validate_local_moe_ffn_bf16_meta as _validate_bf16_meta,
    validate_local_moe_ffn_mixed_w4a4_w8a8_meta as _validate_mixed_meta,
    validate_local_moe_ffn_w4a4_meta as _validate_w4a4_meta,
    validate_local_moe_ffn_w8a8_meta as _validate_w8a8_meta,
    validate_mhmoe_routing_dtypes as _validate_routing_dtypes,
)
from .mhmoe_common import (
    is_op_backend_available,
    normalize_group_sizes,
    require_op_backend_available,
    resolve_num_aic,
    validate_bf16_weight_tensors,
    validate_mixed_weight_tensors,
    validate_w4a4_weight_tensors,
    validate_w8a8_weight_tensors,
)

_BF16_OP_NAME = "local_moe_ffn_bf16"
_BF16_ACLNN_SYMBOLS: dict[int, str] = {
    256: "aclnnLocalMoeFfnBf16",
    512: "aclnnLocalMoeFfnBf16D512",
}
_MIXED_OP_NAME = "local_moe_ffn_mixed_w4a4_w8a8"
_MIXED_ACLNN_SYMBOLS: dict[int, str] = {
    256: "aclnnLocalMoeFfnMixedW4a4W8a8",
    512: "aclnnLocalMoeFfnMixedW4a4W8a8D512",
}
_W8A8_OP_NAME = "local_moe_ffn_w8a8"
_W8A8_ACLNN_SYMBOL = "aclnnLocalMoeFfnW8a8D512"
_W4A4_OP_NAME = "local_moe_ffn_w4a4"
_W4A4_ACLNN_SYMBOL = "aclnnLocalMoeFfnW4a4D512"


def _resolve_profile_aclnn_symbol(x: object, symbols: dict[int, str]) -> str | None:
    """Resolve the ACLNN kernel symbol from ``x.size(-1)`` for supported profiles."""
    if not isinstance(x, torch.Tensor) or x.dim() not in (2, 3):
        return None
    d_head = x.size(-1)
    if d_head == 256:
        return symbols[256]
    if d_head == 512:
        return symbols[512]
    return None


def _resolve_bf16_aclnn_symbol(x: object) -> str | None:
    """Resolve the BF16 ACLNN kernel symbol from ``x.size(-1)``."""
    return _resolve_profile_aclnn_symbol(x, _BF16_ACLNN_SYMBOLS)


def _resolve_mixed_aclnn_symbol(x: object) -> str | None:
    """Resolve the mixed W4A4/W8A8 ACLNN kernel symbol from ``x.size(-1)``."""
    return _resolve_profile_aclnn_symbol(x, _MIXED_ACLNN_SYMBOLS)


def _resolve_w8a8_aclnn_symbol(x: object) -> str | None:
    """Resolve the W8A8 ACLNN kernel symbol from ``x.size(-1)`` (d512 only)."""
    if not isinstance(x, torch.Tensor) or x.dim() not in (2, 3):
        return None
    return _W8A8_ACLNN_SYMBOL if x.size(-1) == 512 else None


def _resolve_w4a4_aclnn_symbol(x: object) -> str | None:
    """Resolve the W4A4 ACLNN kernel symbol from ``x.size(-1)`` (d512 only)."""
    if not isinstance(x, torch.Tensor) or x.dim() not in (2, 3):
        return None
    return _W4A4_ACLNN_SYMBOL if x.size(-1) == 512 else None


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
    aclnn_symbol = _resolve_bf16_aclnn_symbol(x)
    if aclnn_symbol is None or not is_op_backend_available(_BF16_OP_NAME, aclnn_symbol):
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Ascend 950 BF16 local multi-head MoE FFN operator (no fallback).

    Supported profiles (dispatched automatically by ``x.size(-1)`` and enforced by the C++ plugin and fake op):
    - ``d256`` profile: fixed routed ``256 -> 1280 -> 256`` (``top_k = 6``) and shared/group
      ``3072 -> 1280 -> 3072`` (``1 <= N <= 4``, ``x_shared`` required with ``M_sh > 0``);
      ``w_shared_fc1`` (``[N, 2560, 3072]``) uses **row-interleaved** gate/up layout
      ``[g0, u0, g1, u1, ...]`` along axis 1.
    - ``d512`` profile: fixed ``d_head = 512`` (``top_k = 8``) with generalized independent
      ``>= 256`` multiples of 256 for ``d_expert``, ``d_hidden_sh``, and ``d_inter_sh``;
      ``w_shared_fc1`` (``[N, 2 * d_inter_sh, d_hidden_sh]``) uses **stacked** ``[gate; up]``
      layout along axis 1. Supports native pure-routed mode when ``x_shared`` is ``None``
      (returns ``(out_routed, None)``) or ``M_sh == 0``. Routing indices outside
      ``[0, num_experts)`` are safely ignored in-kernel with zero output contribution
      (no blocking host-device range scan on the hot path).
    """
    validate_bf16_weight_tensors(
        _BF16_OP_NAME,
        w_gate,
        w_up,
        w_down,
        w_shared_fc1=w_shared_fc1,
        w_shared_fc2=w_shared_fc2,
    )
    _validate_routing_dtypes(_BF16_OP_NAME, topk_probs, topk_indices, strict_routing_dtypes=False)
    resolved_aic = resolve_num_aic(_BF16_OP_NAME, x, num_experts, num_aic)
    aclnn_symbol = _resolve_bf16_aclnn_symbol(x)
    if aclnn_symbol is None:
        raise ParametersInvalid(
            f"{_BF16_OP_NAME}: x must be 2D or 3D with last dim in {tuple(_BF16_ACLNN_SYMBOLS)}, "
            f"got shape={tuple(x.shape)}"
        )
    require_op_backend_available(_BF16_OP_NAME, aclnn_symbol)
    group_sizes_list = normalize_group_sizes(shared_group_sizes)
    out_routed, out_shared = _local_moe_ffn_bf16_op(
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
    return out_routed, (None if x_shared is None else out_shared)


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
    aclnn_symbol = _resolve_mixed_aclnn_symbol(x)
    if aclnn_symbol is None or not is_op_backend_available(_MIXED_OP_NAME, aclnn_symbol):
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

    Supported fixed hidden-dimension profiles (dispatched automatically by ``x.size(-1)`` and
    enforced by the C++ plugin and fake op):
    - ``d256`` profile: routed MXFP4 ``256 -> 1280 -> 256`` (``top_k = 6``), shared/group
      OCP MXFP8 ``3072 -> 1280 -> 3072`` (``1 <= N <= 4``, stacked ``[gate; up]``).
    - ``d512`` profile: routed MXFP4 ``512 -> 2048 -> 512`` (``top_k = 8``), shared/group
      OCP MXFP8 ``6144 -> 2048 -> 6144`` (``1 <= N <= 4``, stacked ``[gate; up]``). Routing
      indices outside ``[0, num_experts)`` are safely ignored in-kernel with zero output
      contribution (no blocking host-device range scan on the hot path).

    When ``x_shared`` is ``None``, runs native pure-routed mode and returns ``(out_routed, None)``.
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
    _validate_routing_dtypes(_MIXED_OP_NAME, topk_probs, topk_indices, strict_routing_dtypes=False)
    resolved_aic = resolve_num_aic(_MIXED_OP_NAME, x, num_experts, num_aic)
    aclnn_symbol = _resolve_mixed_aclnn_symbol(x)
    if aclnn_symbol is None:
        raise ParametersInvalid(
            f"{_MIXED_OP_NAME}: x must be 2D or 3D with last dim in {tuple(_MIXED_ACLNN_SYMBOLS)}, "
            f"got shape={tuple(x.shape)}"
        )
    require_op_backend_available(_MIXED_OP_NAME, aclnn_symbol)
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


def is_local_moe_ffn_w8a8_supported(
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
    """Return whether Ascend 950 W8A8 ``local_moe_ffn_w8a8`` supports this call (zero allocation)."""
    aclnn_symbol = _resolve_w8a8_aclnn_symbol(x)
    if aclnn_symbol is None or not is_op_backend_available(_W8A8_OP_NAME, aclnn_symbol):
        return False
    try:
        validate_w8a8_weight_tensors(
            _W8A8_OP_NAME,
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
        resolved_aic = resolve_num_aic(_W8A8_OP_NAME, x, num_experts, num_aic)
        group_sizes_list = normalize_group_sizes(shared_group_sizes)
        _validate_w8a8_meta(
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


def local_moe_ffn_w8a8(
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
    """Ascend 950 W8A8 (all-layer OCP MXFP8) local multi-head MoE FFN operator (no fallback).

    Fixed ``d512`` profile (enforced by the C++ plugin and fake op):
    - Routed OCP MXFP8 ``512 -> 2048 -> 512`` (``top_k = 8``), row-major along K.
    - Optional shared/group OCP MXFP8 ``6144 -> 2048 -> 6144`` (``1 <= N <= 4``, stacked ``[gate; up]``).

    When ``x_shared`` is ``None``, runs native pure-routed mode and returns ``(out_routed, None)``.
    Routing indices outside ``[0, num_experts)`` are safely ignored in-kernel with zero output
    contribution (no blocking host-device range scan on the hot path).
    """
    validate_w8a8_weight_tensors(
        _W8A8_OP_NAME,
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
    _validate_routing_dtypes(_W8A8_OP_NAME, topk_probs, topk_indices, strict_routing_dtypes=False)
    resolved_aic = resolve_num_aic(_W8A8_OP_NAME, x, num_experts, num_aic)
    aclnn_symbol = _resolve_w8a8_aclnn_symbol(x)
    if aclnn_symbol is None:
        raise ParametersInvalid(f"{_W8A8_OP_NAME}: x must be 2D or 3D with last dim 512, got shape={tuple(x.shape)}")
    require_op_backend_available(_W8A8_OP_NAME, aclnn_symbol)
    group_sizes_list = normalize_group_sizes(shared_group_sizes)
    out_routed, out_shared = _local_moe_ffn_w8a8_op(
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


def is_local_moe_ffn_w4a4_supported(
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
    """Return whether Ascend 950 W4A4 ``local_moe_ffn_w4a4`` supports this call (zero allocation)."""
    aclnn_symbol = _resolve_w4a4_aclnn_symbol(x)
    if aclnn_symbol is None or not is_op_backend_available(_W4A4_OP_NAME, aclnn_symbol):
        return False
    try:
        validate_w4a4_weight_tensors(
            _W4A4_OP_NAME,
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
        resolved_aic = resolve_num_aic(_W4A4_OP_NAME, x, num_experts, num_aic)
        group_sizes_list = normalize_group_sizes(shared_group_sizes)
        _validate_w4a4_meta(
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


def local_moe_ffn_w4a4(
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
    """Ascend 950 W4A4 (all-layer MXFP4) local multi-head MoE FFN operator (no fallback).

    Fixed ``d512`` profile (enforced by the C++ plugin and fake op):
    - Routed MXFP4 ``512 -> 2048 -> 512`` (``top_k = 8``), packed row-major along K.
    - Optional shared/group MXFP4 ``6144 -> 2048 -> 6144`` (``1 <= N <= 4``, stacked ``[gate; up]``).

    When ``x_shared`` is ``None``, runs native pure-routed mode and returns ``(out_routed, None)``.
    Routing indices outside ``[0, num_experts)`` are safely ignored in-kernel with zero output
    contribution (no blocking host-device range scan on the hot path).
    """
    validate_w4a4_weight_tensors(
        _W4A4_OP_NAME,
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
    _validate_routing_dtypes(_W4A4_OP_NAME, topk_probs, topk_indices, strict_routing_dtypes=False)
    resolved_aic = resolve_num_aic(_W4A4_OP_NAME, x, num_experts, num_aic)
    aclnn_symbol = _resolve_w4a4_aclnn_symbol(x)
    if aclnn_symbol is None:
        raise ParametersInvalid(f"{_W4A4_OP_NAME}: x must be 2D or 3D with last dim 512, got shape={tuple(x.shape)}")
    require_op_backend_available(_W4A4_OP_NAME, aclnn_symbol)
    group_sizes_list = normalize_group_sizes(shared_group_sizes)
    out_routed, out_shared = _local_moe_ffn_w4a4_op(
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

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

"""Ascend 950 multi-head MoE (MH-MoE) fused router operator."""

from __future__ import annotations

import torch

from ...utils import ParametersInvalid
from .._custom_ops import (
    moe_gating_top_k as _moe_gating_top_k_op,
    validate_moe_gating_top_k_meta as _validate_router_meta,
)
from .mhmoe_common import (
    is_op_backend_available,
    is_valid_int,
    require_op_backend_available,
    resolve_num_aic,
    validate_router_weight_tensors,
)

_ROUTER_OP_NAME = "moe_gating_top_k"
_ROUTER_ACLNN_SYMBOL = "aclnnMindieMoeGatingTopK"


def _coerce_real_to_float(name: str, value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ParametersInvalid(f"{_ROUTER_OP_NAME}: {name} must be a real number, got {type(value).__name__}")
    try:
        return float(value)
    except OverflowError as exc:
        raise ParametersInvalid(f"{_ROUTER_OP_NAME}: {name} overflows float range") from exc


def _validate_router_scalars(
    num_experts: object,
    top_k: object,
    route_norm: object,
    route_scale: object,
    norm_eps: object,
) -> tuple[float, float]:
    if not is_valid_int(num_experts) or num_experts < 0:
        raise ParametersInvalid(f"{_ROUTER_OP_NAME}: num_experts must be a nonnegative int, got {num_experts!r}")
    if not is_valid_int(top_k) or top_k <= 0:
        raise ParametersInvalid(f"{_ROUTER_OP_NAME}: top_k must be a positive int, got {top_k!r}")
    if not isinstance(route_norm, bool):
        raise ParametersInvalid(f"{_ROUTER_OP_NAME}: route_norm must be a bool, got {type(route_norm).__name__}")
    return (
        _coerce_real_to_float("route_scale", route_scale),
        _coerce_real_to_float("norm_eps", norm_eps),
    )


def is_moe_gating_top_k_supported(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
    num_experts: int = 0,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = 4.9,
    norm_eps: float = 1e-12,
    num_aic: int | None = None,
) -> bool:
    """Return whether Ascend 950 fused ``moe_gating_top_k`` supports this call (zero allocation)."""
    if not is_op_backend_available(_ROUTER_OP_NAME, _ROUTER_ACLNN_SYMBOL):
        return False
    try:
        validate_router_weight_tensors(_ROUTER_OP_NAME, gate_hi, gate_lo=gate_lo, expert_bias=expert_bias)
        route_scale_f, norm_eps_f = _validate_router_scalars(num_experts, top_k, route_norm, route_scale, norm_eps)
        resolved_aic = resolve_num_aic(_ROUTER_OP_NAME, x_heads, max(int(num_experts), 1), num_aic)
        _validate_router_meta(
            x_heads,
            gate_hi,
            gate_lo,
            expert_bias,
            int(num_experts),
            int(top_k),
            route_norm,
            route_scale_f,
            norm_eps_f,
            resolved_aic,
        )
    except (ParametersInvalid, RuntimeError):
        return False
    return True


def moe_gating_top_k(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
    num_experts: int = 0,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = 4.9,
    norm_eps: float = 1e-12,
    num_aic: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascend 950 fused multi-head MoE router operator (no fallback).

    Fuses ``Batched MatMul (Dual-BF16 / Single-BF16) + Sigmoid + optional per-head bias +
    descending Top-K (strict smallest-expert-id tie-breaking) + unbiased Gather + optional L1
    renormalization * route_scale`` into a single zero-GM-workspace MIX launch.

    Dynamic dimensions and static metadata constraints are enforced by the C++ plugin and fake op:
    - ``x_heads``: BF16 ``[S, H, D]`` (arbitrary positive ``S, H, D``).
    - ``gate_hi``: contiguous BF16 ``[H * E, D]`` (or ``[H, E, D]``).
    - ``gate_lo``: optional contiguous BF16 residual matching ``gate_hi`` (Dual-BF16 when provided,
      Single-BF16 when ``None``).
    - ``expert_bias``: optional contiguous FP32 per-head selection bias ``[H * E]`` (or ``[H, E]``).
    - ``1 <= top_k <= min(E, 64)``; returns ``(topk_probs [H, S, K] float32,
      topk_indices [H, S, K] int32)``.
    """
    validate_router_weight_tensors(_ROUTER_OP_NAME, gate_hi, gate_lo=gate_lo, expert_bias=expert_bias)
    route_scale_f, norm_eps_f = _validate_router_scalars(num_experts, top_k, route_norm, route_scale, norm_eps)
    resolved_aic = resolve_num_aic(_ROUTER_OP_NAME, x_heads, max(int(num_experts), 1), num_aic)
    require_op_backend_available(_ROUTER_OP_NAME, _ROUTER_ACLNN_SYMBOL)
    return _moe_gating_top_k_op(
        x_heads,
        gate_hi,
        gate_lo,
        expert_bias,
        int(num_experts),
        int(top_k),
        route_norm,
        route_scale_f,
        norm_eps_f,
        resolved_aic,
    )

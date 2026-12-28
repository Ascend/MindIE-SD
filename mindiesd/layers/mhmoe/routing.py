#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""BF16 multi-head MoE routing (stages 3-4): logits, gating and top-k selection."""

from __future__ import annotations

import weakref
from collections import OrderedDict

import torch
import torch.nn.functional as F

from ...utils.logs.logging import logger
from .config import MHMoEConfig

ROUTING_NORM_EPS = 1e-12
_VALID_ROUTER_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_GATING_MAX_EXPERTS = 2048
_ROUTER_PREPARE_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_ROUTER_PREPARE_CACHE_MAX = 256
_FUSED_ROUTER_KERNEL_LOGGED = False


def compute_router_logits(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    config: MHMoEConfig,
) -> torch.Tensor:
    """Per-head expert logits ``[H, T, E]`` in FP32 from ``x_heads`` and router weights."""

    gate = router_weight.reshape(config.num_heads, config.num_experts, config.head_dim)
    gate = gate.to(torch.float32)
    # Head-major contiguous operand: matches the vllm-omni native ``_route`` math.
    x_route = hidden_states.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
    return torch.einsum("hsd,hed->hse", x_route, gate)


def topk_probs_and_indices(
    logits: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "sigmoid",
    expert_bias: torch.Tensor | None = None,
    route_norm: bool = True,
    norm_eps: float = ROUTING_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score ``[H, T, E]`` logits and return ``(probs [H, T, K] fp32, ids [H, T, K])``.

    ``expert_bias`` only shifts the selection scores and never changes the
    returned routing probabilities, matching the native training recipe.
    """

    if logits.ndim != 3:
        raise ValueError(f"router logits must be [H, T, E], got shape {tuple(logits.shape)}")
    if not 0 < top_k <= logits.shape[-1]:
        raise ValueError(f"top_k must be in [1, {logits.shape[-1]}], got {top_k}")
    if score_func == "sigmoid":
        router_scores = torch.sigmoid(logits)
    elif score_func == "softmax":
        router_scores = torch.softmax(logits, dim=-1)
    else:
        raise ValueError(f"unsupported score_func {score_func!r}")

    selection_scores = router_scores
    if expert_bias is not None:
        bias = expert_bias.to(torch.float32).view(logits.shape[0], 1, -1)
        selection_scores = selection_scores + bias
    topk_indices = torch.topk(selection_scores, top_k, dim=-1).indices
    topk_probs = router_scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)
    return topk_probs, topk_indices


def _validate_route_inputs(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor | None,
    *,
    config: MHMoEConfig,
    expert_bias: torch.Tensor | None,
) -> None:
    if not isinstance(hidden_states, torch.Tensor):
        raise TypeError(f"hidden_states must be a torch.Tensor, got {type(hidden_states).__name__}")
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be [T, H, D], got shape {tuple(hidden_states.shape)}")
    if tuple(hidden_states.shape[1:]) != (config.num_heads, config.head_dim):
        raise ValueError(
            f"hidden_states must be [T, {config.num_heads}, {config.head_dim}], got shape {tuple(hidden_states.shape)}"
        )
    if expert_bias is not None:
        if not isinstance(expert_bias, torch.Tensor):
            raise TypeError(f"expert_bias must be a torch.Tensor, got {type(expert_bias).__name__}")
        if tuple(expert_bias.shape) != (config.num_flat_experts,):
            raise ValueError(f"expert_bias shape must be {(config.num_flat_experts,)}, got {tuple(expert_bias.shape)}")
        if expert_bias.dtype not in _VALID_ROUTER_DTYPES:
            raise ValueError(f"expert_bias dtype must be one of {_VALID_ROUTER_DTYPES}, got {expert_bias.dtype}")
        if expert_bias.device != hidden_states.device:
            raise ValueError(f"expert_bias is on {expert_bias.device}, expected {hidden_states.device}")

    if router_weight is None:
        raise ValueError("router_weight is required for fused_mhmoe")
    if not isinstance(router_weight, torch.Tensor):
        raise TypeError(f"router_weight must be a torch.Tensor, got {type(router_weight).__name__}")
    expected = (config.num_flat_experts, config.head_dim)
    if tuple(router_weight.shape) != expected:
        raise ValueError(f"router_weight shape must be {expected}, got {tuple(router_weight.shape)}")
    if router_weight.dtype not in _VALID_ROUTER_DTYPES:
        raise ValueError(f"router_weight dtype must be one of {_VALID_ROUTER_DTYPES}, got {router_weight.dtype}")
    if router_weight.device != hidden_states.device:
        raise ValueError(f"router_weight is on {router_weight.device}, expected {hidden_states.device}")


def route_heads(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor | None = None,
    *,
    config: MHMoEConfig,
    expert_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-head top-k routing for ``hidden_states [T, H, D]``.

    Returns head-major ``(probs [H, T, K] fp32, indices [H, T, K] int64)`` with
    ``config.route_scale`` already applied to ``probs``.
    """

    _validate_route_inputs(hidden_states, router_weight, config=config, expert_bias=expert_bias)
    logits = compute_router_logits(hidden_states, router_weight, config=config)
    probs, indices = topk_probs_and_indices(
        logits,
        config.top_k,
        score_func=config.score_func,
        expert_bias=expert_bias,
        route_norm=config.route_norm,
    )
    return probs * config.route_scale, indices


def _fused_router_eligible(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor | None,
    *,
    config: MHMoEConfig,
) -> bool:
    """Return whether F2 can use the MindIE ``moe_gating_top_k`` fused MIX kernel."""
    if config.score_func != "sigmoid":
        return False
    if not str(hidden_states.device).startswith("npu"):
        return False
    if hidden_states.dtype != torch.bfloat16:
        return False
    if router_weight is None or router_weight.dtype not in (torch.bfloat16, torch.float32):
        return False
    top_k = int(config.top_k)
    if top_k > 64 or top_k > int(config.num_experts):
        return False
    return True


def _tensor_version(tensor: torch.Tensor) -> int:
    """Version counter used as cache key; inference tensors have no version counter."""
    try:
        return int(tensor._version)
    except RuntimeError:
        return -1


def _split_gate_dual_bf16(gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an FP32/FP16 router weight into contiguous Dual-BF16 ``(gate_hi, gate_lo)``."""
    gate_f32 = gate.to(torch.float32)
    gate_hi = gate_f32.to(torch.bfloat16)
    gate_lo = (gate_f32 - gate_hi.to(torch.float32)).to(torch.bfloat16)
    return gate_hi.contiguous(), gate_lo.contiguous()


def _tensor_sig(tensor: torch.Tensor) -> tuple:
    """Cache-key signature: address, version, shape, stride/layout, dtype and device.

    ``stride()`` is part of the signature because two views of the same storage
    can share address, shape and version while holding different data (e.g.
    ``base.view(m, n)`` vs ``base.view(n, m).t()``).
    """

    return (
        tensor.data_ptr(),
        _tensor_version(tensor),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        str(tensor.device),
    )


def _prepared_router_weights(
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor | None,
    config: MHMoEConfig,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, bool]:
    """Return cached contiguous ``(gate_hi, gate_lo, bias, use_dual_bf16)`` for the fused router.

    The cache key covers address, version, shape, stride, dtype and device of
    both source tensors; cached entries hold weak references to the sources so
    a hit also requires object identity (address reuse misses and rebuilds).
    Tensors without a version counter (e.g. inference tensors, ``_version ==
    -1``) bypass the cache because in-place updates would not invalidate it.
    """

    use_dual_bf16 = router_weight.dtype != torch.bfloat16
    router_sig = _tensor_sig(router_weight)
    bias_sig = None if expert_bias is None else _tensor_sig(expert_bias)
    key = (
        router_sig,
        bias_sig,
        int(config.num_heads),
        int(config.num_experts),
        bool(use_dual_bf16),
    )
    cacheable = router_sig[1] >= 0 and (bias_sig is None or bias_sig[1] >= 0)
    if cacheable:
        cached = _ROUTER_PREPARE_CACHE.get(key)
        if cached is not None:
            prepared, router_ref, bias_ref = cached
            router_ok = router_ref() is router_weight
            bias_ok = expert_bias is None or (bias_ref is not None and bias_ref() is expert_bias)
            if router_ok and bias_ok:
                _ROUTER_PREPARE_CACHE.move_to_end(key)
                return prepared

    num_rows = int(config.num_flat_experts)
    gate = router_weight.reshape(num_rows, int(router_weight.shape[-1]))
    if use_dual_bf16:
        gate_hi, gate_lo = _split_gate_dual_bf16(gate)
    else:
        gate_hi = gate.to(torch.bfloat16).contiguous()
        gate_lo = None
    bias = None
    if expert_bias is not None:
        bias = expert_bias.to(torch.float32).reshape(num_rows).contiguous()
    prepared = (gate_hi, gate_lo, bias, use_dual_bf16)
    if cacheable:
        _ROUTER_PREPARE_CACHE[key] = (
            prepared,
            weakref.ref(router_weight),
            None if expert_bias is None else weakref.ref(expert_bias),
        )
        if len(_ROUTER_PREPARE_CACHE) > _ROUTER_PREPARE_CACHE_MAX:
            _ROUTER_PREPARE_CACHE.popitem(last=False)
    return prepared


def _route_heads_fused_kernel(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    config: MHMoEConfig,
    expert_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch MIX kernel route (``moe_gating_top_k`` internal operator)."""
    global _FUSED_ROUTER_KERNEL_LOGGED
    from .moe_gating_top_k import moe_gating_top_k

    gate_hi, gate_lo, bias, use_dual_bf16 = _prepared_router_weights(router_weight, expert_bias, config)
    if not _FUSED_ROUTER_KERNEL_LOGGED:
        _FUSED_ROUTER_KERNEL_LOGGED = True
        logger.info(
            "fused MHMoE F2 using MindieMoeGatingTopK kernel: H=%d E=%d D=%d K=%d dual_bf16=%s",
            int(config.num_heads),
            int(config.num_experts),
            int(config.head_dim),
            int(config.top_k),
            bool(use_dual_bf16),
        )
    probs, indices = moe_gating_top_k(
        hidden_states.contiguous(),
        gate_hi,
        gate_lo,
        bias,
        int(config.num_experts),
        int(config.top_k),
        bool(config.route_norm),
        float(config.route_scale),
        ROUTING_NORM_EPS,
    )
    expected = (int(config.num_heads), int(hidden_states.shape[0]), int(config.top_k))
    if tuple(probs.shape) != expected or tuple(indices.shape) != expected:
        raise RuntimeError(
            f"moe_gating_top_k returned shapes {tuple(probs.shape)}/{tuple(indices.shape)}, expected {expected}"
        )
    return probs.to(torch.float32), indices.to(torch.int64)


def route_heads_fused(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor | None = None,
    *,
    config: MHMoEConfig,
    expert_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """F2 routing fusion: ``mindie_moe_gating_top_k`` or logits + ``npu_moe_gating_top_k``.

    The fused MIX kernel (``moe_gating_top_k``) runs logits matmul, sigmoid,
    expert bias, top-k, norm and scale in one launch.  When its preconditions
    are not met or it fails, routing falls back to ``npu_moe_gating_top_k`` and
    finally to :func:`topk_probs_and_indices` (with ``route_scale`` applied).
    """

    _validate_route_inputs(hidden_states, router_weight, config=config, expert_bias=expert_bias)
    if _fused_router_eligible(hidden_states, router_weight, config=config):
        try:
            return _route_heads_fused_kernel(
                hidden_states,
                router_weight,
                config=config,
                expert_bias=expert_bias,
            )
        except Exception as exc:
            logger.warning(
                "fused MHMoE F2 mindie_moe_gating_top_k failed (%s: %s); falling back to npu_moe_gating_top_k route",
                type(exc).__name__,
                exc,
            )

    logits = compute_router_logits(hidden_states, router_weight, config=config)
    try:
        import torch_npu

        op = getattr(torch_npu, "npu_moe_gating_top_k", None)
    except ImportError:
        op = None
    if callable(op):
        experts = int(logits.shape[-1])
        if experts <= _GATING_MAX_EXPERTS:
            try:
                heads, tokens, _ = logits.shape
                bias = None
                if expert_bias is not None:
                    bias = expert_bias.to(torch.float32).reshape(heads, experts)
                if config.score_func == "softmax":
                    norm_type = 0
                else:
                    norm_type = 1 if config.route_norm else 3
                probs_list = []
                idx_list = []
                for head in range(heads):
                    x_head = logits[head].to(torch.float32).contiguous()
                    bias_head = None if bias is None else bias[head].contiguous()
                    y_head, idx_head, _ = op(
                        x_head,
                        int(config.top_k),
                        bias=bias_head,
                        norm_type=int(norm_type),
                        renorm=int(config.route_norm),
                        routed_scaling_factor=float(config.route_scale),
                        eps=ROUTING_NORM_EPS,
                    )
                    probs_list.append(y_head.to(torch.float32))
                    idx_list.append(idx_head.to(torch.int64))
                probs = torch.stack(probs_list, dim=0)
                indices = torch.stack(idx_list, dim=0)
                expected = (heads, tokens, config.top_k)
                if tuple(probs.shape) != expected or tuple(indices.shape) != expected:
                    raise RuntimeError(
                        f"npu_moe_gating_top_k returned shapes {tuple(probs.shape)}/{tuple(indices.shape)}, "
                        f"expected {expected}"
                    )
                return probs, indices
            except Exception as exc:
                logger.warning(
                    "fused MHMoE F2 npu_moe_gating_top_k failed (%s: %s); falling back to torch gating",
                    type(exc).__name__,
                    exc,
                )
        else:
            logger.warning(
                "fused MHMoE F2 supports at most %d experts per head, got %d; falling back to torch gating",
                _GATING_MAX_EXPERTS,
                experts,
            )
    else:
        logger.warning("fused MHMoE F2 npu_moe_gating_top_k is unavailable; falling back to torch gating")
    probs, indices = topk_probs_and_indices(
        logits,
        config.top_k,
        score_func=config.score_func,
        expert_bias=expert_bias,
        route_norm=config.route_norm,
    )
    return probs * config.route_scale, indices


__all__ = [
    "ROUTING_NORM_EPS",
    "compute_router_logits",
    "route_heads",
    "route_heads_fused",
    "topk_probs_and_indices",
]

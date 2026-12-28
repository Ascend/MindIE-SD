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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for MindIE-SD from vllm-omni (MAGI-2 MHMoE Ascend expert path).
# Source: vllm_omni/diffusion/models/magi2/layers/npu/mh_moe.py
# MindIE-SD changes: SwiGLU7 chunked in-place activation, hook plumbing,
# input validation and the grouped-MatMul helper below.

"""BF16 MHMoE expert execution (stages 5-9): InitRouting, GMM1, SwiGLU7, GMM2, Unpermute."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .config import MHMoEConfig
from .weights import MHMoEWeight

MAX_LOCAL_FLAT_EXPERTS = 1024
_SWIGLU7_GATE_LIMIT = 7.0
_SWIGLU7_UP_LIMIT = 7.0
_SWIGLU7_SLOPE = 1.702
_SWIGLU7_UP_OFFSET = 1.0
# Element budget per chunk of the in-place SwiGLU7: ~4M FP32 elements (~16 MiB)
# keeps every temporary well below the 6.62 GiB full-tensor FP32 copy that
# would otherwise be needed on long video sequences.
_SWIGLU7_CHUNK_ELEMS = 4 << 20

# T3 extension point: a fused experts implementation (mh_moe_fused_shared in
# PR #1147) can register here.  Returning ``None`` falls back to this file's
# non-fused implementation for the call.
_FUSED_EXPERTS_HOOK: Callable[..., torch.Tensor | None] | None = None


def set_fused_experts_hook(hook: Callable[..., torch.Tensor | None] | None) -> None:
    """Register (or clear) the T3 fused experts backend hook."""

    global _FUSED_EXPERTS_HOOK
    _FUSED_EXPERTS_HOOK = hook


def swiglu7_pair(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Reference SwiGLU7 activation: clamp(7), sigmoid(1.702 * gate) * (up + 1)."""

    dtype = gate.dtype
    gate = gate.float().clamp(max=_SWIGLU7_GATE_LIMIT)
    up = up.float().clamp(min=-_SWIGLU7_UP_LIMIT, max=_SWIGLU7_UP_LIMIT)
    return (gate * torch.sigmoid(_SWIGLU7_SLOPE * gate) * (up + _SWIGLU7_UP_OFFSET)).to(dtype)


def _swiglu7_inplace_(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Chunked in-place SwiGLU7: overwrite ``gate`` with the activation result.

    Elementwise identical (same operations, same order, same dtypes) to
    :func:`swiglu7_pair`, but computes one chunk at a time so the FP32
    temporaries stay bounded and the BF16 output reuses ``gate`` instead of
    allocating another full-size buffer.  On MAGI-2 long video sequences the
    full-tensor variant needs >6 GiB per temporary, which does not fit next to
    the other live buffers at steady state.
    """

    if gate.shape != up.shape:
        raise ValueError(f"gate and up must share a shape, got {tuple(gate.shape)} and {tuple(up.shape)}")
    if gate.ndim == 0:
        raise ValueError("gate and up must have at least one dimension")
    dtype = gate.dtype
    cols = gate.shape[-1]
    gate_rows = gate.reshape(-1, cols)
    up_rows = up.reshape(-1, cols)
    total_rows = gate_rows.shape[0]
    if total_rows == 0:
        return gate
    step = max(1, _SWIGLU7_CHUNK_ELEMS // max(cols, 1))
    for begin in range(0, total_rows, step):
        end = min(begin + step, total_rows)
        gate_chunk = gate_rows[begin:end].float().clamp(max=_SWIGLU7_GATE_LIMIT)
        up_chunk = up_rows[begin:end].float().clamp(min=-_SWIGLU7_UP_LIMIT, max=_SWIGLU7_UP_LIMIT)
        result = (gate_chunk * torch.sigmoid(_SWIGLU7_SLOPE * gate_chunk) * (up_chunk + _SWIGLU7_UP_OFFSET)).to(dtype)
        gate_rows[begin:end] = result
    return gate


def flatten_routes(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten ``[H, T, K]`` routes to token-major ``[T*H, K]`` ids (int32) and probs."""

    heads, sequence, top_k = topk_indices.shape
    head_offsets = torch.arange(heads, device=topk_indices.device, dtype=topk_indices.dtype)
    head_offsets = head_offsets.view(1, heads, 1).mul(num_experts)
    flat_ids = (topk_indices.permute(1, 0, 2).contiguous() + head_offsets).reshape(sequence * heads, top_k)
    flat_probs = topk_probs.permute(1, 0, 2).contiguous().reshape(sequence * heads, top_k)
    return flat_ids.to(torch.int32).contiguous(), flat_probs


def init_routing(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the stable flattened-expert CSR layout (stage 5, torch layout).

    Mirrors ``global_sort_routes`` in vllm-omni: stable argsort over the
    head-major flattened expert id, ``gather_ids`` are token indices (int32),
    ``sorted_probs`` aligned with the gathered rows (float32) and ``offsets``
    are cumulative expert counts (``group_list_type=0`` semantics, length
    ``H*E + 1`` with ``offsets[0] == 0``).
    """

    if topk_probs.shape != topk_indices.shape or topk_indices.ndim != 3:
        raise ValueError("top-k probabilities and indices must share an [H, T, K] shape")
    heads, tokens, top_k = topk_indices.shape
    device = topk_indices.device
    # Flat expert id of every route: head h owns experts [h * E, (h + 1) * E).
    per_head_base = torch.arange(heads, device=device).mul(num_experts)
    route_experts = (topk_indices + per_head_base[:, None, None]).flatten()
    # Stable sort keeps the (head, token, slot) order inside each expert group.
    route_order = torch.argsort(route_experts, stable=True)
    token_owner = torch.arange(tokens, device=device).repeat_interleave(top_k).repeat(heads)
    gather_ids = token_owner.gather(0, route_order).to(torch.int32)
    sorted_probs = topk_probs.flatten().index_select(0, route_order).float()
    rows_per_expert = torch.bincount(route_experts, minlength=heads * num_experts)
    leading_zero = torch.zeros(1, device=device, dtype=torch.long)
    offsets = torch.cat((leading_zero, rows_per_expert.cumsum(0)), dim=0)
    return gather_ids, sorted_probs, offsets


def _grouped_matmul_npu(activation: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor) -> torch.Tensor:
    """One Ascend ACLNN grouped MatMul over the expert segments in ``group_list``."""

    import torch_npu

    products = torch_npu.npu_grouped_matmul(
        x=[activation],
        weight=[weight],
        split_item=2,
        group_list_type=0,
        group_type=0,
        group_list=group_list,
    )
    return products[0]


def experts_forward_npu(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Non-fused Ascend ACLNN grouped-matmul expert path."""

    import torch_npu  # noqa: F401

    sequence, heads, head_dim = x.shape
    num_flat_experts = heads * num_experts
    if num_flat_experts > MAX_LOCAL_FLAT_EXPERTS:
        raise ValueError(
            "Ascend grouped MatMul supports at most "
            f"{MAX_LOCAL_FLAT_EXPERTS} local expert groups; got {heads} heads x {num_experts} experts. "
            "Use SP/TP head sharding."
        )
    if w_gate.shape[0] != num_flat_experts:
        raise ValueError(f"expected {num_flat_experts} flattened experts, got {w_gate.shape[0]}")
    top_k = topk_indices.shape[-1]
    flat_ids, flat_probs = flatten_routes(topk_probs, topk_indices, num_experts)
    flat_x = x.reshape(sequence * heads, head_dim).contiguous()
    # Each rank owns all heads of its local tokens, so the routing domain is the
    # full head x expert grid and every token activates ``top_k`` routes.
    active_num = flat_x.shape[0] * top_k
    sorted_hidden, expanded_row_idx, expert_tokens = torch_npu.npu_moe_init_routing_v2(
        flat_x,
        flat_ids,
        quant_mode=-1,
        scale=None,
        row_idx_type=0,
        active_num=active_num,
        expert_num=num_flat_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_flat_experts],
    )[:3]
    group_list = expert_tokens.to(torch.int64)
    gate = _grouped_matmul_npu(sorted_hidden, w_gate, group_list)
    up = _grouped_matmul_npu(sorted_hidden, w_up, group_list)
    del sorted_hidden
    hidden = _swiglu7_inplace_(gate, up)
    del gate, up
    sorted_output = _grouped_matmul_npu(hidden, w_down, group_list)
    del hidden
    token_rows = torch.abs(expanded_row_idx)
    output = torch_npu.npu_moe_token_unpermute(
        sorted_output,
        token_rows,
        probs=flat_probs.to(sorted_output.dtype),
    )
    return output.view_as(x)


def _validate_expert_inputs(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    config: MHMoEConfig,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
    if x.ndim != 3 or tuple(x.shape[1:]) != (config.num_heads, config.head_dim):
        raise ValueError(f"expert input must be [T, {config.num_heads}, {config.head_dim}], got shape {tuple(x.shape)}")
    sequence = x.shape[0]
    expected_routes = (config.num_heads, sequence, config.top_k)
    if topk_indices.shape != expected_routes or topk_probs.shape != expected_routes:
        raise ValueError(
            f"routing tensors must be [H, T, K] = {expected_routes}, "
            f"got indices {tuple(topk_indices.shape)} and probs {tuple(topk_probs.shape)}"
        )
    total = config.num_flat_experts
    expected_weights = {
        "gate_weight": ((total, config.head_dim, config.intermediate_size), w_gate),
        "up_weight": ((total, config.head_dim, config.intermediate_size), w_up),
        "down_weight": ((total, config.intermediate_size, config.head_dim), w_down),
    }
    for name, (shape, tensor) in expected_weights.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} shape must be {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
        if tensor.device != x.device:
            raise ValueError(f"{name} is on {tensor.device}, expected {x.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


def experts_forward(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    config: MHMoEConfig,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Run the task-2 non-fused expert pipeline for local heads.

    ``x`` is ``[T, H, D]`` BF16, routing tensors are head-major ``[H, T, K]``;
    the output has the same shape as ``x``.
    """

    w_gate_t = w_gate.tensor if isinstance(w_gate, MHMoEWeight) else w_gate
    w_up_t = w_up.tensor if isinstance(w_up, MHMoEWeight) else w_up
    w_down_t = w_down.tensor if isinstance(w_down, MHMoEWeight) else w_down
    _validate_expert_inputs(x, topk_probs, topk_indices, config, w_gate_t, w_up_t, w_down_t)

    if _FUSED_EXPERTS_HOOK is not None:
        fused = _FUSED_EXPERTS_HOOK(
            x,
            topk_probs,
            topk_indices,
            config,
            w_gate_t,
            w_up_t,
            w_down_t,
        )
        if fused is not None:
            return fused
    return experts_forward_npu(
        x,
        topk_probs,
        topk_indices,
        config.num_experts,
        w_gate_t,
        w_up_t,
        w_down_t,
    )


__all__ = [
    "MAX_LOCAL_FLAT_EXPERTS",
    "experts_forward",
    "experts_forward_npu",
    "flatten_routes",
    "init_routing",
    "set_fused_experts_hook",
    "swiglu7_pair",
]

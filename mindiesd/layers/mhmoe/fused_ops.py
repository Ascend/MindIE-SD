#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. all rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused levels for the MHMoE pipeline.

* F2 route: ``routing.route_heads_fused`` (gating op + logits matmul).
* F3 experts: ``local_moe_ffn_bf16`` / ``local_moe_ffn_mixed_w4a4_w8a8`` /
  ``local_moe_ffn_w8a8`` kernels (routed + shared/modality experts); kernel
  failures propagate to the caller, there is no non-fused reference fallback.
* F1/F4 comm: ``npu_matmul_all_to_all`` / ``npu_all_to_all_matmul`` versus
  ``matmul + all_to_all_single``.
"""

from __future__ import annotations

import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...utils.logs.logging import logger
from .experts import experts_forward
from .local_moe_ffn import local_moe_ffn_bf16, local_moe_ffn_mixed_w4a4_w8a8, local_moe_ffn_w8a8
from .parallel import _validate_exchange_state, exchange_forward, reverse_exchange
from .weights import (
    MHMoEQuantWeight,
    SharedExpertWeights,
    _ROUTED_PACKING,
    _W8A8_ROUTED_PACKING,
    _routed_quant_packing,
)

_COMM_WORLDS = (2, 4, 8, 16)
_LAST_EXPERTS_KERNEL: str | None = None


def _log_experts_kernel(kernel: str, *, shared: bool) -> None:
    """Log the selected F3 experts kernel on first execution and on path change.

    Mirrors the one-shot F2 router log so an end-to-end run can be checked
    against the kernel that actually executed (BF16 vs mixed-quantized, with
    or without the shared experts branch) without printing on every call.
    """

    global _LAST_EXPERTS_KERNEL
    selection = f"{kernel} (shared={'on' if shared else 'off'})"
    if selection != _LAST_EXPERTS_KERNEL:
        _LAST_EXPERTS_KERNEL = selection
        logger.info("fused MHMoE F3 experts selected kernel: %s", selection)


def _get_npu_op(name: str):
    try:
        import torch_npu
    except ImportError:
        return None
    op = getattr(torch_npu, name, None)
    return op if callable(op) else None


def _exchange_hcom_name(exchange_group: object) -> str:
    """Return the HCCL comm name of a caller-created exchange ProcessGroup.

    The name is cached per exchange group so the per-layer fused F1/F4 calls do
    not re-query the HCCL backend on every MoE layer.  The cache holds only a
    weak reference to the group (with a finalizer dropping the entry) so a
    destroyed group can be garbage collected and a reused ``id`` never hits a
    stale name.
    """

    if exchange_group is None:
        raise ValueError("exchange_group is required for fused communication")
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("fused communication requires an initialized torch.distributed group")
    entry_id = id(exchange_group)
    cached = _exchange_hcom_name.cache.get(entry_id)
    if cached is not None and cached[0]() is exchange_group:
        return cached[1]
    local_rank = dist.get_rank(exchange_group)
    backend = exchange_group._get_backend(torch.device("npu"))
    name = backend.get_hccl_comm_name(int(local_rank), init_comm=True)
    if not isinstance(name, str):
        name = str(name)

    def _drop_entry(dead_ref: object, key: int = entry_id) -> None:
        current = _exchange_hcom_name.cache.get(key)
        if current is not None and current[0] is dead_ref:
            _exchange_hcom_name.cache.pop(key, None)

    try:
        group_ref = weakref.ref(exchange_group, _drop_entry)
    except TypeError:
        return name
    _exchange_hcom_name.cache[entry_id] = (group_ref, name)
    return name


_exchange_hcom_name.cache = {}


def _resolve_split_sizes(
    hidden_states: torch.Tensor,
    topology: object,
    head_parallel_size: int,
    token_state: dict | None,
) -> tuple[int, ...]:
    """Resolve exchange token counts, reusing caller-supplied host sizes when given.

    With ``token_state["split_sizes"]`` the per-layer device all-gather and
    ``.item()`` synchronization are skipped; ``None`` keeps the original
    collective fallback.
    """

    tokens = int(hidden_states.shape[0])
    if token_state is None:
        local_count = torch.tensor([tokens], dtype=torch.int64, device=hidden_states.device)
        counts = [torch.empty_like(local_count) for _ in range(head_parallel_size)]
        dist.all_gather(counts, local_count, group=topology.exchange_group)
        return tuple(int(count.item()) for count in counts)
    if not isinstance(token_state, dict):
        raise TypeError(f"token_state must be a dict or None, got {type(token_state).__name__}")
    raw_sizes = token_state.get("split_sizes")
    if raw_sizes is None:
        raise ValueError("token_state must provide split_sizes for the HEAD-parallel exchange")
    split_sizes = tuple(int(size) for size in raw_sizes)
    if len(split_sizes) != head_parallel_size:
        raise ValueError(
            f"token_state split_sizes must contain {head_parallel_size} exchange members, got {split_sizes!r}"
        )
    if any(size < 0 for size in split_sizes):
        raise ValueError(f"token_state split_sizes must be non-negative, got {split_sizes!r}")
    self_index = int(topology.self_index)
    if split_sizes[self_index] != tokens:
        raise ValueError(
            f"token_state split_sizes[{self_index}]={split_sizes[self_index]} does not match "
            f"the local token count {tokens}"
        )
    return split_sizes


def split_linear_exchange(
    hidden_states: torch.Tensor,
    split_weight: torch.Tensor,
    split_bias: torch.Tensor | None,
    topology: object,
    config: object,
    token_state: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    """F1: split linear | first all-to-all for the HEAD-parallel pipeline.

    Returns ``(x_local [sum_s T_s, local_heads, head_dim], token_state)``;
    falls back to ``F.linear + exchange_forward`` when the fused operator is
    unavailable or a fused constraint is not met.  Unequal exchange token
    counts are supported by padding the shorter sender to ``max(split_sizes)``
    and slicing per-sender blocks back to their real sizes.

    ``token_state`` may carry the per-request host token counts already
    reordered into exchange sender order (``split_sizes``); when present the
    per-layer ``all_gather`` + ``.item()`` is skipped and the caller's dict is
    not mutated.
    """

    head_parallel_size = int(topology.head_parallel_size)
    if head_parallel_size <= 1:
        raise ValueError("split_linear_exchange requires head_parallel_size > 1")
    if topology.exchange_group is None:
        raise ValueError("exchange_group is required for the HEAD-parallel pipeline")
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("HEAD parallel pipeline requires an initialized torch.distributed group")

    tokens = int(hidden_states.shape[0])
    split_sizes = _resolve_split_sizes(hidden_states, topology, head_parallel_size, token_state)
    token_state = {
        "split_sizes": split_sizes,
        "rank_order": topology.exchange_rank_order,
        "group_ids": topology.exchange_group_ids,
    }

    uniform = all(size == tokens for size in split_sizes)
    t_max = max(split_sizes) if split_sizes else 0
    head_dim = int(config.head_dim)
    hidden = int(config.hidden_size)
    split_dim = int(config.split_merge_dim)
    local_cols = int(topology.local_heads) * head_dim
    op = _get_npu_op("npu_matmul_all_to_all")
    can_fuse = (
        op is not None
        and all(size > 0 for size in split_sizes)
        and split_bias is None
        and head_parallel_size in _COMM_WORLDS
        and split_dim == head_parallel_size * local_cols
        and tuple(split_weight.shape) == (split_dim, hidden)
    )
    if can_fuse:
        # Selection is group-uniform (it only depends on the resolved
        # split_sizes and static shapes), and once the fused collective starts
        # there is no safe per-rank fallback: any failure propagates so every
        # rank fails the same way instead of one falling back to a different
        # collective.
        hcom = _exchange_hcom_name(topology.exchange_group)
        # The fused operator requires equal token counts per exchange
        # member.  When sequence-parallel shards differ (e.g. 115630
        # tokens over 8 ranks -> three ranks with T and one with T-1),
        # zero-pad the shorter ranks to T_max, run the equal-count op,
        # and slice each sender block back to its real token count.
        padded_input = hidden_states
        if tokens < t_max:
            padded_input = torch.zeros((t_max, hidden), dtype=hidden_states.dtype, device=hidden_states.device)
            padded_input[:tokens] = hidden_states
        # x1: [T_max, hidden] -> x2 transposed split weight [hidden, split_dim];
        # out [T_max * G, hidden / G] ordered by exchange-group sender rank.
        out = op(padded_input.contiguous(), split_weight.t(), hcom, head_parallel_size)
        expected = (t_max * head_parallel_size, local_cols)
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != expected:
            raise RuntimeError(
                f"npu_matmul_all_to_all returned shape {getattr(out, 'shape', None)}, expected {expected}"
            )
        if uniform:
            x_local = out.view(t_max * head_parallel_size, topology.local_heads, head_dim)
        else:
            blocks = out.view(head_parallel_size, t_max, topology.local_heads, head_dim)
            x_local = torch.cat(
                [blocks[index, :size] for index, size in enumerate(split_sizes)],
                dim=0,
            )
        return x_local.contiguous(), token_state

    split_out = F.linear(hidden_states, split_weight, split_bias)  # pylint: disable=not-callable
    x_heads = split_out.reshape(tokens, int(config.num_heads), head_dim)
    x_local, _ = exchange_forward(x_heads, topology, config, split_sizes=split_sizes)
    return x_local, token_state


def merge_linear_exchange(
    output_local: torch.Tensor,
    merge_weight: torch.Tensor,
    merge_bias: torch.Tensor | None,
    topology: object,
    token_state: dict | None,
    config: object,
) -> torch.Tensor:
    """F4: second all-to-all | merge linear for the HEAD-parallel pipeline.

    ``output_local`` is ``[sum_s T_s, local_heads, head_dim]`` in exchange
    sender order; the result is ``[T_rank, hidden]`` in local token order.
    Unequal token counts are padded per sender to ``max(split_sizes)`` before
    the fused equal-count operator and sliced back to ``T_rank`` rows.
    """

    head_parallel_size = int(topology.head_parallel_size)
    if head_parallel_size <= 1:
        raise ValueError("merge_linear_exchange requires head_parallel_size > 1")
    if token_state is None:
        raise ValueError("token_state is required to merge a HEAD-parallel exchange")
    if not isinstance(token_state, dict):
        raise TypeError(f"token_state must be a dict, got {type(token_state).__name__}")
    if topology.exchange_group is None:
        raise ValueError("exchange_group is required for the HEAD-parallel pipeline")
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("HEAD parallel pipeline requires an initialized torch.distributed group")
    for key in ("split_sizes", "group_ids", "rank_order"):
        if key not in token_state:
            raise ValueError(f"token_state must provide {key!r} to merge a HEAD-parallel exchange")
    split_sizes, group_ids, _ = _validate_exchange_state(
        topology,
        token_state["split_sizes"],
        token_state["rank_order"],
        token_state["group_ids"],
    )
    if sum(split_sizes) != int(output_local.shape[0]):
        raise ValueError(
            f"exchange token count mismatch: sum(split_sizes)={sum(split_sizes)} != "
            f"output tokens={output_local.shape[0]}"
        )
    local_tokens = int(split_sizes[topology.self_index])
    t_max = max(split_sizes) if split_sizes else 0
    head_dim = int(config.head_dim)
    hidden = int(config.hidden_size)
    split_dim = int(config.split_merge_dim)
    local_heads = int(topology.local_heads)
    local_cols = local_heads * head_dim
    uniform = all(size == local_tokens for size in split_sizes)
    natural = group_ids == tuple(range(head_parallel_size))

    op = _get_npu_op("npu_all_to_all_matmul")
    can_fuse = (
        op is not None
        and all(size > 0 for size in split_sizes)
        and natural
        and head_parallel_size in _COMM_WORLDS
        and tuple(output_local.shape) == (sum(split_sizes), local_heads, head_dim)
        and tuple(merge_weight.shape) == (hidden, split_dim)
        and split_dim == head_parallel_size * local_cols
    )
    if can_fuse:
        # Group-uniform selection; once the fused collective starts a failure
        # propagates instead of falling back on a subset of ranks.
        hcom = _exchange_hcom_name(topology.exchange_group)
        flat = output_local.reshape(sum(split_sizes), local_cols)
        if uniform:
            x1 = flat.contiguous()
        else:
            # Pad each sender block [T_s, C] to [T_max, C] with zeros so
            # the equal-count all-to-all+matmul op can be used; padded rows
            # are discarded after slicing the local tokens.
            blocks = torch.empty(
                (head_parallel_size, t_max, local_cols),
                dtype=output_local.dtype,
                device=output_local.device,
            )
            offset = 0
            for index, size in enumerate(split_sizes):
                blocks[index, :size] = flat[offset : offset + size]
                if size < t_max:
                    blocks[index, size:] = 0
                offset += size
            x1 = blocks.view(head_parallel_size * t_max, local_cols)
        # x1 [G*T_max, C] -> all-to-all splits rows into G chunks of
        # T_max; x2 is the transposed merge weight [G*C, hidden].
        out, _ = op(x1.contiguous(), merge_weight.t(), hcom, head_parallel_size, all2all_out_flag=False)
        expected = (t_max, hidden)
        if not isinstance(out, torch.Tensor) or tuple(out.shape) != expected:
            raise RuntimeError(
                f"npu_all_to_all_matmul returned shape {getattr(out, 'shape', None)}, expected {expected}"
            )
        out = out[:local_tokens]
        if merge_bias is not None:
            out = out + merge_bias
        return out

    gathered = reverse_exchange(output_local, topology, token_state, config)
    return F.linear(gathered.reshape(local_tokens, split_dim), merge_weight, merge_bias)  # pylint: disable=not-callable


def _validate_modality_group_sizes(
    modality_count: int,
    modality_group_sizes: object,
    m_sh: int,
) -> tuple[int, ...] | None:
    """Validate the per-request modality token counts against ``modality_expert``."""

    if modality_count <= 0:
        if modality_group_sizes is not None:
            raise ValueError("modality_group_sizes must be None when the layer has no modality_expert")
        return None
    if modality_group_sizes is None:
        raise ValueError(
            f"modality_group_sizes is required when modality_expert has {modality_count} experts "
            f"(expected {modality_count} entries)"
        )
    if not isinstance(modality_group_sizes, (tuple, list)):
        raise TypeError(
            f"modality_group_sizes must be a tuple of {modality_count} ints, got {type(modality_group_sizes).__name__}"
        )
    groups = tuple(modality_group_sizes)
    if len(groups) != modality_count:
        raise ValueError(f"modality_group_sizes must have {modality_count} entries, got {len(groups)}")
    for value in groups:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"modality_group_sizes entries must be int, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"modality_group_sizes entries must be non-negative, got {groups!r}")
    if sum(groups) != m_sh:
        raise ValueError(f"modality_group_sizes {groups} must sum to M_sh={m_sh}")
    return groups


def experts_forward_full(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    config: object,
    w_gate: object,
    w_up: object,
    w_down: object,
    *,
    x_shared: torch.Tensor | None = None,
    shared_spec: object | None = None,
    modality_group_sizes: object = None,
    quantized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """F3: routed experts plus optional shared/modality experts.

    Returns ``(out_routed [S, H, D], out_shared [M_sh, hidden] | None)``.

    ``quantized=False`` keeps the BF16 path.  With ``quantized=True`` the
    routed weights are ``MHMoEQuantWeight`` and the shared weights, when
    present, are a quantized ``SharedExpertWeights`` (MXFP8).  Routed packing
    selects the kernel: ``mxfp4_e2m1`` calls ``local_moe_ffn_mixed_w4a4_w8a8``
    (W4A4 routed + W8A8 shared), ``mxfp8_e4m3fn`` calls ``local_moe_ffn_w8a8``
    (W8A8 routed + W8A8 shared); kernel failures propagate (no fallback).

    ``modality_group_sizes`` are the ``N_modality`` token counts of this
    request (one per modality expert; ``None`` when the layer has no
    ``modality_expert``); their sum must equal the shared input row count
    ``M_sh``.  ``shared_spec`` is the merged kernel stack
    (slot 0 = global shared expert, slots 1.. = modality experts).
    """
    if quantized:
        return _experts_forward_full_quant(
            x,
            topk_probs,
            topk_indices,
            config,
            w_gate,
            w_up,
            w_down,
            x_shared=x_shared,
            shared_spec=shared_spec,
            modality_group_sizes=modality_group_sizes,
        )

    if (
        isinstance(w_gate, MHMoEQuantWeight)
        or isinstance(w_up, MHMoEQuantWeight)
        or isinstance(w_down, MHMoEQuantWeight)
    ):
        raise ValueError("quantized weight references require quantized=True")
    if isinstance(shared_spec, SharedExpertWeights) and shared_spec.is_quantized:
        raise ValueError("quantized SharedExpertWeights requires quantized=True")
    if x_shared is None:
        if shared_spec is not None:
            raise ValueError("shared_spec requires x_shared")
        if modality_group_sizes is not None:
            raise ValueError("modality_group_sizes requires a shared_expert")
        _log_experts_kernel("experts_forward", shared=False)
        return experts_forward(x, topk_probs, topk_indices, config, w_gate, w_up, w_down), None
    if not isinstance(shared_spec, SharedExpertWeights):
        raise TypeError(
            f"shared_spec must be a SharedExpertWeights when x_shared is given, got {type(shared_spec).__name__}"
        )
    expected_width = int(shared_spec.w_fc1.shape[2])
    if tuple(x_shared.shape) != (int(x_shared.shape[0]), expected_width):
        raise ValueError(f"x_shared must be [M_sh, {expected_width}], got shape {tuple(x_shared.shape)}")
    m_sh = int(x_shared.shape[0])
    groups = _validate_modality_group_sizes(int(shared_spec.w_fc1.shape[0]) - 1, modality_group_sizes, m_sh)

    gate = w_gate.tensor if hasattr(w_gate, "tensor") else w_gate
    up = w_up.tensor if hasattr(w_up, "tensor") else w_up
    down = w_down.tensor if hasattr(w_down, "tensor") else w_down
    if m_sh == 0:
        # Empty shared shard: skip the shared computation and run the
        # native pure-routed kernel (returns ``out_shared=None``); every rank
        # still joins the reverse exchange in the caller.
        _log_experts_kernel("local_moe_ffn_bf16", shared=False)
        return local_moe_ffn_bf16(
            x,
            topk_probs,
            topk_indices,
            int(config.num_experts),
            gate,
            up,
            down,
        )
    _log_experts_kernel("local_moe_ffn_bf16", shared=True)
    return local_moe_ffn_bf16(
        x,
        topk_probs,
        topk_indices,
        int(config.num_experts),
        gate,
        up,
        down,
        x_shared=x_shared,
        w_shared_fc1=shared_spec.w_fc1,
        w_shared_fc2=shared_spec.w_fc2,
        shared_group_sizes=groups,
    )


def _quant_refs_to_tensors(w_gate: object, w_up: object, w_down: object) -> tuple[torch.Tensor, ...]:
    refs = (w_gate, w_up, w_down)
    for name, ref in zip(("gate_weight", "up_weight", "down_weight"), refs):
        if not isinstance(ref, MHMoEQuantWeight):
            raise TypeError(f"{name} must be an MHMoEQuantWeight for quantized experts, got {type(ref).__name__}")
    return (
        w_gate.weight,
        w_gate.scale,
        w_up.weight,
        w_up.scale,
        w_down.weight,
        w_down.scale,
    )


def _experts_forward_full_quant(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    config: object,
    w_gate: object,
    w_up: object,
    w_down: object,
    *,
    x_shared: torch.Tensor | None,
    shared_spec: object | None,
    modality_group_sizes: object = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    wg_q, wg_s, wu_q, wu_s, wd_q, wd_s = _quant_refs_to_tensors(w_gate, w_up, w_down)
    packing = _routed_quant_packing(w_gate, w_up, w_down)
    if packing == _ROUTED_PACKING:
        kernel_name, kernel = "local_moe_ffn_mixed_w4a4_w8a8", local_moe_ffn_mixed_w4a4_w8a8
    elif packing == _W8A8_ROUTED_PACKING:
        kernel_name, kernel = "local_moe_ffn_w8a8", local_moe_ffn_w8a8
    else:
        raise ValueError(f"routed packing must be one of {(_ROUTED_PACKING, _W8A8_ROUTED_PACKING)}, got {packing!r}")
    num_experts = int(config.num_experts)

    if x_shared is None:
        if shared_spec is not None:
            raise ValueError("shared_spec requires x_shared")
        if modality_group_sizes is not None:
            raise ValueError("modality_group_sizes requires a shared_expert")
        _log_experts_kernel(kernel_name, shared=False)
        return kernel(
            x,
            topk_probs,
            topk_indices,
            num_experts,
            wg_q,
            wg_s,
            wu_q,
            wu_s,
            wd_q,
            wd_s,
        )

    if not isinstance(shared_spec, SharedExpertWeights) or not shared_spec.is_quantized:
        raise TypeError(
            "shared_spec must be a quantized SharedExpertWeights when x_shared is given "
            f"for quantized experts, got {type(shared_spec).__name__}"
        )
    expected_width = int(shared_spec.w_fc1.shape[2])
    if tuple(x_shared.shape) != (int(x_shared.shape[0]), expected_width):
        raise ValueError(f"x_shared must be [M_sh, {expected_width}], got shape {tuple(x_shared.shape)}")
    m_sh = int(x_shared.shape[0])
    groups = _validate_modality_group_sizes(int(shared_spec.w_fc1.shape[0]) - 1, modality_group_sizes, m_sh)
    if m_sh == 0:
        # Empty shared shard: pure-routed quantized kernel, no shared kwargs.
        _log_experts_kernel(kernel_name, shared=False)
        return kernel(
            x,
            topk_probs,
            topk_indices,
            num_experts,
            wg_q,
            wg_s,
            wu_q,
            wu_s,
            wd_q,
            wd_s,
        )

    _log_experts_kernel(kernel_name, shared=True)
    return kernel(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        wg_q,
        wg_s,
        wu_q,
        wu_s,
        wd_q,
        wd_s,
        x_shared=x_shared,
        w_shared_fc1=shared_spec.w_fc1,
        w_shared_fc1_scale=shared_spec.w_fc1_scale,
        w_shared_fc2=shared_spec.w_fc2,
        w_shared_fc2_scale=shared_spec.w_fc2_scale,
        shared_group_sizes=groups,
    )


__all__ = [
    "experts_forward_full",
    "merge_linear_exchange",
    "split_linear_exchange",
]

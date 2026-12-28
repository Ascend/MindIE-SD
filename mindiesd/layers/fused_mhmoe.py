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

"""MHMoE public entry: :func:`prepare_mhmoe_weights` + :func:`fused_mhmoe`.

Two phases keep the per-forward call minimal:

* :func:`prepare_mhmoe_weights` takes the raw flat weights of one layer once
  (per layer / whenever the tensors or devices change) and validates them:
  it infers ``head_dim`` / ``intermediate_size`` / ``num_heads`` /
  ``num_experts`` from the weight shapes, selects BF16 or quantized mode from
  the routed weight format (MXFP4 routed -> mixed W4A4/W8A8 kernel, MXFP8
  routed -> all-W8A8 kernel), slices full weights to this rank's head segment,
  builds (or reuses) the HEAD-parallel exchange group and returns an opaque
  :class:`MHMoEWeights` bundle.  It performs no kernel work; the only
  possible copy is the one-time stacking of ``shared_expert`` +
  ``modality_expert`` into the kernel's ``[N, ...]`` operand (zero-copy when
  the inputs are adjacent slices of one already-stacked tensor).
* :func:`fused_mhmoe` runs one forward with ``hidden_states``, the prepared
  ``weights`` and the per-request ``modality_group_sizes`` / ``token_state``.
"""

from __future__ import annotations

import torch

from .mhmoe.config import MIXED_W4A4_W8A8_PROFILES, W8A8_PROFILES, MHMoEConfig, _require_int
from .mhmoe.layer import full_forward
from .mhmoe.parallel import resolve_parallel_config, resolve_topology
from .mhmoe.weights import (
    MHMoEQuantWeight,
    MHMoEWeight,
    MHMoEWeights,
    MX_SCALE_GROUP,
    QuantConfigError,
    SharedExpertWeights,
    _ROUTED_PACKING,
    _W8A8_ROUTED_PACKING,
    merge_expert_stacks,
)

_VALID_ROUTER_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _require_tensor(name: str, value: object) -> torch.Tensor:
    if value is None:
        raise ValueError(f"{name} is required for prepare_mhmoe_weights")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _require_bf16_matrix(name: str, value: object, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    tensor = _require_tensor(name, value)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be a 2-D tensor, got shape {tuple(tensor.shape)}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.device != device:
        raise ValueError(f"{name} is on {tensor.device}, expected {device}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} shape must be {shape}, got {tuple(tensor.shape)}")
    return tensor.detach()


def _require_bias(
    name: str,
    value: object,
    hidden: int,
    device: torch.device,
) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = _require_tensor(name, value)
    if tuple(tensor.shape) != (hidden,):
        raise ValueError(f"{name} shape must be {(hidden,)}, got {tuple(tensor.shape)}")
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.device != device:
        raise ValueError(f"{name} is on {tensor.device}, expected {device}")
    return tensor.detach()


def _normalize_routed_weight(name: str, value: object) -> tuple[str, object]:
    """Normalize a routed weight to BF16 tensor or MXFP4/MXFP8 ``(weight, scale)`` pair."""

    if value is None:
        raise ValueError(f"{name} is required for prepare_mhmoe_weights")
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(
                f"{name} must be a BF16 torch.Tensor or a (weight, scale) uint8 pair, got tuple of length {len(value)}"
            )
        weight, scale = value
        for part_name, tensor in (("weight", weight), ("scale", scale)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name}.{part_name} must be a torch.Tensor, got {type(tensor).__name__}")
            if tensor.dtype != torch.uint8:
                raise QuantConfigError(
                    f"{name}.{part_name} must be torch.uint8 for MXFP4/MXFP8 quantized weights, got {tensor.dtype}"
                )
            if tensor.ndim != 3:
                raise QuantConfigError(f"{name}.{part_name} must be 3-D, got shape {tuple(tensor.shape)}")
            if not tensor.is_contiguous():
                raise QuantConfigError(f"{name}.{part_name} must be contiguous")
        if tuple(weight.shape[:2]) != tuple(scale.shape[:2]):
            raise QuantConfigError(
                f"{name} weight and scale must share leading dims, got {tuple(weight.shape)} and {tuple(scale.shape)}"
            )
        if weight.device != scale.device:
            raise QuantConfigError(
                f"{name} weight and scale must share a device, got {weight.device} and {scale.device}"
            )
        return "quantized", (weight.detach(), scale.detach())
    if isinstance(value, torch.Tensor):
        if value.dtype != torch.bfloat16:
            raise ValueError(
                f"{name} must be torch.bfloat16, or a (weight, scale) uint8 tuple for MXFP4/MXFP8 quantized "
                f"weights, got {value.dtype}"
            )
        if value.ndim != 3:
            raise ValueError(f"{name} must be 3-D, got shape {tuple(value.shape)}")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return "bf16", value.detach()
    raise TypeError(f"{name} must be a BF16 torch.Tensor or a (weight, scale) uint8 tuple, got {type(value).__name__}")


def _infer_routed_layout(
    gate: object,
    up: object,
    down: object,
    quantized: bool,
) -> tuple[int, int, int, str | None]:
    """Infer ``(head_dim, intermediate_size, rows, packing)`` and cross-check all three weights.

    ``packing`` is ``"mxfp4_e2m1"`` (two FP4 values per byte along the reduction
    axis), ``"mxfp8_e4m3fn"`` (one MXFP8 byte per element, all-W8A8 path) or
    ``None`` for BF16 weights.  The quantized packing is self-described by the
    last dims: with group size 32 a byte dimension of ``scale_k * 32`` means
    MXFP8 and ``scale_k * 16`` means MXFP4.
    """

    if quantized:
        g_q, g_s = gate
        u_q, u_s = up
        d_q, d_s = down
        rows, inter, packed_k = (int(v) for v in g_q.shape)
        if tuple(u_q.shape) != (rows, inter, packed_k) or tuple(u_s.shape) != tuple(g_s.shape):
            raise QuantConfigError(
                f"up_weight weight/scale shapes must match gate_weight {(rows, inter, packed_k)}/"
                f"{tuple(g_s.shape)}, got {tuple(u_q.shape)}/{tuple(u_s.shape)}"
            )
        scale_k = int(g_s.shape[-1])
        if packed_k == scale_k * MX_SCALE_GROUP:
            packing = _W8A8_ROUTED_PACKING
            head_dim = packed_k
            down_last = inter
        elif packed_k * 2 == scale_k * MX_SCALE_GROUP:
            packing = _ROUTED_PACKING
            head_dim = packed_k * 2
            down_last = inter // 2
        else:
            raise QuantConfigError(
                f"gate_weight packed last dim ({packed_k}) and scale last dim ({scale_k}) are "
                f"inconsistent with MXFP4 group size {MX_SCALE_GROUP} or MXFP8 group size {MX_SCALE_GROUP}"
            )
        _require_int("head_dim", head_dim)
        _require_int("intermediate_size", inter)
        _require_int("routed rows", rows)
        if inter % MX_SCALE_GROUP:
            raise QuantConfigError(
                f"intermediate_size ({inter}) must be a multiple of {MX_SCALE_GROUP} for {packing} weights"
            )
        expected_down_weight = (rows, head_dim, down_last)
        expected_down_scale = (rows, head_dim, inter // MX_SCALE_GROUP)
        if tuple(d_q.shape) != expected_down_weight or tuple(d_s.shape) != expected_down_scale:
            raise QuantConfigError(
                f"down_weight weight/scale shapes must be {expected_down_weight}/{expected_down_scale}, "
                f"got {tuple(d_q.shape)}/{tuple(d_s.shape)}"
            )
        return head_dim, inter, rows, packing

    rows, head_dim, inter = (int(v) for v in gate.shape)
    if tuple(up.shape) != (rows, head_dim, inter):
        raise ValueError(f"up_weight shape must be {(rows, head_dim, inter)}, got {tuple(up.shape)}")
    if tuple(down.shape) != (rows, inter, head_dim):
        raise ValueError(f"down_weight shape must be {(rows, inter, head_dim)}, got {tuple(down.shape)}")
    _require_int("head_dim", head_dim)
    _require_int("intermediate_size", inter)
    _require_int("routed rows", rows)
    return head_dim, inter, rows, None


# Fixed dimension profiles of the two quantized kernels, keyed by routed packing:
# MXFP4 routed -> local_moe_ffn_mixed_w4a4_w8a8 (d256 / d512);
# MXFP8 routed -> local_moe_ffn_w8a8 (d512 only, routed and shared all W8A8).
_QUANT_PROFILES = {
    _ROUTED_PACKING: MIXED_W4A4_W8A8_PROFILES,
    _W8A8_ROUTED_PACKING: W8A8_PROFILES,
}


def _validate_quant_profile(
    packing: str,
    *,
    head_dim: int,
    intermediate: int,
    top_k: int,
    hidden: int,
) -> int:
    """Validate the fixed kernel profile for ``packing``; return the shared intermediate size."""

    profiles = _QUANT_PROFILES[packing]
    spec = profiles.get(head_dim)
    if spec is None:
        supported = ", ".join(str(key) for key in sorted(profiles))
        raise QuantConfigError(
            f"quantized fused_mhmoe requires head_dim in ({supported}), got {head_dim} (packing={packing})"
        )
    spec_intermediate, spec_top_k, spec_hidden, spec_shared_intermediate = spec
    if intermediate != spec_intermediate:
        raise QuantConfigError(
            f"quantized fused_mhmoe head_dim={head_dim} requires intermediate_size={spec_intermediate}, "
            f"got {intermediate} (packing={packing})"
        )
    if top_k != spec_top_k:
        raise QuantConfigError(
            f"quantized fused_mhmoe head_dim={head_dim} requires top_k={spec_top_k}, got {top_k} (packing={packing})"
        )
    if hidden != spec_hidden:
        raise QuantConfigError(
            f"quantized fused_mhmoe head_dim={head_dim} requires hidden_size={spec_hidden}, "
            f"got {hidden} (packing={packing})"
        )
    return spec_shared_intermediate


_MAX_SHARED_EXPERTS = 1  # kernel slot 0 is the single global shared expert
_MAX_MODALITY_EXPERTS = 3  # kernel: N = 1 + len(shared_group_sizes) <= 4


def _normalize_expert_stack(
    name: str,
    value: object,
    *,
    hidden: int,
    device: torch.device,
    quantized: bool,
) -> SharedExpertWeights | None:
    """Normalize ``None`` / ``(w_fc1, w_fc2)`` / 4-tuple into ``SharedExpertWeights``.

    ``w_fc1`` / ``w_fc2`` may be 2-D (single expert, promoted to ``[1, ...]``
    via a view) or 3-D ``[N, ...]``.  ``name`` is ``"shared_expert"`` or
    ``"modality_expert"`` and prefixes every error.
    """

    if value is None:
        return None
    if not isinstance(value, tuple):
        raise TypeError(
            f"{name} must be (w_fc1, w_fc2) or (w_fc1, w_fc2, w_fc1_scale, w_fc2_scale), got {type(value).__name__}"
        )
    if len(value) not in (2, 4):
        raise ValueError(
            f"{name} must be (w_fc1, w_fc2) or (w_fc1, w_fc2, w_fc1_scale, w_fc2_scale), "
            f"got tuple of length {len(value)}"
        )
    part_names = ("w_fc1", "w_fc2", "w_fc1_scale", "w_fc2_scale")[: len(value)]
    tensors: list[torch.Tensor] = []
    for part_name, tensor in zip(part_names, value):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name}.{part_name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.ndim == 2:
            if not tensor.is_contiguous():
                raise ValueError(f"{name}.{part_name} must be contiguous")
            tensor = tensor.unsqueeze(0)
        tensors.append(tensor.detach())
    try:
        if len(tensors) == 2:
            spec = SharedExpertWeights(w_fc1=tensors[0], w_fc2=tensors[1])
        else:
            spec = SharedExpertWeights(
                w_fc1=tensors[0],
                w_fc2=tensors[1],
                w_fc1_scale=tensors[2],
                w_fc2_scale=tensors[3],
            )
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{name}: {exc}") from exc
    if spec.w_fc1.device != device:
        raise ValueError(f"{name} weights are on {spec.w_fc1.device}, expected {device}")
    if int(spec.w_fc1.shape[2]) != hidden:
        raise ValueError(f"{name} hidden dim must be {hidden}, got {int(spec.w_fc1.shape[2])}")
    if quantized and not spec.is_quantized:
        raise QuantConfigError(
            f"quantized routed weights require a quantized {name} (w_fc1, w_fc2, w_fc1_scale, w_fc2_scale)"
        )
    if not quantized and spec.is_quantized:
        raise QuantConfigError(f"BF16 routed weights require a BF16 {name} (w_fc1, w_fc2) or None")
    return spec


def prepare_mhmoe_weights(
    *,
    split_weight: torch.Tensor,
    merge_weight: torch.Tensor,
    router_weight: torch.Tensor,
    gate_weight: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    up_weight: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    down_weight: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    top_k: int,
    split_bias: torch.Tensor | None = None,
    merge_bias: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
    shared_expert: tuple[torch.Tensor, ...] | None = None,
    modality_expert: tuple[torch.Tensor, ...] | None = None,
    head_parallel_size: int = 1,
    num_experts: int | None = None,
    score_func: str = "sigmoid",
    route_norm: bool = True,
    route_scale: float = 1.0,
) -> MHMoEWeights:
    """Validate one MHMoE layer's flat weights and build a reusable bundle.

    Call once per layer (and rebuild only when its tensors or devices change);
    the returned :class:`MHMoEWeights` is passed to :func:`fused_mhmoe` on
    every forward.  No kernel work and no weight copy is performed: every
    stored tensor is a ``detach()`` / ``narrow()`` view of the caller's
    storage.  The only possible copy is the one-time stacking of
    ``shared_expert`` + ``modality_expert`` into the kernel's ``[N, ...]``
    operand, and even that is skipped (zero-copy view) when the modality
    tensors are adjacent slices of one already-stacked tensor.

    Shapes and mode are inferred from the weights:

    * ``split_weight`` / ``merge_weight`` are 2-D BF16
      ``[split_dim, hidden]`` / ``[hidden, split_dim]``; ``num_heads =
      split_dim // head_dim`` (so a rectangular model may have ``split_dim !=
      hidden``); ``split_bias`` is ``[split_dim]`` and ``merge_bias`` is
      ``[hidden]``.
    * ``gate_weight`` / ``up_weight`` / ``down_weight`` are either BF16
      tensors ``[rows, head_dim, intermediate_size]`` /
      ``[rows, intermediate_size, head_dim]`` (BF16 path), or
      ``(uint8_weight, uint8_scale)`` pairs for quantized weights.  The
      packed format is inferred from the last dims: with E8M0 scale group
      size 32, ``gate`` last dim ``head_dim / 2`` / ``intermediate_size / 2``
      for ``down`` means MXFP4 (``packing="mxfp4_e2m1"``) and
      ``head_dim`` / ``intermediate_size`` means MXFP8
      (``packing="mxfp8_e4m3fn"``).  All three must use the same format;
      mixing raises ``QuantConfigError``.  Quantized weights must match one
      of the fixed kernel profiles: MXFP4 routed uses the mixed kernel
      (``d256``: ``head_dim=256, intermediate_size=1280, top_k=6,
      hidden=3072, shared intermediate_size=1280``; ``d512``: ``head_dim=512,
      intermediate_size=2048, top_k=8, hidden=6144, shared
      intermediate_size=2048``) and MXFP8 routed uses the all-W8A8 kernel
      (``d512``: ``head_dim=512, intermediate_size=2048, top_k=8,
      hidden=6144, shared intermediate_size=2048``); any other combination
      raises ``QuantConfigError`` at prepare time.
    * ``num_experts`` is optional.  ``None`` treats the routed rows as
      *local* weights (``rows = local_heads * num_experts``); passing
      ``num_experts`` additionally allows *full* weights
      (``rows = num_heads * num_experts``), which are zero-copy sliced to
      this rank's head segment ``[group_id * local_rows : (group_id + 1) *
      local_rows]`` (``router_weight`` / ``expert_bias`` rows likewise).
    * ``head_parallel_size`` (``G``, default 1) enables HEAD parallelism.
      With ``G > 1`` the exchange process group is created automatically via
      ``torch.distributed.new_group`` (cached per ``(world_size, G)``), on the
      default contiguous full-mesh layout ``group_id = rank % G``,
      ``position = rank // G``, exchange group ``p`` = ``(p*G .. p*G+G-1)``.
      No topology override is accepted; ``head_parallel_size > 1`` requires an
      initialized ``torch.distributed`` process group.
    * ``top_k`` is required; ``score_func`` (default ``"sigmoid"``),
      ``route_norm`` (default ``True``) and ``route_scale`` (default ``1.0``)
      match :class:`MHMoEConfig`.
    * ``shared_expert`` is the global shared expert stack (applies to every
      token) and ``modality_expert`` is the per-modality expert stack (each
      expert applies to one contiguous token segment).  Each is ``None``,
      ``(w_fc1, w_fc2)`` (BF16) or ``(w_fc1, w_fc2, w_fc1_scale, w_fc2_scale)``
      (MXFP8, required with quantized routed weights) and must match the
      routed format.  ``w_fc1`` is ``[N, 2 * I, hidden]`` (``2-D`` single
      expert promoted to ``[1, ...]``), ``w_fc2`` is ``[N, hidden, I]``.
      Supported combinations (anything else raises an explicit error):

      ======================  ======================  ============================
      ``shared_expert`` N_s   ``modality_expert`` N_m  kernel stack ``N = N_s + N_m``
      ======================  ======================  ============================
      ``None`` (0)            ``None`` (0)            0 (routed only)
      1                       ``None`` (0)            1 (``N_s == 1`` only)
      1                       1..3                    1 + N_m (``N <= 4``)
      ======================  ======================  ============================

      ``N_s > 1`` (multiple global shared experts) is not supported by the
      fused kernel, and ``modality_expert`` without ``shared_expert`` is not
      supported either (slot 0 is always the global shared expert).  The
      per-request modality token counts are NOT part of the weights: they are
      ``modality_group_sizes`` of :func:`fused_mhmoe` (length = ``N_m``, sum ==
      ``T``).

    Returns a frozen :class:`MHMoEWeights`.  Typical use::

        weights = prepare_mhmoe_weights(
            split_weight=sw, split_bias=sb, merge_weight=mw, merge_bias=mb,
            router_weight=router, expert_bias=bias,
            gate_weight=wg, up_weight=wu, down_weight=wd,  # or (w, scale)
            top_k=6, head_parallel_size=4,
            shared_expert=(fc1, fc2),
            modality_expert=(mod_fc1, mod_fc2),
        )
        out = fused_mhmoe(hidden_states, weights,
                          modality_group_sizes=(s0, s1, s2), token_state=token_state)
    """

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError(f"top_k must be an int, got {type(top_k).__name__}")
    top_k = _require_int("top_k", top_k)
    head_parallel_size = _require_int("head_parallel_size", head_parallel_size)

    split = _require_tensor("split_weight", split_weight)
    if split.ndim != 2:
        raise ValueError(f"split_weight must be a 2-D [split_dim, hidden] tensor, got shape {tuple(split.shape)}")
    merge = _require_tensor("merge_weight", merge_weight)
    if merge.ndim != 2:
        raise ValueError(f"merge_weight must be a 2-D [hidden, split_dim] tensor, got shape {tuple(merge.shape)}")
    split_dim, hidden = int(split.shape[0]), int(split.shape[1])
    split_dim = _require_int("split_dim", split_dim)
    hidden = _require_int("hidden", hidden)
    device = split.device
    split = _require_bf16_matrix("split_weight", split, (split_dim, hidden), device)
    merge = _require_bf16_matrix("merge_weight", merge, (hidden, split_dim), device)
    split_b = _require_bias("split_bias", split_bias, split_dim, device)
    merge_b = _require_bias("merge_bias", merge_bias, hidden, device)

    gate_mode, gate = _normalize_routed_weight("gate_weight", gate_weight)
    up_mode, up = _normalize_routed_weight("up_weight", up_weight)
    down_mode, down = _normalize_routed_weight("down_weight", down_weight)
    modes = {gate_mode, up_mode, down_mode}
    if len(modes) != 1:
        raise QuantConfigError("routed weights must not mix BF16 tensors and (weight, scale) quantized tuples")
    quantized = gate_mode == "quantized"

    head_dim, intermediate, rows, packing = _infer_routed_layout(gate, up, down, quantized)
    for name, value in (("gate_weight", gate), ("up_weight", up), ("down_weight", down)):
        tensors = value if quantized else (value,)
        for tensor in tensors:
            if tensor.device != device:
                raise ValueError(f"{name} is on {tensor.device}, expected {device}")

    spec_shared_intermediate: int | None = None
    if quantized:
        spec_shared_intermediate = _validate_quant_profile(
            packing,
            head_dim=head_dim,
            intermediate=intermediate,
            top_k=top_k,
            hidden=hidden,
        )

    if split_dim % head_dim:
        raise ValueError(
            f"split_weight rows ({split_dim}) must be divisible by head_dim ({head_dim}) "
            "inferred from the routed weights"
        )
    num_heads = split_dim // head_dim
    if num_heads % head_parallel_size:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by head_parallel_size ({head_parallel_size})")
    local_heads = num_heads // head_parallel_size

    parallel = resolve_parallel_config(head_parallel_size)

    if num_experts is None:
        if rows % local_heads:
            raise ValueError(
                f"routed weight rows ({rows}) must be divisible by local_heads ({local_heads}) "
                "when num_experts is omitted"
            )
        resolved_experts = rows // local_heads
        full_weights = False
    else:
        resolved_experts = _require_int("num_experts", num_experts)
        local_rows = local_heads * resolved_experts
        full_rows = num_heads * resolved_experts
        if rows == local_rows:
            full_weights = False
        elif rows == full_rows:
            full_weights = True
        else:
            raise ValueError(
                f"routed weight rows ({rows}) must equal local_heads*num_experts={local_rows} "
                f"or num_heads*num_experts={full_rows}"
            )

    local_total = local_heads * resolved_experts
    slice_start = int(parallel.group_id) * local_total if full_weights else 0

    def _slice_rows(tensor: torch.Tensor) -> torch.Tensor:
        if full_weights:
            return tensor.narrow(0, slice_start, local_total)
        return tensor

    config = MHMoEConfig(
        num_heads=num_heads,
        head_dim=head_dim,
        num_experts=resolved_experts,
        top_k=top_k,
        intermediate_size=intermediate,
        score_func=score_func,
        route_norm=route_norm,
        route_scale=route_scale,
        hidden_size=hidden,
    )
    parallel.validate_for(config)
    if head_parallel_size > 1:
        resolve_topology(config, parallel)

    router = _require_tensor("router_weight", router_weight)
    if router.ndim != 2:
        raise ValueError(f"router_weight must be [experts, head_dim], got shape {tuple(router.shape)}")
    if router.dtype not in _VALID_ROUTER_DTYPES:
        raise ValueError(f"router_weight dtype must be one of {_VALID_ROUTER_DTYPES}, got {router.dtype}")
    if router.device != device:
        raise ValueError(f"router_weight is on {router.device}, expected {device}")
    if full_weights:
        if int(router.shape[0]) != num_heads * resolved_experts:
            raise ValueError(
                f"router_weight rows must be {num_heads * resolved_experts} for full weights, "
                f"got {int(router.shape[0])}"
            )
        router = _slice_rows(router.detach())
    else:
        router = router.detach()
    if tuple(router.shape) != (local_total, head_dim):
        raise ValueError(f"router_weight shape must be {(local_total, head_dim)}, got {tuple(router.shape)}")

    bias: torch.Tensor | None = None
    if expert_bias is not None:
        bias = _require_tensor("expert_bias", expert_bias)
        if bias.ndim != 1:
            raise ValueError(f"expert_bias must be [experts], got shape {tuple(bias.shape)}")
        if bias.dtype not in _VALID_ROUTER_DTYPES:
            raise ValueError(f"expert_bias dtype must be one of {_VALID_ROUTER_DTYPES}, got {bias.dtype}")
        if bias.device != device:
            raise ValueError(f"expert_bias is on {bias.device}, expected {device}")
        if full_weights:
            if int(bias.shape[0]) != num_heads * resolved_experts:
                raise ValueError(
                    f"expert_bias rows must be {num_heads * resolved_experts} for full weights, "
                    f"got {int(bias.shape[0])}"
                )
            bias = _slice_rows(bias.detach())
        else:
            bias = bias.detach()
        if tuple(bias.shape) != (local_total,):
            raise ValueError(f"expert_bias shape must be {(local_total,)}, got {tuple(bias.shape)}")

    shared = _normalize_expert_stack("shared_expert", shared_expert, hidden=hidden, device=device, quantized=quantized)
    modality = _normalize_expert_stack(
        "modality_expert", modality_expert, hidden=hidden, device=device, quantized=quantized
    )
    shared_count = 0 if shared is None else shared.num_experts
    modality_count = 0 if modality is None else modality.num_experts
    if shared_count > _MAX_SHARED_EXPERTS:
        raise ValueError(
            f"shared_expert: {shared_count} shared experts are not supported; the fused kernel has a single "
            f"global shared slot (at most {_MAX_SHARED_EXPERTS})"
        )
    if modality_count > _MAX_MODALITY_EXPERTS:
        raise ValueError(
            f"modality_expert: {modality_count} modality experts are not supported; the fused kernel supports "
            f"at most {_MAX_MODALITY_EXPERTS} (N = 1 + N_modality <= 4)"
        )
    if modality_count > 0 and shared_count == 0:
        raise ValueError(
            "modality_expert is not supported without shared_expert: the fused kernel applies slot 0 "
            "(the global shared expert) to every token, so N = 1 + N_modality requires 1 shared expert"
        )
    stacked = merge_expert_stacks(shared, modality)
    if quantized and stacked is not None:
        stacked_intermediate = int(stacked.w_fc2.shape[2])
        if stacked_intermediate != spec_shared_intermediate:
            raise QuantConfigError(
                f"quantized fused_mhmoe head_dim={head_dim} requires shared/modality "
                f"intermediate_size={spec_shared_intermediate}, got {stacked_intermediate}"
            )

    expert_range = (0, local_total)
    head_range = (0, num_heads) if head_parallel_size == 1 else parallel.local_head_range(num_heads)
    if quantized:
        gate_ref: MHMoEWeight | MHMoEQuantWeight = MHMoEQuantWeight(
            weight=_slice_rows(gate[0]),
            scale=_slice_rows(gate[1]),
            expert_range=expert_range,
            head_range=head_range,
            packing=packing,
            layout="row_major",
        )
        up_ref: MHMoEWeight | MHMoEQuantWeight = MHMoEQuantWeight(
            weight=_slice_rows(up[0]),
            scale=_slice_rows(up[1]),
            expert_range=expert_range,
            head_range=head_range,
            packing=packing,
            layout="row_major",
        )
        down_ref: MHMoEWeight | MHMoEQuantWeight = MHMoEQuantWeight(
            weight=_slice_rows(down[0]),
            scale=_slice_rows(down[1]),
            expert_range=expert_range,
            head_range=head_range,
            packing=packing,
            layout="row_major",
        )
    else:
        gate_ref = MHMoEWeight(tensor=_slice_rows(gate), expert_range=expert_range, head_range=head_range)
        up_ref = MHMoEWeight(tensor=_slice_rows(up), expert_range=expert_range, head_range=head_range)
        down_ref = MHMoEWeight(tensor=_slice_rows(down), expert_range=expert_range, head_range=head_range)

    return MHMoEWeights(
        config=config,
        parallel_config=parallel,
        split_weight=split,
        split_bias=split_b,
        merge_weight=merge,
        merge_bias=merge_b,
        router_weight=router,
        expert_bias=bias,
        gate_weight=gate_ref,
        up_weight=up_ref,
        down_weight=down_ref,
        shared_expert=shared,
        modality_expert=modality,
        stacked_experts=stacked,
    )


def fused_mhmoe(
    hidden_states: torch.Tensor,
    weights: MHMoEWeights,
    *,
    modality_group_sizes: tuple[int, ...] | None = None,
    token_state: dict | None = None,
) -> torch.Tensor:
    """Run one MHMoE layer forward with weights prepared by :func:`prepare_mhmoe_weights`.

    ``hidden_states`` is the ``[T, hidden_size]`` BF16 pre-norm output.
    ``weights`` carries every static tensor (split/merge linear + biases,
    router weight, expert bias, routed gate/up/down and the logical
    shared/modality experts plus their merged kernel stack) plus the config
    and HEAD-parallel topology; build it once per layer and reuse it on every
    forward.

    ``modality_group_sizes`` is the dynamic per-request counterpart of
    ``weights.modality_expert``: ``N_modality`` non-negative ints (one per
    modality expert) whose sum equals ``T``.  It must be ``None`` when the
    layer has no ``modality_expert`` (including when ``shared_expert`` itself
    is ``None`` or when there is only a single global shared expert).

    ``token_state`` is an optional perf hint for HEAD parallel
    (``head_parallel_size > 1``): ``{"split_sizes": (...)}`` holds the token
    counts per exchange-group sender (exchange order) so the per-layer
    all-gather + ``.item()`` is skipped; ``None`` keeps the collective
    fallback.  It is forbidden (``ValueError``) when ``head_parallel_size
    == 1``.  The returned tensor is BF16 ``[T, hidden_size]``.
    """

    if not isinstance(weights, MHMoEWeights):
        raise TypeError(f"weights must be an MHMoEWeights from prepare_mhmoe_weights, got {type(weights).__name__}")
    return full_forward(
        hidden_states,
        weights,
        modality_group_sizes=modality_group_sizes,
        token_state=token_state,
    )


__all__ = ["MHMoEWeights", "fused_mhmoe", "prepare_mhmoe_weights"]

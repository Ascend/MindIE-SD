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

"""Weight descriptors and format validation for the MHMoE pipeline.

MindIE-SD performs no weight quantization.  The caller (vllm-omni) quantizes
weights and hands the packed uint8 tensors plus their E8M0 scales to
:func:`mindiesd.fused_mhmoe` through :class:`MHMoEQuantWeight`:

* mixed mode (``packing="mxfp4_e2m1"``): routed experts W4A4 MXFP4 (FP4 E2M1
  + E8M0 scale, group size 32, clip 7.25); shared/modality experts W8A8 OCP
  MXFP8 (E4M3FN + E8M0 scale, group 32);
* all-W8A8 mode (``packing="mxfp8_e4m3fn"``): routed experts and
  shared/modality experts are all W8A8 OCP MXFP8 (E4M3FN + E8M0 scale,
  group 32).

All three routed weights must use the same packing.  Passing
:class:`MHMoEQuantWeight` for ``gate_weight``/``up_weight``/``down_weight`` is
what selects the quantized execution path (MXFP4 routed -> mixed kernel,
MXFP8 routed -> W8A8 kernel); passing :class:`MHMoEWeight` selects the BF16
path.  Activation dynamic quantization runs inside every forward of the fused
kernel and is never cached here.

Nothing in this module imports ``torch_npu``; all validation is plain PyTorch
and works on CPU for the unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import (
    MHMoEConfig,
    MHMoEParallelConfig,
    _require_int,
    _validate_range,
)

# OCP MX block size shared by MXFP4/MXFP8 scales (element count per scale byte).
MX_SCALE_GROUP = 32


@dataclass(frozen=True)
class MHMoEWeight:
    """Read-only BF16 weight descriptor for one MHMoE layer (not a weak reference).

    Two shapes are accepted:

    * 3-D ``[local_total, in, out]`` routed expert weights:
      ``gate_weight`` / ``up_weight`` are ``[rows, head_dim, intermediate_size]``
      and ``down_weight`` is ``[rows, intermediate_size, head_dim]``;
      ``expert_range``, ``head_range`` and ``layer_id`` are optional slice
      metadata validated by the entry.
    * 2-D split/merge linear weights (``split_weight`` is
      ``[split_dim, hidden]`` and ``merge_weight`` is
      ``[hidden, split_dim]``, so ``split_dim != hidden`` is supported for
      rectangular models); ``expert_range`` and ``head_range`` must be
      ``None`` and ``layer_id`` stays optional.

    ``tensor`` is the original storage view, never copied.
    """

    tensor: torch.Tensor
    expert_range: tuple[int, int] | None = None
    head_range: tuple[int, int] | None = None
    layer_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, torch.Tensor):
            raise TypeError(f"tensor must be a torch.Tensor, got {type(self.tensor).__name__}")
        if self.tensor.ndim not in (2, 3):
            raise ValueError(
                f"tensor must be a 2-D split/merge or 3-D expert weight view, got shape {tuple(self.tensor.shape)}"
            )
        if self.tensor.dtype != torch.bfloat16:
            raise ValueError(f"tensor must be torch.bfloat16, got {self.tensor.dtype}")
        if not self.tensor.is_contiguous():
            raise ValueError("tensor must be contiguous")
        if self.tensor.ndim == 2 and (self.expert_range is not None or self.head_range is not None):
            raise ValueError(
                "expert_range and head_range must be None for a 2-D split/merge weight, "
                f"got expert_range={self.expert_range!r}, head_range={self.head_range!r}"
            )
        _validate_range("expert_range", self.expert_range)
        _validate_range("head_range", self.head_range)
        if self.layer_id is not None:
            _require_int("layer_id", self.layer_id, minimum=0)


def require_bf16_weight_ref(
    name: str,
    value: object,
    expected_shape: tuple[int, ...],
    config: MHMoEConfig,
) -> MHMoEWeight:
    """Validate a BF16 full-local weight view against the MHMoE configuration."""

    if value is None:
        raise ValueError(f"{name} is required for BF16 fused_mhmoe")
    if not isinstance(value, MHMoEWeight):
        raise TypeError(f"{name} must be an MHMoEWeight, got {type(value).__name__}")
    actual = tuple(value.tensor.shape)
    if actual != expected_shape:
        raise ValueError(f"{name} shape must be {expected_shape}, got {actual}")
    full_experts = (0, config.num_flat_experts)
    full_heads = (0, config.num_heads)
    if value.expert_range is not None and value.expert_range != full_experts:
        raise ValueError(f"{name}.expert_range must be {full_experts} in full-weight mode, got {value.expert_range}")
    if value.head_range is not None and value.head_range != full_heads:
        raise ValueError(f"{name}.head_range must be {full_heads} in full-weight mode, got {value.head_range}")
    return value


def require_head_parallel_weight_ref(
    name: str,
    value: object,
    expected_shape: tuple[int, ...],
    config: MHMoEConfig,
    parallel_config: MHMoEParallelConfig,
    *,
    local_heads: int,
) -> MHMoEWeight:
    """Validate a replicated BF16 group-weight slice for HEAD parallel."""

    if value is None:
        raise ValueError(f"{name} is required for BF16 fused_mhmoe")
    if not isinstance(value, MHMoEWeight):
        raise TypeError(f"{name} must be an MHMoEWeight, got {type(value).__name__}")
    actual = tuple(value.tensor.shape)
    if actual != expected_shape:
        raise ValueError(f"{name} shape must be {expected_shape}, got {actual}")
    local_total = local_heads * config.num_experts
    expected_head_range = (
        parallel_config.group_id * local_heads,
        (parallel_config.group_id + 1) * local_heads,
    )
    if value.expert_range is not None and value.expert_range != (0, local_total):
        raise ValueError(
            f"{name}.expert_range must be {(0, local_total)} in HEAD-parallel mode, got {value.expert_range}"
        )
    if value.head_range is not None and value.head_range != expected_head_range:
        raise ValueError(
            f"{name}.head_range must be {expected_head_range} for head group "
            f"{parallel_config.group_id}, got {value.head_range}"
        )
    return value


@dataclass(frozen=True)
class SharedExpertWeights:
    """Stacked shared or modality expert weights (BF16 or W8A8 MXFP8).

    One instance describes ``N >= 1`` experts sharing the same dimensions:
    ``w_fc1`` has shape ``[N, 2 * I, hidden]`` (row-interleaved gate/up) and
    ``w_fc2`` has shape ``[N, hidden, I]``.  Without scales both tensors are
    contiguous BF16; with ``w_fc1_scale``/``w_fc2_scale`` (both required) the
    weights are MXFP8 uint8 tensors and the E8M0 scales have shape
    ``[N, 2 * I, hidden // 32]`` and ``[N, hidden, I // 32]``.

    :class:`MHMoEWeights` stores the logical bundles separately
    (``shared_expert`` = global shared experts, ``modality_expert`` =
    per-modality experts) and keeps the merged kernel-facing stack in
    ``stacked_experts`` (slot 0 = global shared, slots 1.. = modality
    experts).  The per-request modality token counts
    (``modality_group_sizes``) are a forward-time argument of
    :func:`mindiesd.fused_mhmoe`, not a weight field.
    """

    w_fc1: torch.Tensor
    w_fc2: torch.Tensor
    w_fc1_scale: torch.Tensor | None = None
    w_fc2_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        weight_tensors = {"w_fc1": self.w_fc1, "w_fc2": self.w_fc2}
        for name, tensor in weight_tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
            if tensor.ndim != 3:
                raise ValueError(f"{name} must be 3-D, got shape {tuple(tensor.shape)}")
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
        quantized = self.w_fc1_scale is not None or self.w_fc2_scale is not None
        if quantized:
            if self.w_fc1_scale is None or self.w_fc2_scale is None:
                raise ValueError("w_fc1_scale and w_fc2_scale must both be set or both be None")
            scale_tensors = {"w_fc1_scale": self.w_fc1_scale, "w_fc2_scale": self.w_fc2_scale}
            for name, tensor in scale_tensors.items():
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
                if tensor.ndim != 3:
                    raise ValueError(f"{name} must be 3-D, got shape {tuple(tensor.shape)}")
                if tensor.dtype != torch.uint8:
                    raise ValueError(f"{name} must be torch.uint8, got {tensor.dtype}")
                if not tensor.is_contiguous():
                    raise ValueError(f"{name} must be contiguous")
            for name, tensor in weight_tensors.items():
                if tensor.dtype != torch.uint8:
                    raise ValueError(f"{name} must be torch.uint8 for MXFP8 weights, got {tensor.dtype}")
            device = self.w_fc1.device
            for tensor in (self.w_fc2, self.w_fc1_scale, self.w_fc2_scale):
                if tensor.device != device:
                    raise ValueError(
                        f"expert stack tensors must share a device, got {self.w_fc1.device} and {tensor.device}"
                    )
        else:
            for name, tensor in weight_tensors.items():
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"{name} must be torch.bfloat16, got {tensor.dtype}")
            if self.w_fc1.device != self.w_fc2.device:
                raise ValueError(
                    f"expert stack weights must share a device, got {self.w_fc1.device} and {self.w_fc2.device}"
                )
        count = int(self.w_fc1.shape[0])
        if count < 1:
            raise ValueError(f"N must be >= 1, got {count}")
        if int(self.w_fc2.shape[0]) != count:
            raise ValueError(f"w_fc1/w_fc2 must share N, got {count} and {int(self.w_fc2.shape[0])}")
        hidden = int(self.w_fc1.shape[2])
        if int(self.w_fc2.shape[1]) != hidden:
            raise ValueError(f"w_fc2 hidden dim must be {hidden}, got {int(self.w_fc2.shape[1])}")
        intermediate = int(self.w_fc2.shape[2])
        if int(self.w_fc1.shape[1]) != 2 * intermediate:
            raise ValueError(
                f"w_fc1 rows must be 2 * shared intermediate ({2 * intermediate}), got {int(self.w_fc1.shape[1])}"
            )
        if quantized:
            if hidden % MX_SCALE_GROUP or intermediate % MX_SCALE_GROUP:
                raise ValueError(
                    f"MXFP8 dims must be multiples of {MX_SCALE_GROUP}, got hidden={hidden}, "
                    f"intermediate={intermediate}"
                )
            expected_fc1_scale = (count, 2 * intermediate, hidden // MX_SCALE_GROUP)
            expected_fc2_scale = (count, hidden, intermediate // MX_SCALE_GROUP)
            if tuple(self.w_fc1_scale.shape) != expected_fc1_scale:
                raise ValueError(f"w_fc1_scale shape must be {expected_fc1_scale}, got {tuple(self.w_fc1_scale.shape)}")
            if tuple(self.w_fc2_scale.shape) != expected_fc2_scale:
                raise ValueError(f"w_fc2_scale shape must be {expected_fc2_scale}, got {tuple(self.w_fc2_scale.shape)}")

    @property
    def is_quantized(self) -> bool:
        return self.w_fc1_scale is not None

    @property
    def num_experts(self) -> int:
        return int(self.w_fc1.shape[0])


def _combine_stack_pair(lead: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Stack two contiguous ``[N, ...]`` tensors along dim 0.

    Returns a zero-copy ``[N_lead + N_tail, ...]`` view when ``tail`` is the
    slice immediately following ``lead`` in the same underlying storage (for
    example ``stacked[0:1]`` + ``stacked[1:4]``); otherwise copies with
    ``torch.cat``.
    """

    if lead.dtype != tail.dtype or tuple(lead.shape[1:]) != tuple(tail.shape[1:]):
        raise ValueError(
            f"shared_expert and modality_expert must share trailing dims/dtype, got "
            f"{tuple(lead.shape)} {lead.dtype} and {tuple(tail.shape)} {tail.dtype}"
        )
    if lead.device != tail.device:
        raise ValueError(f"shared_expert and modality_expert must share a device, got {lead.device} and {tail.device}")
    lookback = tail.storage_offset() == lead.storage_offset() + lead.numel()
    per_expert = lead.numel() // int(lead.shape[0]) if int(lead.shape[0]) > 0 else 0
    same_storage = (
        lookback
        and lead.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        and lead.stride() == tail.stride()
        and lead.is_contiguous()
        and tail.is_contiguous()
        and per_expert > 0
        and int(lead.stride(0)) == per_expert
    )
    if same_storage:
        total = int(lead.shape[0]) + int(tail.shape[0])
        return lead.as_strided((total, *tuple(lead.shape[1:])), lead.stride())
    return torch.cat((lead, tail), dim=0)


def merge_expert_stacks(
    shared: SharedExpertWeights | None,
    modality: SharedExpertWeights | None,
) -> SharedExpertWeights | None:
    """Merge the logical shared/modality stacks into the kernel's ``[N, ...]`` stack.

    Slot 0 is the global shared expert, slots 1.. are the modality experts
    (``N = 1 + N_modality``).  When the modality tensors are adjacent slices
    of the same storage as the shared tensors (e.g. ``stacked[0:1]`` and
    ``stacked[1:4]``) the merged stack is a zero-copy view; otherwise this is
    the one-time ``torch.cat`` performed at prepare time.
    """

    if modality is None:
        return shared
    if shared is None:
        raise ValueError("modality_expert requires shared_expert (kernel slot 0 is the global shared expert)")
    if shared.num_experts != 1:
        raise ValueError(
            f"shared_expert must contain exactly 1 expert when modality_expert is given, got {shared.num_experts}"
        )
    if shared.is_quantized != modality.is_quantized:
        raise QuantConfigError("shared_expert and modality_expert must both be BF16 or both MXFP8 quantized")
    if tuple(shared.w_fc1.shape[1:]) != tuple(modality.w_fc1.shape[1:]) or tuple(shared.w_fc2.shape[1:]) != tuple(
        modality.w_fc2.shape[1:]
    ):
        raise ValueError(
            "modality_expert must share intermediate_size/hidden with shared_expert; got "
            f"fc1 {tuple(shared.w_fc1.shape)} vs {tuple(modality.w_fc1.shape)}, "
            f"fc2 {tuple(shared.w_fc2.shape)} vs {tuple(modality.w_fc2.shape)}"
        )
    fc1 = _combine_stack_pair(shared.w_fc1, modality.w_fc1)
    fc2 = _combine_stack_pair(shared.w_fc2, modality.w_fc2)
    if shared.is_quantized:
        return SharedExpertWeights(
            w_fc1=fc1,
            w_fc2=fc2,
            w_fc1_scale=_combine_stack_pair(shared.w_fc1_scale, modality.w_fc1_scale),
            w_fc2_scale=_combine_stack_pair(shared.w_fc2_scale, modality.w_fc2_scale),
        )
    return SharedExpertWeights(w_fc1=fc1, w_fc2=fc2)


class QuantConfigError(ValueError):
    """Raised when a quantized weight reference is illegal."""


VALID_PACKINGS = ("mxfp4_e2m1", "mxfp8_e4m3fn")
VALID_LAYOUTS = ("row_major", "stacked_gate_up")

# Default routed packing (mixed W4A4 routed / W8A8 shared path).
_ROUTED_PACKING = "mxfp4_e2m1"
# Routed packing that selects the all-MXFP8 W8A8 local FFN operator.
_W8A8_ROUTED_PACKING = "mxfp8_e4m3fn"


@dataclass(frozen=True)
class MHMoEQuantWeight:
    """Read-only quantized weight + scale view for one MHMoE layer range."""

    weight: torch.Tensor
    scale: torch.Tensor
    expert_range: tuple[int, int] | None = None
    head_range: tuple[int, int] | None = None
    layer_id: int | None = None
    packing: str = _ROUTED_PACKING
    layout: str = "row_major"

    def __post_init__(self) -> None:
        if not isinstance(self.weight, torch.Tensor):
            raise TypeError(f"weight must be a torch.Tensor, got {type(self.weight).__name__}")
        if self.scale is None:
            raise QuantConfigError("scale is required for a quantized MHMoE weight reference")
        if not isinstance(self.scale, torch.Tensor):
            raise TypeError(f"scale must be a torch.Tensor, got {type(self.scale).__name__}")
        for name, tensor in (("weight", self.weight), ("scale", self.scale)):
            if tensor.dtype != torch.uint8:
                raise QuantConfigError(f"{name} must be torch.uint8, got {tensor.dtype}")
            if not tensor.is_contiguous():
                raise QuantConfigError(f"{name} must be contiguous")
            if tensor.ndim != 3:
                raise QuantConfigError(f"{name} must be a 3-D tensor, got shape {tuple(tensor.shape)}")
        if self.weight.device != self.scale.device:
            raise QuantConfigError(
                f"weight and scale must share a device, got {self.weight.device} and {self.scale.device}"
            )
        if self.packing not in VALID_PACKINGS:
            raise QuantConfigError(f"packing must be one of {VALID_PACKINGS}, got {self.packing!r}")
        if self.layout not in VALID_LAYOUTS:
            raise QuantConfigError(f"layout must be one of {VALID_LAYOUTS}, got {self.layout!r}")
        if tuple(self.weight.shape[:2]) != tuple(self.scale.shape[:2]):
            raise QuantConfigError(
                "weight and scale must share leading dimensions, got "
                f"{tuple(self.weight.shape)} and {tuple(self.scale.shape)}"
            )
        k_packed = int(self.weight.shape[-1])
        k_scale = int(self.scale.shape[-1])
        if self.packing == _ROUTED_PACKING:
            if k_packed * 2 != k_scale * MX_SCALE_GROUP:
                raise QuantConfigError(
                    "MXFP4 weight/scale last dims are inconsistent with group size "
                    f"{MX_SCALE_GROUP}: weight {k_packed}, scale {k_scale}"
                )
        else:
            if k_packed != k_scale * MX_SCALE_GROUP:
                raise QuantConfigError(
                    "MXFP8 weight/scale last dims are inconsistent with group size "
                    f"{MX_SCALE_GROUP}: weight {k_packed}, scale {k_scale}"
                )
        _validate_range("expert_range", self.expert_range)
        _validate_range("head_range", self.head_range)
        if self.layer_id is not None:
            _require_int("layer_id", self.layer_id, minimum=0)

    @property
    def nbytes(self) -> int:
        return int(self.weight.numel() + self.scale.numel())


def _quant_routed_shapes(
    head_dim: int,
    intermediate_size: int,
    rows: int,
    *,
    packing: str = _ROUTED_PACKING,
) -> dict[str, tuple[int, ...]]:
    """Return the canonical routed weight/scale shapes for ``rows`` experts.

    ``packing="mxfp4_e2m1"`` packs two FP4 values per byte along the reduction
    axis; ``packing="mxfp8_e4m3fn"`` stores one MXFP8 byte per element.
    """
    if packing not in (_ROUTED_PACKING, _W8A8_ROUTED_PACKING):
        raise QuantConfigError(
            f"unsupported routed packing {packing!r}; expected {(_ROUTED_PACKING, _W8A8_ROUTED_PACKING)}"
        )
    if head_dim % MX_SCALE_GROUP or intermediate_size % MX_SCALE_GROUP:
        raise QuantConfigError(
            f"MXFP4 dims must be multiples of {MX_SCALE_GROUP}, got head_dim={head_dim}, "
            f"intermediate_size={intermediate_size}"
        )
    if packing == _ROUTED_PACKING:
        gate_last = head_dim // 2
        down_last = intermediate_size // 2
    else:
        gate_last = head_dim
        down_last = intermediate_size
    gate_shape = (rows, intermediate_size, gate_last)
    gate_scale = (rows, intermediate_size, head_dim // MX_SCALE_GROUP)
    down_shape = (rows, head_dim, down_last)
    down_scale = (rows, head_dim, intermediate_size // MX_SCALE_GROUP)
    return {
        "gate": gate_shape,
        "gate_scale": gate_scale,
        "down": down_shape,
        "down_scale": down_scale,
    }


def _routed_weight_mode(gate_weight: object, up_weight: object, down_weight: object) -> str:
    """Return ``"quantized"`` or ``"bf16"`` from the routed weight reference types.

    ``None`` and non-weight objects fall through to the BF16 validators so the
    per-argument error mentions the offending argument name.  All quantized
    routed weights must also agree on one packing (MXFP4 or MXFP8).
    """
    routed = (gate_weight, up_weight, down_weight)
    if any(isinstance(value, MHMoEQuantWeight) for value in routed):
        if all(isinstance(value, MHMoEQuantWeight) for value in routed):
            packings = {value.packing for value in routed}
            if len(packings) != 1:
                raise QuantConfigError(f"routed quantized weights must share one packing, got {sorted(packings)}")
            return "quantized"
        raise QuantConfigError("routed weights must not mix MHMoEWeight (BF16) and MHMoEQuantWeight (quantized)")
    for name, value in zip(("gate_weight", "up_weight", "down_weight"), routed):
        if value is not None and not isinstance(value, MHMoEWeight):
            raise TypeError(f"{name} must be an MHMoEWeight, got {type(value).__name__}")
    return "bf16"


def _routed_quant_packing(gate_weight: object, up_weight: object, down_weight: object) -> str:
    """Return the shared packing of quantized routed weights (``mxfp4_e2m1`` / ``mxfp8_e4m3fn``)."""

    routed = (gate_weight, up_weight, down_weight)
    if not all(isinstance(value, MHMoEQuantWeight) for value in routed):
        raise QuantConfigError("routed quantized weights must all be MHMoEQuantWeight")
    packings = {value.packing for value in routed}
    if len(packings) != 1:
        raise QuantConfigError(f"routed quantized weights must share one packing, got {sorted(packings)}")
    packing = next(iter(packings))
    if packing not in (_ROUTED_PACKING, _W8A8_ROUTED_PACKING):
        raise QuantConfigError(f"unsupported routed packing {packing!r}")
    return packing


def _validate_quant_weight(
    name: str,
    value: object,
    *,
    weight_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
    packing: str = _ROUTED_PACKING,
    layout: str = "row_major",
    rows: int | None = None,
    expected_head_range: tuple[int, int] | None = None,
    expected_expert_range: tuple[int, int] | None = None,
) -> MHMoEQuantWeight:
    """Validate one quantized routed weight reference (shape/scale/range)."""
    if value is None:
        raise QuantConfigError(f"{name} is required for quantized fused_mhmoe")
    if not isinstance(value, MHMoEQuantWeight):
        raise TypeError(f"{name} must be an MHMoEQuantWeight, got {type(value).__name__}")
    if value.packing != packing:
        raise QuantConfigError(f"{name}.packing must be {packing!r}, got {value.packing!r}")
    if value.layout != layout:
        raise QuantConfigError(f"{name}.layout must be {layout!r}, got {value.layout!r}")
    if tuple(value.weight.shape) != tuple(weight_shape):
        raise QuantConfigError(f"{name}.weight shape must be {weight_shape}, got {tuple(value.weight.shape)}")
    if tuple(value.scale.shape) != tuple(scale_shape):
        raise QuantConfigError(f"{name}.scale shape must be {scale_shape}, got {tuple(value.scale.shape)}")
    if rows is not None:
        actual_rows = int(value.weight.shape[0])
        if actual_rows != rows:
            raise QuantConfigError(f"{name}.weight rows must be {rows}, got {actual_rows}")
    if expected_head_range is not None and value.head_range is not None and value.head_range != expected_head_range:
        raise QuantConfigError(f"{name}.head_range must be {expected_head_range}, got {value.head_range}")
    if (
        expected_expert_range is not None
        and value.expert_range is not None
        and value.expert_range != expected_expert_range
    ):
        raise QuantConfigError(f"{name}.expert_range must be {expected_expert_range}, got {value.expert_range}")
    return value


@dataclass(frozen=True)
class MHMoEWeights:
    """Opaque, validated weight bundle returned by :func:`mindiesd.prepare_mhmoe_weights`.

    Built once per layer (rebuilt only when the source tensors or devices
    change) and passed to :func:`mindiesd.fused_mhmoe` on every forward.
    Every tensor is a zero-copy reference (``detach`` / ``narrow`` views) to
    the caller's storage; preparation never copies weights.

    ``gate_weight`` / ``up_weight`` / ``down_weight`` are already sliced to
    this rank's local head segment (``local_heads * num_experts`` rows) and
    are either all :class:`MHMoEWeight` (BF16) or all
    :class:`MHMoEQuantWeight` (already quantized by the caller) selected by
    their element format.

    Shared/modality experts are split logically: ``shared_expert`` holds the
    global shared experts (currently at most one, slot 0 of the kernel
    operand) and ``modality_expert`` holds the per-modality experts (slots
    1..N).  ``stacked_experts`` is the kernel-facing ``[1 + N_modality, ...]``
    stack built once by :func:`prepare_mhmoe_weights` (a zero-copy view when
    the inputs are adjacent slices of one stacked tensor, otherwise a one-time
    ``torch.cat``); callers never construct it.
    """

    config: MHMoEConfig
    parallel_config: MHMoEParallelConfig
    split_weight: torch.Tensor
    split_bias: torch.Tensor | None
    merge_weight: torch.Tensor
    merge_bias: torch.Tensor | None
    router_weight: torch.Tensor
    expert_bias: torch.Tensor | None
    gate_weight: MHMoEWeight | MHMoEQuantWeight
    up_weight: MHMoEWeight | MHMoEQuantWeight
    down_weight: MHMoEWeight | MHMoEQuantWeight
    shared_expert: SharedExpertWeights | None = None
    modality_expert: SharedExpertWeights | None = None
    stacked_experts: SharedExpertWeights | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, MHMoEConfig):
            raise TypeError(f"config must be an MHMoEConfig, got {type(self.config).__name__}")
        if not isinstance(self.parallel_config, MHMoEParallelConfig):
            raise TypeError(
                f"parallel_config must be an MHMoEParallelConfig, got {type(self.parallel_config).__name__}"
            )
        refs = (self.gate_weight, self.up_weight, self.down_weight)
        if not all(isinstance(ref, MHMoEQuantWeight) for ref in refs) and not all(
            isinstance(ref, MHMoEWeight) for ref in refs
        ):
            raise QuantConfigError("routed weights must all be MHMoEWeight (BF16) or all MHMoEQuantWeight (quantized)")
        for name in ("shared_expert", "modality_expert", "stacked_experts"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, SharedExpertWeights):
                raise TypeError(f"{name} must be a SharedExpertWeights or None, got {type(value).__name__}")
        if (self.shared_expert is None) != (self.stacked_experts is None):
            raise ValueError("shared_expert and stacked_experts must both be set or both be None")
        if self.modality_expert is not None and self.shared_expert is None:
            raise ValueError("modality_expert requires shared_expert")
        quantized = isinstance(self.gate_weight, MHMoEQuantWeight)
        if quantized:
            packings = {ref.packing for ref in refs}
            if len(packings) != 1:
                raise QuantConfigError(f"routed weights must share one packing, got {sorted(packings)}")
            packing = next(iter(packings))
            if packing not in (_ROUTED_PACKING, _W8A8_ROUTED_PACKING):
                raise QuantConfigError(
                    f"routed packing must be one of {(_ROUTED_PACKING, _W8A8_ROUTED_PACKING)}, got {packing!r}"
                )
        for name in ("shared_expert", "modality_expert", "stacked_experts"):
            value = getattr(self, name)
            if value is not None and value.is_quantized != quantized:
                raise QuantConfigError(
                    f"{name} must use {'MXFP8 quantized' if quantized else 'BF16'} weights to match the routed experts"
                )

    @property
    def quantized(self) -> bool:
        """Whether the routed/shared experts use the quantized kernel path."""

        return isinstance(self.gate_weight, MHMoEQuantWeight)

    @property
    def routed_packing(self) -> str | None:
        """Routed weight packing (``mxfp4_e2m1`` / ``mxfp8_e4m3fn``) or ``None`` for BF16."""

        return self.gate_weight.packing if isinstance(self.gate_weight, MHMoEQuantWeight) else None

    @property
    def device(self) -> torch.device:
        return self.split_weight.device


__all__ = [
    "MHMoEQuantWeight",
    "MHMoEWeight",
    "MHMoEWeights",
    "MX_SCALE_GROUP",
    "QuantConfigError",
    "SharedExpertWeights",
    "VALID_LAYOUTS",
    "VALID_PACKINGS",
    "require_bf16_weight_ref",
    "require_head_parallel_weight_ref",
]

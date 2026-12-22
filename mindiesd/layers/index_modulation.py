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

"""Indexed RMSNorm with an explicit multi-row loop per Triton program."""

from __future__ import annotations

import math
import struct
from contextlib import nullcontext
from functools import lru_cache
from typing import Final

import torch

from .triton_utils import _HAS_TRITON, get_vectorcore_num

_ASCEND950_UB_BYTES: Final[int] = 216 * 1024
_DEVICE_CACHE_MAXSIZE: Final[int] = 64
_EPS_FAST_MIN: Final[float] = 1e-37
_EPS_FAST_MAX: Final[float] = 1e38

if _HAS_TRITON:
    from .triton_utils import tl, triton
    from triton.runtime import driver


def _resolve_device_index(device: torch.device) -> int | None:
    device_index = getattr(device, "index", None)
    if device_index is not None:
        return device_index
    current_device = getattr(torch.npu, "current_device", None)
    return None if current_device is None else current_device()


def _npu_device_context(device_index: int | None):
    if device_index is None:
        return nullcontext()
    current_device = getattr(torch.npu, "current_device", None)
    if current_device is not None and current_device() == device_index:
        return nullcontext()
    return torch.npu.device(device_index)


@lru_cache(maxsize=_DEVICE_CACHE_MAXSIZE)
def _cached_is_ascend950_device(device_index: int) -> bool:
    with _npu_device_context(device_index):
        return torch.npu.get_device_name(device_index).lower().startswith("ascend950")


def _is_ascend950_device(device_index: int | None) -> bool:
    if device_index is None:
        return torch.npu.get_device_name(None).lower().startswith("ascend950")
    return _cached_is_ascend950_device(device_index)


@lru_cache(maxsize=_DEVICE_CACHE_MAXSIZE)
def _cached_num_vector_cores(device_index: int) -> int:
    num_cores = int(
        driver.active.utils.get_device_properties(device_index)[  # pylint: disable=possibly-used-before-assignment
            "num_vectorcore"
        ]
    )
    if num_cores <= 0:
        raise RuntimeError(f"Invalid Vector core count for npu:{device_index}: {num_cores}")
    return num_cores


def _get_num_vector_cores(device: torch.device) -> int:
    if not _HAS_TRITON:
        raise RuntimeError("triton is required to query the Ascend vector core count")
    device_index = getattr(device, "index", None)
    if device_index is None:
        device_index = driver.active.get_current_device()  # pylint: disable=possibly-used-before-assignment
    return _cached_num_vector_cores(device_index)


if _HAS_TRITON:
    # Keep the baseline kernel name for existing profiling filters.
    @triton.jit
    def _rms_norm_indexed_scale_shift_kernel(
        rows: tl.constexpr,
        hidden_size: tl.constexpr,
        eps: tl.constexpr,
        block_n: tl.constexpr,
        x_ptr,
        stride_x_row,
        weight_ptr,
        shift_ptr,
        stride_shift_row,
        scale_ptr,
        stride_scale_row,
        indices_ptr,
        stride_indices,
        output_ptr,
    ):
        lane_ids = tl.arange(0, block_n)
        norm_gain = tl.load(weight_ptr + lane_ids).to(tl.float32)

        # A program handles pid, pid + grid_size, pid + 2 * grid_size, ...
        # Leave cross-iteration buffering and scheduling to the compiler.
        for row_id in range(tl.program_id(0), rows, tl.num_programs(0)):
            group_id = tl.load(indices_ptr + row_id * stride_indices)

            row_value = tl.load(x_ptr + row_id * stride_x_row + lane_ids).to(tl.float32)
            # block_n == hidden_size, so the reduction has no padding lanes.
            mean_square = tl.sum(row_value * row_value, axis=0) / hidden_size
            norm_value = row_value * tl.rsqrt(mean_square + eps) * norm_gain
            row_scale = tl.load(scale_ptr + group_id * stride_scale_row + lane_ids).to(tl.float32)
            row_bias = tl.load(shift_ptr + group_id * stride_shift_row + lane_ids).to(tl.float32)
            result = norm_value * (1.0 + row_scale) + row_bias
            tl.store(
                output_ptr + row_id * hidden_size + lane_ids,
                result,
            )


def _check_inputs(x, weight, shift, scale, indices, eps):
    if x.dim() != 2:
        raise ValueError("x must have shape [N, H]")
    rows, hidden_size = x.shape
    if not 0 < hidden_size <= 8192:
        raise ValueError(
            "rms_norm_indexed_scale_shift requires 1 <= block_n = hidden_size <= 8192, "
            f"but got x.shape={tuple(x.shape)} (hidden_size={hidden_size})."
        )
    if weight.shape != (hidden_size,):
        raise ValueError("weight must have shape [H]")
    if shift.dim() != 2 or shift.shape[0] == 0 or shift.shape[1] != hidden_size:
        raise ValueError("shift must have shape [K, H] with K > 0")
    if scale.shape != shift.shape:
        raise ValueError("shift and scale must have the same [K, H] shape")
    if indices.shape != (rows,) or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must have shape [N] and dtype int32 or int64")
    if (
        x.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or shift.dtype is not torch.bfloat16
        or scale.dtype is not torch.bfloat16
    ):
        raise ValueError("x, weight, shift, and scale must all be bfloat16")
    device = x.device
    if weight.device != device or shift.device != device or scale.device != device or indices.device != device:
        raise ValueError("all inputs must be on the same device")
    # The kernel addresses the innermost dimension as a contiguous run, so the
    # last dim of every participating tensor must be stride-1. The row stride is
    # still taken from the tensor (x.stride(0)), which allows non-contiguous
    # row strides such as the NaN-filled production-width case.
    if x.stride(-1) != 1 or weight.stride(-1) != 1 or shift.stride(-1) != 1 or scale.stride(-1) != 1:
        raise ValueError(
            "x, weight, shift, and scale must be contiguous along the last dimension; "
            f"got x.stride={x.stride()} weight.stride={weight.stride()} "
            f"shift.stride={shift.stride()} scale.stride={scale.stride()}"
        )
    if not (isinstance(eps, (int, float)) and _EPS_FAST_MIN <= eps <= _EPS_FAST_MAX):
        try:
            eps_fp32 = struct.unpack("f", struct.pack("f", eps))[0]
        except OverflowError:
            eps_fp32 = math.inf
        if not math.isfinite(eps_fp32) or eps_fp32 <= 0:
            raise ValueError("eps must be finite and positive in FP32")


def rms_norm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """RMSNorm and indexed affine on NPU, with FP32 arithmetic and a final BF16 store.

    x is [N,H], weight is [H], and shift/scale are [K,H], all BF16 on one NPU.
    1 <= H <= 8192, K > 0; N may be zero. Floating inputs have unit last stride;
    row gaps and storage offsets are allowed. indices is int32/int64 [N], with
    arbitrary stride and caller-guaranteed values in [0,K). eps must remain
    finite and positive in FP32. Returns a new contiguous tensor without
    modifying inputs. Inference only. Ascend 950 uses the native kernel when
    registered. Other supported configurations use Triton.
    """
    _check_inputs(x, weight, shift, scale, indices, eps)
    if x.device.type == "npu":
        device_index = _resolve_device_index(x.device)
        native = getattr(torch.ops.mindiesd, "eagle_rms_norm_indexed_scale_shift", None)
        # A5 can also return an empty output when neither backend is installed.
        if (native is not None or (x.shape[0] == 0 and not _HAS_TRITON)) and _is_ascend950_device(device_index):
            if x.shape[0] == 0:
                return x.new_empty(x.shape)
            with _npu_device_context(device_index):
                return native(
                    x,
                    weight.contiguous(),
                    shift.contiguous(),
                    scale.contiguous(),
                    indices.contiguous(),
                    eps,
                )
    return _triton_rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)


def _triton_rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps):
    if not _HAS_TRITON:
        raise RuntimeError("rms_norm_indexed_scale_shift requires triton")
    if x.device.type != "npu":
        raise ValueError("rms_norm_indexed_scale_shift requires Ascend NPU inputs")
    rows, hidden_size = x.shape
    # Always produce a contiguous output regardless of x's memory format.
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        # Triton obtains the launch device and stream from the current context.
        with _npu_device_context(_resolve_device_index(x.device)):
            grid_size = min(_get_num_vector_cores(x.device), rows)
            _rms_norm_indexed_scale_shift_kernel[(grid_size,)](  # pylint: disable=possibly-used-before-assignment
                rows=rows,
                hidden_size=hidden_size,
                eps=eps,
                block_n=hidden_size,
                x_ptr=x,
                stride_x_row=x.stride(0),
                weight_ptr=weight,
                shift_ptr=shift,
                stride_shift_row=shift.stride(0),
                scale_ptr=scale,
                stride_scale_row=scale.stride(0),
                indices_ptr=indices,
                stride_indices=indices.stride(0),
                output_ptr=output,
            )
    return output


@lru_cache(maxsize=None)
def _get_npu_resources(device_index: int) -> tuple[int, int]:
    with torch.npu.device(device_index):
        vector_count = int(get_vectorcore_num())
        device_name = torch.npu.get_device_name(device_index)
    ub_sizes = {"ascend950": _ASCEND950_UB_BYTES, "ascend910": 183 * 1024}
    ub_size = next((size for series, size in ub_sizes.items() if device_name.lower().startswith(series)), None)
    if ub_size is None:
        raise RuntimeError(f"Unsupported NPU device: {device_name}; expected Ascend 910 or 950")
    if vector_count <= 0:
        raise RuntimeError(f"Invalid NPU resources for {device_name}: vector_count={vector_count}, ub_size={ub_size}")
    return vector_count, ub_size


def _tile_shape(width: int, ub_size: int) -> tuple[int, int]:
    """Choose (block_rows, block_cols) within the UB budget, given in bytes."""
    # Split the UB budget between the kernel's two pipeline stages.
    STAGES: Final[int] = 2
    # Conservative per-element allowance per stage, including compiler temporaries.
    BYTES_PER_ELEMENT: Final[int] = 16
    BYTES_PER_INDEX: Final[int] = 8
    # Column alignment in elements, not bytes: 32 BF16 elements occupy 64 bytes.
    COLUMN_ALIGNMENT: Final[int] = 32
    bytes_per_stage = ub_size // STAGES
    aligned_width = triton.cdiv(width, COLUMN_ALIGNMENT) * COLUMN_ALIGNMENT
    # Each tile uses a scalar gate index. Split wide rows to stay within the UB budget.
    max_cols = (bytes_per_stage - BYTES_PER_INDEX) // (BYTES_PER_ELEMENT * COLUMN_ALIGNMENT) * COLUMN_ALIGNMENT
    return 1, min(aligned_width, max_cols)


if _HAS_TRITON:

    @triton.jit
    def _indexed_gate_kernel(
        output_ptr,
        x_ptr,
        gate_ptr,
        other_ptr,
        indices_ptr,
        stride_output_row: tl.constexpr,
        stride_x_row: tl.constexpr,
        stride_gate_row: tl.constexpr,
        stride_other_row: tl.constexpr,
        stride_indices: tl.constexpr,
        rows: tl.constexpr,
        width: tl.constexpr,
        column_tiles: tl.constexpr,
        tiles_per_program: tl.constexpr,
        extra_tiles: tl.constexpr,
        block_rows: tl.constexpr,
        block_cols: tl.constexpr,
    ):
        # Each output row uses its index to select a gate row: output = x + gate[indices] * other.
        program = tl.program_id(0)
        first_tile = program * tiles_per_program + tl.minimum(program, extra_tiles)
        program_tiles = tiles_per_program + (program < extra_tiles)
        columns = tl.arange(0, block_cols)

        for local_tile in tl.range(0, program_tiles, num_stages=2):
            tile = first_tile + local_tile
            first_row = (tile // column_tiles) * block_rows
            cols = (tile % column_tiles) * block_cols + columns

            if block_rows == 1:
                # Process one row or a column chunk of a wide row, using a scalar gate index.
                index = tl.load(indices_ptr + first_row * stride_indices)
                # Mask columns beyond the row width in the final chunk.
                mask = cols < width
                # Load x and other from the current row, and gate from the indexed row, all in FP32.
                x = tl.load(x_ptr + first_row * stride_x_row + cols, mask=mask).to(tl.float32)
                gate = tl.load(gate_ptr + index * stride_gate_row + cols, mask=mask).to(tl.float32)
                other = tl.load(
                    other_ptr + first_row * stride_other_row + cols,
                    mask=mask,
                ).to(tl.float32)
                # Store valid lanes only; masked lanes need no padding values for this elementwise operation.
                tl.store(output_ptr + first_row * stride_output_row + cols, x + gate * other, mask=mask)
            else:
                # Batch narrow rows, broadcasting each row's gate index across its columns.
                tile_rows = first_row + tl.arange(0, block_rows)
                indices = tl.load(indices_ptr + tile_rows * stride_indices, mask=tile_rows < rows)
                mask = (tile_rows[:, None] < rows) & (cols[None, :] < width)
                x = tl.load(
                    x_ptr + tile_rows[:, None] * stride_x_row + cols[None, :],
                    mask=mask,
                ).to(tl.float32)
                gate = tl.load(
                    gate_ptr + indices[:, None] * stride_gate_row + cols[None, :],
                    mask=mask,
                ).to(tl.float32)
                other = tl.load(
                    other_ptr + tile_rows[:, None] * stride_other_row + cols[None, :],
                    mask=mask,
                ).to(tl.float32)
                tl.store(
                    output_ptr + tile_rows[:, None] * stride_output_row + cols[None, :],
                    x + gate * other,
                    mask=mask,
                )


def _check_indexed_gate_inputs(x, gate, other, indices):
    if x.dim() != 2:
        raise ValueError("x must have shape [N, H]")
    rows, width = x.shape
    if rows == 0 or width == 0:
        raise ValueError("indexed_gate requires N > 0 and H > 0")
    if other.shape != x.shape:
        raise ValueError("x and other must have the same [N, H] shape")
    if gate.dim() != 2 or gate.shape[0] == 0 or gate.shape[1] != width:
        raise ValueError("gate must have shape [K, H] with K > 0")
    if indices.shape != (rows,) or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must have shape [N] and dtype int32 or int64")
    tensors = (x, gate, other)
    if any(value.dtype != torch.bfloat16 for value in tensors):
        raise ValueError("x, gate, and other must all be bfloat16")
    if any(value.device != x.device for value in (*tensors, indices)):
        raise ValueError("all inputs must be on the same device")
    if any(value.stride(-1) != 1 for value in tensors):
        raise ValueError("x, gate, and other must be contiguous along the last dimension")


def indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return x + gate[indices] * other in a new contiguous tensor, using FP32 arithmetic.

    x and other are BF16 [N, H]; gate is BF16 [K, H] with N, H, K > 0.
    All inputs must be on one NPU. Floating inputs have unit last stride;
    row gaps and read-only input aliases are supported. indices is int32/int64
    [N], with arbitrary stride and caller-guaranteed values in [0, K).
    The BF16 output has x's shape and device and shares no storage with inputs.
    """
    _check_indexed_gate_inputs(x, gate, other, indices)
    if not _HAS_TRITON:
        raise RuntimeError("indexed_gate requires triton")
    if x.device.type != "npu":
        raise ValueError("indexed_gate requires Ascend NPU inputs")
    rows, width = x.shape
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    vector_count, ub_size = _get_npu_resources(x.device.index)
    block_rows, block_cols = _tile_shape(width, ub_size)

    column_tiles = triton.cdiv(width, block_cols)
    row_tiles = triton.cdiv(rows, block_rows)
    num_tiles = row_tiles * column_tiles

    num_programs = min(vector_count, num_tiles)
    tiles_per_program = num_tiles // num_programs
    extra_tiles = num_tiles % num_programs

    grid = (num_programs,)
    with torch.npu.device(x.device):
        _indexed_gate_kernel[grid](  # pylint: disable=possibly-used-before-assignment
            output,
            x,
            gate,
            other,
            indices,
            stride_output_row=output.stride(0),
            stride_x_row=x.stride(0),
            stride_gate_row=gate.stride(0),
            stride_other_row=other.stride(0),
            stride_indices=indices.stride(0),
            rows=rows,
            width=width,
            column_tiles=column_tiles,
            tiles_per_program=tiles_per_program,
            extra_tiles=extra_tiles,
            block_rows=block_rows,
            block_cols=block_cols,
        )
    return output


def _dispatch_indexed_gate(residual: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    if residual.device.type not in ("npu", "meta"):
        raise ValueError("indexed_gate_rms_norm_scale_shift requires NPU or Meta tensors")

    from . import _custom_ops

    with torch.npu.device(residual.device) if residual.device.type == "npu" else nullcontext():
        return _custom_ops.eagle_indexed_gate_norm_modulate(residual=residual, **kwargs)


def indexed_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-6,
    *,
    output_dtype: torch.dtype | None = None,
    norm_in_fp32: bool = False,
    norm_out_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the gated residual and its weighted RMSNorm with indexed scale and shift.

    For each row, compute updated = residual + gate[indices] * branch, then
    RMSNorm(updated, weight, eps) * (1 + scale[indices]) + shift[indices].
    By default updated rounds to BF16 before writing the residual and computing
    RMSNorm, and the weighted RMSNorm result stays in FP32 for scale and shift.
    Set norm_in_fp32=True to keep updated in FP32, or norm_out_fp32=False to
    round the weighted result to BF16 before modulation. Both outputs have residual.shape
    and use output_dtype, defaulting to residual.dtype.
    """
    return _dispatch_indexed_gate(
        residual,
        gate=gate,
        branch=branch,
        weight=weight,
        shift=shift,
        scale=scale,
        indices=indices,
        eps=eps,
        output_dtype=output_dtype,
        norm_in_fp32=norm_in_fp32,
        norm_out_fp32=norm_out_fp32,
    )


def indexed_gate_rms_norm_scale_shift_packed(
    residual: torch.Tensor,
    adaln: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-6,
    *,
    previous_adaln: torch.Tensor | None = None,
    column_starts: tuple[int, int, int] | None = None,
    output_dtype: torch.dtype | None = None,
    norm_in_fp32: bool = False,
    norm_out_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply indexed gate/RMSNorm using D = residual.shape[-1] columns per slice.

    For MiniMax-H3, adaln is [K,6D]. The same-block call reads slots (2,3,4).
    With previous_adaln, gate comes from its slot 5, and shift and scale from
    the current table's slots 0 and 1. For custom widths or layouts, supply
    column_starts=(gate_start, shift_start, scale_start) in elements. Each slice
    selects columns [start, start + D) from its parent table.
    indices selects rows of the tables. Precision and outputs follow the compact entry point.
    """
    gate = adaln if previous_adaln is None else previous_adaln
    if column_starts is None:
        torch._check(residual.dim() == 2)
        hidden = residual.shape[1]
        for table in (gate, adaln):
            torch._check(table.dim() == 2)
            torch._check(table.shape[1] == 6 * hidden, lambda: "the default AdaLN layout requires 6D columns")
        column_starts = (2 * hidden, 3 * hidden, 4 * hidden) if previous_adaln is None else (5 * hidden, 0, hidden)
    elif not (
        isinstance(column_starts, (tuple, list))
        and len(column_starts) == 3
        and all(isinstance(start, (int, torch.SymInt)) and not isinstance(start, bool) for start in column_starts)
    ):
        raise ValueError("column_starts must contain three integer column offsets (gate, shift, scale)")
    gate_start, shift_start, scale_start = column_starts
    return _dispatch_indexed_gate(
        residual,
        gate=gate,
        branch=branch,
        weight=weight,
        shift=adaln,
        scale=adaln,
        indices=indices,
        eps=eps,
        output_dtype=output_dtype,
        norm_in_fp32=norm_in_fp32,
        norm_out_fp32=norm_out_fp32,
        gate_col_start=gate_start,
        shift_col_start=shift_start,
        scale_col_start=scale_start,
    )

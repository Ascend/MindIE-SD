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

"""Fused tensor scale-shift for MiniMax-H3 AdaLN modulation.

Two variants (both Triton kernels on Ascend NPU, torch-op fallbacks otherwise):

1. ``scale_shift(x, scale, shift)``: out = x * (1 + scale) + shift, with
   per-row scale/shift tensors [S, D] broadcast against x of [1, S, D].
   Plain elementwise; kept as the shape-generic fallback path.

2. ``gather_scale_shift(x, scale_table, shift_table, indices)``: out =
   x * (1 + scale_table[indices]) + shift_table[indices]. Absorbs the two
   ``index_select`` gathers (tables are tiny, e.g. [3, D] per-modality rows,
   fully L2-resident) so the whole AdaLN site becomes ONE kernel with half
   the memory traffic (no [S, D] scale/shift materialization).
"""

from contextlib import nullcontext

import torch

from .triton_utils import _HAS_TRITON, _TRITON_ON_ASCEND

if _HAS_TRITON:
    from .triton_utils import tl, triton

# Max block elements the Ascend UB can hold (BS32768 failed to compile).
_MAX_BLOCK = 16384


if _HAS_TRITON:

    @triton.jit
    def scale_shift_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        out_ptr,
        n_elements,
        n_blocks,
        BLOCK_SIZE: tl.constexpr,  # noqa: N803  # triton constexpr naming
    ):
        pid = tl.program_id(axis=0)
        num_programs = tl.num_programs(axis=0)
        for block_id in range(pid, n_blocks, num_programs):
            offs = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask)
            s = tl.load(scale_ptr + offs, mask=mask)
            sh = tl.load(shift_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x * (1.0 + s) + sh, mask=mask)

    @triton.jit
    def swiglu_kernel(
        x_ptr,
        out_ptr,
        rows,
        F,  # noqa: N803  # triton half-dim arg
        n_chunk,
        BLOCK_D: tl.constexpr,  # noqa: N803  # triton constexpr naming
    ):
        # Persistent row kernel: proj [S, 2F] = [hidden | gate]; out = hidden * silu(gate).
        # Compute sigmoid/product in FP32 so BF16 inputs compile cleanly on Ascend Triton
        # and match torch.nn.functional.silu accuracy.
        pid = tl.program_id(axis=0)
        num_programs = tl.num_programs(axis=0)
        for row in range(pid, rows, num_programs):
            base = row * 2 * F
            obase = row * F
            for c in tl.range(0, n_chunk):
                col = c * BLOCK_D + tl.arange(0, BLOCK_D)
                mask = col < F
                hv = tl.load(x_ptr + base + col, mask=mask).to(tl.float32)
                gv = tl.load(x_ptr + base + F + col, mask=mask).to(tl.float32)
                tl.store(out_ptr + obase + col, hv * (gv * tl.sigmoid(gv)), mask=mask)

    @triton.jit
    def gather_residual_gate_kernel(
        res_ptr,
        val_ptr,
        gate_ptr,
        idx_ptr,
        out_ptr,
        rows,
        D,  # noqa: N803  # triton row-length arg
        BLOCK_D: tl.constexpr,  # noqa: N803  # triton constexpr naming
    ):
        # Persistent vector-core loop: out = residual + gate_table[idx[row]] * value.
        pid = tl.program_id(axis=0)
        num_programs = tl.num_programs(axis=0)
        col = tl.arange(0, BLOCK_D)
        for row in range(pid, rows, num_programs):
            ii = tl.load(idx_ptr + row).to(tl.int32)
            offs = row * D + col
            rv = tl.load(res_ptr + offs)
            vv = tl.load(val_ptr + offs)
            gv = tl.load(gate_ptr + ii * D + col)
            tl.store(out_ptr + offs, rv + gv * vv)

    @triton.jit
    def gather_scale_shift_kernel(
        x_ptr,
        scale_ptr,
        shift_ptr,
        idx_ptr,
        out_ptr,
        rows,
        D,  # noqa: N803  # triton row-length arg
        BLOCK_D: tl.constexpr,  # noqa: N803  # triton constexpr naming
    ):
        # Persistent vector-core loop: out = x * (1 + scale_table[idx[row]]) + shift_table[idx[row]].
        pid = tl.program_id(axis=0)
        num_programs = tl.num_programs(axis=0)
        col = tl.arange(0, BLOCK_D)
        for row in range(pid, rows, num_programs):
            ii = tl.load(idx_ptr + row).to(tl.int32)
            offs = row * D + col
            xv = tl.load(x_ptr + offs)
            sv = tl.load(scale_ptr + ii * D + col)
            shv = tl.load(shift_ptr + ii * D + col)
            tl.store(out_ptr + offs, xv * (1.0 + sv) + shv)

    def _scale_shift_triton(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        # x: [1, S, D]; scale/shift: [S, D] -> flatten to 1D elementwise
        n_elements = x.numel()
        if n_elements == 0:
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)
        s = scale.reshape(-1).contiguous()
        sh = shift.reshape(-1).contiguous()
        xf = x.reshape(-1).contiguous()
        out = torch.empty_like(xf)

        from .triton_utils import get_vectorcore_num

        block_size = 8192
        n_blocks = (n_elements + block_size - 1) // block_size
        device_ctx = torch.npu.device(x.device) if x.device.type == "npu" else nullcontext()
        with device_ctx:
            num_cores = get_vectorcore_num()
            num_programs = min(n_blocks, num_cores)
            scale_shift_kernel[(num_programs,)](
                xf,
                s,
                sh,
                out,
                n_elements,
                n_blocks,
                BLOCK_SIZE=block_size,
            )
        return out.reshape(x.shape)

    def _gather_scale_shift_triton(
        x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        # x: [1, S, D]; tables: [K, D]; indices: [S] (int64/int32)
        D = x.shape[-1]  # noqa: N806  # row length
        if x.numel() == 0:
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if D > _MAX_BLOCK or x.numel() % D != 0:
            return _gather_scale_shift_eager(x, scale_table, shift_table, indices)
        xc = x.reshape(-1, D).contiguous()
        st = scale_table.contiguous()
        ht = shift_table.contiguous()
        ii = indices.contiguous()
        out = torch.empty_like(xc)
        rows = xc.shape[0]

        from .triton_utils import get_vectorcore_num

        device_ctx = torch.npu.device(x.device) if x.device.type == "npu" else nullcontext()
        with device_ctx:
            num_programs = min(rows, get_vectorcore_num())
            gather_scale_shift_kernel[(num_programs,)](
                xc,
                st,
                ht,
                ii,
                out,
                rows,
                D,
                BLOCK_D=D,
            )
        return out.reshape(x.shape)

    def _gather_scale_shift_eager(
        x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        scale = scale_table.index_select(0, indices)
        shift = shift_table.index_select(0, indices)
        return x * (1.0 + scale) + shift

    def _swiglu_triton(x: torch.Tensor) -> torch.Tensor:
        # x: [..., 2F] (proj); out: [..., F] = hidden * silu(gate)
        F = x.shape[-1] // 2  # noqa: N806  # half dim
        out_shape = x.shape[:-1] + (F,)
        if x.numel() == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)
        xc = x.reshape(-1, 2 * F).contiguous()
        rows = xc.shape[0]
        out = torch.empty(rows, F, dtype=x.dtype, device=x.device)
        # BLOCK_D=7168 divides F=14336 (2 chunks); generic ceil-chunk w/ mask.
        block_d = 7168 if F % 7168 == 0 else min(F, 8192)
        n_chunk = (F + block_d - 1) // block_d

        from .triton_utils import get_vectorcore_num

        device_ctx = torch.npu.device(x.device) if x.device.type == "npu" else nullcontext()
        with device_ctx:
            num_programs = min(rows, get_vectorcore_num())
            swiglu_kernel[(num_programs,)](xc, out, rows, F, n_chunk, BLOCK_D=block_d)
        return out.reshape(out_shape)

    def _gather_residual_gate_triton(
        residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        # out = residual + gate_table[indices] * value, all [1, S, D]
        D = value.shape[-1]  # noqa: N806  # row length
        if value.numel() == 0:
            return torch.empty(value.shape, dtype=value.dtype, device=value.device)
        if D > _MAX_BLOCK or value.numel() % D != 0:
            return _gather_residual_gate_eager(residual, value, gate_table, indices)
        rc = residual.reshape(-1, D).contiguous()
        vc = value.reshape(-1, D).contiguous()
        gt = gate_table.contiguous()
        ii = indices.contiguous()
        out = torch.empty_like(vc)
        rows = vc.shape[0]

        from .triton_utils import get_vectorcore_num

        device_ctx = torch.npu.device(value.device) if value.device.type == "npu" else nullcontext()
        with device_ctx:
            num_programs = min(rows, get_vectorcore_num())
            gather_residual_gate_kernel[(num_programs,)](
                rc,
                vc,
                gt,
                ii,
                out,
                rows,
                D,
                BLOCK_D=D,
            )
        return out.reshape(value.shape)

    def _gather_residual_gate_eager(
        residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        gate = gate_table.index_select(0, indices)
        return residual + gate * value

else:

    def _scale_shift_triton(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Triton is not available. Use torch fallback.")

    def _gather_scale_shift_triton(
        x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        raise RuntimeError("Triton is not available. Use torch fallback.")

    def _gather_scale_shift_eager(
        x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        scale = scale_table.index_select(0, indices)
        shift = shift_table.index_select(0, indices)
        return x * (1.0 + scale) + shift

    def _swiglu_triton(x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Triton is not available. Use torch fallback.")

    def _gather_residual_gate_triton(
        residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        raise RuntimeError("Triton is not available. Use torch fallback.")

    def _gather_residual_gate_eager(
        residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        gate = gate_table.index_select(0, indices)
        return residual + gate * value


@torch.library.custom_op("mindiesd::scale_shift", mutates_args=())
def scale_shift(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Fused tensor scale-shift: out = x * (1 + scale) + shift.

    Args:
        x: activation, [1, S, D] (or any shape whose trailing dims match scale).
        scale: per-row scale, [S, D] broadcastable to x.
        shift: per-row shift, [S, D] broadcastable to x.

    Returns:
        Tensor of x's shape.
    """
    if _TRITON_ON_ASCEND:
        return _scale_shift_triton(x, scale, shift)
    return x * (1.0 + scale) + shift


@torch.library.custom_op("mindiesd::gather_scale_shift", mutates_args=())
def gather_scale_shift(
    x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Gather + scale-shift fused: out = x * (1 + scale_table[indices]) + shift_table[indices].

    Args:
        x: activation, [1, S, D] (contiguous rows of D).
        scale_table: per-modality scale rows, [K, D] (tiny, L2-resident).
        shift_table: per-modality shift rows, [K, D].
        indices: per-row table index, [S] (int64/int32).

    Returns:
        Tensor of x's shape.
    """
    if _TRITON_ON_ASCEND:
        return _gather_scale_shift_triton(x, scale_table, shift_table, indices)
    return _gather_scale_shift_eager(x, scale_table, shift_table, indices)


@scale_shift.register_fake
def _scale_shift_fake(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@gather_scale_shift.register_fake
def _gather_scale_shift_fake(
    x: torch.Tensor, scale_table: torch.Tensor, shift_table: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("mindiesd::swiglu", mutates_args=())
def swiglu(x: torch.Tensor) -> torch.Tensor:
    """SwiGLU without concat: out = hidden * silu(gate) for proj [..., 2F].

    Replaces the cat([gate, hidden]) + npu_swiglu pair with one persistent row kernel.

    Args:
        x: proj [..., 2F] = [hidden | gate].

    Returns:
        Tensor of shape [..., F].
    """
    if _TRITON_ON_ASCEND:
        return _swiglu_triton(x)
    hidden, gate = x.chunk(2, dim=-1)
    return hidden * torch.nn.functional.silu(gate)


@torch.library.custom_op("mindiesd::gather_residual_gate", mutates_args=())
def gather_residual_gate(
    residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Residual gate fusion: out = residual + gate_table[indices] * value.

    Absorbs the index_select gather (table [3, D] L2-resident) + mul + add of
    MiniMax-H3's `hidden + gate_msa[adaln_indices] * attn_out` sites into one
    persistent Triton kernel.

    Args:
        residual: [1, S, D].
        value: [1, S, D] (attn output or ff output).
        gate_table: per-modality gate rows, [K, D].
        indices: per-row table index, [S].

    Returns:
        Tensor of value's shape.
    """
    if _TRITON_ON_ASCEND:
        return _gather_residual_gate_triton(residual, value, gate_table, indices)
    return _gather_residual_gate_eager(residual, value, gate_table, indices)


@swiglu.register_fake
def _swiglu_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype, device=x.device)


@gather_residual_gate.register_fake
def _gather_residual_gate_fake(
    residual: torch.Tensor, value: torch.Tensor, gate_table: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    return torch.empty(value.shape, dtype=value.dtype, device=value.device)

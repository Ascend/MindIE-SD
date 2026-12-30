#!/usr/bin/env python
# pylint: disable=duplicate-code,too-many-lines
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
from typing import Tuple, List, Optional
import math
import struct
import torch
import torch_npu
from . import register_ops
from ..utils import ParametersInvalid

FREQUENCY_REGULATOR_MAX_FREQ = 0xFFFFFFFF
APPLY_ROTARY_POS_EMB_LAYOUTS = ("BSND", "SBND", "BNSD", "TND")
APPLY_ROTARY_POS_EMB_ROTARY_MODES = ("half", "interleave", "quarter")


def eagle_quant_batch_matmul_swiglu(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    pertoken_scale: Optional[torch.Tensor] = None,
    output_dtype: torch.dtype = torch.bfloat16,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    group_size: int = 0,
) -> torch.Tensor:
    """910B INT8 QBMM + FP32 SwiGLU; ND activation, ND/NZ weight, N/2 output, no bias."""
    return torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu(
        x1,
        x2,
        scale,
        offset,
        bias,
        pertoken_scale,
        output_dtype,
        transpose_x1,
        transpose_x2,
        group_size,
    )


@register_ops.register_mindie_fake_op("eagle_quant_batch_matmul_swiglu")
def _eagle_quant_batch_matmul_swiglu_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    pertoken_scale: Optional[torch.Tensor] = None,
    output_dtype: torch.dtype = torch.bfloat16,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    group_size: int = 0,
) -> torch.Tensor:
    torch._check(2 <= x1.dim() <= 6 and 2 <= x2.dim() <= 6)
    torch._check(x1.dtype == torch.int8 and x2.dtype == torch.int8)
    output_dtype = torch.bfloat16 if output_dtype is None else output_dtype
    torch._check(output_dtype in (torch.bfloat16, torch.float16))
    torch._check(bias is None)
    torch._check(pertoken_scale is not None)
    torch._check(scale.dtype == torch.float32 and pertoken_scale.dtype == torch.float32)
    torch._check(offset is None)
    torch._check(group_size == 0)
    for tensor in (x1, x2, scale, offset, bias, pertoken_scale):
        if tensor is not None:
            torch._check(tensor.is_contiguous())
            torch._check(tensor.device == x1.device)
    torch._check(x1.shape[-2 if transpose_x1 else -1] == x2.shape[-1 if transpose_x2 else -2])
    batch = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    batch_a, batch_b, batch_c = math.prod(x1.shape[:-2]), math.prod(x2.shape[:-2]), math.prod(batch)
    if batch_a != 1:
        torch._check(batch_a == batch_c)
    if batch_b != 1:
        torch._check(batch_b == batch_c)
    m = x1.shape[-1 if transpose_x1 else -2]
    n = x2.shape[-2 if transpose_x2 else -1]
    torch._check(m > 0)
    torch._check(x1.shape[-2 if transpose_x1 else -1] > 0)
    torch._check(n > 0)
    torch._check(n % 2 == 0)
    torch._check(scale.dim() == 1 and scale.numel() == n)
    torch._check(pertoken_scale.dim() == 1 and pertoken_scale.numel() == m)
    return x1.new_empty((*batch, m, n // 2), dtype=output_dtype)


def eagle_indexed_gate_norm_modulate(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    norm_type: int = 0,
    eps: float = 1e-6,
    output_dtype: torch.dtype | None = None,
    *,
    norm_in_fp32: bool = False,
    norm_out_fp32: bool = True,
    gate_col_start: int | None = None,
    shift_col_start: int | None = None,
    scale_col_start: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (updated residual, modulated RMSNorm), with independent output dtype.

    residual/branch are [N,D], gate/shift/scale are [K,D], weight is [D], and
    indices is int32/int64 [N] with values in [0,K). All six floating inputs
    share FP16 or BF16 dtype and one NPU device. D is in [1,7168], K >= 1,
    and eps defaults to 1e-6 and must be finite and positive in FP32. N may be zero.
    Only norm_type=0 (weighted RMSNorm) is supported. The optional weight
    argument reserves the interface; this mode requires a non-None weight.
    bias is reserved for future normalization modes and must be None.

    By default the gated residual rounds to BF16 before both RMSNorm and the
    residual output. The weighted RMSNorm result stays in FP32 for scale and
    shift. Set norm_in_fp32=True to keep the gated residual in FP32, or
    norm_out_fp32=False to round the weighted result to BF16 before modulation.
    Both returned tensors use output_dtype, defaulting to residual.dtype.
    A table with a column start can be wider than D; its D selected columns
    start at that element offset. Each table may have its own physical row width.
    """
    return torch.ops.mindiesd.eagle_indexed_gate_norm_modulate(
        residual,
        gate,
        branch,
        shift,
        scale,
        indices,
        weight=weight,
        bias=bias,
        norm_type=norm_type,
        eps=eps,
        output_dtype=output_dtype,
        norm_in_fp32=norm_in_fp32,
        norm_out_fp32=norm_out_fp32,
        gate_col_start=gate_col_start,
        shift_col_start=shift_col_start,
        scale_col_start=scale_col_start,
    )


@register_ops.register_mindie_fake_op("eagle_indexed_gate_norm_modulate")
def eagle_indexed_gate_norm_modulate_fake(
    residual,
    gate,
    branch,
    shift,
    scale,
    indices,
    weight=None,
    bias=None,
    norm_type=0,
    eps=1e-6,
    output_dtype=None,
    *,
    norm_in_fp32=False,
    norm_out_fp32=True,
    gate_col_start=None,
    shift_col_start=None,
    scale_col_start=None,
):
    if norm_type != 0:
        raise ValueError("eagle_indexed_gate_norm_modulate: only norm_type=0 (weighted RMSNorm) is supported")
    if bias is not None:
        raise ValueError("eagle_indexed_gate_norm_modulate: bias must be None for norm_type=0 (weighted RMSNorm)")
    if weight is None:
        raise ValueError("eagle_indexed_gate_norm_modulate: weight is required for norm_type=0 (weighted RMSNorm)")
    dtype = residual.dtype if output_dtype is None else output_dtype
    if residual.dtype not in (torch.float16, torch.bfloat16) or dtype not in (
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("eagle_indexed_gate_norm_modulate: input/output dtype must be FP16 or BF16")
    try:
        eps_fp32 = struct.unpack("f", struct.pack("f", eps))[0]
    except OverflowError:
        eps_fp32 = math.inf
    if not math.isfinite(eps_fp32) or eps_fp32 <= 0:
        raise ValueError("eagle_indexed_gate_norm_modulate: eps must be finite and positive in FP32")
    torch._check(residual.dim() == 2)
    rows, hidden = residual.shape
    torch._check(hidden >= 1)
    torch._check(hidden <= 7168)
    for value in (gate, branch, weight, shift, scale):
        torch._check(value.dtype == residual.dtype)
        torch._check(value.device == residual.device)
    torch._check(branch.dim() == 2)
    torch._check(branch.shape[0] == rows)
    torch._check(branch.shape[1] == hidden)
    torch._check(gate.dim() == 2)
    torch._check(gate.shape[0] >= 1)
    for table, start in ((gate, gate_col_start), (shift, shift_col_start), (scale, scale_col_start)):
        torch._check(table.dim() == 2)
        torch._check(table.shape[0] == gate.shape[0])
        if start is None:
            torch._check(table.shape[1] == hidden, lambda: "a compact modulation table must have D columns")
        else:
            torch._check(start >= 0, lambda: "column starts must be nonnegative")
            torch._check(start <= table.shape[1] - hidden, lambda: "the selected D columns must fit inside the table")
    torch._check(weight.dim() == 1)
    torch._check(weight.shape[0] == hidden)
    torch._check(indices.dim() == 1)
    torch._check(indices.shape[0] == rows)
    torch._check(indices.dtype in (torch.int32, torch.int64))
    torch._check(indices.device == residual.device)
    return (
        torch.empty(residual.shape, dtype=dtype, device=residual.device),
        torch.empty(residual.shape, dtype=dtype, device=residual.device),
    )


def eagle_split_norm_rope_concat(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: List[int],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[int] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    num_head_partitions: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKV, RMS-normalize Q/K and rotate their first rotary_dim features.

    qkv is contiguous FP16/BF16 [S,Hq+Hk+Hv,D] or [B,S,Hq+Hk+Hv,D].
    head_counts is [Hq,Hk,Hv] with positive counts summing to qkv's head dimension.
    Ascend 950 accepts independent counts in [1,128]; 910B/910C require Hk=Hv and Hq%Hk=0.
    D=64 is supported with rotary_dim=48.
    For D=128, rotary_dim is a multiple of 32 in [32,128], or None (the full D).
    norm_type is required: 2=RMSNorm, 3=RMSNorm with weights; other modes, including skipping norm, are unsupported.
    Weights are [D], required for type 3 and unused for type 2 (pass None).
    Caches are [S,W], [Bc,S,W] or [Bc,S,1,W], with Bc=1 or B and W=R or R/2.
    R is the resolved rotary_dim; half-width caches repeat adjacent values for interleave,
    or repeat the entire half for half mode. All floating inputs share dtype/device and are contiguous.
    rope_type is required: 0 for interleave, 1 for half. V is copied without normalization/RoPE.
    By default Q/K round to the input dtype after RMSNorm (including weights), then RoPE runs in FP32.
    Set norm_out_fp32=True to pass the FP32 RMSNorm result directly to RoPE.
    Outputs default to [B,H,S,D] (B=1 for 3D input); output_bnsd=False preserves SND/BSND.
    On Ascend 950, num_head_partitions=P > 1 packs each output as contiguous [P,S,H/P,D].
    This requires B=1, output_bnsd=False and each of Hq/Hk/Hv divisible by P.
    Tensors must be nonempty with numel <= INT32_MAX. Shapes use qkv.shape/head_counts without data reads; no backward.
    """
    return torch.ops.mindiesd.eagle_split_norm_rope_concat(
        qkv,
        norm_query_weight,
        norm_key_weight,
        rope_cos,
        rope_sin,
        head_counts,
        norm_type,
        rope_type,
        rotary_dim,
        eps,
        output_bnsd,
        norm_out_fp32=norm_out_fp32,
        num_head_partitions=num_head_partitions,
    )


def eagle_split_norm_rope_concat_v2(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: Optional[List[int]],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[List[int]] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    rope_fused: bool = False,
    norm_bf16_gain: bool = False,
    k_cache_mode: Optional[int] = None,
    token_indices: Optional[torch.Tensor] = None,
    weight_indices: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
) -> (
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
):
    """Apply a shared RoPE mode independently to consecutive sections of Q and K.

    Use head_counts=None for [S,H,3,D] or [B,H,S,3,D]. A list selects packed SND or BSND.
    rotary_dim lists consecutive section widths. For D=128 the widths must total
    32, 64, 96 or 128, and None is equivalent to [128]. For D=64 supply widths
    totaling 48, with multiple sections only for interleave. A half-width cache holds
    one coefficient per pair in section order. A full-width cache holds one per channel.
    """
    indices = {}
    if token_indices is not None or weight_indices is not None:
        indices = dict(token_indices=token_indices, weight_indices=weight_indices, validate_indices=validate_indices)
    query, key, value, cache = torch.ops.mindiesd.eagle_split_norm_rope_concat_v2(
        qkv,
        norm_query_weight,
        norm_key_weight,
        rope_cos,
        rope_sin,
        head_counts,
        norm_type,
        rope_type,
        rotary_dim,
        eps,
        output_bnsd,
        norm_out_fp32=norm_out_fp32,
        rope_fused=rope_fused,
        norm_bf16_gain=norm_bf16_gain,
        k_cache_mode=k_cache_mode,
        **indices,
    )
    if k_cache_mode is None:
        return query, key, value
    return query, key, value, cache


def eagle_split_norm_rope_concat_v2_fake(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: Optional[List[int]],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[List[int]] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    rope_fused: bool = False,
    norm_bf16_gain: bool = False,
    k_cache_mode: Optional[int] = None,
    token_indices: Optional[torch.Tensor] = None,
    weight_indices: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    sh3d = head_counts is None and qkv.ndim == 4
    indexed = token_indices is not None
    torch._check(indexed or weight_indices is None, lambda: "weight_indices requires token_indices")
    if indexed:
        torch._check(qkv.ndim == 3 and qkv.dtype == torch.bfloat16)
        torch._check(head_counts is not None and tuple(head_counts) == (24, 24, 24))
        torch._check(qkv.shape[-1] == 128)
        torch._check(norm_type == 3 and rope_type == 1 and norm_out_fp32 and not output_bnsd)
        torch._check(not rope_fused and not norm_bf16_gain and k_cache_mode is None)
        torch._check(rotary_dim is not None and tuple(rotary_dim) == (96,))
        torch._check(rope_cos.ndim == 2 and rope_cos.dtype == torch.float32)
        torch._check(rope_cos.shape[-1] == 48)
        torch._check(norm_query_weight is not None and norm_key_weight is not None)
        torch._check(norm_query_weight.ndim == norm_key_weight.ndim)
        torch._check(norm_query_weight.ndim == 1 or weight_indices is not None)
        for index in (token_indices, weight_indices):
            if index is not None:
                torch._check(index.ndim == 1 and index.dtype in (torch.int32, torch.int64))
                torch._check(index.device == qkv.device and index.is_contiguous())
                torch._check(index.shape[0] == qkv.shape[0])
    if k_cache_mode is not None:
        torch._check(k_cache_mode in (0, 1, 2), lambda: "k_cache_mode must be 0, 1 or 2")
        torch._check(sh3d and norm_bf16_gain and rope_type == 1 and not output_bnsd)
        torch._check(qkv.shape[-1] == 128)
        torch._check(rotary_dim is not None and tuple(rotary_dim) in ((32,), (32, 48, 48)))
        torch._check(rope_cos.ndim == 2 and rope_cos.dtype == torch.float32)
        torch._check(rope_cos.shape[-1] == sum(rotary_dim) // 2)
    packed_fp32_weights = False
    if head_counts is None:
        torch._check(qkv.ndim in (4, 5), lambda: "head_counts=None requires SH3D or BHS3D")
        torch._check(qkv.shape[-2] == 3, lambda: "interleaved QKV requires a component dimension of 3")
        torch._check(qkv.is_contiguous(), lambda: "qkv must be contiguous")
        # Only the fake operator needs this shape-only view to share packed validation and output inference.
        heads = qkv.shape[1]
        head_counts = [heads, heads, heads]
        prefix = (qkv.shape[0],) if qkv.ndim == 4 else (qkv.shape[0], qkv.shape[2])
        qkv = qkv.view(*prefix, heads * 3, qkv.shape[-1])
    else:
        torch._check(qkv.ndim in (3, 4), lambda: "qkv must be SND or BSND")
        if not indexed and norm_query_weight is not None and norm_query_weight.dtype == torch.float32:
            torch._check(
                qkv.dtype == torch.bfloat16 and rope_cos.dtype == torch.float32,
                lambda: "FP32 norm weights require BF16 qkv and FP32 rope_cos/rope_sin",
            )
            torch._check(
                norm_type == 3 and norm_out_fp32 and not norm_bf16_gain,
                lambda: "FP32 norm weights require norm_type=3, norm_out_fp32=True and norm_bf16_gain=False",
            )
            torch._check(qkv.shape[-1] == 128, lambda: "FP32 norm weights require head_dim=128")
            packed_fp32_weights = True
    if norm_bf16_gain:
        torch._check(
            qkv.dtype == torch.bfloat16 and norm_type == 3,
            lambda: "norm_bf16_gain requires BF16 and norm_type=3",
        )
    dim = qkv.shape[-1]
    rotary_width = dim
    if rotary_dim is not None:
        torch._check(1 <= len(rotary_dim) <= 64, lambda: "rotary_dim must contain 1 to 64 widths")
        rotary_width = 0
        for width in rotary_dim:
            torch._check((width > 0) & (width % 2 == 0), lambda: "rotary_dim widths must be positive even integers")
            torch._check(width <= dim - rotary_width, lambda: "sum of rotary_dim exceeds head_dim")
            rotary_width += width
        if rope_type == 1 and len(rotary_dim) > 1:
            torch._check(dim == 128, lambda: "grouped Half requires head_dim=128")
        torch._check(
            ((dim == 128) & (rotary_width % 32 == 0)) | ((dim == 64) & (rotary_width == 48)),
            lambda: "rotary_dim must total 32, 64, 96 or 128 for head_dim=128, or 48 for head_dim=64",
        )
        torch._check(rope_cos.ndim in (2, 3, 4), lambda: "RoPE cache must have rank 2, 3 or 4")
        torch._check(
            (rope_cos.shape[-1] == rotary_width) | (rope_cos.shape[-1] == rotary_width // 2),
            lambda: "RoPE cache last dimension must equal the rotated width or half of it",
        )
    outputs = _eagle_split_norm_rope_concat_meta(
        qkv,
        norm_query_weight,
        norm_key_weight,
        rope_cos,
        rope_sin,
        head_counts,
        norm_type,
        rope_type,
        rotary_width,
        eps,
        output_bnsd,
        allow_fp32_phase=True,
        allow_empty_seq=sh3d,
        indexed=indexed,
        packed_fp32_weights=packed_fp32_weights,
    )
    cache = outputs[1].new_empty(outputs[1].shape) if k_cache_mode else None
    return (*outputs, cache)


# A V1-only plugin must still be able to import the existing operators.
if register_ops.check_mindie_operator_exists("eagle_split_norm_rope_concat_v2"):
    register_ops.register_mindie_fake_op("eagle_split_norm_rope_concat_v2")(eagle_split_norm_rope_concat_v2_fake)


@register_ops.register_mindie_fake_op("eagle_split_norm_rope_concat")
def eagle_split_norm_rope_concat_fake(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: List[int],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[int] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    num_head_partitions: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _eagle_split_norm_rope_concat_meta(
        qkv,
        norm_query_weight,
        norm_key_weight,
        rope_cos,
        rope_sin,
        head_counts,
        norm_type,
        rope_type,
        rotary_dim,
        eps,
        output_bnsd,
        allow_fp32_phase=False,
        num_head_partitions=num_head_partitions,
    )


def _eagle_split_norm_rope_concat_meta(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: List[int],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[int],
    eps: float,
    output_bnsd: bool,
    *,
    allow_fp32_phase: bool,
    num_head_partitions: int = 1,
    allow_empty_seq: bool = False,
    indexed: bool = False,
    packed_fp32_weights: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(qkv.ndim in (3, 4), lambda: "qkv must be SND or BSND")
    torch._check(qkv.dtype in (torch.float16, torch.bfloat16), lambda: "qkv must be FP16/BF16")
    torch._check(len(head_counts) == 3, lambda: "head_counts must contain exactly three integers [Hq,Hk,Hv]")
    batch = qkv.shape[0] if qkv.ndim == 4 else 1
    sequence, total_heads, dim = qkv.shape[-3:]
    for heads in head_counts:
        torch._check(heads > 0, lambda: "each head count must be in [1,Htotal]")
        torch._check(heads <= total_heads, lambda: "each head count must be in [1,Htotal]")
    torch._check(sum(head_counts) == total_heads, lambda: "head counts must sum to Htotal")
    from ..utils.get_platform import is_a5_device

    is950 = is_a5_device()
    torch._check(num_head_partitions > 0, lambda: "num_head_partitions must be positive")
    if num_head_partitions > 1:
        torch._check(is950, lambda: "Grouped output requires Ascend950")
        torch._check(not output_bnsd, lambda: "Grouped output requires output_bnsd=False")
        torch._check(batch == 1, lambda: "Grouped output requires batch one")
        for heads in head_counts:
            torch._check(
                heads % num_head_partitions == 0, lambda: "Each head count must be divisible by num_head_partitions"
            )
    if is950:
        for heads in head_counts:
            torch._check(heads <= 128, lambda: "Ascend950 requires each Q/K/V head count in [1,128]")
    else:
        torch._check(head_counts[1] == head_counts[2], lambda: "require Hk=Hv and Hq divisible by Hk")
        torch._check(head_counts[0] % head_counts[1] == 0, lambda: "require Hk=Hv and Hq divisible by Hk")
    rotary_dim = dim if rotary_dim is None else rotary_dim
    short_head = (dim == 64) & (rotary_dim == 48)
    torch._check((dim == 128) | short_head, lambda: "head_dim must be 128; other dimensions are not supported")
    torch._check(rotary_dim >= 32)
    torch._check((rotary_dim % 32 == 0) | short_head)
    torch._check(rotary_dim <= dim)
    torch._check(rope_type in (0, 1), lambda: "rope_type must be 0 (interleave) or 1 (half)")
    torch._check(norm_type in (2, 3), lambda: "norm_type must be 2 (RMS_NORM) or 3 (RMS_NORM_AFFINE)")
    try:
        float_eps = struct.unpack("f", struct.pack("f", eps))[0]
    except OverflowError:
        float_eps = math.inf
    torch._check(
        math.isfinite(float_eps) and float_eps > 0,
        lambda: "eps must be finite and positive after conversion to float32",
    )
    torch._check(rope_cos.dtype == rope_sin.dtype, lambda: "rope_cos and rope_sin must have identical dtypes")
    torch._check(
        rope_cos.dtype == qkv.dtype
        or (allow_fp32_phase and qkv.dtype == torch.bfloat16 and rope_cos.dtype == torch.float32),
        lambda: "unsupported RoPE phase dtype for qkv",
    )
    for tensor in (qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin):
        if tensor is None:
            continue
        torch._check(tensor.device == qkv.device)
        torch._check(tensor.is_contiguous())
        torch._check((tensor.numel() > 0) | (allow_empty_seq & (sequence == 0)))
        torch._check(tensor.numel() <= 2147483647)
    weight_dtype = torch.float32 if indexed or packed_fp32_weights else qkv.dtype
    for weight in (norm_query_weight, norm_key_weight):
        torch._check(norm_type != 3 or weight is not None, lambda: "weights are required for norm_type=3")
        if weight is not None:
            torch._check(
                weight.dtype == weight_dtype,
                lambda: f"norm_query_weight and norm_key_weight must both be {weight_dtype}",
            )
            if indexed and weight.ndim == 2:
                torch._check(weight.shape[0] == 3)
            else:
                torch._check(weight.ndim == 1)
            torch._check(weight.shape[-1] == dim)
    torch._check(rope_cos.ndim in (2, 3, 4))
    torch._check(rope_sin.ndim == rope_cos.ndim)
    for cos_size, sin_size in zip(rope_cos.shape, rope_sin.shape):
        torch._check(cos_size == sin_size)
    torch._check((rope_cos.shape[-1] == rotary_dim) | (rope_cos.shape[-1] == rotary_dim // 2))
    torch._check(rope_cos.shape[1 if rope_cos.ndim == 4 else -2] == sequence)
    if rope_cos.ndim > 2:
        torch._check((rope_cos.shape[0] == 1) | (rope_cos.shape[0] == batch))
    if rope_cos.ndim == 4:
        torch._check(rope_cos.shape[2] == 1)
    outputs = []
    for heads in head_counts:
        if num_head_partitions > 1:
            shape = (num_head_partitions, sequence, heads // num_head_partitions, dim)
        elif output_bnsd:
            shape = (batch, heads, sequence, dim)
        elif qkv.ndim == 4:
            shape = (batch, sequence, heads, dim)
        else:
            shape = (sequence, heads, dim)
        outputs.append(qkv.new_empty(shape))
    return tuple(outputs)


def eagle_split_norm_rope_concat_mx_quant(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: List[int],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[int] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    is_q_quant: bool = False,
    is_k_quant: bool = False,
    is_v_quant: bool = False,
    dst_type: str = "mxfp4",
):
    return torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        qkv,
        norm_query_weight,
        norm_key_weight,
        rope_cos,
        rope_sin,
        head_counts,
        norm_type,
        rope_type,
        rotary_dim,
        eps,
        output_bnsd,
        norm_out_fp32=norm_out_fp32,
        is_q_quant=is_q_quant,
        is_k_quant=is_k_quant,
        is_v_quant=is_v_quant,
        dst_type=dst_type,
    )


@register_ops.register_mindie_fake_op("eagle_split_norm_rope_concat_mx_quant")
def eagle_split_norm_rope_concat_mx_quant_fake(
    qkv: torch.Tensor,
    norm_query_weight: Optional[torch.Tensor],
    norm_key_weight: Optional[torch.Tensor],
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    head_counts: List[int],
    norm_type: int,
    rope_type: int,
    rotary_dim: Optional[int] = None,
    eps: float = 1e-5,
    output_bnsd: bool = True,
    *,
    norm_out_fp32: bool = False,
    is_q_quant: bool = False,
    is_k_quant: bool = False,
    is_v_quant: bool = False,
    dst_type: str = "mxfp4",
):
    torch._check(qkv.dtype == torch.bfloat16, lambda: "quantization requires BF16")
    torch._check(dst_type in ("mxfp4", "mxfp8"), lambda: "dst_type must be mxfp4 or mxfp8")
    outputs = list(
        eagle_split_norm_rope_concat_fake(
            qkv,
            norm_query_weight,
            norm_key_weight,
            rope_cos,
            rope_sin,
            head_counts,
            norm_type,
            rope_type,
            rotary_dim,
            eps,
            output_bnsd,
            norm_out_fp32=norm_out_fp32,
        )
    )
    scales = [None, None, None]
    for i, enabled in enumerate((is_q_quant, is_k_quant, is_v_quant)):
        if enabled:
            *prefix, dim = outputs[i].shape
            fp4 = dst_type == "mxfp4"
            outputs[i] = qkv.new_empty(
                (*prefix, dim // 2 if fp4 else dim), dtype=torch.uint8 if fp4 else torch.float8_e4m3fn
            )
            if i == 2:
                seq_axis = -1 if output_bnsd else -2
                prefix[seq_axis] = (prefix[seq_axis] + 63) // 64
            scales[i] = qkv.new_empty((*prefix, dim if i == 2 else dim // 64, 2), dtype=torch.uint8)
    return (*outputs, *scales)


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: str = "BSND",
    rotary_mode: str = "half",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embedding to query and key in place on NPU.

    Delegates to Pytorch Adapter (PTA) `torch_npu.npu_apply_rotary_pos_emb` without a CPU
    fallback or a `fused=False` path. The wrapper explicitly forwards `layout`, preserving
    its `BSND` default instead of PTA's `BSH` default. Supported layouts, modes, dtypes and
    head dimensions also depend on the NPU model and the installed torch_npu/CANN versions;
    accepting a layout or mode here does not guarantee support on every device.

    Warning:
        Both query and key are overwritten. Clone them before this call if their unrotated
        values are needed later. Unlike `rotary_position_embedding`, which processes one
        tensor and returns a new result, this API processes both query and key in place.

    Args:
        query (torch.Tensor): NPU query tensor. Updated in place.
        key (torch.Tensor): NPU key tensor. Updated in place.
        cos (torch.Tensor): NPU cosine cache with a backend-supported broadcast shape.
        sin (torch.Tensor): NPU sine cache with the same shape and dtype as cos.
        layout (str): Input layout, one of `BSND`, `SBND`, `BNSD` or `TND`. Defaults to `BSND`.
        rotary_mode (str): One of `half`, `interleave` or `quarter`. Defaults to `half`.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The rotated query and key, sharing storage with
        the corresponding input tensors, not independent copies.

    Raises:
        ParametersInvalid: If `layout` or `rotary_mode` is unsupported.
        RuntimeError: If the installed torch_npu does not provide `npu_apply_rotary_pos_emb`.
    """
    if layout not in APPLY_ROTARY_POS_EMB_LAYOUTS:
        raise ParametersInvalid(
            f"apply_rotary_pos_emb: layout must be one of {APPLY_ROTARY_POS_EMB_LAYOUTS}, but got {layout}."
        )
    if rotary_mode not in APPLY_ROTARY_POS_EMB_ROTARY_MODES:
        raise ParametersInvalid(
            f"apply_rotary_pos_emb: rotary_mode must be one of {APPLY_ROTARY_POS_EMB_ROTARY_MODES}, "
            f"but got {rotary_mode}."
        )
    if not hasattr(torch_npu, "npu_apply_rotary_pos_emb"):
        raise RuntimeError(
            "apply_rotary_pos_emb requires torch_npu.npu_apply_rotary_pos_emb, which is missing in the "
            "installed torch_npu version. Please upgrade torch_npu to a version that provides this API."
        )
    return torch_npu.npu_apply_rotary_pos_emb(query, key, cos, sin, layout=layout, rotary_mode=rotary_mode)


def frequency_regulator(freq: int) -> torch.Tensor:
    if isinstance(freq, bool) or not isinstance(freq, int):
        raise ParametersInvalid(f"freq must be an int, but got {type(freq).__name__}")
    if freq < 0 or freq > FREQUENCY_REGULATOR_MAX_FREQ:
        raise ParametersInvalid(f"freq must be in range [0, {FREQUENCY_REGULATOR_MAX_FREQ}], but got {freq}")
    return getattr(torch.ops.mindiesd, "frequency_regulator")(freq)


@register_ops.register_mindie_fake_op("frequency_regulator")
def frequency_regulator_fake(freq: int) -> torch.Tensor:
    return torch.empty((1,), device="meta", dtype=torch.int64)


def laser_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: torch.Tensor | None = None,
    alibi_mask: torch.Tensor | None = None,
    drop_mask: torch.Tensor | None = None,
    scale_value: float | torch.Tensor = 1.0,
    head_num: int = 2,
    input_layout: str = "BNSD",
    keep_prob: float = 1.0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 1,
    is_high_precision: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return getattr(torch.ops.mindiesd, "la")(
        query=query,
        key=key,
        value=value,
        atten_mask=atten_mask,
        alibi_mask=alibi_mask,
        drop_mask=drop_mask,
        scale_value=scale_value,
        head_num=head_num,
        input_layout=input_layout,
        keep_prob=keep_prob,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        is_highPrecision=is_high_precision,
    )


@register_ops.register_mindie_fake_op("la")
def attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: torch.Tensor = None,
    alibi_mask: torch.Tensor = None,
    drop_mask: torch.Tensor = None,
    scale_value: float = 1.0,
    head_num: int = 2,
    input_layout: str = "BNSD",
    keep_prob: float = 1.0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 1,
    is_high_precision: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    softmax_log_max_sum = torch.empty(
        [query.shape[0], query.shape[1], query.shape[2]], device=query.device, dtype=torch.float32
    )
    output_dtype = torch.bfloat16 if query.dtype == torch.bfloat16 else torch.float32
    output = torch.empty_like(query, dtype=output_dtype)
    return softmax_log_max_sum, output


def laser_attention_preprocess(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int = 256,
    q_dtype: torch.dtype | None = None,
    k_dtype: torch.dtype | None = None,
    v_dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    native = getattr(torch.ops.mindiesd, "la_preprocess")
    if q_dtype is None and k_dtype is None and v_dtype is None:
        return native(query, key, value, align_len)
    return native(query, key, value, align_len, q_dtype, k_dtype, v_dtype)


@register_ops.register_mindie_fake_op("la_preprocess")
def attention_preprocess_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int = 256,
    q_dtype: torch.dtype | None = None,
    k_dtype: torch.dtype | None = None,
    v_dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Meta dispatch omits arguments equal to the schema default, so align_len keeps that default.
    if align_len <= 0:
        raise ValueError("align_len must be positive")
    if any(t.dim() != 4 for t in (query, key, value)):
        raise ValueError("la_preprocess requires 4D BSND inputs")
    if key.shape[0] != query.shape[0] or value.shape[0] != query.shape[0]:
        raise ValueError("batch_size of query/key/value must match")
    if key.shape[2] != query.shape[2] or value.shape[2] != query.shape[2]:
        raise ValueError("head_num of query/key/value must match")
    if key.shape[3] != query.shape[3] or value.shape[3] != query.shape[3]:
        raise ValueError("head_dim of query/key/value must match")
    if query.shape[3] not in (128, 256):
        raise ValueError("la_preprocess head_dim must be 128 or 256")
    if query.dtype not in (torch.float16, torch.bfloat16) or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ParametersInvalid("la_preprocess requires matching FP16 or BF16 inputs")

    qk_dtype = q_dtype or torch.float16
    if (
        qk_dtype != (k_dtype or torch.float16)
        or (v_dtype or torch.float16) != torch.float16
        or qk_dtype not in (torch.float16, query.dtype)
    ):
        raise ParametersInvalid("la_preprocess only supports FP16 outputs or retaining both Q and K dtypes")

    def padded(tensor, dtype):
        batch, length, heads, dim = tensor.shape
        padded_length = (length + align_len - 1) // align_len * align_len
        return tensor.new_empty((batch, heads, padded_length, dim), dtype=dtype)

    return padded(query, qk_dtype), padded(key, qk_dtype), padded(value, torch.float16)


def rain_fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    select_idx: torch.Tensor,
    select_num_idx: torch.Tensor,
    blockshape: List[int],
    attn_mask: Optional[torch.Tensor] = None,
    actual_seq_qlen: Optional[List[int]] = None,
    actual_seq_kvlen: Optional[List[int]] = None,
    block_table: Optional[torch.Tensor] = None,
    q_input_layout: str = "TND",
    kv_input_layout: str = "TND",
    head_num: int = 1,
    mask_type: int = 0,
    scale: float = 1.0,
    inner_precise: int = 1,
    block_size: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return getattr(torch.ops.mindiesd, "rainfusionattention")(
        query=query,
        key=key,
        value=value,
        select_idx=select_idx,
        select_num_idx=select_num_idx,
        blockshape=blockshape,
        attn_mask=attn_mask,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen,
        block_table=block_table,
        q_input_layout=q_input_layout,
        kv_input_layout=kv_input_layout,
        head_num=head_num,
        mask_type=mask_type,
        scale=scale,
        inner_precise=inner_precise,
        block_size=block_size,
    )


@register_ops.register_mindie_fake_op("rainfusionattention")
def rain_fusion_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    select_idx: torch.Tensor,
    select_num_idx: torch.Tensor,
    blockshape: List[int],
    attn_mask: Optional[torch.Tensor] = None,
    actual_seq_qlen: Optional[List[int]] = None,
    actual_seq_kvlen: Optional[List[int]] = None,
    block_table: Optional[torch.Tensor] = None,
    q_input_layout: str = "TND",
    kv_input_layout: str = "TND",
    head_num: int = 1,
    mask_type: int = 0,
    scale: float = 1.0,
    inner_precise: int = 1,
    block_size: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    softmax_lse = torch.empty([query.shape[0], query.shape[1], query.shape[2]], device=query.device, dtype=query.dtype)
    output = torch.empty_like(query)
    return output, softmax_lse


def sparse_block_estimate(
    query: torch.Tensor,
    key: torch.Tensor,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    input_layout: str = "BNSD",
    stride: int = 8,
    sparse_size: int = 128,
    num_heads: int = 1,
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    threshold: float = 1.0,
    causal: bool = False,
    keep_sink: bool = True,
    keep_recent: bool = True,
    row_sparse: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return getattr(torch.ops.mindiesd, "sparse_block_estimate")(
        query=query,
        key=key,
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        input_layout=input_layout,
        stride=stride,
        sparse_size=sparse_size,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        threshold=threshold,
        causal=causal,
        keep_sink=keep_sink,
        keep_recent=keep_recent,
        row_sparse=row_sparse,
    )


@register_ops.register_mindie_fake_op("sparse_block_estimate")
def sparse_block_estimate_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    input_layout: str = "BNSD",
    stride: int = 8,
    sparse_size: int = 128,
    num_heads: int = 1,
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    threshold: float = 1.0,
    causal: bool = False,
    keep_sink: bool = True,
    keep_recent: bool = True,
    row_sparse: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, nq, s, d = 0, 0, 0, 0
    if input_layout == "BNSD":
        b, nq, s, d = query.shape
    elif input_layout == "BSND":
        b, s, nq, d = query.shape
    elif input_layout == "BSH":
        b, s = query.shape[0], query.shape[1]
        nq = num_heads
    else:
        raise ParametersInvalid(f"The input_layout only supports 'BNSD', 'BSND', 'BSH', but got {input_layout}")
    seqlen_sparse = int((s + sparse_size - 1) / sparse_size)
    seqlen_sparse_align32 = (seqlen_sparse + 31) / 32 * 32
    sparse_mask_shape = (b, nq, seqlen_sparse, seqlen_sparse_align32)
    sparse_count_table_shape = (b, nq, seqlen_sparse)

    sparse_mask = torch.empty(sparse_mask_shape, device=query.device, dtype=torch.int8)
    sparse_count_table = torch.empty(sparse_count_table_shape, device=query.device, dtype=torch.int32)
    return sparse_mask, sparse_count_table


def ada_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_mask: torch.Tensor,
    sparse_count_table: torch.Tensor,
    input_layout: str = "BNSD",
    sparse_size: int = 128,
    num_heads: int = 1,
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    causal: bool = False,
    inner_precise: int = 1,
    pre_tokens: int = 214748647,
    next_tokens: int = 214748647,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
) -> torch.Tensor:
    return getattr(torch.ops.mindiesd, "ada_block_sparse_attention")(
        query=query,
        key=key,
        value=value,
        sparse_mask=sparse_mask,
        sparse_count_table=sparse_count_table,
        input_layout=input_layout,
        sparse_size=sparse_size,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        causal=causal,
        inner_precise=inner_precise,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        actual_seq_lengths=actual_seq_lengths,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
    )


@register_ops.register_mindie_fake_op("ada_block_sparse_attention")
def ada_block_sparse_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_mask: torch.Tensor,
    sparse_count_table: torch.Tensor,
    input_layout: str = "BNSD",
    sparse_size: int = 128,
    num_heads: int = 1,
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    causal: bool = False,
    inner_precise: int = 1,
    pre_tokens: int = 214748647,
    next_tokens: int = 214748647,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty_like(query)
    return output


def block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 4,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
    q_dequant_scale: Optional[torch.Tensor] = None,
    k_dequant_scale: Optional[torch.Tensor] = None,
    v_dequant_scale: Optional[torch.Tensor] = None,
    quant_mode: int = -1,
    dst_type_max: float = 0.0,
    q_dtype: Optional[int] = None,
    k_dtype: Optional[int] = None,
    v_dtype: Optional[int] = None,
    q_scale_dtype: Optional[int] = None,
    k_scale_dtype: Optional[int] = None,
    v_scale_dtype: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if block_shape is None:
        block_shape = [128, 128]
    kwargs = dict(
        query=query,
        key=key,
        value=value,
        block_sparse_mask=block_sparse_mask,
        block_shape=block_shape,
        q_input_layout=q_input_layout,
        kv_input_layout=kv_input_layout,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        inner_precise=inner_precise,
        softmax_lse_flag=softmax_lse_flag,
    )
    if actual_seq_lengths is not None:
        kwargs["actual_seq_lengths"] = actual_seq_lengths
    if actual_seq_lengths_kv is not None:
        kwargs["actual_seq_lengths_kv"] = actual_seq_lengths_kv
    if q_dequant_scale is not None:
        kwargs["q_dequant_scale"] = q_dequant_scale
        kwargs["k_dequant_scale"] = k_dequant_scale
        kwargs["v_dequant_scale"] = v_dequant_scale
    if quant_mode != -1:
        kwargs["quant_mode"] = quant_mode
    if dst_type_max != 0.0:
        kwargs["dst_type_max"] = dst_type_max
    for name, dtype in (
        ("q_dtype", q_dtype),
        ("k_dtype", k_dtype),
        ("v_dtype", v_dtype),
        ("q_scale_dtype", q_scale_dtype),
        ("k_scale_dtype", k_scale_dtype),
        ("v_scale_dtype", v_scale_dtype),
    ):
        if dtype is not None:
            kwargs[name] = dtype
    return getattr(torch.ops.mindiesd, "block_sparse_attention")(**kwargs)


@register_ops.register_mindie_fake_op("block_sparse_attention")
def block_sparse_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 4,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
    q_dequant_scale: Optional[torch.Tensor] = None,
    k_dequant_scale: Optional[torch.Tensor] = None,
    v_dequant_scale: Optional[torch.Tensor] = None,
    quant_mode: int = -1,
    dst_type_max: float = 0.0,
    q_dtype: Optional[int] = None,
    k_dtype: Optional[int] = None,
    v_dtype: Optional[int] = None,
    q_scale_dtype: Optional[int] = None,
    k_scale_dtype: Optional[int] = None,
    v_scale_dtype: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # FP8/MXFP4 path: output is BF16; BF16/FP16 path: output matches input dtype.
    # MXFP4 query packs 2 elements/byte, so the output head-dim doubles back.
    out_dtype = torch.bfloat16 if q_dequant_scale is not None else query.dtype
    out_shape = list(query.shape)
    if quant_mode >= 2:
        out_shape[-1] *= 2
    attention_out = torch.empty(out_shape, device=query.device, dtype=out_dtype)
    # softmax_lse shape: TND -> [T, N, 1], BNSD -> [B, N, S, 1]
    if q_input_layout == "TND":
        lse_shape = [query.shape[0], query.shape[1], 1]
    else:
        lse_shape = [query.shape[0], query.shape[1], query.shape[2], 1]
    softmax_lse = torch.empty(lse_shape, device=query.device, dtype=torch.float32)
    return attention_out, softmax_lse


def eagle_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 0,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if block_shape is None:
        block_shape = [128, 128]
    kwargs = dict(
        query=query,
        key=key,
        value=value,
        block_sparse_mask=block_sparse_mask,
        block_shape=block_shape,
        q_input_layout=q_input_layout,
        kv_input_layout=kv_input_layout,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        inner_precise=inner_precise,
        softmax_lse_flag=softmax_lse_flag,
    )
    if actual_seq_lengths is not None:
        kwargs["actual_seq_lengths"] = actual_seq_lengths
    if actual_seq_lengths_kv is not None:
        kwargs["actual_seq_lengths_kv"] = actual_seq_lengths_kv
    return getattr(torch.ops.mindiesd, "eagle_block_sparse_attention")(**kwargs)


@register_ops.register_mindie_fake_op("eagle_block_sparse_attention")
def eagle_block_sparse_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 0,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    attention_out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    if q_input_layout == "TND":
        lse_shape = [query.shape[0], query.shape[1], 1]
    else:
        lse_shape = [query.shape[0], query.shape[1], query.shape[2], 1]
    softmax_lse = torch.empty(lse_shape, device=query.device, dtype=torch.float32)
    return attention_out, softmax_lse


def eagle_quant_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 4,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    value_scale: Optional[torch.Tensor] = None,
    query_dtype: Optional[torch.dtype] = None,
    key_dtype: Optional[torch.dtype] = None,
    value_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = None,
    *,
    query_dtype_scale: Optional[torch.Tensor] = None,
    key_dtype_scale: Optional[torch.Tensor] = None,
    value_dtype_scale: Optional[torch.Tensor] = None,
    block_eff_rows: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if block_shape is None:
        block_shape = [128, 128]
    kwargs = dict(
        query=query,
        key=key,
        value=value,
        block_sparse_mask=block_sparse_mask,
        block_shape=block_shape,
        q_input_layout=q_input_layout,
        kv_input_layout=kv_input_layout,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        inner_precise=inner_precise,
        softmax_lse_flag=softmax_lse_flag,
        query_scale=query_scale,
        key_scale=key_scale,
        value_scale=value_scale,
        query_dtype_scale=query_dtype_scale,
        key_dtype_scale=key_dtype_scale,
        value_dtype_scale=value_dtype_scale,
    )
    if actual_seq_lengths is not None:
        kwargs["actual_seq_lengths"] = actual_seq_lengths
    if actual_seq_lengths_kv is not None:
        kwargs["actual_seq_lengths_kv"] = actual_seq_lengths_kv
    if query_dtype is not None:
        kwargs["query_dtype"] = query_dtype
    if key_dtype is not None:
        kwargs["key_dtype"] = key_dtype
    if value_dtype is not None:
        kwargs["value_dtype"] = value_dtype
    if output_dtype is not None:
        kwargs["output_dtype"] = output_dtype
    if block_eff_rows is not None:
        kwargs["block_eff_rows"] = block_eff_rows
    if learnable_sink is not None:
        kwargs["learnable_sink"] = learnable_sink
    return getattr(torch.ops.mindiesd, "eagle_quant_block_sparse_attention")(**kwargs)


@register_ops.register_mindie_fake_op("eagle_quant_block_sparse_attention")
def eagle_quant_block_sparse_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_sparse_mask: Optional[torch.Tensor] = None,
    block_shape: List[int] = None,
    q_input_layout: str = "BNSD",
    kv_input_layout: str = "BNSD",
    num_key_value_heads: int = 1,
    scale_value: float = 1.0,
    inner_precise: int = 4,
    actual_seq_lengths: Optional[List[int]] = None,
    actual_seq_lengths_kv: Optional[List[int]] = None,
    softmax_lse_flag: int = 0,
    query_scale: Optional[torch.Tensor] = None,
    key_scale: Optional[torch.Tensor] = None,
    value_scale: Optional[torch.Tensor] = None,
    query_dtype: Optional[torch.dtype] = None,
    key_dtype: Optional[torch.dtype] = None,
    value_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = None,
    query_dtype_scale: Optional[torch.Tensor] = None,
    key_dtype_scale: Optional[torch.Tensor] = None,
    value_dtype_scale: Optional[torch.Tensor] = None,
    block_eff_rows: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if softmax_lse_flag not in (0, 1):
        raise RuntimeError("eagle_quant_block_sparse_attention: softmax_lse_flag must be 0 or 1")
    if query.dtype == torch.float8_e4m3fn:
        if key.dtype != torch.float8_e4m3fn or value.dtype not in (torch.float8_e4m3fn, torch.int8):
            raise RuntimeError("MXFP8 requires FP8 E4M3 Q/K and FP8 E4M3 V (or V bytes in int8)")
        if q_input_layout not in ("BNSD", "TND") or kv_input_layout != q_input_layout:
            raise RuntimeError("MXFP8 requires matching BNSD or TND layouts")
        rank = 4 if q_input_layout == "BNSD" else 3
        if query.ndim != rank or key.ndim != rank or value.ndim != rank:
            raise RuntimeError("Q/K/V ranks must match input layout")
        if key.shape[1] != num_key_value_heads or value.shape[1] != num_key_value_heads:
            raise RuntimeError("MXFP8 K/V head counts must both match num_key_value_heads")
        if num_key_value_heads <= 0 or query.shape[1] == 0 or query.shape[1] % num_key_value_heads != 0:
            raise RuntimeError("MXFP8 Q heads must be a positive multiple of KV heads")
        token_axis = 2 if rank == 4 else 0
        if key.shape[token_axis] != value.shape[token_axis]:
            raise RuntimeError("MXFP8 K/V token counts must match")
        if query.shape[-1] not in (64, 128) or key.shape[-1] != query.shape[-1]:
            raise RuntimeError("MXFP8 Q/K head dimension must be 64 or 128")
        if value.shape[-1] != query.shape[-1]:
            raise RuntimeError("MXFP8 V head dimension must match Q/K")
        for tensor, scale in ((query, query_scale), (key, key_scale)):
            expected = (*tensor.shape[:-1], tensor.shape[-1] // 64, 2)
            if scale is None or scale.dtype != torch.uint8 or tuple(scale.shape) != expected:
                raise RuntimeError("MXFP8 Q/K scale must be uint8 E8M0 bytes with shape input.shape[:-1]+[D/64,2]")
        if rank == 3 and (actual_seq_lengths is None or actual_seq_lengths_kv is None):
            raise RuntimeError("TND requires actual sequence lengths")
        if rank == 4:
            expected_v_scale = (value.shape[0], value.shape[1], (value.shape[2] + 63) // 64, value.shape[3], 2)
        else:
            groups = sum((length + 63) // 64 for length in actual_seq_lengths_kv)
            expected_v_scale = (groups, value.shape[1], value.shape[2], 2)
        if value_scale is None or value_scale.dtype != torch.uint8 or tuple(value_scale.shape) != expected_v_scale:
            raise RuntimeError("MXFP8 V scale must use uint8 E8M0 pairs along the KV sequence")
        if inner_precise != 4:
            raise RuntimeError("MXFP8 fixed P scale requires inner_precise=4.")
        if output_dtype not in (None, torch.float16, torch.bfloat16):
            raise RuntimeError("MXFP8 output must be float16 or bfloat16")
    if block_eff_rows is not None:
        if query.dtype != torch.float8_e4m3fn or block_eff_rows.dtype != torch.int32:
            raise RuntimeError("block_eff_rows requires MXFP8 Q/K and INT32 prefix lengths")
        x, y = [128, 128] if block_shape is None else block_shape
        if x <= 0 or y <= 0 or y % 128:
            raise RuntimeError("block_shape must be positive and the KV block width a multiple of 128")
        if q_input_layout == "BNSD":
            batch, heads, sq, _ = query.shape
            skv = key.shape[2]
        else:
            batch, heads = len(actual_seq_lengths), query.shape[1]
            sq, skv = max(actual_seq_lengths, default=0), max(actual_seq_lengths_kv, default=0)
        nx, ny = (sq + x - 1) // x, (skv + y - 1) // y
        if block_sparse_mask is None or tuple(block_sparse_mask.shape) != (batch, heads, nx, ny):
            raise RuntimeError("block_sparse_mask must cover the Q and KV block grid")
        if (
            block_eff_rows.ndim != 4
            or block_eff_rows.shape[:2] != (batch, heads)
            or block_eff_rows.shape[2] < max(nx, ny)
            or block_eff_rows.shape[3] != 2
        ):
            raise RuntimeError("Expected block_eff_rows[B,qHeads,maxBlockNum,2] covering both axes")
    if query.dtype == torch.int8 and key.dtype == torch.int8:
        if inner_precise not in (4, 6):
            raise RuntimeError("INT8 Q/K requires inner_precise=4 or 6.")
    elif inner_precise in (6, 7):
        raise RuntimeError("inner_precise=6 requires INT8 Q/K; 7 is unsupported.")
    is_mxfp4 = query_dtype is not None and query_dtype == getattr(torch_npu, "float4_e2m1fn_x2", None)
    if is_mxfp4:
        if q_input_layout != "BNSD" or kv_input_layout != "BNSD":
            raise RuntimeError("MXFP4 only supports BNSD for Q and KV")
        if any(tensor.ndim != 4 for tensor in (query, key, value)):
            raise RuntimeError("MXFP4 BNSD requires rank-4 Q/K/V")
        # Each byte stores two E2M1 elements.
        if any(tensor.shape[-1] * 2 != 128 for tensor in (query, key, value)):
            raise RuntimeError("MXFP4 requires Q/K/V headDim 128")
        if block_shape is not None and tuple(block_shape) != (128, 128):
            raise RuntimeError("MXFP4 requires block_shape [128, 128]")
    out_shape = (*query.shape[:-1], query.shape[-1] * 2) if is_mxfp4 else query.shape
    if output_dtype is not None:
        out_dtype = output_dtype
    elif (query_dtype_scale if is_mxfp4 else query_scale) is not None:
        out_dtype = torch.bfloat16
    else:
        out_dtype = query.dtype
    if learnable_sink is not None:
        if (
            q_input_layout != "BNSD"
            or kv_input_layout != "BNSD"
            or any(t.ndim != 4 or t.shape[-1] != 128 for t in (query, key, value))
        ):
            raise RuntimeError("learnable_sink requires BNSD Q/K/V with head dimension 128.")
        if query.dtype != torch.int8 or key.dtype != torch.int8 or value.dtype not in (torch.int8, torch.float8_e4m3fn):
            raise RuntimeError("learnable_sink requires INT8 Q/K and FP8 E4M3 V (or V bytes in int8).")
        if out_dtype != torch.bfloat16 or inner_precise != 4 or softmax_lse_flag != 0:
            raise RuntimeError("learnable_sink requires BF16 output, inner_precise=4 and LSE off.")
        if (
            learnable_sink.device != query.device
            or learnable_sink.dtype != torch.float32
            or learnable_sink.shape != (query.shape[1],)
        ):
            raise RuntimeError("learnable_sink must be float32 [query_heads] on the query device.")
    attention_out = torch.empty(out_shape, device=query.device, dtype=out_dtype)
    # softmax_lse shape: TND -> [T, N, 1], BNSD -> [B, N, S, 1]
    if q_input_layout == "TND":
        lse_shape = [query.shape[0], query.shape[1], 1]
    else:
        lse_shape = [query.shape[0], query.shape[1], query.shape[2], 1]
    softmax_lse = torch.empty(lse_shape, device=query.device, dtype=torch.float32)
    return attention_out, softmax_lse


# ---------------------------------------------------------------------------
# fused_infer_attention_score_v2 的 Meta 形状/类型规则
# ---------------------------------------------------------------------------
# 与 csrc/plugin/fused_infer_attention_score.cpp 的 FIA_LAYOUT_MAP / GetQueryBnsd /
# GetQueryTnd / GetValueD / InferAttentionOut / InferOutputDtype / InferLseOut 一一对应。
# fake 必须给出与真实算子一致的元数据：输出末维来自 value 的 head dim（Dq != Dv 时与
# query 不同），量化输出类型由 quant_scale_out / query dtype 决定，NTD/TND 的 LSE 是
# [T, N, 1]。给不出等价结论的组合显式报错，不返回近似值。
_FIA_LAYOUT_MAP = {
    "BSH": ("BSH", "BSH", 3),
    "BSND": ("BSND", "BSND", 4),
    "BNSD": ("BNSD", "BNSD", 4),
    "TND": ("TND", "TND", 3),
    "NTD": ("NTD", "NTD", 3),
    "BNSD_BSND": ("BNSD", "BSND", 4),
    "BSH_BNSD": ("BSH", "BNSD", 3),
    "BSND_BNSD": ("BSND", "BNSD", 4),
    "NTD_TND": ("NTD", "TND", 3),
    "BSH_NBSD": ("BSH", "NBSD", 3),
    "BSND_NBSD": ("BSND", "NBSD", 4),
    "BNSD_NBSD": ("BNSD", "NBSD", 4),
    "TND_NTD": ("TND", "NTD", 3),
    "NSD": ("NSD", "NSD", 3),
}
_FIA_TND_LAYOUTS = ("TND", "NTD", "TND_NTD", "NTD_TND")
_FIA_PA_VALUE_DIMS = (3, 4, 5)


def _fia_layouts(query, input_layout):
    """input_layout -> (queryLayout, outputLayout)，并按真实算子校验维度。"""
    info = _FIA_LAYOUT_MAP.get(input_layout)
    if info is None:
        raise RuntimeError(f"unsupported fused_infer_attention_score input_layout: {input_layout}")
    query_layout, output_layout, query_dim = info
    if query.dim() != query_dim:
        raise RuntimeError(f"query dim does not match input_layout {input_layout}: got {query.dim()}, want {query_dim}")
    return query_layout, output_layout


def _fia_query_bnsd(query, query_layout, num_heads):
    """(query -> b, n, s, d)，对齐 GetQueryBnsd。"""
    if query_layout == "BSH":
        return query.shape[0], num_heads, query.shape[1], query.shape[2] // num_heads
    if query_layout == "BSND":
        return query.shape[0], query.shape[2], query.shape[1], query.shape[3]
    if query_layout == "BNSD":
        return query.shape[0], query.shape[1], query.shape[2], query.shape[3]
    if query_layout == "NSD":
        return 1, query.shape[0], query.shape[1], query.shape[2]
    raise RuntimeError(f"layout is not supported as BNSD-like query layout: {query_layout}")


def _fia_query_tnd(query, query_layout):
    """(query -> t, n, d)，对齐 GetQueryTnd；NTD 的前两维是 [N, T]。"""
    if query_layout == "TND":
        return query.shape[0], query.shape[1], query.shape[2]
    if query_layout == "NTD":
        return query.shape[1], query.shape[0], query.shape[2]
    raise RuntimeError(f"layout is not supported as TND-like query layout: {query_layout}")


def _fia_value_d(value, block_table, query, query_layout, num_kv_heads):
    """输出末维的 head dim，对齐 GetValueD。"""
    if block_table is not None:
        if value.dim() not in _FIA_PA_VALUE_DIMS:
            raise RuntimeError(f"when page attention is enabled, value dim should be 3, 4, or 5, but got {value.dim()}")
        if value.dim() == 3:
            return value.shape[2] // num_kv_heads
        if value.dim() == 4:
            return value.shape[3]
        return value.shape[2] * value.shape[4]
    if value.dim() != query.dim():
        raise RuntimeError("when page attention is disabled, value dim should equal query dim.")
    if query_layout == "BSH":
        return value.shape[2] // num_kv_heads
    if query_layout in ("BSND", "BNSD"):
        return value.shape[3]
    if query_layout in ("TND", "NTD", "NSD"):
        return value.shape[2]
    raise RuntimeError(f"unsupported query layout for value dim inference: {query_layout}")


def _fia_attention_out_shape(query, query_layout, output_layout, num_heads, value_d):
    """注意力输出形状，对齐 InferAttentionOut。"""
    if output_layout == "BSH":
        batch, _, seq_len, _ = _fia_query_bnsd(query, query_layout, num_heads)
        out_h = num_heads * value_d
        out_h = query.shape[2] if (out_h == 0 or seq_len == 0) else out_h
        return (batch, seq_len, out_h)
    if output_layout == "BSND":
        batch, heads, seq_len, d = _fia_query_bnsd(query, query_layout, num_heads)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (batch, seq_len, heads, out_d)
    if output_layout == "BNSD":
        batch, heads, seq_len, d = _fia_query_bnsd(query, query_layout, num_heads)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (batch, heads, seq_len, out_d)
    if output_layout == "NBSD":
        batch, heads, seq_len, d = _fia_query_bnsd(query, query_layout, num_heads)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (heads, batch, seq_len, out_d)
    if output_layout == "TND":
        t, n, d = _fia_query_tnd(query, query_layout)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (t, n, out_d)
    if output_layout == "NTD":
        t, n, d = _fia_query_tnd(query, query_layout)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (n, t, out_d)
    if output_layout == "NSD":
        _, n, s, d = _fia_query_bnsd(query, query_layout, num_heads)
        out_d = d if (value_d == 0 or d == 0) else value_d
        return (n, s, out_d)
    raise RuntimeError(f"unsupported fused_infer_attention_score output layout: {output_layout}")


def _fia_output_dtype(query, query_rope, quant_scale_out, out_dtype):
    """输出 dtype，对齐 InferOutputDtype。"""
    if out_dtype is not None:
        return out_dtype
    if quant_scale_out is not None:
        return torch.int8
    if query.dtype == torch.int8:
        return query_rope.dtype if query_rope is not None else torch.float16
    return query.dtype


def _fia_lse_shape(query, input_layout, query_layout, num_heads, return_softmax_lse):
    """softmax_lse 形状，对齐 InferLseOut。"""
    if not return_softmax_lse:
        return (0,)
    if input_layout in _FIA_TND_LAYOUTS:
        t, n, _ = _fia_query_tnd(query, query_layout)
        return (t, n, 1)
    batch, n, seq_len, _ = _fia_query_bnsd(query, query_layout, num_heads)
    return (batch, n, seq_len, 1)


@register_ops.register_mindie_fake_op("fused_infer_attention_score_v2")
def fused_infer_attention_score_v2_fake(query, key, value, **kwargs):
    # Block-FP8 attention path (quant_flash_attn._fp8_attention_forward) calls the
    # mindiesd custom op (eagle_fused_infer_attention_score kernel). Without a fake
    # impl, Dynamo/AOT fake-tensor propagation cannot infer output metadata and
    # breaks the graph at exactly this op call site. Output metadata follows the
    # rules in csrc/plugin/fused_infer_attention_score.cpp rather than query.shape:
    # the last output dim is valueD (differs from Dq when Dq != Dv), int8 query
    # defaults back to fp16, and NTD/TND lse is [T, N, 1].
    input_layout = kwargs.get("input_layout", "BSH")
    query_layout, output_layout = _fia_layouts(query, input_layout)
    num_heads = kwargs.get("num_query_heads", 1)
    if num_heads <= 0:
        raise RuntimeError(f"num_query_heads should be greater than 0, but got {num_heads}")
    num_kv_heads = kwargs.get("num_key_value_heads", 0) or num_heads
    value_d = _fia_value_d(value, kwargs.get("block_table"), query, query_layout, num_kv_heads)
    out_dtype = _fia_output_dtype(
        query, kwargs.get("query_rope"), kwargs.get("quant_scale_out"), kwargs.get("out_dtype")
    )
    attention_out = torch.empty(
        _fia_attention_out_shape(query, query_layout, output_layout, num_heads, value_d),
        device=query.device,
        dtype=out_dtype,
    )
    softmax_lse = torch.empty(
        _fia_lse_shape(query, input_layout, query_layout, num_heads, kwargs.get("return_softmax_lse", False)),
        device=query.device,
        dtype=torch.float32,
    )
    return attention_out, softmax_lse


def adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    epsilon: float = 1e-05,
) -> torch.Tensor:
    return getattr(torch.ops.mindiesd, "adaln")(
        x=x, scale=scale, shift=shift, weight=weight, bias=bias, epsilon=epsilon
    )


@register_ops.register_mindie_fake_op("adaln")
def adaln_fake(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    epsilon: float = 1e-05,
) -> torch.Tensor:
    return torch.empty_like(x)


def indexed_adaln(
    x: torch.Tensor,
    scale_table: torch.Tensor,
    shift_table: torch.Tensor,
    mod_index: torch.Tensor,
    epsilon: float = 1e-06,
) -> torch.Tensor:
    return getattr(torch.ops.mindiesd, "indexed_adaln")(
        x=x,
        scale_table=scale_table,
        shift_table=shift_table,
        mod_index=mod_index,
        epsilon=epsilon,
    )


@register_ops.register_mindie_fake_op("indexed_adaln")
def indexed_adaln_fake(
    x: torch.Tensor,
    scale_table: torch.Tensor,
    shift_table: torch.Tensor,
    mod_index: torch.Tensor,
    epsilon: float = 1e-06,
) -> torch.Tensor:
    return torch.empty_like(x)


def layernorm(
    x: torch.Tensor,
    normalized_shape: List[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-05,
    impl_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return getattr(torch.ops.mindiesd, "layernorm")(
        input=x,
        normalized_shape=normalized_shape,
        weight=weight,
        bias=bias,
        eps=eps,
        impl_mode=impl_mode,
    )


@register_ops.register_mindie_fake_op("layernorm")
def layernorm_fake(
    x: torch.Tensor,
    normalized_shape: List[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-05,
    impl_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output = torch.empty_like(x)

    norm_ndim = len(normalized_shape)
    input_ndim = x.dim()
    if norm_ndim > input_ndim:
        raise ParametersInvalid(
            f"normalized_shape must fit within input dimensions, but got "
            f"normalized_shape={normalized_shape} (ndim={norm_ndim}) and input.dim()={input_ndim}"
        )
    begin_axis = input_ndim - norm_ndim

    m = math.prod(x.shape[:begin_axis])

    if m <= 0:
        mean_shape = [m]
    else:
        mean_shape = list(x.shape[:begin_axis]) + [1] * norm_ndim

    mean_out = torch.empty(mean_shape, dtype=x.dtype, device=x.device)
    rstd_out = torch.empty(mean_shape, dtype=x.dtype, device=x.device)

    return output, mean_out, rstd_out


def adaln_v2(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    epsilon: float = 1e-05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return getattr(torch.ops.mindiesd, "adaln_v2")(
        x=x, scale=scale, shift=shift, weight=weight, bias=bias, epsilon=epsilon
    )


@register_ops.register_mindie_fake_op("adaln_v2")
def adaln_v2_fake(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    epsilon: float = 1e-05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s, _ = x.shape
    mean_out = torch.empty((b, s, 1), dtype=x.dtype, device=x.device)
    rstd_out = torch.empty((b, s, 1), dtype=x.dtype, device=x.device)
    return torch.empty_like(x), mean_out, rstd_out


def eagle_ffn_linear(
    x: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    activation: str = "gelu",
    inner_precise: int = 0,
) -> torch.Tensor:
    """FFN 融合算子：y = act(x @ W1^T + b1) @ W2^T + b2（ascend950）。

    weight1/weight2 支持 linear [N,K]/[N,H] 与 canonical [K,N]/[H,N] 双布局（自动检测，
    方阵歧义默认 linear）；swiglu 使用单 matmul 形式 weight1=[2H,K]。
    """
    return getattr(torch.ops.mindiesd, "eagle_ffn_linear")(x, weight1, weight2, bias1, bias2, activation, inner_precise)


@register_ops.register_mindie_fake_op("eagle_ffn_linear")
def eagle_ffn_linear_fake(
    x: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    activation: str = "gelu",
    inner_precise: int = 0,
) -> torch.Tensor:
    # 形状推导与 plugin 侧布局检测一致：方阵歧义默认 linear
    x_k = x.shape[-1]
    w1d0, w1d1 = weight1.shape[-2], weight1.shape[-1]
    w2d0, w2d1 = weight2.shape[-2], weight2.shape[-1]
    swiglu = activation.lower() == "swiglu"
    hidden_w = w1d0 // 2 if swiglu else w1d0
    hidden_w2 = w1d1 // 2 if swiglu else w1d1
    if w1d1 == x_k and w1d0 != x_k:
        is_linear = True
    elif w1d0 == x_k and w1d1 != x_k:
        is_linear = False
    elif w1d0 == x_k and w1d1 == x_k:
        is_linear = not (w2d0 == hidden_w2 and w2d1 != hidden_w)
    else:
        raise RuntimeError(f"eagle_ffn_linear: weight1 shape [{w1d0}, {w1d1}] does not match x K={x_k}")
    out_last = w2d0 if is_linear else w2d1
    return torch.empty(x.shape[:-1] + (out_last,), dtype=x.dtype, device=x.device)


# ============================================================================
# quant_four_over_six_a5（dynamic MX quant，46 自适应：bf16 -> FLOAT4_E2M1）
# 注册名: quant_four_over_six_a5（aclnn 直调路径，无 torch_npu 内置对应）
# T9b: 46 自适应算法固定 scale_alg=2；fused/D4NORM sparse 已合并为单一实现，
# 由 host tiling 按输入元素总数自动选路，Python 侧不再暴露路径参数。
# 非 46 组合（dst_type 41/36/35、scale_alg 0/1、dst_type_max 0/6/7、fp16 输入）已随
# 清理删除——host tiling / plugin / fake 三层校验保持一致。
# 注：float4 输出在 torch 层以 uint8 呈现（npu_dtype_cast 后 tensor.dtype == torch.uint8）。
# ============================================================================
_QUANT_DST_TYPE_TO_DTYPE = {
    40: torch.uint8,  # FLOAT4_E2M1（4bit 打包，torch 层 uint8 呈现）
}


def _quant_dst_type_to_dtype(dst_type: int) -> torch.dtype:
    dtype = _QUANT_DST_TYPE_TO_DTYPE.get(dst_type)
    if dtype is None:
        raise ParametersInvalid(
            f"dst_type must be 40 (FLOAT4_E2M1, 4/6 adaptive is the only remaining path), but got {dst_type}"
        )
    return dtype


def _quant_scale_dtype() -> torch.dtype:
    # mxscale 为 E8M0（torch 层同样以 uint8 呈现，与 C++ 输出一致）
    return torch.uint8


def _validate_quant_scale_alg(scale_alg: int) -> None:
    if scale_alg != 2:
        raise ValueError(f"scale_alg must be 2, got {scale_alg}")


def quant_four_over_six_a5(
    x: torch.Tensor,
    axis: int = -1,
    round_mode: str = "rint",
    dst_type: int = 40,
    blocksize: int = 32,
    scale_alg: int = 2,
    dst_type_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """dynamic MX 量化（46 自适应）：y = fp4 打包数据（float4 每字节 2 元素），mxscale 为 E8M0 缩放。

    仅支持 46 自适应组合：bf16 输入、dst_type=40、scale_alg=2、dst_type_max=4.0、
    blocksize=32、量化轴为尾轴。fused/D4NORM sparse 由 host 按输入元素总数自动选路。
    其余组合已随清理删除，非法入参由 NPU 侧报错。
    返回 (y, mxscale)，y 形状 = x 形状最后一维减半（uint8 打包呈现），mxscale 形状
    为 x 在 axis 维按 ceil(ceil(dim/blocksize)/2) 压缩并 append 2（与 infershape 公式一致）。
    """
    _validate_quant_scale_alg(scale_alg)
    return getattr(torch.ops.mindiesd, "quant_four_over_six_a5")(
        x=x,
        axis=axis,
        round_mode=round_mode,
        dst_type=dst_type,
        blocksize=blocksize,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )


def sigmoid_mul_dynamic_mx_quant(x: torch.Tensor, gate: torch.Tensor, precision_mode: int = 0, scale_alg: int = 0):
    """Quantize x * sigmoid(gate) with max-exponent (0) or ceiling (1) E8M0 scales per 32 columns."""
    return torch.ops.mindiesd.sigmoid_mul_dynamic_mx_quant(x, gate, precision_mode, scale_alg)


@register_ops.register_mindie_fake_op("sigmoid_mul_dynamic_mx_quant")
def sigmoid_mul_dynamic_mx_quant_fake(x: torch.Tensor, gate: torch.Tensor, precision_mode: int = 0, scale_alg: int = 0):
    torch._check(precision_mode in (0, 1))
    torch._check(scale_alg in (0, 1))
    torch._check(x.dim() == 2 and gate.dim() == 2)
    torch._check(x.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16)
    torch._check(x.device == gate.device)
    torch._check(x.size(0) == gate.size(0))
    torch._check(x.size(1) == gate.size(1))
    rows, cols = x.shape
    return (
        x.new_empty((rows, cols), dtype=torch.float8_e4m3fn),
        x.new_empty((rows, (cols + 63) // 64, 2), dtype=torch.uint8),
    )


@register_ops.register_mindie_fake_op("quant_four_over_six_a5")
def quant_four_over_six_a5_fake(
    x: torch.Tensor,
    axis: int = -1,
    round_mode: str = "rint",
    dst_type: int = 40,
    blocksize: int = 32,
    scale_alg: int = 2,
    dst_type_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """占位 fake：只推导形状与 dtype，不做计算。

    y 为 float4 打包输出，torch 层以 uint8 呈现（每字节 2 个 4bit 元素），
    形状 = x 形状最后一维减半（与 C++ 实现/CollectB4ShapeInfo 语义一致）。
    """
    dim = axis if axis >= 0 else axis + x.dim()
    _validate_quant_scale_alg(scale_alg)
    # float4 打包：torch 层 uint8，形状最后一维减半
    y_shape = list(x.shape[:-1]) + [x.shape[-1] // 2]
    y = torch.empty(y_shape, dtype=_quant_dst_type_to_dtype(dst_type), device=x.device)
    scale_shape = list(x.shape)
    scale_shape[dim] = ((x.shape[dim] + blocksize - 1) // blocksize + 1) // 2
    scale_shape.append(2)
    mxscale = torch.empty(scale_shape, dtype=_quant_scale_dtype(), device=x.device)
    return y, mxscale


def local_moe_ffn_bf16(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend 950 BF16 local MoE FFN op."""
    return getattr(torch.ops.mindiesd, "local_moe_ffn_bf16")(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        w_gate,
        w_up,
        w_down,
        x_shared,
        w_shared_fc1,
        w_shared_fc2,
        shared_group_sizes,
        num_aic,
    )


def validate_mhmoe_routing_dtypes(
    op_label: str,
    topk_probs: object,
    topk_indices: object,
    *,
    strict_routing_dtypes: bool = False,
) -> None:
    """Validate routing tensor types and dtypes before any float32/int32 conversion."""
    if not isinstance(topk_probs, torch.Tensor):
        raise ParametersInvalid(f"{op_label}: topk_probs must be a torch.Tensor, got {type(topk_probs).__name__}")
    if not isinstance(topk_indices, torch.Tensor):
        raise ParametersInvalid(f"{op_label}: topk_indices must be a torch.Tensor, got {type(topk_indices).__name__}")
    if strict_routing_dtypes:
        torch._check(topk_indices.dtype == torch.int32, lambda: f"{op_label} requires int32 topk_indices")
        torch._check(topk_probs.dtype == torch.float32, lambda: f"{op_label} requires float32 topk_probs")
        return
    if topk_indices.is_floating_point() or topk_indices.is_complex() or topk_indices.dtype == torch.bool:
        raise ParametersInvalid(f"{op_label}: topk_indices must be a non-bool integer tensor, got {topk_indices.dtype}")
    if not topk_probs.is_floating_point():
        raise ParametersInvalid(f"{op_label}: topk_probs must be a floating-point tensor, got {topk_probs.dtype}")


def _validate_bf16_routing_and_weights(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    heads: int,
    s_len: int,
    squeeze_output: bool,
    top_k: int,
    d_head: int,
    d_expert: int,
    strict_routing_dtypes: bool,
) -> None:
    validate_mhmoe_routing_dtypes(
        "local_moe_ffn_bf16", topk_probs, topk_indices, strict_routing_dtypes=strict_routing_dtypes
    )
    if squeeze_output and topk_indices.dim() == 2:
        torch._check(topk_indices.size(0) == s_len, lambda: "local_moe_ffn_bf16 topk_indices dim 0 must match S")
        torch._check(topk_indices.size(1) == top_k, lambda: "local_moe_ffn_bf16 topk_indices last dim mismatch")
    else:
        torch._check(topk_indices.dim() == 3, lambda: "local_moe_ffn_bf16 topk_indices must be [H, S, top_k]")
        torch._check(topk_indices.size(0) == heads, lambda: "local_moe_ffn_bf16 topk_indices dim 0 must match H")
        torch._check(topk_indices.size(1) == s_len, lambda: "local_moe_ffn_bf16 topk_indices dim 1 must match S")
        torch._check(topk_indices.size(2) == top_k, lambda: "local_moe_ffn_bf16 topk_indices last dim mismatch")

    if squeeze_output and topk_probs.dim() == 2:
        torch._check(topk_probs.size(0) == s_len, lambda: "local_moe_ffn_bf16 topk_probs dim 0 must match S")
        torch._check(topk_probs.size(1) == top_k, lambda: "local_moe_ffn_bf16 topk_probs last dim mismatch")
    else:
        torch._check(topk_probs.dim() == 3, lambda: "local_moe_ffn_bf16 topk_probs must be [H, S, top_k]")
        torch._check(topk_probs.size(0) == heads, lambda: "local_moe_ffn_bf16 topk_probs dim 0 must match H")
        torch._check(topk_probs.size(1) == s_len, lambda: "local_moe_ffn_bf16 topk_probs dim 1 must match S")
        torch._check(topk_probs.size(2) == top_k, lambda: "local_moe_ffn_bf16 topk_probs last dim mismatch")

    e_total = heads * num_experts
    for weight, d0, d1 in ((w_gate, d_head, d_expert), (w_up, d_head, d_expert), (w_down, d_expert, d_head)):
        torch._check(weight.is_contiguous(), lambda: "local_moe_ffn_bf16 routed weights must be contiguous")
        torch._check(weight.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 routed weights must be BF16")
        torch._check(weight.dim() in (3, 4), lambda: "local_moe_ffn_bf16 routed weights must be 3D or 4D")
        if weight.dim() == 3:
            torch._check(
                weight.size(0) == e_total,
                lambda: "local_moe_ffn_bf16 3D routed weight dim 0 must equal H * E",
            )
            torch._check(weight.size(1) == d0, lambda: "local_moe_ffn_bf16 3D routed weight dim 1 mismatch")
            torch._check(weight.size(2) == d1, lambda: "local_moe_ffn_bf16 3D routed weight dim 2 mismatch")
        else:
            torch._check(weight.size(0) == heads, lambda: "local_moe_ffn_bf16 4D routed weight dim 0 must match H")
            torch._check(
                weight.size(1) == num_experts,
                lambda: "local_moe_ffn_bf16 4D routed weight dim 1 must match E",
            )
            torch._check(weight.size(2) == d0, lambda: "local_moe_ffn_bf16 4D routed weight dim 2 mismatch")
            torch._check(weight.size(3) == d1, lambda: "local_moe_ffn_bf16 4D routed weight dim 3 mismatch")


def _validate_bf16_shared_groups(
    m_sh: int,
    n_shared: int,
    shared_group_sizes: Optional[List[int]],
) -> Tuple[int, int, int]:
    if shared_group_sizes is None:
        torch._check(n_shared == 1, lambda: "local_moe_ffn_bf16 requires shared_group_sizes when N > 1")
        return m_sh, 0, 0
    n_groups = len(shared_group_sizes)
    torch._check(1 <= n_groups <= 3, lambda: "local_moe_ffn_bf16 shared_group_sizes must have 1 to 3 entries")
    torch._check(
        n_shared == 1 + n_groups,
        lambda: "local_moe_ffn_bf16 N must equal 1 + len(shared_group_sizes)",
    )
    m0 = shared_group_sizes[0]
    m1 = shared_group_sizes[1] if n_groups > 1 else 0
    m2 = shared_group_sizes[2] if n_groups > 2 else 0
    torch._check(m0 >= 0, lambda: "local_moe_ffn_bf16 shared_group_sizes must be nonnegative")
    torch._check(m1 >= 0, lambda: "local_moe_ffn_bf16 shared_group_sizes must be nonnegative")
    torch._check(m2 >= 0, lambda: "local_moe_ffn_bf16 shared_group_sizes must be nonnegative")
    torch._check(m0 + m1 + m2 == m_sh, lambda: "local_moe_ffn_bf16 shared_group_sizes must sum to M_sh")
    return m0, m1, m2


def _validate_local_moe_ffn_bf16_d256_meta(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: Optional[torch.Tensor],
    w_shared_fc1: Optional[torch.Tensor],
    w_shared_fc2: Optional[torch.Tensor],
    shared_group_sizes: Optional[List[int]],
    num_aic: int,
    *,
    heads: int,
    s_len: int,
    squeeze_output: bool,
    strict_routing_dtypes: bool,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    max_n_cap = ((1 << 31) - 1) // 256
    e_total = heads * num_experts
    n_cap = heads * s_len * 6 + 15 * e_total + 16
    torch._check(n_cap <= max_n_cap, lambda: "local_moe_ffn_bf16 N_cap exceeds int32 row-offset limit")

    _validate_bf16_routing_and_weights(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        w_gate,
        w_up,
        w_down,
        heads=heads,
        s_len=s_len,
        squeeze_output=squeeze_output,
        top_k=6,
        d_head=256,
        d_expert=1280,
        strict_routing_dtypes=strict_routing_dtypes,
    )

    torch._check(isinstance(x_shared, torch.Tensor), lambda: "local_moe_ffn_bf16 BF16 kernel requires x_shared")
    torch._check(x_shared.device == x.device, lambda: "local_moe_ffn_bf16 x_shared must share x.device")
    torch._check(x_shared.dim() == 2, lambda: "local_moe_ffn_bf16 x_shared must be 2D")
    torch._check(x_shared.size(1) == 3072, lambda: "local_moe_ffn_bf16 x_shared must have last dim 3072")
    torch._check(x_shared.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 x_shared must be BF16")
    m_sh = x_shared.size(0)
    torch._check(m_sh > 0, lambda: "local_moe_ffn_bf16 requires M_sh > 0")

    torch._check(
        isinstance(w_shared_fc1, torch.Tensor) and isinstance(w_shared_fc2, torch.Tensor),
        lambda: "local_moe_ffn_bf16 requires shared weights",
    )
    torch._check(w_shared_fc1.device == x.device, lambda: "local_moe_ffn_bf16 w_shared_fc1 must share x.device")
    torch._check(w_shared_fc2.device == x.device, lambda: "local_moe_ffn_bf16 w_shared_fc2 must share x.device")
    torch._check(w_shared_fc1.is_contiguous(), lambda: "local_moe_ffn_bf16 w_shared_fc1 must be contiguous")
    torch._check(w_shared_fc2.is_contiguous(), lambda: "local_moe_ffn_bf16 w_shared_fc2 must be contiguous")
    torch._check(w_shared_fc1.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 w_shared_fc1 must be BF16")
    torch._check(w_shared_fc2.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 w_shared_fc2 must be BF16")
    torch._check(w_shared_fc1.dim() == 3, lambda: "local_moe_ffn_bf16 w_shared_fc1 must be 3D")
    torch._check(w_shared_fc2.dim() == 3, lambda: "local_moe_ffn_bf16 w_shared_fc2 must be 3D")
    n_shared = w_shared_fc1.size(0)
    torch._check(n_shared >= 1, lambda: "local_moe_ffn_bf16 requires 1 <= N <= 4")
    torch._check(n_shared <= 4, lambda: "local_moe_ffn_bf16 requires 1 <= N <= 4")
    torch._check(w_shared_fc1.size(1) == 2560, lambda: "local_moe_ffn_bf16 w_shared_fc1 dim 1 must be 2560")
    torch._check(w_shared_fc1.size(2) == 3072, lambda: "local_moe_ffn_bf16 w_shared_fc1 dim 2 must be 3072")
    torch._check(w_shared_fc2.size(0) == n_shared, lambda: "local_moe_ffn_bf16 w_shared_fc2 dim 0 must match N")
    torch._check(w_shared_fc2.size(1) == 3072, lambda: "local_moe_ffn_bf16 w_shared_fc2 dim 1 must be 3072")
    torch._check(w_shared_fc2.size(2) == 1280, lambda: "local_moe_ffn_bf16 w_shared_fc2 dim 2 must be 1280")

    m0, m1, m2 = _validate_bf16_shared_groups(m_sh, n_shared, shared_group_sizes)
    total_sh_tiles = (m0 + 127) // 128 + (m1 + 127) // 128 + (m2 + 127) // 128
    m_max = (total_sh_tiles + num_aic - 1) // num_aic
    torch._check(m_max <= 20, lambda: "local_moe_ffn_bf16 M_max shared tiles/AIC exceeds limit 20")

    out_shape = (s_len, 256) if squeeze_output else (s_len, heads, 256)
    return out_shape, (m_sh, 3072)


def _validate_local_moe_ffn_bf16_d512_meta(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: Optional[torch.Tensor],
    w_shared_fc1: Optional[torch.Tensor],
    w_shared_fc2: Optional[torch.Tensor],
    shared_group_sizes: Optional[List[int]],
    num_aic: int,
    *,
    heads: int,
    s_len: int,
    squeeze_output: bool,
    strict_routing_dtypes: bool,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    max_int32 = (1 << 31) - 1
    max_sh_ws_bytes = 4 * 1024 * 1024 * 1024
    e_total = heads * num_experts

    torch._check(w_gate.dim() in (3, 4), lambda: "local_moe_ffn_bf16 routed weights must be 3D or 4D")
    d_expert = w_gate.size(-1)
    torch._check(d_expert >= 256, lambda: "local_moe_ffn_bf16 d512 requires D_expert >= 256")
    torch._check(d_expert % 256 == 0, lambda: "local_moe_ffn_bf16 d512 requires D_expert % 256 == 0")
    torch._check(d_expert <= max_int32 // 512, lambda: "local_moe_ffn_bf16 d512 D_head * D_expert exceeds int32")

    torch._check(s_len <= max_int32 // heads, lambda: "local_moe_ffn_bf16 d512 S * H exceeds int32 limit")
    torch._check(s_len <= max_int32 - 15, lambda: "local_moe_ffn_bf16 d512 S exceeds int32 alignment limit")
    s_pad = ((s_len + 15) // 16) * 16
    torch._check(s_pad <= max_int32 // 8, lambda: "local_moe_ffn_bf16 d512 S_pad * TOP_K exceeds int32 limit")
    s_pad_topk = s_pad * 8
    torch._check(heads <= max_int32 // s_pad_topk, lambda: "local_moe_ffn_bf16 d512 H * S_pad_topk exceeds int32")
    n_raw = heads * s_len * 8
    n_cap = n_raw + 15 * e_total + 16
    torch._check(n_cap <= max_int32, lambda: "local_moe_ffn_bf16 d512 N_cap exceeds int32 row-index limit")
    t_cap = (n_raw + 255) // 256 + e_total + 16
    torch._check(t_cap <= max_int32 // 4, lambda: "local_moe_ffn_bf16 d512 T_cap * 4 exceeds int32 limit")
    eh_pad = ((num_experts + 15) // 16) * 16
    v_h = heads * 2 * num_aic
    torch._check(v_h <= max_int32 // eh_pad, lambda: "local_moe_ffn_bf16 d512 VH * Eh_pad exceeds int32 limit")

    g2_tile_m = num_aic * 512
    g2_hrows = num_aic * 2 * ((d_expert // 128) * 256)
    torch._check(g2_tile_m <= max_int32 // 512, lambda: "local_moe_ffn_bf16 d512 x_ws exceeds int32 offset limit")
    torch._check(g2_hrows <= max_int32 // 128, lambda: "local_moe_ffn_bf16 d512 h_ws exceeds int32 offset limit")
    ws_bytes = g2_tile_m * 1024 + g2_hrows * 256 + 1024 + (v_h * eh_pad * 8) + (heads * eh_pad * 12)
    torch._check(ws_bytes <= max_int32, lambda: "local_moe_ffn_bf16 d512 workspace exceeds int32 byte-offset limit")

    _validate_bf16_routing_and_weights(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        w_gate,
        w_up,
        w_down,
        heads=heads,
        s_len=s_len,
        squeeze_output=squeeze_output,
        top_k=8,
        d_head=512,
        d_expert=d_expert,
        strict_routing_dtypes=strict_routing_dtypes,
    )

    out_shape = (s_len, 512) if squeeze_output else (s_len, heads, 512)
    if x_shared is None:
        torch._check(
            w_shared_fc1 is None and w_shared_fc2 is None and shared_group_sizes is None,
            lambda: "local_moe_ffn_bf16 shared weights and shared_group_sizes must be None when x_shared is None",
        )
        return out_shape, (0, 256)

    torch._check(isinstance(x_shared, torch.Tensor), lambda: "local_moe_ffn_bf16 x_shared must be a Tensor or None")
    torch._check(x_shared.device == x.device, lambda: "local_moe_ffn_bf16 x_shared must share x.device")
    torch._check(x_shared.dim() == 2, lambda: "local_moe_ffn_bf16 x_shared must be 2D")
    torch._check(x_shared.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 x_shared must be BF16")
    m_sh = x_shared.size(0)
    d_hidden_sh = x_shared.size(1)
    torch._check(m_sh >= 0, lambda: "local_moe_ffn_bf16 d512 requires M_sh >= 0")
    torch._check(d_hidden_sh >= 256, lambda: "local_moe_ffn_bf16 d512 requires D_hidden_sh >= 256")
    torch._check(d_hidden_sh % 256 == 0, lambda: "local_moe_ffn_bf16 d512 requires D_hidden_sh % 256 == 0")

    torch._check(
        isinstance(w_shared_fc1, torch.Tensor) and isinstance(w_shared_fc2, torch.Tensor),
        lambda: "local_moe_ffn_bf16 requires shared weights when x_shared is set",
    )
    for weight in (w_shared_fc1, w_shared_fc2):
        torch._check(weight.device == x.device, lambda: "local_moe_ffn_bf16 shared weights must share x.device")
        torch._check(weight.is_contiguous(), lambda: "local_moe_ffn_bf16 shared weights must be contiguous")
        torch._check(weight.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 shared weights must be BF16")
        torch._check(weight.dim() == 3, lambda: "local_moe_ffn_bf16 shared weights must be 3D")

    n_shared = w_shared_fc1.size(0)
    d_inter_sh = w_shared_fc2.size(2)
    torch._check(n_shared >= 1, lambda: "local_moe_ffn_bf16 requires 1 <= N <= 4")
    torch._check(n_shared <= 4, lambda: "local_moe_ffn_bf16 requires 1 <= N <= 4")
    torch._check(d_inter_sh >= 256, lambda: "local_moe_ffn_bf16 d512 requires D_inter_sh >= 256")
    torch._check(d_inter_sh % 256 == 0, lambda: "local_moe_ffn_bf16 d512 requires D_inter_sh % 256 == 0")
    torch._check(d_inter_sh <= max_int32 // 2, lambda: "local_moe_ffn_bf16 d512 2 * D_inter_sh exceeds int32")
    sh_fc1_rows = 2 * d_inter_sh
    torch._check(w_shared_fc1.size(1) == sh_fc1_rows, lambda: "local_moe_ffn_bf16 w_shared_fc1 dim 1 mismatch")
    torch._check(w_shared_fc1.size(2) == d_hidden_sh, lambda: "local_moe_ffn_bf16 w_shared_fc1 dim 2 mismatch")
    torch._check(w_shared_fc2.size(0) == n_shared, lambda: "local_moe_ffn_bf16 w_shared_fc2 dim 0 must match N")
    torch._check(w_shared_fc2.size(1) == d_hidden_sh, lambda: "local_moe_ffn_bf16 w_shared_fc2 dim 1 mismatch")
    torch._check(
        sh_fc1_rows <= max_int32 // d_hidden_sh,
        lambda: "local_moe_ffn_bf16 d512 Sh_fc1_rows * D_hidden_sh exceeds int32",
    )
    torch._check(
        d_hidden_sh <= max_int32 // d_inter_sh,
        lambda: "local_moe_ffn_bf16 d512 D_hidden_sh * D_inter_sh exceeds int32",
    )

    m0, m1, m2 = _validate_bf16_shared_groups(m_sh, n_shared, shared_group_sizes)
    if shared_group_sizes is not None:
        n_mod = n_shared - 1
        torch._check(
            n_mod * sh_fc1_rows <= max_int32 // d_hidden_sh,
            lambda: "local_moe_ffn_bf16 d512 shared-group FC1 elements exceed int32",
        )
        torch._check(
            n_mod * d_hidden_sh <= max_int32 // d_inter_sh,
            lambda: "local_moe_ffn_bf16 d512 shared-group FC2 elements exceed int32",
        )

    total_sh_tiles = (m0 + 127) // 128 + (m1 + 127) // 128 + (m2 + 127) // 128
    m_max = (total_sh_tiles + num_aic - 1) // num_aic
    torch._check(m_max <= 96, lambda: "local_moe_ffn_bf16 d512 M_max shared tiles/AIC exceeds limit 96")
    n_sh_stripes = (2 if shared_group_sizes is not None else 1) * (d_inter_sh // 128)
    sh_ws_slots = num_aic * m_max * n_sh_stripes
    torch._check(sh_ws_slots <= max_int32 // (128 * 128), lambda: "local_moe_ffn_bf16 d512 sh_ws exceeds int32")
    torch._check(sh_ws_slots * 128 * 128 * 2 <= max_sh_ws_bytes, lambda: "local_moe_ffn_bf16 d512 sh_ws exceeds 4 GiB")

    return out_shape, (m_sh, d_hidden_sh)


def validate_local_moe_ffn_bf16_meta(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
    *,
    strict_routing_dtypes: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    """Validate static metadata for ``local_moe_ffn_bf16`` without allocating tensors."""
    for tensor in (x, topk_probs, topk_indices, w_gate, w_up, w_down):
        torch._check(isinstance(tensor, torch.Tensor), lambda: "local_moe_ffn_bf16 required arguments must be tensors")
    torch._check(num_aic >= 1, lambda: "local_moe_ffn_bf16 requires 1 <= num_aic <= 32")
    torch._check(num_aic <= 32, lambda: "local_moe_ffn_bf16 requires 1 <= num_aic <= 32")
    for tensor in (topk_probs, topk_indices, w_gate, w_up, w_down):
        torch._check(tensor.device == x.device, lambda: "local_moe_ffn_bf16 routed tensors must share x.device")

    torch._check(x.dim() in (2, 3), lambda: "local_moe_ffn_bf16 requires 2D or 3D x")
    d_head_sym = x.size(-1)
    is_d512 = d_head_sym == 512
    torch._check(
        (d_head_sym == 256) or is_d512,
        lambda: "local_moe_ffn_bf16 requires x.size(-1) in (256, 512)",
    )
    torch._check(x.dtype == torch.bfloat16, lambda: "local_moe_ffn_bf16 requires BF16 x")

    squeeze_output = x.dim() == 2
    s_len = x.size(0)
    heads = 1 if squeeze_output else x.size(1)
    torch._check(s_len > 0, lambda: "local_moe_ffn_bf16 requires S > 0")
    torch._check(heads >= 1, lambda: "local_moe_ffn_bf16 requires 1 <= H <= 13")
    torch._check(heads <= 13, lambda: "local_moe_ffn_bf16 requires 1 <= H <= 13")
    torch._check(num_experts >= 1, lambda: "local_moe_ffn_bf16 requires 1 <= num_experts <= 256")
    torch._check(num_experts <= 256, lambda: "local_moe_ffn_bf16 requires 1 <= num_experts <= 256")
    torch._check(
        heads * num_experts <= 2 * num_aic * 96,
        lambda: "local_moe_ffn_bf16 requires H * num_experts <= 2 * num_aic * 96",
    )

    if is_d512:
        return _validate_local_moe_ffn_bf16_d512_meta(
            x,
            topk_probs,
            topk_indices,
            num_experts,
            w_gate,
            w_up,
            w_down,
            x_shared,
            w_shared_fc1,
            w_shared_fc2,
            shared_group_sizes,
            num_aic,
            heads=heads,
            s_len=s_len,
            squeeze_output=squeeze_output,
            strict_routing_dtypes=strict_routing_dtypes,
        )
    return _validate_local_moe_ffn_bf16_d256_meta(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        w_gate,
        w_up,
        w_down,
        x_shared,
        w_shared_fc1,
        w_shared_fc2,
        shared_group_sizes,
        num_aic,
        heads=heads,
        s_len=s_len,
        squeeze_output=squeeze_output,
        strict_routing_dtypes=strict_routing_dtypes,
    )


@register_ops.register_mindie_fake_op("local_moe_ffn_bf16")
def local_moe_ffn_bf16_fake(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_shape, out_sh_shape = validate_local_moe_ffn_bf16_meta(
        x,
        topk_probs,
        topk_indices,
        num_experts,
        w_gate,
        w_up,
        w_down,
        x_shared,
        w_shared_fc1,
        w_shared_fc2,
        shared_group_sizes,
        num_aic,
    )
    sh_ref = x if x_shared is None else x_shared
    return (
        x.new_empty(out_shape, dtype=torch.bfloat16),
        sh_ref.new_empty(out_sh_shape, dtype=torch.bfloat16),
    )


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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend 950 mixed-quant (MXFP8 + MXFP4) local MoE FFN op."""
    return getattr(torch.ops.mindiesd, "local_moe_ffn_mixed_w4a4_w8a8")(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )


def _mixed_moe_specs() -> dict[int, tuple[int, int, int, int, int, bool]]:
    """Return the mixed-kernel profile table derived from the shared config.

    Imported lazily because ``mindiesd.layers.mhmoe.__init__`` imports
    ``local_moe_ffn``, which imports this module, so a module-level import of
    the ``mhmoe`` package here would be circular.
    """
    from .mhmoe.config import MIXED_W4A4_W8A8_PROFILES

    return {
        # d_head: (d_expert, top_k, d_hidden_sh, d_inter_sh, sh_max_tiles, sorted_output_int64)
        256: (*MIXED_W4A4_W8A8_PROFILES[256], 20, False),
        512: (*MIXED_W4A4_W8A8_PROFILES[512], 96, True),
    }


def validate_local_moe_ffn_mixed_w4a4_w8a8_meta(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
    *,
    strict_routing_dtypes: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    """Validate static metadata for ``local_moe_ffn_mixed_w4a4_w8a8`` without allocating tensors."""
    max_int32 = (1 << 31) - 1
    for tensor in (x, topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(
            isinstance(tensor, torch.Tensor),
            lambda: "local_moe_ffn_mixed_w4a4_w8a8 required arguments must be tensors",
        )
    torch._check(num_aic >= 1, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= num_aic <= 32")
    torch._check(num_aic <= 32, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= num_aic <= 32")
    for tensor in (topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(
            tensor.device == x.device, lambda: "local_moe_ffn_mixed_w4a4_w8a8 routed tensors must share x.device"
        )

    torch._check(x.dim() in (2, 3), lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 2D or 3D x")
    d_head_sym = x.size(-1)
    is_d512 = d_head_sym == 512
    torch._check(
        (d_head_sym == 256) or is_d512,
        lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires x.size(-1) in (256, 512)",
    )
    torch._check(x.dtype == torch.bfloat16, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires BF16 x")
    d_head = 512 if is_d512 else 256
    d_expert, top_k, d_hidden_sh, d_inter_sh, sh_max_tiles, sorted_output_i64 = _mixed_moe_specs()[d_head]

    squeeze_output = x.dim() == 2
    s_len = x.size(0)
    heads = 1 if squeeze_output else x.size(1)
    torch._check(s_len > 0, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires S > 0")
    torch._check(heads >= 1, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= H <= 13")
    torch._check(heads <= 13, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= H <= 13")
    torch._check(num_experts >= 1, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= num_experts <= 256")
    torch._check(num_experts <= 256, lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires 1 <= num_experts <= 256")

    e_total = heads * num_experts
    torch._check(
        e_total <= 2 * num_aic * 96,
        lambda: "local_moe_ffn_mixed_w4a4_w8a8 requires H * num_experts <= 2 * num_aic * 96",
    )
    n_cap = heads * s_len * top_k + 15 * e_total + 16
    if sorted_output_i64:
        torch._check(n_cap <= max_int32, lambda: "local_moe_ffn_mixed_w4a4_w8a8 N_cap exceeds int32 row-index limit")
        torch._check(
            (s_len * heads - 1) * d_head <= max_int32,
            lambda: "local_moe_ffn_mixed_w4a4_w8a8 x_flat/out_routed row-start offset exceeds int32 limit",
        )
    else:
        torch._check(
            n_cap <= max_int32 // d_head,
            lambda: "local_moe_ffn_mixed_w4a4_w8a8 N_cap exceeds int32 row-offset limit",
        )

    validate_mhmoe_routing_dtypes(
        "local_moe_ffn_mixed_w4a4_w8a8", topk_probs, topk_indices, strict_routing_dtypes=strict_routing_dtypes
    )
    if squeeze_output and topk_indices.dim() == 2:
        torch._check(topk_indices.size(0) == s_len, lambda: "topk_indices dim 0 must match S")
        torch._check(topk_indices.size(1) == top_k, lambda: "topk_indices last dim must match top_k")
    else:
        torch._check(topk_indices.dim() == 3, lambda: "topk_indices must be [H, S, top_k]")
        torch._check(topk_indices.size(0) == heads, lambda: "topk_indices dim 0 must match H")
        torch._check(topk_indices.size(1) == s_len, lambda: "topk_indices dim 1 must match S")
        torch._check(topk_indices.size(2) == top_k, lambda: "topk_indices last dim must match top_k")

    if squeeze_output and topk_probs.dim() == 2:
        torch._check(topk_probs.size(0) == s_len, lambda: "topk_probs dim 0 must match S")
        torch._check(topk_probs.size(1) == top_k, lambda: "topk_probs last dim must match top_k")
    else:
        torch._check(topk_probs.dim() == 3, lambda: "topk_probs must be [H, S, top_k]")
        torch._check(topk_probs.size(0) == heads, lambda: "topk_probs dim 0 must match H")
        torch._check(topk_probs.size(1) == s_len, lambda: "topk_probs dim 1 must match S")
        torch._check(topk_probs.size(2) == top_k, lambda: "topk_probs last dim must match top_k")

    for tensor, d0, d1 in (
        (w_gate, d_expert, d_head // 2),
        (w_gate_scale, d_expert, d_head // 32),
        (w_up, d_expert, d_head // 2),
        (w_up_scale, d_expert, d_head // 32),
        (w_down, d_head, d_expert // 2),
        (w_down_scale, d_head, d_expert // 32),
    ):
        torch._check(tensor.is_contiguous(), lambda: "routed weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "routed weights/scales must be uint8")
        torch._check(tensor.dim() in (3, 4), lambda: "routed weights/scales must be 3D or 4D")
        if tensor.dim() == 3:
            torch._check(tensor.size(0) == e_total, lambda: "3D routed weight/scale dim 0 must equal H * E")
            torch._check(tensor.size(1) == d0, lambda: "3D routed weight/scale dim 1 mismatch")
            torch._check(tensor.size(2) == d1, lambda: "3D routed weight/scale dim 2 mismatch")
        else:
            torch._check(tensor.size(0) == heads, lambda: "4D routed weight/scale dim 0 must match H")
            torch._check(tensor.size(1) == num_experts, lambda: "4D routed weight/scale dim 1 must match E")
            torch._check(tensor.size(2) == d0, lambda: "4D routed weight/scale dim 2 mismatch")
            torch._check(tensor.size(3) == d1, lambda: "4D routed weight/scale dim 3 mismatch")

    out_shape = (s_len, d_head) if squeeze_output else (s_len, heads, d_head)
    if x_shared is None:
        torch._check(
            w_shared_fc1 is None
            and w_shared_fc1_scale is None
            and w_shared_fc2 is None
            and w_shared_fc2_scale is None
            and shared_group_sizes is None,
            lambda: "shared weights/scales/group_sizes must all be None when x_shared is None",
        )
        return out_shape, (0, d_hidden_sh)

    torch._check(isinstance(x_shared, torch.Tensor), lambda: "x_shared must be a torch.Tensor or None")
    torch._check(x_shared.device == x.device, lambda: "x_shared must share x.device")
    torch._check(x_shared.dim() == 2, lambda: "x_shared must be 2D")
    torch._check(x_shared.size(1) == d_hidden_sh, lambda: "x_shared last dim mismatch")
    torch._check(x_shared.dtype == torch.bfloat16, lambda: "x_shared must be BF16")
    m_sh = x_shared.size(0)
    torch._check(m_sh >= 0, lambda: "M_sh must be nonnegative")
    torch._check(m_sh <= max_int32 // d_hidden_sh, lambda: "x_shared elements exceed int32 offset limit")

    torch._check(
        isinstance(w_shared_fc1, torch.Tensor)
        and isinstance(w_shared_fc1_scale, torch.Tensor)
        and isinstance(w_shared_fc2, torch.Tensor)
        and isinstance(w_shared_fc2_scale, torch.Tensor),
        lambda: "all shared weight/scale tensors must be provided when x_shared is set",
    )
    for tensor in (w_shared_fc1, w_shared_fc1_scale, w_shared_fc2, w_shared_fc2_scale):
        torch._check(tensor.device == x.device, lambda: "shared weights/scales must share x.device")
        torch._check(tensor.is_contiguous(), lambda: "shared weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "shared weights/scales must be uint8")
        torch._check(tensor.dim() == 3, lambda: "shared weights/scales must be 3D")

    n_shared = w_shared_fc1.size(0)
    sh_fc1_rows = 2 * d_inter_sh
    torch._check(n_shared >= 1, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(n_shared <= 4, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(w_shared_fc1.size(1) == sh_fc1_rows, lambda: "w_shared_fc1 dim 1 mismatch")
    torch._check(w_shared_fc1.size(2) == d_hidden_sh, lambda: "w_shared_fc1 dim 2 mismatch")
    torch._check(w_shared_fc1_scale.size(0) == n_shared, lambda: "w_shared_fc1_scale dim 0 must match N")
    torch._check(w_shared_fc1_scale.size(1) == sh_fc1_rows, lambda: "w_shared_fc1_scale dim 1 mismatch")
    torch._check(w_shared_fc1_scale.size(2) == d_hidden_sh // 32, lambda: "w_shared_fc1_scale dim 2 mismatch")
    torch._check(w_shared_fc2.size(0) == n_shared, lambda: "w_shared_fc2 dim 0 must match N")
    torch._check(w_shared_fc2.size(1) == d_hidden_sh, lambda: "w_shared_fc2 dim 1 mismatch")
    torch._check(w_shared_fc2.size(2) == d_inter_sh, lambda: "w_shared_fc2 dim 2 mismatch")
    torch._check(w_shared_fc2_scale.size(0) == n_shared, lambda: "w_shared_fc2_scale dim 0 must match N")
    torch._check(w_shared_fc2_scale.size(1) == d_hidden_sh, lambda: "w_shared_fc2_scale dim 1 mismatch")
    torch._check(w_shared_fc2_scale.size(2) == d_inter_sh // 32, lambda: "w_shared_fc2_scale dim 2 mismatch")

    if shared_group_sizes is None:
        torch._check(n_shared == 1, lambda: "shared_group_sizes is required when N > 1")
        m0, m1, m2 = m_sh, 0, 0
    else:
        n_groups = len(shared_group_sizes)
        torch._check(1 <= n_groups <= 3, lambda: "shared_group_sizes must have 1 to 3 entries")
        torch._check(n_shared == 1 + n_groups, lambda: "N must equal 1 + len(shared_group_sizes)")
        m0 = shared_group_sizes[0]
        m1 = shared_group_sizes[1] if n_groups > 1 else 0
        m2 = shared_group_sizes[2] if n_groups > 2 else 0
        torch._check(m0 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m1 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m2 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m0 + m1 + m2 == m_sh, lambda: "shared_group_sizes must sum to M_sh")

    total_sh_tiles = (m0 + 127) // 128 + (m1 + 127) // 128 + (m2 + 127) // 128
    m_max = (total_sh_tiles + num_aic - 1) // num_aic
    torch._check(m_max <= sh_max_tiles, lambda: "M_max shared tiles/AIC exceeds kernel limit")
    n_sh_stripes = (2 * (d_expert // 128)) if shared_group_sizes is not None else (d_expert // 128)
    torch._check(
        num_aic * m_max * (n_sh_stripes // 2) <= max_int32 // (128 * 256),
        lambda: "sh_h_ws elements exceed int32 offset limit",
    )

    return out_shape, (m_sh, d_hidden_sh)


@register_ops.register_mindie_fake_op("local_moe_ffn_mixed_w4a4_w8a8")
def local_moe_ffn_mixed_w4a4_w8a8_fake(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_shape, out_sh_shape = validate_local_moe_ffn_mixed_w4a4_w8a8_meta(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )
    sh_ref = x if x_shared is None else x_shared
    return (
        x.new_empty(out_shape, dtype=torch.bfloat16),
        sh_ref.new_empty(out_sh_shape, dtype=torch.bfloat16),
    )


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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend 950 W8A8 (all-layer OCP MXFP8) local MoE FFN op."""
    return getattr(torch.ops.mindiesd, "local_moe_ffn_w8a8")(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )


def validate_local_moe_ffn_w8a8_meta(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
    *,
    strict_routing_dtypes: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    """Validate static metadata for ``local_moe_ffn_w8a8`` without allocating tensors."""
    max_int32 = (1 << 31) - 1
    d_head, d_expert, top_k, d_hidden_sh, d_inter_sh, sh_max_tiles = 512, 2048, 8, 6144, 2048, 96
    for tensor in (x, topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(
            isinstance(tensor, torch.Tensor),
            lambda: "local_moe_ffn_w8a8 required arguments must be tensors",
        )
    torch._check(num_aic >= 1, lambda: "local_moe_ffn_w8a8 requires 1 <= num_aic <= 32")
    torch._check(num_aic <= 32, lambda: "local_moe_ffn_w8a8 requires 1 <= num_aic <= 32")
    for tensor in (topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(tensor.device == x.device, lambda: "local_moe_ffn_w8a8 routed tensors must share x.device")

    torch._check(x.dim() in (2, 3), lambda: "local_moe_ffn_w8a8 requires 2D or 3D x")
    torch._check(x.size(-1) == d_head, lambda: "local_moe_ffn_w8a8 requires x.size(-1) == 512")
    torch._check(x.dtype == torch.bfloat16, lambda: "local_moe_ffn_w8a8 requires BF16 x")

    squeeze_output = x.dim() == 2
    s_len = x.size(0)
    heads = 1 if squeeze_output else x.size(1)
    torch._check(s_len > 0, lambda: "local_moe_ffn_w8a8 requires S > 0")
    torch._check(heads >= 1, lambda: "local_moe_ffn_w8a8 requires 1 <= H <= 13")
    torch._check(heads <= 13, lambda: "local_moe_ffn_w8a8 requires 1 <= H <= 13")
    torch._check(num_experts >= 1, lambda: "local_moe_ffn_w8a8 requires 1 <= num_experts <= 256")
    torch._check(num_experts <= 256, lambda: "local_moe_ffn_w8a8 requires 1 <= num_experts <= 256")

    e_total = heads * num_experts
    torch._check(
        e_total <= 2 * num_aic * 96,
        lambda: "local_moe_ffn_w8a8 requires H * num_experts <= 2 * num_aic * 96",
    )
    torch._check(s_len <= max_int32 // heads, lambda: "local_moe_ffn_w8a8 S * H exceeds int32 limit")
    torch._check(s_len <= max_int32 - 15, lambda: "local_moe_ffn_w8a8 S exceeds int32 alignment limit")
    s_pad = ((s_len + 15) // 16) * 16
    torch._check(s_pad <= max_int32 // top_k, lambda: "local_moe_ffn_w8a8 S_pad * TOP_K exceeds int32 limit")
    s_pad_topk = s_pad * top_k
    torch._check(heads <= max_int32 // s_pad_topk, lambda: "local_moe_ffn_w8a8 H * S_pad_topk exceeds int32 limit")
    n_raw = heads * s_len * top_k
    n_cap = n_raw + 15 * e_total + 16
    torch._check(n_cap <= max_int32, lambda: "local_moe_ffn_w8a8 N_cap exceeds int32 row-index limit")
    t_cap = (n_raw + 255) // 256 + e_total + 16
    torch._check(t_cap <= max_int32 // 4, lambda: "local_moe_ffn_w8a8 T_cap * 4 exceeds int32 limit")

    validate_mhmoe_routing_dtypes(
        "local_moe_ffn_w8a8", topk_probs, topk_indices, strict_routing_dtypes=strict_routing_dtypes
    )
    if squeeze_output and topk_indices.dim() == 2:
        torch._check(topk_indices.size(0) == s_len, lambda: "topk_indices dim 0 must match S")
        torch._check(topk_indices.size(1) == top_k, lambda: "topk_indices last dim must match top_k")
    else:
        torch._check(topk_indices.dim() == 3, lambda: "topk_indices must be [H, S, top_k]")
        torch._check(topk_indices.size(0) == heads, lambda: "topk_indices dim 0 must match H")
        torch._check(topk_indices.size(1) == s_len, lambda: "topk_indices dim 1 must match S")
        torch._check(topk_indices.size(2) == top_k, lambda: "topk_indices last dim must match top_k")

    if squeeze_output and topk_probs.dim() == 2:
        torch._check(topk_probs.size(0) == s_len, lambda: "topk_probs dim 0 must match S")
        torch._check(topk_probs.size(1) == top_k, lambda: "topk_probs last dim must match top_k")
    else:
        torch._check(topk_probs.dim() == 3, lambda: "topk_probs must be [H, S, top_k]")
        torch._check(topk_probs.size(0) == heads, lambda: "topk_probs dim 0 must match H")
        torch._check(topk_probs.size(1) == s_len, lambda: "topk_probs dim 1 must match S")
        torch._check(topk_probs.size(2) == top_k, lambda: "topk_probs last dim must match top_k")

    for tensor, d0, d1 in (
        (w_gate, d_expert, d_head),
        (w_gate_scale, d_expert, d_head // 32),
        (w_up, d_expert, d_head),
        (w_up_scale, d_expert, d_head // 32),
        (w_down, d_head, d_expert),
        (w_down_scale, d_head, d_expert // 32),
    ):
        torch._check(tensor.is_contiguous(), lambda: "routed weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "routed weights/scales must be uint8")
        torch._check(tensor.dim() in (3, 4), lambda: "routed weights/scales must be 3D or 4D")
        if tensor.dim() == 3:
            torch._check(tensor.size(0) == e_total, lambda: "3D routed weight/scale dim 0 must equal H * E")
            torch._check(tensor.size(1) == d0, lambda: "3D routed weight/scale dim 1 mismatch")
            torch._check(tensor.size(2) == d1, lambda: "3D routed weight/scale dim 2 mismatch")
        else:
            torch._check(tensor.size(0) == heads, lambda: "4D routed weight/scale dim 0 must match H")
            torch._check(tensor.size(1) == num_experts, lambda: "4D routed weight/scale dim 1 must match E")
            torch._check(tensor.size(2) == d0, lambda: "4D routed weight/scale dim 2 mismatch")
            torch._check(tensor.size(3) == d1, lambda: "4D routed weight/scale dim 3 mismatch")

    out_shape = (s_len, d_head) if squeeze_output else (s_len, heads, d_head)
    if x_shared is None:
        torch._check(
            w_shared_fc1 is None
            and w_shared_fc1_scale is None
            and w_shared_fc2 is None
            and w_shared_fc2_scale is None
            and shared_group_sizes is None,
            lambda: "shared weights/scales/group_sizes must all be None when x_shared is None",
        )
        return out_shape, (0, d_hidden_sh)

    torch._check(isinstance(x_shared, torch.Tensor), lambda: "x_shared must be a torch.Tensor or None")
    torch._check(x_shared.device == x.device, lambda: "x_shared must share x.device")
    torch._check(x_shared.dim() == 2, lambda: "x_shared must be 2D")
    torch._check(x_shared.size(1) == d_hidden_sh, lambda: "x_shared last dim mismatch")
    torch._check(x_shared.dtype == torch.bfloat16, lambda: "x_shared must be BF16")
    m_sh = x_shared.size(0)
    torch._check(m_sh >= 0, lambda: "M_sh must be nonnegative")
    torch._check(m_sh <= max_int32 // d_hidden_sh, lambda: "x_shared elements exceed int32 offset limit")

    torch._check(
        isinstance(w_shared_fc1, torch.Tensor)
        and isinstance(w_shared_fc1_scale, torch.Tensor)
        and isinstance(w_shared_fc2, torch.Tensor)
        and isinstance(w_shared_fc2_scale, torch.Tensor),
        lambda: "all shared weight/scale tensors must be provided when x_shared is set",
    )
    for tensor in (w_shared_fc1, w_shared_fc1_scale, w_shared_fc2, w_shared_fc2_scale):
        torch._check(tensor.device == x.device, lambda: "shared weights/scales must share x.device")
        torch._check(tensor.is_contiguous(), lambda: "shared weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "shared weights/scales must be uint8")
        torch._check(tensor.dim() == 3, lambda: "shared weights/scales must be 3D")

    n_shared = w_shared_fc1.size(0)
    sh_fc1_rows = 2 * d_inter_sh
    torch._check(n_shared >= 1, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(n_shared <= 4, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(w_shared_fc1.size(1) == sh_fc1_rows, lambda: "w_shared_fc1 dim 1 mismatch")
    torch._check(w_shared_fc1.size(2) == d_hidden_sh, lambda: "w_shared_fc1 dim 2 mismatch")
    torch._check(w_shared_fc1_scale.size(0) == n_shared, lambda: "w_shared_fc1_scale dim 0 must match N")
    torch._check(w_shared_fc1_scale.size(1) == sh_fc1_rows, lambda: "w_shared_fc1_scale dim 1 mismatch")
    torch._check(w_shared_fc1_scale.size(2) == d_hidden_sh // 32, lambda: "w_shared_fc1_scale dim 2 mismatch")
    torch._check(w_shared_fc2.size(0) == n_shared, lambda: "w_shared_fc2 dim 0 must match N")
    torch._check(w_shared_fc2.size(1) == d_hidden_sh, lambda: "w_shared_fc2 dim 1 mismatch")
    torch._check(w_shared_fc2.size(2) == d_inter_sh, lambda: "w_shared_fc2 dim 2 mismatch")
    torch._check(w_shared_fc2_scale.size(0) == n_shared, lambda: "w_shared_fc2_scale dim 0 must match N")
    torch._check(w_shared_fc2_scale.size(1) == d_hidden_sh, lambda: "w_shared_fc2_scale dim 1 mismatch")
    torch._check(w_shared_fc2_scale.size(2) == d_inter_sh // 32, lambda: "w_shared_fc2_scale dim 2 mismatch")

    if shared_group_sizes is None:
        torch._check(n_shared == 1, lambda: "shared_group_sizes is required when N > 1")
        m0, m1, m2 = m_sh, 0, 0
    else:
        n_groups = len(shared_group_sizes)
        torch._check(1 <= n_groups <= 3, lambda: "shared_group_sizes must have 1 to 3 entries")
        torch._check(n_shared == 1 + n_groups, lambda: "N must equal 1 + len(shared_group_sizes)")
        m0 = shared_group_sizes[0]
        m1 = shared_group_sizes[1] if n_groups > 1 else 0
        m2 = shared_group_sizes[2] if n_groups > 2 else 0
        torch._check(m0 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m1 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m2 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m0 + m1 + m2 == m_sh, lambda: "shared_group_sizes must sum to M_sh")

    total_sh_tiles = (m0 + 127) // 128 + (m1 + 127) // 128 + (m2 + 127) // 128
    m_max = (total_sh_tiles + num_aic - 1) // num_aic
    torch._check(m_max <= sh_max_tiles, lambda: "M_max shared tiles/AIC exceeds kernel limit")
    n_sh_stripes = (2 * (d_expert // 128)) if shared_group_sizes is not None else (d_expert // 128)
    torch._check(
        num_aic * m_max * (n_sh_stripes // 2) <= max_int32 // (128 * 256),
        lambda: "sh_h_ws elements exceed int32 offset limit",
    )

    return out_shape, (m_sh, d_hidden_sh)


@register_ops.register_mindie_fake_op("local_moe_ffn_w8a8")
def local_moe_ffn_w8a8_fake(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_shape, out_sh_shape = validate_local_moe_ffn_w8a8_meta(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )
    sh_ref = x if x_shared is None else x_shared
    return (
        x.new_empty(out_shape, dtype=torch.bfloat16),
        sh_ref.new_empty(out_sh_shape, dtype=torch.bfloat16),
    )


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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend 950 W4A4 (all-layer MXFP4) local MoE FFN op."""
    return getattr(torch.ops.mindiesd, "local_moe_ffn_w4a4")(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )


def validate_local_moe_ffn_w4a4_meta(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
    *,
    strict_routing_dtypes: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, int]]:
    """Validate static metadata for ``local_moe_ffn_w4a4`` without allocating tensors."""
    max_int32 = (1 << 31) - 1
    d_head, d_expert, top_k, d_hidden_sh, d_inter_sh, sh_max_tiles = 512, 2048, 8, 6144, 2048, 96
    for tensor in (x, topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(
            isinstance(tensor, torch.Tensor),
            lambda: "local_moe_ffn_w4a4 required arguments must be tensors",
        )
    torch._check(num_aic >= 1, lambda: "local_moe_ffn_w4a4 requires 1 <= num_aic <= 32")
    torch._check(num_aic <= 32, lambda: "local_moe_ffn_w4a4 requires 1 <= num_aic <= 32")
    for tensor in (topk_probs, topk_indices, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale):
        torch._check(tensor.device == x.device, lambda: "local_moe_ffn_w4a4 routed tensors must share x.device")

    torch._check(x.dim() in (2, 3), lambda: "local_moe_ffn_w4a4 requires 2D or 3D x")
    torch._check(x.size(-1) == d_head, lambda: "local_moe_ffn_w4a4 requires x.size(-1) == 512")
    torch._check(x.dtype == torch.bfloat16, lambda: "local_moe_ffn_w4a4 requires BF16 x")

    squeeze_output = x.dim() == 2
    s_len = x.size(0)
    heads = 1 if squeeze_output else x.size(1)
    torch._check(s_len > 0, lambda: "local_moe_ffn_w4a4 requires S > 0")
    torch._check(heads >= 1, lambda: "local_moe_ffn_w4a4 requires 1 <= H <= 13")
    torch._check(heads <= 13, lambda: "local_moe_ffn_w4a4 requires 1 <= H <= 13")
    torch._check(num_experts >= 1, lambda: "local_moe_ffn_w4a4 requires 1 <= num_experts <= 256")
    torch._check(num_experts <= 256, lambda: "local_moe_ffn_w4a4 requires 1 <= num_experts <= 256")

    e_total = heads * num_experts
    torch._check(
        e_total <= 2 * num_aic * 96,
        lambda: "local_moe_ffn_w4a4 requires H * num_experts <= 2 * num_aic * 96",
    )
    torch._check(s_len <= max_int32 // heads, lambda: "local_moe_ffn_w4a4 S * H exceeds int32 limit")
    torch._check(
        (s_len * heads - 1) <= max_int32 // d_head,
        lambda: "local_moe_ffn_w4a4 x_flat/out_routed row-start offset exceeds int32 limit",
    )
    torch._check(s_len <= max_int32 - 15, lambda: "local_moe_ffn_w4a4 S exceeds int32 alignment limit")
    s_pad = ((s_len + 15) // 16) * 16
    torch._check(s_pad <= max_int32 // top_k, lambda: "local_moe_ffn_w4a4 S_pad * TOP_K exceeds int32 limit")
    s_pad_topk = s_pad * top_k
    torch._check(heads <= max_int32 // s_pad_topk, lambda: "local_moe_ffn_w4a4 H * S_pad_topk exceeds int32 limit")
    n_raw = heads * s_len * top_k
    n_cap = n_raw + 15 * e_total + 16
    torch._check(n_cap <= max_int32, lambda: "local_moe_ffn_w4a4 N_cap exceeds int32 row-index limit")
    t_cap = (n_raw + 255) // 256 + e_total + 16
    torch._check(t_cap <= max_int32 // 4, lambda: "local_moe_ffn_w4a4 T_cap * 4 exceeds int32 limit")

    validate_mhmoe_routing_dtypes(
        "local_moe_ffn_w4a4", topk_probs, topk_indices, strict_routing_dtypes=strict_routing_dtypes
    )
    if squeeze_output and topk_indices.dim() == 2:
        torch._check(topk_indices.size(0) == s_len, lambda: "topk_indices dim 0 must match S")
        torch._check(topk_indices.size(1) == top_k, lambda: "topk_indices last dim must match top_k")
    else:
        torch._check(topk_indices.dim() == 3, lambda: "topk_indices must be [H, S, top_k]")
        torch._check(topk_indices.size(0) == heads, lambda: "topk_indices dim 0 must match H")
        torch._check(topk_indices.size(1) == s_len, lambda: "topk_indices dim 1 must match S")
        torch._check(topk_indices.size(2) == top_k, lambda: "topk_indices last dim must match top_k")

    if squeeze_output and topk_probs.dim() == 2:
        torch._check(topk_probs.size(0) == s_len, lambda: "topk_probs dim 0 must match S")
        torch._check(topk_probs.size(1) == top_k, lambda: "topk_probs last dim must match top_k")
    else:
        torch._check(topk_probs.dim() == 3, lambda: "topk_probs must be [H, S, top_k]")
        torch._check(topk_probs.size(0) == heads, lambda: "topk_probs dim 0 must match H")
        torch._check(topk_probs.size(1) == s_len, lambda: "topk_probs dim 1 must match S")
        torch._check(topk_probs.size(2) == top_k, lambda: "topk_probs last dim must match top_k")

    for tensor, d0, d1 in (
        (w_gate, d_expert, d_head // 2),
        (w_gate_scale, d_expert, d_head // 32),
        (w_up, d_expert, d_head // 2),
        (w_up_scale, d_expert, d_head // 32),
        (w_down, d_head, d_expert // 2),
        (w_down_scale, d_head, d_expert // 32),
    ):
        torch._check(tensor.is_contiguous(), lambda: "routed weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "routed weights/scales must be uint8")
        torch._check(tensor.dim() in (3, 4), lambda: "routed weights/scales must be 3D or 4D")
        if tensor.dim() == 3:
            torch._check(tensor.size(0) == e_total, lambda: "3D routed weight/scale dim 0 must equal H * E")
            torch._check(tensor.size(1) == d0, lambda: "3D routed weight/scale dim 1 mismatch")
            torch._check(tensor.size(2) == d1, lambda: "3D routed weight/scale dim 2 mismatch")
        else:
            torch._check(tensor.size(0) == heads, lambda: "4D routed weight/scale dim 0 must match H")
            torch._check(tensor.size(1) == num_experts, lambda: "4D routed weight/scale dim 1 must match E")
            torch._check(tensor.size(2) == d0, lambda: "4D routed weight/scale dim 2 mismatch")
            torch._check(tensor.size(3) == d1, lambda: "4D routed weight/scale dim 3 mismatch")

    out_shape = (s_len, d_head) if squeeze_output else (s_len, heads, d_head)
    if x_shared is None:
        torch._check(
            w_shared_fc1 is None
            and w_shared_fc1_scale is None
            and w_shared_fc2 is None
            and w_shared_fc2_scale is None
            and shared_group_sizes is None,
            lambda: "shared weights/scales/group_sizes must all be None when x_shared is None",
        )
        return out_shape, (0, d_hidden_sh)

    torch._check(isinstance(x_shared, torch.Tensor), lambda: "x_shared must be a torch.Tensor or None")
    torch._check(x_shared.device == x.device, lambda: "x_shared must share x.device")
    torch._check(x_shared.dim() == 2, lambda: "x_shared must be 2D")
    torch._check(x_shared.size(1) == d_hidden_sh, lambda: "x_shared last dim mismatch")
    torch._check(x_shared.dtype == torch.bfloat16, lambda: "x_shared must be BF16")
    m_sh = x_shared.size(0)
    torch._check(m_sh >= 0, lambda: "M_sh must be nonnegative")
    torch._check(m_sh <= max_int32 // d_hidden_sh, lambda: "x_shared elements exceed int32 offset limit")

    torch._check(
        isinstance(w_shared_fc1, torch.Tensor)
        and isinstance(w_shared_fc1_scale, torch.Tensor)
        and isinstance(w_shared_fc2, torch.Tensor)
        and isinstance(w_shared_fc2_scale, torch.Tensor),
        lambda: "all shared weight/scale tensors must be provided when x_shared is set",
    )
    for tensor in (w_shared_fc1, w_shared_fc1_scale, w_shared_fc2, w_shared_fc2_scale):
        torch._check(tensor.device == x.device, lambda: "shared weights/scales must share x.device")
        torch._check(tensor.is_contiguous(), lambda: "shared weights/scales must be contiguous")
        torch._check(tensor.dtype == torch.uint8, lambda: "shared weights/scales must be uint8")
        torch._check(tensor.dim() == 3, lambda: "shared weights/scales must be 3D")

    n_shared = w_shared_fc1.size(0)
    sh_fc1_rows = 2 * d_inter_sh
    torch._check(n_shared >= 1, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(n_shared <= 4, lambda: "requires 1 <= N <= 4 shared experts")
    torch._check(w_shared_fc1.size(1) == sh_fc1_rows, lambda: "w_shared_fc1 dim 1 mismatch")
    torch._check(w_shared_fc1.size(2) == d_hidden_sh // 2, lambda: "w_shared_fc1 dim 2 mismatch")
    torch._check(w_shared_fc1_scale.size(0) == n_shared, lambda: "w_shared_fc1_scale dim 0 must match N")
    torch._check(w_shared_fc1_scale.size(1) == sh_fc1_rows, lambda: "w_shared_fc1_scale dim 1 mismatch")
    torch._check(w_shared_fc1_scale.size(2) == d_hidden_sh // 32, lambda: "w_shared_fc1_scale dim 2 mismatch")
    torch._check(w_shared_fc2.size(0) == n_shared, lambda: "w_shared_fc2 dim 0 must match N")
    torch._check(w_shared_fc2.size(1) == d_hidden_sh, lambda: "w_shared_fc2 dim 1 mismatch")
    torch._check(w_shared_fc2.size(2) == d_inter_sh // 2, lambda: "w_shared_fc2 dim 2 mismatch")
    torch._check(w_shared_fc2_scale.size(0) == n_shared, lambda: "w_shared_fc2_scale dim 0 must match N")
    torch._check(w_shared_fc2_scale.size(1) == d_hidden_sh, lambda: "w_shared_fc2_scale dim 1 mismatch")
    torch._check(w_shared_fc2_scale.size(2) == d_inter_sh // 32, lambda: "w_shared_fc2_scale dim 2 mismatch")

    if shared_group_sizes is None:
        torch._check(n_shared == 1, lambda: "shared_group_sizes is required when N > 1")
        m0, m1, m2 = m_sh, 0, 0
    else:
        n_groups = len(shared_group_sizes)
        torch._check(1 <= n_groups <= 3, lambda: "shared_group_sizes must have 1 to 3 entries")
        torch._check(n_shared == 1 + n_groups, lambda: "N must equal 1 + len(shared_group_sizes)")
        m0 = shared_group_sizes[0]
        m1 = shared_group_sizes[1] if n_groups > 1 else 0
        m2 = shared_group_sizes[2] if n_groups > 2 else 0
        torch._check(m0 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m1 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m2 >= 0, lambda: "shared_group_sizes must be nonnegative")
        torch._check(m0 + m1 + m2 == m_sh, lambda: "shared_group_sizes must sum to M_sh")

    total_sh_tiles = (m0 + 127) // 128 + (m1 + 127) // 128 + (m2 + 127) // 128
    m_max = (total_sh_tiles + num_aic - 1) // num_aic
    torch._check(m_max <= sh_max_tiles, lambda: "M_max shared tiles/AIC exceeds kernel limit")
    n_sh_stripes = (2 * (d_expert // 128)) if shared_group_sizes is not None else (d_expert // 128)
    sh_m_slots = num_aic * m_max
    torch._check(
        sh_m_slots * (n_sh_stripes // 4) <= max_int32 // (128 * 256),
        lambda: "sh_h_ws elements exceed int32 offset limit",
    )
    torch._check(
        sh_m_slots <= max_int32 // (128 * 128),
        lambda: "sh_scale_ws elements exceed int32 offset limit",
    )

    return out_shape, (m_sh, d_hidden_sh)


@register_ops.register_mindie_fake_op("local_moe_ffn_w4a4")
def local_moe_ffn_w4a4_fake(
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
    x_shared: Optional[torch.Tensor] = None,
    w_shared_fc1: Optional[torch.Tensor] = None,
    w_shared_fc1_scale: Optional[torch.Tensor] = None,
    w_shared_fc2: Optional[torch.Tensor] = None,
    w_shared_fc2_scale: Optional[torch.Tensor] = None,
    shared_group_sizes: Optional[List[int]] = None,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_shape, out_sh_shape = validate_local_moe_ffn_w4a4_meta(
        x,
        topk_probs,
        topk_indices,
        num_experts,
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
        shared_group_sizes,
        num_aic,
    )
    sh_ref = x if x_shared is None else x_shared
    return (
        x.new_empty(out_shape, dtype=torch.bfloat16),
        sh_ref.new_empty(out_sh_shape, dtype=torch.bfloat16),
    )


def moe_gating_top_k(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: Optional[torch.Tensor] = None,
    expert_bias: Optional[torch.Tensor] = None,
    num_experts: int = 0,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = 4.9,
    norm_eps: float = 1e-12,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Ascend 950 fused multi-head MoE router (Batched MatMul + Sigmoid + Top-K)."""
    return getattr(torch.ops.mindiesd, "moe_gating_top_k")(
        x_heads,
        gate_hi,
        gate_lo,
        expert_bias,
        num_experts,
        top_k,
        route_norm,
        route_scale,
        norm_eps,
        num_aic,
    )


def validate_moe_gating_top_k_meta(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: Optional[torch.Tensor] = None,
    expert_bias: Optional[torch.Tensor] = None,
    num_experts: int = 0,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = 4.9,
    norm_eps: float = 1e-12,
    num_aic: int = 28,
) -> Tuple[int, int, int]:
    """Validate static metadata for ``moe_gating_top_k`` without allocating tensors."""
    _ = route_norm
    max_int32 = (1 << 31) - 1
    for tensor in (x_heads, gate_hi):
        torch._check(isinstance(tensor, torch.Tensor), lambda: "moe_gating_top_k required arguments must be tensors")
    torch._check(num_aic >= 1, lambda: "moe_gating_top_k requires 1 <= num_aic <= 32")
    torch._check(num_aic <= 32, lambda: "moe_gating_top_k requires 1 <= num_aic <= 32")
    torch._check(x_heads.dim() == 3, lambda: "moe_gating_top_k requires 3D x_heads [S, H, D]")
    torch._check(x_heads.dtype == torch.bfloat16, lambda: "moe_gating_top_k requires BF16 x_heads")
    torch._check(gate_hi.device == x_heads.device, lambda: "moe_gating_top_k gate_hi must share x_heads.device")
    torch._check(gate_hi.is_contiguous(), lambda: "moe_gating_top_k gate_hi must be contiguous")
    torch._check(gate_hi.dtype == torch.bfloat16, lambda: "moe_gating_top_k requires BF16 gate_hi")

    s_len = x_heads.size(0)
    heads = x_heads.size(1)
    d_head = x_heads.size(2)
    torch._check(s_len > 0, lambda: "moe_gating_top_k requires S > 0")
    torch._check(heads > 0, lambda: "moe_gating_top_k requires H > 0")
    torch._check(d_head > 0, lambda: "moe_gating_top_k requires D > 0")
    torch._check(num_experts >= 0, lambda: "moe_gating_top_k requires num_experts >= 0")

    torch._check(gate_hi.dim() in (2, 3), lambda: "moe_gating_top_k gate_hi must be 2D [H*E, D] or 3D [H, E, D]")
    if gate_hi.dim() == 3:
        torch._check(gate_hi.size(0) == heads, lambda: "moe_gating_top_k 3D gate_hi dim 0 must match H")
        torch._check(gate_hi.size(2) == d_head, lambda: "moe_gating_top_k 3D gate_hi dim 2 must match D")
        resolved_e = gate_hi.size(1)
    else:
        torch._check(gate_hi.size(1) == d_head, lambda: "moe_gating_top_k 2D gate_hi dim 1 must match D")
        torch._check(gate_hi.size(0) % heads == 0, lambda: "moe_gating_top_k 2D gate_hi dim 0 must be divisible by H")
        resolved_e = gate_hi.size(0) // heads

    torch._check(resolved_e > 0, lambda: "moe_gating_top_k requires E > 0")
    if num_experts > 0:
        torch._check(resolved_e == num_experts, lambda: "moe_gating_top_k inferred E must match num_experts")

    torch._check(top_k >= 1, lambda: "moe_gating_top_k requires 1 <= top_k <= min(E, 64)")
    torch._check(top_k <= 64, lambda: "moe_gating_top_k requires 1 <= top_k <= min(E, 64)")
    torch._check(top_k <= resolved_e, lambda: "moe_gating_top_k requires top_k <= E")

    try:
        route_scale_f64 = float(route_scale)
        route_scale_fp32 = struct.unpack("<f", struct.pack("<f", route_scale_f64))[0]
    except OverflowError:
        route_scale_f64 = math.inf
        route_scale_fp32 = math.inf
    torch._check(
        math.isfinite(route_scale_f64) and math.isfinite(route_scale_fp32),
        lambda: "moe_gating_top_k route_scale must be finite in FP32",
    )

    try:
        norm_eps_f64 = float(norm_eps)
        norm_eps_fp32 = struct.unpack("<f", struct.pack("<f", norm_eps_f64))[0]
    except OverflowError:
        norm_eps_f64 = math.inf
        norm_eps_fp32 = math.inf
    torch._check(
        math.isfinite(norm_eps_f64) and math.isfinite(norm_eps_fp32) and norm_eps_fp32 > 0.0,
        lambda: "moe_gating_top_k norm_eps must be finite and positive in FP32",
    )

    hd = heads * d_head
    he = heads * resolved_e
    hs = heads * s_len
    tiles_per_h = (s_len + 127) // 128
    torch._check(hd <= max_int32, lambda: "moe_gating_top_k H*D exceeds int32 limit")
    torch._check(s_len * hd <= max_int32, lambda: "moe_gating_top_k S*H*D exceeds int32 limit")
    torch._check(he <= max_int32, lambda: "moe_gating_top_k H*E exceeds int32 limit")
    torch._check(he * d_head <= max_int32, lambda: "moe_gating_top_k H*E*D exceeds int32 limit")
    torch._check(hs <= max_int32, lambda: "moe_gating_top_k H*S exceeds int32 limit")
    torch._check(hs * top_k <= max_int32, lambda: "moe_gating_top_k H*S*K exceeds int32 limit")
    torch._check(heads * tiles_per_h <= max_int32, lambda: "moe_gating_top_k H*ceil(S/128) exceeds int32 limit")

    if gate_lo is not None:
        torch._check(isinstance(gate_lo, torch.Tensor), lambda: "moe_gating_top_k gate_lo must be a tensor or None")
        torch._check(gate_lo.device == x_heads.device, lambda: "moe_gating_top_k gate_lo must share x_heads.device")
        torch._check(gate_lo.is_contiguous(), lambda: "moe_gating_top_k gate_lo must be contiguous")
        torch._check(gate_lo.dtype == torch.bfloat16, lambda: "moe_gating_top_k requires BF16 gate_lo")
        torch._check(gate_lo.dim() in (2, 3), lambda: "moe_gating_top_k gate_lo must be 2D [H*E, D] or 3D [H, E, D]")
        if gate_lo.dim() == 3:
            torch._check(gate_lo.size(0) == heads, lambda: "moe_gating_top_k 3D gate_lo dim 0 must match H")
            torch._check(gate_lo.size(1) == resolved_e, lambda: "moe_gating_top_k 3D gate_lo dim 1 must match E")
            torch._check(gate_lo.size(2) == d_head, lambda: "moe_gating_top_k 3D gate_lo dim 2 must match D")
        else:
            torch._check(gate_lo.size(0) == he, lambda: "moe_gating_top_k 2D gate_lo dim 0 must equal H*E")
            torch._check(gate_lo.size(1) == d_head, lambda: "moe_gating_top_k 2D gate_lo dim 1 must match D")

    if expert_bias is not None:
        torch._check(
            isinstance(expert_bias, torch.Tensor),
            lambda: "moe_gating_top_k expert_bias must be a tensor or None",
        )
        torch._check(
            expert_bias.device == x_heads.device,
            lambda: "moe_gating_top_k expert_bias must share x_heads.device",
        )
        torch._check(expert_bias.is_contiguous(), lambda: "moe_gating_top_k expert_bias must be contiguous")
        torch._check(expert_bias.dtype == torch.float32, lambda: "moe_gating_top_k requires FP32 expert_bias")
        torch._check(expert_bias.dim() in (1, 2), lambda: "moe_gating_top_k expert_bias must be 1D [H*E] or 2D [H, E]")
        if expert_bias.dim() == 2:
            torch._check(expert_bias.size(0) == heads, lambda: "moe_gating_top_k 2D expert_bias dim 0 must match H")
            torch._check(
                expert_bias.size(1) == resolved_e, lambda: "moe_gating_top_k 2D expert_bias dim 1 must match E"
            )
        else:
            torch._check(expert_bias.size(0) == he, lambda: "moe_gating_top_k 1D expert_bias dim 0 must equal H*E")

    return (heads, s_len, top_k)


@register_ops.register_mindie_fake_op("moe_gating_top_k")
def moe_gating_top_k_fake(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: Optional[torch.Tensor] = None,
    expert_bias: Optional[torch.Tensor] = None,
    num_experts: int = 0,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = 4.9,
    norm_eps: float = 1e-12,
    num_aic: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_shape = validate_moe_gating_top_k_meta(
        x_heads,
        gate_hi,
        gate_lo,
        expert_bias,
        num_experts,
        top_k,
        route_norm,
        route_scale,
        norm_eps,
        num_aic,
    )
    return (
        x_heads.new_empty(out_shape, dtype=torch.float32),
        x_heads.new_empty(out_shape, dtype=torch.int32),
    )

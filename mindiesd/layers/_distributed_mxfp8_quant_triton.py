# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""A5 MXFP8 V encoding for a BF16 BSND shard. Groups use global RF row numbers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_v(
    X,
    MAXIMA,
    first,
    lead,
    valid,
    H: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
):
    pid = tl.program_id(0)
    head = (pid % H).to(tl.int64)
    group = pid // H
    rows = group * 32 + tl.arange(0, 32) - lead
    dims = tl.arange(0, 128).to(tl.int64)
    src = rows[:, None].to(tl.int64) * ST + head * SH + dims[None, :] * SD
    x = tl.load(X + src, (rows[:, None] >= 0) & (rows[:, None] < valid), other=0.0)
    peak = tl.max(tl.abs(x.to(tl.float32)), axis=0)
    tl.store(MAXIMA + ((first + group) * H + head) * 128 + dims, peak)


@triton.jit
def _e8m0(peak):
    # MAX over BF16 values stored in FP32 is exact. Keep the reserved non-finite code.
    exponent = (peak.to(tl.int32, bitcast=True) >> 23) & 255
    return tl.where(exponent == 255, 255, tl.maximum(exponent - 8, 0))


@triton.jit
def _encode_scales(MAXIMA, PAIRS, groups, H: tl.constexpr, B: tl.constexpr):
    pair = tl.program_id(0) // tl.cdiv(H * 128, B)
    col = tl.program_id(0) % tl.cdiv(H * 128, B) * B + tl.arange(0, B)
    live = col < H * 128
    src = pair * 2 * H * 128 + col
    even = tl.load(MAXIMA + src, live, other=0.0)
    odd = tl.load(MAXIMA + src + H * 128, live & (pair * 2 + 1 < groups), other=0.0)
    # A5 stores the even group in the low byte. EQBSA expects [H, pairs, D, 2].
    dst = (col // 128 * ((groups + 1) // 2) + pair) * 128 + col % 128
    tl.store(PAIRS + dst, _e8m0(even) | (_e8m0(odd) << 8), live)


@triton.jit
def _encode_v(
    X,
    PAIRS,
    OUT,
    first,
    lead,
    valid,
    rows,
    pairs,
    H: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
):
    pid = tl.program_id(0)
    head = (pid % H).to(tl.int64)
    group = first + pid // H
    row = pid // H * 32 + tl.arange(0, 32) - lead
    dims = tl.arange(0, 128).to(tl.int64)
    idx = (head * pairs + group // 2) * 128 + dims
    codes = tl.load(PAIRS + idx, group // 2 < pairs, other=0).to(tl.int32)
    code = (codes >> ((group % 2) * 8)) & 255
    # 2**(127 - code), constructed exactly to avoid approximate division.
    inv = ((254 - tl.minimum(code, 254)) << 23).to(tl.float32, bitcast=True)
    src = row[:, None].to(tl.int64) * ST + head * SH + dims[None, :] * SD
    x = tl.load(X + src, (row[:, None] >= 0) & (row[:, None] < valid), other=0.0).to(tl.float32)
    value = tl.minimum(tl.maximum(x * inv[None, :], -448.0), 448.0)
    value = tl.where(code[None, :] == 255, 0.0, value)
    dst = (row[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    tl.store(OUT + dst, value.to(OUT.dtype.element_ty), (row[:, None] >= 0) & (row[:, None] < rows))


def reduce_mxfp8_v(value, start, valid, groups):
    """Emit the same full FP32 table for the existing MAX collective, without padding V."""
    heads = value.shape[2]
    maxima = value.new_zeros((groups, heads, 128), dtype=torch.float32)
    if valid:
        first, lead = divmod(start, 32)
        grid = (triton.cdiv(lead + valid, 32) * heads,)
        _reduce_v[grid](value, maxima, first, lead, valid, heads, *value.stride()[1:])
    return maxima


def encode_mxfp8_v_scales(maxima):
    """Write adjacent E8M0 bytes directly in the global EQBSA scale layout."""
    groups, heads, dim = maxima.shape
    pairs = triton.cdiv(groups, 2)
    out = maxima.new_empty((heads, pairs, dim), dtype=torch.int16)
    _encode_scales[(pairs * triton.cdiv(heads * dim, 1024),)](maxima, out, groups, heads, 1024)
    return out.view(torch.uint8).unflatten(-1, (dim, 2))


def encode_mxfp8_v(value, scales, start, valid):
    """Read the aligned scales for this shard and write contiguous E4M3, including zero padding."""
    _, rows, heads, _ = value.shape
    first, lead = divmod(start, 32)
    out = value.new_empty(value.shape, dtype=torch.float8_e4m3fn)
    grid = (triton.cdiv(lead + rows, 32) * heads,)
    _encode_v[grid](
        value,
        scales.view(torch.int16),
        out,
        first,
        lead,
        valid,
        rows,
        scales.size(1),
        heads,
        *value.stride()[1:],
    )
    return out

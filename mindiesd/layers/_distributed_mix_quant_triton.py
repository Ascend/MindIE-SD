# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""A5 Mix encoders for a single BF16 BSND shard. Output stays in local token order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice


@triton.jit
def _divide(x, scale):
    # Refine the quotient before INT8 / E4M3 rounding (especially half-way values).
    divisor = tl.where(scale == 0, 1.0, scale)
    initial = x / divisor
    return initial + tl.fma(-initial, divisor, x) / divisor


@triton.jit
def _qk_tile(X, rows, head, live, ST: tl.constexpr, SH: tl.constexpr, SD: tl.constexpr):
    dims = tl.arange(0, 128)
    src = rows[:, None].to(tl.int64) * ST + head.to(tl.int64) * SH + dims[None, :].to(tl.int64) * SD
    return tl.load(X + src, live[:, None], other=0.0).to(tl.float32)


@triton.jit
def _write_qk(OUT, x, step, rows, head, store, H: tl.constexpr):
    result = libdevice.rint(_divide(x, step))
    dst = (rows[:, None].to(tl.int64) * H + head) * 128 + tl.arange(0, 128)[None, :]
    tl.store(OUT + dst, result.to(tl.int8), store[:, None])


@triton.jit
def _reduce_encode_mix_qk_kernel(
    X,
    SCALES,
    MAXIMA,
    OUT,
    valid,
    start,
    left,
    right,
    index,
    N: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
):
    # One program owns the local intersection of a global 64-row group with one head.
    tile = tl.program_id(0)
    group, head = tile // H, tile % H
    base = group * 64 - start % 64
    rows = base + tl.arange(0, 64)
    live = (rows >= 0) & (rows < valid)
    x = _qk_tile(X, rows, head, live, ST, SH, SD)
    peak = tl.max(tl.max(tl.abs(x), 1), 0)
    last = (start % 64 + valid - 1) // 64
    slot = tl.where(group == 0, left, -1)
    slot = tl.where(group == last, right, slot)
    if slot >= 0:
        # The global scale is not known yet. Do not encode this fragment twice.
        tl.store(MAXIMA + (slot * 2 + index) * H + head, peak)
    else:
        step = peak * (1.0 / 127.0)
        if base < valid:
            tl.store(SCALES + (start // 64 + group).to(tl.int64) * H + head, step)
        _write_qk(OUT, x, step, rows, head, (rows >= 0) & (rows < N), H)


@triton.jit
def _encode_mix_qk_boundary_kernel(
    Q,
    K,
    Q8,
    K8,
    QS,
    KS,
    EDGES,
    start,
    valid,
    left,
    right,
    H: tl.constexpr,
    N: tl.constexpr,
    QT: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KT: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
):
    tile = tl.program_id(0)
    # A shard can touch at most two distinct split groups, even for tiny shards.
    use_left = (tile // (2 * H) == 0) & (left >= 0)
    slot = tl.where(use_left, left, right)
    block = tl.where(use_left, start // 64, (start + valid - 1) // 64)
    rows = block * 64 - start + tl.arange(0, 64)
    live = (rows >= 0) & (rows < valid)
    head = tile % H
    peak = tl.load(EDGES + slot * (2 * H) + tile % (2 * H))
    step = peak * (1.0 / 127.0)
    store = (rows >= 0) & (rows < N)
    offset = block.to(tl.int64) * H + head
    if tile // H % 2 == 0:
        x = _qk_tile(Q, rows, head, live, QT, QH, QD)
        tl.store(QS + offset, step)
        _write_qk(Q8, x, step, rows, head, store, H)
    else:
        x = _qk_tile(K, rows, head, live, KT, KH, KD)
        tl.store(KS + offset, step)
        _write_qk(K8, x, step, rows, head, store, H)


@triton.jit
def _encode_mix_v_kernel(
    X,
    SCALES,
    OUT,
    valid,
    N: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    R: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = (tile // H * R + tl.arange(0, R)).to(tl.int64)
    head = (tile % H).to(tl.int64)
    dims = tl.arange(0, 128).to(tl.int64)
    scale = tl.load(SCALES + head * 128 + dims)
    src = rows[:, None] * ST + head * SH + dims[None, :] * SD
    x = tl.load(X + src, rows[:, None] < valid, other=0.0).to(tl.float32)
    y = _divide(x, scale[None, :])
    result = tl.minimum(tl.maximum(y, -448.0), 448.0)
    # Quotient refinement can turn a valid -0 into +0. Padding must remain +0.
    result = tl.where(x == 0.0, x, result)
    dst = (rows[:, None] * H + head) * 128 + dims[None, :]
    tl.store(OUT + dst, result.to(OUT.dtype.element_ty), rows[:, None] < N)


def encode_mix_qk(value, scales, maxima, index, start, valid, slots):
    """Write complete groups now, retaining only partial maxima for shared groups."""
    _, rows, heads, _ = value.shape
    out = torch.empty(value.shape, dtype=torch.int8, device=value.device)
    groups = triton.cdiv(start % 64 + rows, 64)
    left, right = slots or (-1, -1)
    _reduce_encode_mix_qk_kernel[(groups * heads,)](
        value, scales, maxima, out, valid, start, left, right, index, rows, heads, *value.stride()[1:]
    )
    return out


def encode_mix_qk_boundary(q, k, q8, k8, qs, ks, edges, start, valid, slots):
    """Finish both operands from the original BF16 shard after the existing shared MAX."""
    _, rows, heads, _ = q.shape
    left, right = slots
    count = 1 + int(left >= 0 and right >= 0 and left != right)
    _encode_mix_qk_boundary_kernel[(count * 2 * heads,)](
        q, k, q8, k8, qs, ks, edges, start, valid, left, right, heads, rows, *q.stride()[1:], *k.stride()[1:]
    )


def encode_mix_v(value, scales, valid):
    """Use the global per-channel V scale, writing zero bytes for padding."""
    _, rows, heads, _ = value.shape
    out = torch.empty(value.shape, dtype=torch.float8_e4m3fn, device=value.device)
    grid = (triton.cdiv(rows, 64) * heads,)
    _encode_mix_v_kernel[grid](value, scales, out, valid, rows, heads, *value.stride()[1:], 64)
    return out

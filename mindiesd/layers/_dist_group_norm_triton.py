# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend vector kernels for eager spatial GroupNorm."""

from functools import cache
from math import gcd

import torch

from .triton_utils import get_vectorcore_num, tl, triton


@triton.jit
def _collect(  # pragma: no cover - NPU kernel
    X,
    Partial,
    rows: tl.constexpr,
    spatial: tl.constexpr,
    groups: tl.constexpr,
    cpg: tl.constexpr,
    tiles: tl.constexpr,
    nhwc: tl.constexpr,
    block: tl.constexpr,
):
    group_size = spatial * cpg
    lane = tl.arange(0, block)
    for task in range(tl.program_id(0), rows * tiles, tl.num_programs(0)):
        row = task // tiles
        tile = task % tiles
        i = tile * block + lane
        if nhwc:
            batch_start = (row // groups).to(tl.int64) * (groups * group_size)
            physical = batch_start + (i // cpg) * (groups * cpg) + (row % groups) * cpg + i % cpg
        else:
            physical = row.to(tl.int64) * group_size + i
        valid = i < group_size
        x = tl.load(X + physical, valid, 0).to(tl.float32)
        count = tl.minimum(block, group_size - tile * block).to(tl.float32)
        mean = tl.sum(x, 0) / count
        centered = tl.where(valid, x - mean, 0.0)
        tl.store(Partial + task * 3, mean)
        tl.store(Partial + task * 3 + 1, tl.sum(centered * centered, 0))
        tl.store(Partial + task * 3 + 2, count)


@triton.jit
def _merge(  # pragma: no cover - NPU kernel
    Input,
    Output,
    entries: tl.constexpr,
    row_stride: tl.constexpr,
    entry_stride: tl.constexpr,
    chunks: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0) // chunks
    chunk = tl.program_id(0) % chunks
    i = chunk * block + tl.arange(0, block)
    address = row * row_stride + i * entry_stride
    valid = i < entries
    means = tl.load(Input + address, valid, 0.0)
    m2 = tl.load(Input + address + 1, valid, 0.0)
    counts = tl.load(Input + address + 2, valid, 0.0)
    count = tl.sum(counts, 0)
    mean = tl.sum(means * counts, 0) / count
    delta = means - mean
    offset = tl.program_id(0) * 3
    tl.store(Output + offset, mean)
    tl.store(Output + offset + 1, tl.sum(m2 + counts * delta * delta, 0))
    tl.store(Output + offset + 2, count)


@triton.jit
def _apply(  # pragma: no cover - NPU kernel
    X,
    Stats,
    Weight,
    Bias,
    Y,
    eps,
    total: tl.constexpr,
    spatial: tl.constexpr,
    channels: tl.constexpr,
    cpg: tl.constexpr,
    nhwc: tl.constexpr,
    swish: tl.constexpr,
    act_dtype: tl.constexpr,
    block: tl.constexpr,
):
    lane = tl.arange(0, block)
    if nhwc:
        tasks = tl.cdiv(total, block)
    else:
        tasks = (total // spatial) * tl.cdiv(spatial, block)
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        if nhwc:
            i = task.to(tl.int64) * block + lane
            valid = i < total
            batch = i // (channels * spatial)
            channel = i % channels
        else:
            # One channel per tile: scalar statistics and affine parameters
            # are broadcast across a contiguous vector of pixels on Ascend.
            tile_count = tl.cdiv(spatial, block)
            row = task // tile_count
            offset = (task % tile_count) * block + lane
            i = row.to(tl.int64) * spatial + offset
            valid = offset < spatial
            batch = row // channels
            channel = row % channels
        stat = (batch * (channels // cpg) + channel // cpg) * 3
        if nhwc:
            mean = tl.load(Stats + stat, valid, 0.0)
            m2 = tl.load(Stats + stat + 1, valid, 0.0)
            count = tl.load(Stats + stat + 2, valid, 1.0)
        else:
            mean = tl.load(Stats + stat)
            m2 = tl.load(Stats + stat + 1)
            count = tl.load(Stats + stat + 2)
        x = tl.load(X + i, valid, 0.0).to(tl.float32)
        y = (x - mean) * tl.rsqrt(m2 / count + eps)
        if Weight is not None:
            y = y * tl.load(Weight + channel).to(tl.float32)
        if Bias is not None:
            y = y + tl.load(Bias + channel).to(tl.float32)
        if swish:
            y = y.to(act_dtype).to(tl.float32)
            y = y * tl.sigmoid(y)
        tl.store(Y + i, y, valid)


@triton.jit
def _stripe_stats(  # pragma: no cover - NPU kernel
    X,
    Partials,
    spatial: tl.constexpr,
    cpg: tl.constexpr,
    stripes: tl.constexpr,
    block: tl.constexpr,
):
    # Read a contiguous stripe once and reduce its partials in registers.
    # Center on the first tile mean to limit cancellation at large offsets.
    part = tl.program_id(0)
    count = spatial * cpg // stripes
    base = part.to(tl.int64) * count + tl.arange(0, block)
    first = tl.load(X + base).to(tl.float32)
    shift = tl.sum(first, 0) / block
    delta = first - shift
    sums = delta
    squares = delta * delta
    for j in range(1, count // block):
        delta = tl.load(X + base + j * block).to(tl.float32) - shift
        sums += delta
        squares += delta * delta
    offset = tl.sum(sums, 0) / count
    m2 = tl.maximum(tl.sum(squares, 0) - count * offset * offset, 0.0)
    tl.store(Partials + part * 3, shift + offset)
    tl.store(Partials + part * 3 + 1, m2)
    tl.store(Partials + part * 3 + 2, count)


@triton.jit
def _stripe_apply(  # pragma: no cover - NPU kernel
    X,
    Stats,
    Weight,
    Bias,
    Y,
    eps,
    spatial: tl.constexpr,
    channels: tl.constexpr,
    groups: tl.constexpr,
    stripes: tl.constexpr,
    swish: tl.constexpr,
    act_dtype: tl.constexpr,
    block: tl.constexpr,
    world: tl.constexpr = 1,
):
    program = tl.program_id(0)
    row = program // stripes
    stat = (row // (channels // groups)) * 3
    if world == 2:
        # Rank-major FP32 centered moments. Keep actual counts for unequal shards.
        other = stat + groups * 3
        mean0 = tl.load(Stats + stat)
        mean1 = tl.load(Stats + other)
        count0 = tl.load(Stats + stat + 2)
        count1 = tl.load(Stats + other + 2)
        count = count0 + count1
        mean = mean0 + (mean1 - mean0) * (count1 / count)
        delta0 = mean0 - mean
        delta1 = mean1 - mean
        m2 = (
            tl.load(Stats + stat + 1) + count0 * delta0 * delta0 + tl.load(Stats + other + 1) + count1 * delta1 * delta1
        )
        rstd = tl.rsqrt(m2 / count + eps)
    else:
        mean = tl.load(Stats + stat)
        rstd = tl.rsqrt(tl.load(Stats + stat + 1) / tl.load(Stats + stat + 2) + eps)
    if Weight is not None:
        weight = tl.load(Weight + row % channels).to(tl.float32)
    if Bias is not None:
        bias = tl.load(Bias + row % channels).to(tl.float32)
    extent = spatial // stripes
    base = program.to(tl.int64) * extent + tl.arange(0, block)
    for j in range(extent // block):
        i = base + j * block
        y = (tl.load(X + i).to(tl.float32) - mean) * rstd
        if Weight is not None:
            y *= weight
        if Bias is not None:
            y += bias
        if swish:
            y = y.to(act_dtype).to(tl.float32)
            y *= tl.sigmoid(y)
        tl.store(Y + i, y)


def _use_large_nchw_stripes(x, groups, nhwc):
    if nhwc or groups != 32 or x.dtype != torch.bfloat16 or x.ndim != 4:
        return False
    batch, channels, height, width = x.shape
    # These measured two- and four-rank height shards divide evenly into full blocks.
    return batch == 1 and channels in (128, 256) and height in (512, 1024) and width == 2048


def merge_stats(data, rows, entries, *, rank_major=False):
    # Before communication stats are row-major; all_gather concatenates ranks.
    row_stride, entry_stride = (3, rows * 3) if rank_major else (entries * 3, 3)
    while entries > 1:
        block = min(triton.next_power_of_2(entries), 256)
        chunks = triton.cdiv(entries, block)
        merged = data.new_empty((rows, chunks, 3))
        _merge[(rows * chunks,)](data, merged, entries, row_stride, entry_stride, chunks, block)
        data, entries = merged, chunks
        row_stride, entry_stride = entries * 3, 3
    return data.view(rows, 3)


def collect_stats(x, groups, nhwc):
    batch = x.shape[0]
    channels = x.shape[-1] if nhwc else x.shape[1]
    spatial = x.numel() // (batch * channels)
    cpg = channels // groups
    if _use_large_nchw_stripes(x, groups, nhwc):
        stripes = 32
        rows = batch * groups
        partials = x.new_empty((rows, stripes, 3), dtype=torch.float32)
        _stripe_stats[(rows * stripes,)](x, partials, spatial, cpg, stripes, 8192)
        return merge_stats(partials, rows, stripes)

    block = min(4096, triton.next_power_of_2(cpg * spatial))
    tiles = triton.cdiv(cpg * spatial, block)
    rows = batch * groups
    partial = x.new_empty((rows, tiles, 3), dtype=torch.float32)
    programs = min(rows * tiles, get_vectorcore_num())
    _collect[(programs,)](x, partial, rows, spatial, groups, cpg, tiles, nhwc, block)
    return merge_stats(partial, rows, tiles)


@cache
def _is_ascend_950(device_index):
    return torch.npu.get_device_name(device_index).startswith("Ascend950")


def _fused_apply_geometry(x, groups, spatial, nhwc, output_dtype, activation, activation_dtype, world):
    if world != 2 or nhwc or x.ndim != 4 or x.shape[0] != 1:
        return None
    if (
        groups != 32
        or x.dtype != torch.bfloat16
        or output_dtype != torch.bfloat16
        or (activation == "swish" and activation_dtype != torch.bfloat16)
    ):
        return None

    # The fused path repeats rank-moment loads for each channel stripe. Use it
    # for small shards, where saving a kernel launch offsets that work.
    limit = {128: 524288, 256: 294912, 512: 73728}.get(x.shape[1], 0)
    if spatial > limit or spatial % 256 or not _is_ascend_950(x.device.index):
        return None

    block = min(8192, spatial & -spatial)
    return block, gcd(spatial // block, 8)


def apply(x, stats, groups, weight, bias, eps, activation, nhwc, output_dtype, activation_dtype, *, world=1):
    """Apply local moments or rank-major gathered moments when world exceeds one."""
    channels = x.shape[-1] if nhwc else x.shape[1]
    spatial = x.numel() // (x.shape[0] * channels)
    output = torch.empty_like(x, dtype=output_dtype)
    tl_dtype = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
    geometry = _fused_apply_geometry(x, groups, spatial, nhwc, output_dtype, activation, activation_dtype, world)
    if geometry is not None:
        block, stripes = geometry
        _stripe_apply[(channels * stripes,)](
            x,
            stats,
            weight,
            bias,
            output,
            eps,
            spatial,
            channels,
            groups,
            stripes,
            activation == "swish",
            tl_dtype[activation_dtype],
            block,
            world,
        )
        return output

    if world > 1:
        stats = merge_stats(stats, x.shape[0] * groups, world, rank_major=True)

    block = min(4096, triton.next_power_of_2(x.numel() if nhwc else spatial))
    if (
        activation == "swish"
        and activation_dtype == torch.bfloat16
        and output_dtype == torch.bfloat16
        and _use_large_nchw_stripes(x, groups, nhwc)
    ):
        block = 8192
        if channels == 256:
            stripes = 4
            _stripe_apply[(x.shape[0] * channels * stripes,)](
                x,
                stats,
                weight,
                bias,
                output,
                eps,
                spatial,
                channels,
                groups,
                stripes,
                True,
                tl.bfloat16,
                block,
            )
            return output

    tasks = triton.cdiv(x.numel(), block) if nhwc else x.shape[0] * channels * triton.cdiv(spatial, block)
    programs = min(tasks, get_vectorcore_num())
    _apply[(programs,)](
        x,
        stats,
        weight,
        bias,
        output,
        eps,
        x.numel(),
        spatial,
        channels,
        channels // groups,
        nhwc,
        activation == "swish",
        tl_dtype[activation_dtype],
        block,
    )
    return output

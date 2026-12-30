# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Packed video sparse attention for 64- and 128-token tiles on Ascend A5."""

import functools
import math
from decimal import Decimal

import torch
import torch_npu

from ._vsa_post_triton import can_fuse_vsa_post, fused_vsa_post
from .sparse_flash_attn_rf_v3 import _eagle_qbsa_quant_qkv
from .vsa_backend import (
    apply_padding_correction as _apply_padding_correction,
    correct_padding as _correct_padding,
    padding_correction as _padding_correction,
    unquantized_tile_attention as _unquantized_tile_attention,
    tile_scores,
    select_tiles,
)

_EAGLE_KV_BLOCK_SIZE = 128


def quantized_vsa_tile_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    sizes: torch.Tensor,
    scale: float,
    *,
    block_size: int = 128,
) -> torch.Tensor:
    """Compute INT8-Q/K and FP8-V attention on prepacked BF16 BSND tiles.

    Q, K, and V are shaped [batch, tiles * block_size, heads, head_dim].
    The boolean mask has shape [batch, heads, tiles, tiles].
    Sizes contains each tile's valid prefix length. Callers zero-pad
    the remaining positions and discard padded query rows in the result.
    Each valid query tile must select at least one nonempty KV tile.
    If the padding correction yields a nonpositive or nonfinite valid
    softmax mass, that query row's fine attention output is zero.
    Padded query rows also return zero.
    """
    if block_size not in (64, 128):
        raise ValueError("VSA block_size must be 64 or 128")
    out, lse = _run_eagle_qbsa(query, key, value, mask, sizes, scale, block_size)
    return _correct_padding(out, lse, mask, sizes, block_size, _EAGLE_KV_BLOCK_SIZE)


def _run_eagle_qbsa(query, key, value, mask, sizes, scale, block_size):
    # Eagle QBSA requires KV multiples of 128. Give every logical tile its
    # own physical KV block so independent TopK decisions are preserved.
    kv_block = _EAGLE_KV_BLOCK_SIZE
    if block_size != kv_block:

        def pad_kv(x):
            tiles = x.unflatten(1, (sizes.numel(), block_size))
            return torch.nn.functional.pad(tiles, (0, 0, 0, 0, 0, kv_block - block_size)).flatten(1, 2)

        key, value = pad_kv(key), pad_kv(value)
    query, key, value = (tensor.transpose(1, 2).contiguous() for tensor in (query, key, value))
    qi, ki, vi, qs, ks, vs = _eagle_qbsa_quant_qkv(query, key, value, block_size_q=64, layout="BNSD")
    return torch.ops.mindiesd.eagle_quant_block_sparse_attention(
        query=qi,
        key=ki,
        value=vi.view(torch.int8),
        block_sparse_mask=mask.to(torch.int8).contiguous(),
        block_shape=[block_size, kv_block],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=query.shape[1],
        scale_value=scale,
        inner_precise=4,
        softmax_lse_flag=1,
        actual_seq_lengths=[query.shape[2]] * query.shape[0],
        actual_seq_lengths_kv=[key.shape[2]] * key.shape[0],
        query_scale=qs,
        key_scale=ks,
        value_scale=vs,
        query_dtype=torch.int8,
        key_dtype=torch.int8,
        value_dtype=torch_npu.float8_e4m3fn,
        output_dtype=torch.bfloat16,
    )


def _mean_pool_tiles(x: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    batch, _, heads, width = x.shape
    pooled = x.reshape(batch, sizes.numel(), -1, heads, width).sum(dim=2, dtype=torch.float32)
    return (pooled / sizes.view(1, -1, 1, 1).clamp_min(1)).permute(0, 2, 1, 3)


def vsa_region_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    tile_sizes: torch.Tensor,
    permutation: torch.Tensor,
    valid_slots: torch.Tensor,
    inverse: torch.Tensor,
    prefix_blocks: int,
    regions: tuple[tuple[int, int], ...],
    keep_blocks: tuple[int, ...] | None,
    scale: float,
    block_size: int = 128,
    gate_compress: torch.Tensor | None = None,
    precision: str = "mix",
    bsa_backend: str = "cann",
    fuse_post: bool = False,
    fused_layout: bool = False,
) -> torch.Tensor:
    """Run packed VSA on BF16 BSND tensors.

    The caller describes its sequence geometry as a permutation of source rows,
    valid slots in the padded tiles, and an inverse that restores source order.
    Regions are half-open tile ranges following the dense prefix. Each keep
    budget applies to one region; None enables all block connections. For VSA
    the optional gate multiplies the coarse branch before adding it to the
    fine branch.

    Set fused_layout=True to pack valid rows with index_copy_ into zero-filled
    tiles. This requires valid_slots to be a 1-D LongTensor of distinct indices
    with one slot per permuted row. The option defaults to False.
    """
    if block_size not in (64, 128):
        raise ValueError("VSA block_size must be 64 or 128")
    if bsa_backend not in ("cann", "eagle"):
        raise ValueError("bsa_backend must be cann or eagle")
    if precision == "mix":
        fine_attention = functools.partial(quantized_vsa_tile_attention, block_size=block_size)
    elif precision in ("bf16", "fp16"):
        fine_attention = functools.partial(
            _unquantized_tile_attention,
            block_size=block_size,
            bsa_backend=bsa_backend,
            dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
        )
    else:
        raise ValueError("VSA precision must be bf16, fp16 or mix")
    shape = (query.shape[0], tile_sizes.numel() * block_size, *query.shape[2:])

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        packed = tensor.new_zeros(shape)
        source = tensor[:, permutation]
        if fused_layout:
            packed.index_copy_(1, valid_slots, source)
        else:
            packed[:, valid_slots] = source
        return packed

    q, k, v = (pack(tensor) for tensor in (query, key, value))
    blocks = tile_sizes.numel()
    if keep_blocks is None:
        if gate_compress is not None:
            raise ValueError("A VSA compression gate requires region budgets")
        mask = torch.ones((query.shape[0], query.shape[2], blocks, blocks), dtype=torch.bool, device=query.device)
        return fine_attention(q, k, v, mask, tile_sizes, scale)[:, inverse].contiguous()

    scores = tile_scores(_mean_pool_tiles(q, tile_sizes), _mean_pool_tiles(k, tile_sizes), scale)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for (start, end), keep in zip(regions, keep_blocks, strict=True):
        if not prefix_blocks <= start < end <= blocks or not 1 <= keep <= end - start:
            raise ValueError("Invalid VSA region or keep budget")
        indices = select_tiles(scores[..., prefix_blocks:, start:end], keep, sorted_indices=True) + start
        mask[..., prefix_blocks:, :].scatter_(-1, indices, True)
    mask[..., :prefix_blocks] = True
    mask[..., :prefix_blocks, :] = True
    use_fused_post = (
        fuse_post
        and precision == "mix"
        and block_size == _EAGLE_KV_BLOCK_SIZE
        and gate_compress is not None
        and can_fuse_vsa_post(query, key, value, gate_compress)
    )
    if use_fused_post:
        output, lse = _run_eagle_qbsa(q, k, v, mask, tile_sizes, scale, block_size)
    else:
        output = fine_attention(q, k, v, mask, tile_sizes, scale)
    if gate_compress is not None:
        gate = pack(gate_compress)
        coarse = torch.matmul(torch.softmax(scores, dim=-1), _mean_pool_tiles(v, tile_sizes))
        coarse = coarse.permute(0, 2, 1, 3).to(output.dtype)
        if use_fused_post:
            denominator, normalizable = _padding_correction(lse, mask, tile_sizes, block_size, _EAGLE_KV_BLOCK_SIZE)
            fused = fused_vsa_post(output, denominator, normalizable, coarse, gate)
            if fused is not None:
                return fused[:, inverse].contiguous()
            output = _apply_padding_correction(output, denominator, normalizable)
        gate = gate.reshape(query.shape[0], blocks, block_size, *query.shape[2:])
        output = (output.reshape_as(gate) + coarse.unsqueeze(2) * gate).reshape_as(output)
    return output[:, inverse].contiguous()


@functools.lru_cache(maxsize=32)
def _vsa_layout(prefix_segments, video_regions, tile_shape, device):
    """Build a cached layout including partial tiles and dense prefix segments."""
    dt, dh, dw = tile_shape
    block_size = math.prod(tile_shape)
    prefix_length = sum(prefix_segments)
    if not video_regions or video_regions[-1][0] != prefix_length:
        raise ValueError("The target video must start immediately after the prefix")
    if any(length <= 0 for length in prefix_segments):
        raise ValueError("Prefix segment lengths must be positive")

    partitions, sizes, intervals = [], [], []
    for start, (time, height, width) in video_regions:
        if start < 0 or min(time, height, width) <= 0:
            raise ValueError("Video regions require nonnegative offsets and positive grids")
        end = start + time * height * width
        if intervals and start < intervals[-1][1]:
            raise ValueError("Video regions must be ordered and non-overlapping")
        intervals.append((start, end))

    cursor = 0
    for length in prefix_segments:
        end = cursor + length
        dense_start = cursor
        for video_start, video_end in intervals[:-1]:
            dense_end = min(end, video_start)
            if dense_start < dense_end:
                partitions.append(torch.arange(dense_start, dense_end, device=device))
                sizes.extend(min(block_size, dense_end - row) for row in range(dense_start, dense_end, block_size))
            dense_start = max(dense_start, video_end)
        if dense_start < end:
            partitions.append(torch.arange(dense_start, end, device=device))
            sizes.extend(min(block_size, end - row) for row in range(dense_start, end, block_size))
        cursor = end

    prefix_blocks = len(sizes)
    regions = []
    for (start, grid), (_, end) in zip(video_regions, intervals, strict=True):
        indices = torch.arange(start, end, device=device).reshape(grid)
        first = len(sizes)
        for t in range(0, grid[0], dt):
            for h in range(0, grid[1], dh):
                for w in range(0, grid[2], dw):
                    tile = indices[t : t + dt, h : h + dh, w : w + dw].flatten()
                    partitions.append(tile)
                    sizes.append(tile.numel())
        regions.append((first, len(sizes)))

    partition = torch.cat(partitions)
    sorted_rows, restore = partition.sort()
    if not torch.equal(sorted_rows, torch.arange(intervals[-1][1], device=device)):
        raise ValueError("VSA regions must cover each packed row exactly once")
    tile_sizes = torch.tensor(sizes, dtype=torch.int32, device=device)
    offsets = torch.arange(block_size, device=device)
    slots = (torch.arange(len(sizes), device=device)[:, None] * block_size + offsets)[offsets < tile_sizes[:, None]]
    return tile_sizes, partition, slots, slots[restore], prefix_blocks, tuple(regions)


def vsa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    prefix_segments: tuple[int, ...],
    video_regions: tuple[tuple[int, tuple[int, int, int]], ...],
    tile_shape: tuple[int, int, int],
    mode: str = "vsa",
    scale: float,
    sparsity: float | None = None,
    reference_keep_rate: float | None = None,
    gate_compress: torch.Tensor | None = None,
    precision: str = "mix",
    bsa_backend: str = "cann",
    fuse_post: bool = False,
    fused_layout: bool = False,
) -> torch.Tensor:
    """Apply VSA to packed BSND tensors with a projected compression gate.

    tile_shape is (time, height, width), either (4, 4, 4) or (4, 4, 8).
    Each video region is (start, grid),
    references first and target last. Prefix lengths include references.
    VSA selects ceil((1 - sparsity) * tiles) per target, at least one.
    BSA uses the given sparsity across all video regions. Dense keeps all blocks.
    Both omit the coarse branch.

    As in bsa_sparse_attention_v3, bf16/fp16 use the selected cann or eagle
    backend. Only fine attention changes precision. The compatibility default
    mix always uses EagleQBSA (INT8 Q/K, FP8 V), regardless of bsa_backend.
    All paths require a kernel with softmax LSE output for padding correction.
    Set fuse_post=True to try experimental post fusion for eager Ascend 950
    BF16 inputs with one batch, one head, D=128, 128-token tiles and mix precision.
    Fusion is disabled by default. Set fused_layout=True to use index_copy_
    for tile packing while preserving zero padding and the original token order.
    """
    if tile_shape not in ((4, 4, 4), (4, 4, 8)):
        raise ValueError("Unsupported VSA tile_shape, expected (4, 4, 4) or (4, 4, 8)")
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("VSA requires matching BSND query, key and value")
    if mode not in ("vsa", "bsa", "dense"):
        raise ValueError(f"Unknown VSA mode: {mode}")
    tile_sizes, partition, slots, inverse, prefix_blocks, regions = _vsa_layout(
        prefix_segments, video_regions, tile_shape, query.device
    )
    if query.shape[1] != partition.numel():
        raise ValueError("VSA geometry does not match the packed sequence length")

    keep_blocks = None
    if mode == "vsa":
        if gate_compress is None or gate_compress.shape != query.shape:
            raise ValueError("VSA requires a projected gate matching the query shape")
        if sparsity is None or not 0 <= sparsity < 1:
            raise ValueError("VSA sparsity must be in [0, 1)")
        if reference_keep_rate is not None and not 0 <= reference_keep_rate <= 1:
            raise ValueError("reference_keep_rate must be in [0, 1]")
        target_rate = 1.0 - sparsity
        ref_rate = target_rate if reference_keep_rate is None else 1.0 - (1.0 - reference_keep_rate)
        rates = (ref_rate,) * (len(regions) - 1) + (target_rate,)
        keep_blocks = tuple(
            max(1, min(math.ceil(rate * (end - start)), end - start))
            for (start, end), rate in zip(regions, rates, strict=True)
        )
    elif mode == "bsa":
        if sparsity is None or not 0 <= sparsity < 1:
            raise ValueError("BSA sparsity must be in [0, 1)")
        end = tile_sizes.numel()
        regions = ((prefix_blocks, end),)
        video_blocks = end - prefix_blocks
        # Use the decimal ratio so 0.8 keeps exactly one of five tiles.
        keep_blocks = (video_blocks - int(Decimal(str(sparsity)) * video_blocks),)

    return vsa_region_attention(
        query,
        key,
        value,
        block_size=math.prod(tile_shape),
        precision=precision,
        bsa_backend=bsa_backend,
        tile_sizes=tile_sizes,
        permutation=partition,
        valid_slots=slots,
        inverse=inverse,
        prefix_blocks=prefix_blocks,
        regions=regions,
        keep_blocks=keep_blocks,
        scale=scale,
        gate_compress=gate_compress if mode == "vsa" else None,
        fuse_post=fuse_post,
        fused_layout=fused_layout,
    )


def fasth3_ref2va_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    prefix_segments: tuple[int, ...],
    video_regions: tuple[tuple[int, tuple[int, int, int]], ...],
    mode: str,
    scale: float,
    sparsity: float | None = None,
    reference_keep_rate: float | None = None,
    gate_compress: torch.Tensor | None = None,
    precision: str = "mix",
    bsa_backend: str = "cann",
    fuse_post: bool = False,
    fused_layout: bool = False,
) -> torch.Tensor:
    """Apply attention with the 128-token FastH3 Ref2VA tile shape."""
    return vsa_attention(
        query,
        key,
        value,
        tile_shape=(4, 4, 8),
        prefix_segments=prefix_segments,
        video_regions=video_regions,
        mode=mode,
        scale=scale,
        sparsity=sparsity,
        reference_keep_rate=reference_keep_rate,
        gate_compress=gate_compress,
        precision=precision,
        bsa_backend=bsa_backend,
        fuse_post=fuse_post,
        fused_layout=fused_layout,
    )

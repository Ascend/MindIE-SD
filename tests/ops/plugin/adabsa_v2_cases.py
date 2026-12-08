# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Construct equivalent bitmap and precomputed-index inputs for adaBSA v2."""

import torch

BLOCK = 128


def encode_sparse_tables(keep):
    """Encode a CPU [B,H,Q blocks,KV blocks] bool grid; counts delimit the valid prefixes."""
    if keep.device.type != "cpu" or keep.dtype != torch.bool or keep.ndim != 4:
        raise ValueError("keep must be a CPU bool tensor with shape [B,H,Q blocks,KV blocks]")
    num_blocks = keep.shape[-1]
    counts = keep.sum(dim=-1, dtype=torch.int32)
    bitmap = torch.nn.functional.pad(keep.to(torch.int8), (0, -num_blocks % 32))
    block_ids = torch.arange(num_blocks, dtype=torch.int32)
    ordered = torch.where(keep, block_ids, num_blocks).sort(dim=-1).values
    active = int(counts.max())
    # V2 copies a full group of up to 16 int32 IDs for its last inner tile.
    # Reserve readable space through the end of the final physical row as well.
    width = max(16, (active + 15) // 16 * 16)
    prefix = ordered[..., :active].masked_fill(ordered[..., :active] == num_blocks, 0)
    indices = torch.nn.functional.pad(prefix, (0, width - active)).contiguous()
    return bitmap, indices, counts


def reference_attention(query, key, value, keep, causal=False):
    """Independent FP32 attention, bounded to one query block of logits at a time."""
    sq, skv = query.size(2), key.size(2)
    if query.size(1) != key.size(1):
        group_size = query.size(1) // key.size(1)
        key = key.repeat_interleave(group_size, dim=1)
        value = value.repeat_interleave(group_size, dim=1)
    key_t = key.float().transpose(-1, -2)
    value = value.float()
    output = torch.empty_like(query, dtype=torch.float32)
    key_positions = torch.arange(skv)
    for start in range(0, sq, BLOCK):
        stop = min(start + BLOCK, sq)
        visible = keep[:, :, start // BLOCK, key_positions // BLOCK].unsqueeze(2)
        if causal:
            visible = visible & (torch.arange(start, stop)[:, None] >= key_positions)
        logits = query[:, :, start:stop].float() @ key_t * query.size(-1) ** -0.5
        probs = logits.masked_fill(~visible, -torch.inf).softmax(dim=-1)
        probs = torch.where(visible.any(dim=-1, keepdim=True), probs, 0.0)
        output[:, :, start:stop] = probs @ value
    return output

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""U-group coordinates, rank ownership and reversible per-round head placement."""

from dataclasses import dataclass

import torch.distributed as dist


@dataclass(frozen=True)
class RowShard:
    """RF row coordinates: [start, stop) are valid; physical_stop includes padding."""

    source_rank: int
    start: int
    stop: int
    physical_stop: int

    @property
    def valid_rows(self):
        return self.stop - self.start

    def __post_init__(self):
        if not 0 <= self.start <= self.stop <= self.physical_stop:
            raise ValueError("invalid RF row extent")


def get_group_size_and_rank(group, world=None, rank=None):
    if group is None:
        raise ValueError("state.group must be the caller-owned U process group")
    size, index = dist.get_world_size(group), dist.get_rank(group)
    if index < 0 or size < 1:
        raise ValueError("caller is not a member of the U group")
    if world not in (None, size) or rank not in (None, index):
        raise ValueError("world/rank disagree with the U process group")
    return size, index


def get_owned_head_ids(ulysses_rank, ulysses_size, num_rounds):
    """Global heads computed by this rank, in round order."""
    if not 0 <= ulysses_rank < ulysses_size:
        raise ValueError("rank must belong to the U group")
    first = ulysses_rank * num_rounds
    return tuple(range(first, first + num_rounds))


def get_heads_for_round(round_id, num_rounds):
    """Select head j * num_rounds + round_id for each destination j."""
    return slice(round_id, None, num_rounds)


def select_heads_by_destination(tensor, heads, *, head_dim):
    """Return a view indexed by destination rank. No copy or communication."""
    return tensor.movedim(head_dim, 0)[heads]


def restore_output_heads(output, round_id, num_rounds, received):
    """Write each computing rank's returned head into its original BSND position."""
    heads = get_heads_for_round(round_id, num_rounds)
    select_heads_by_destination(output[0], heads, head_dim=1).copy_(received)


def get_cp_window(cfg, owner):
    "Global extent of one CP segment after U exchange, excluding padding from stop."
    capacity = cfg.ulysses_size * cfg.local_seq_len
    start = owner * capacity
    end = start + capacity
    return RowShard(owner, start, max(start, min(end, cfg.valid_seq_len)), end)


def get_source_rows(cfg):
    base = get_cp_window(cfg, cfg.cp_rank).start
    for rank in range(cfg.ulysses_size):
        start = base + rank * cfg.local_seq_len
        end = start + cfg.local_seq_len
        yield RowShard(rank, start, max(start, min(end, cfg.valid_seq_len)), end)


def validate_ring_topology(cfg, group, cp_group):
    """Check whole RF blocks per CP segment and phase-major groups before the WORLD MAX."""
    capacity = cfg.ulysses_size * cfg.local_seq_len
    last = cfg.valid_seq_len - (cfg.cp_size - 1) * capacity
    if capacity % 128 or not 0 < last <= capacity:
        raise ValueError("Ring requires whole 128-row CP blocks and a nonempty final segment")
    base = cfg.cp_rank * cfg.ulysses_size
    size = cfg.ulysses_size * cfg.cp_size
    if (
        dist.get_world_size() != size
        or dist.get_process_group_ranks(group) != list(range(base, base + cfg.ulysses_size))
        or dist.get_process_group_ranks(cp_group) != list(range(cfg.ulysses_rank, size, cfg.ulysses_size))
    ):
        raise ValueError("expected orthogonal phase-major U and CP groups spanning WORLD")

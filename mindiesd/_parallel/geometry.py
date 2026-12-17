# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Static placement shared across rounds. No payload values or algorithm decisions."""

from dataclasses import dataclass

from .config import ParallelConfig
from .topology import RowShard, get_owned_head_ids


@dataclass(frozen=True)
class PoolMapping:
    """Source-ordered cell placement for a U group, computed once outside the head loop."""

    rows: tuple[RowShard, ...]
    cell_ids: tuple[tuple[int, ...], ...]
    counts: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if not self.rows or not len(self.rows) == len(self.cell_ids) == len(self.counts):
            raise ValueError("expected row and cell metadata in U-group source order")
        for row, ids, ns in zip(self.rows, self.cell_ids, self.counts):
            if (
                len(ids) != len(ns)
                or len(set(ids)) != len(ids)
                or any(n <= 0 for n in ns)
                or sum(ns) != row.stop - row.start
            ):
                raise ValueError("cell counts must cover the valid source rows")

    def build_pool_slot_mapping(self, capacity):
        """Return sorted cells, valid counts and slot indices. Padding maps to a discard slot."""
        totals = {}
        for ids, counts in zip(self.cell_ids, self.counts):
            if len(ids) > capacity:
                raise ValueError("pool fields exceed packet capacity")
            for cell, count in zip(ids, counts):
                totals[cell] = totals.get(cell, 0) + count
        cells = tuple(sorted(totals))
        positions = {cell: i for i, cell in enumerate(cells)}
        slots = []
        for ids in self.cell_ids:
            slots.extend(positions[i] for i in ids)
            slots.extend([len(cells)] * (capacity - len(ids)))
        return cells, tuple(totals[i] for i in cells), slots


@dataclass(frozen=True)
class ParallelPlan:
    config: ParallelConfig
    owned_head_ids: tuple[int, ...]
    quant_blocks: int | None
    pool_mapping: PoolMapping | None = None

    @property
    def round_ids(self):
        return range(self.config.num_rounds)


def derive_plan(config, *, quant_block_size=None, pool_mapping=None):
    heads = get_owned_head_ids(config.ulysses_rank, config.ulysses_size, config.num_rounds)
    blocks = None
    if quant_block_size is not None:
        blocks = (config.valid_seq_len + quant_block_size - 1) // quant_block_size
    return ParallelPlan(config, heads, blocks, pool_mapping)


def build_placeholder_pool_mapping(config):
    """Use consecutive KV blocks as diagnostic cells, not the model's RF grid."""
    rows, cell_ids, counts = [], [], []
    block = config.block_size_kv
    for rank in range(config.ulysses_size):
        start = rank * config.local_seq_len
        end = start + config.local_seq_len
        stop = max(start, min(end, config.valid_seq_len))
        rows.append(RowShard(rank, start, stop, end))
        ids = tuple(range(start // block, (stop + block - 1) // block)) if start < stop else ()
        cell_ids.append(ids)
        counts.append(tuple(min(stop, (i + 1) * block) - max(start, i * block) for i in ids))
    return PoolMapping(tuple(rows), tuple(cell_ids), tuple(counts))

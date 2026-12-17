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
from .topology import RowShard, get_owned_head_ids, get_source_rows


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
    boundary_blocks: tuple[int, ...] = ()

    @property
    def round_ids(self):
        return range(self.config.num_rounds)


def derive_plan(config, *, quant_block_size=None, pool_mapping=None):
    heads = get_owned_head_ids(config.ulysses_rank, config.ulysses_size, config.num_rounds)
    blocks = None
    if quant_block_size is not None:
        blocks = (config.valid_seq_len + quant_block_size - 1) // quant_block_size
    boundaries = ()
    if quant_block_size is not None:
        # Use the same global slots on every participant in the MAX reduction.
        edges = range(config.local_seq_len, config.valid_seq_len, config.local_seq_len)
        boundaries = tuple(sorted({i // quant_block_size for i in edges if i % quant_block_size}))
    return ParallelPlan(config, heads, blocks, pool_mapping, boundaries)


def build_pool_mapping(config):
    """Map valid rows to global cells in the caller's pre-rearranged sequence."""
    rows = tuple(get_source_rows(config))
    block = config.block_size_kv
    ids = tuple(tuple(range(r.start // block, (r.stop + block - 1) // block)) if r.valid_rows else () for r in rows)
    counts = tuple(
        tuple(min(r.stop, (i + 1) * block) - max(r.start, i * block) for i in group) for r, group in zip(rows, ids)
    )
    return PoolMapping(rows, ids, counts)

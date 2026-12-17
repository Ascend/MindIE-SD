# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Sparse algorithm operations. CP strategies supply key coverage, not RF rules."""

from dataclasses import dataclass
from math import prod
from typing import Literal, Protocol

import torch
from torch import Tensor

from .topology import RowShard


@dataclass(frozen=True)
class BlockPoolSummary:
    """Local sums are [cells, heads, dim]; per-head U-group means are [cells, dim].

    cell_ids and counts match the first axis. Rows use global RF coordinates.
    """

    values: Tensor
    cell_ids: tuple[int, ...]
    counts: tuple[int, ...]
    rows: tuple[RowShard, ...]
    form: Literal["sum", "mean"]

    def covers(self, valid_seq_len):
        end = 0
        for row in sorted(self.rows, key=lambda r: r.start):
            if row.start == row.stop:
                continue
            if row.start != end:
                return False
            end = row.stop
        return end == valid_seq_len


class Consumer(Protocol):
    mask_type: str | None

    @staticmethod
    def validate_layout(config): ...

    def compute_local_pool_sums(self, q, k): ...

    def reconstruct_pool_means(self, q_sum, k_sum): ...

    def build_mask(self, q_summary, full_k_summary, *, sparsity): ...

    def attention(self, q, window, mask, *, scale, inner_precise): ...


class RainFusionConsumer:
    mask_type = "rf_v3"

    @staticmethod
    def validate_layout(config):
        """Validate the static RF contract once per cached layout."""
        if config.block_size_kv != 128 or not config.spans:
            raise ValueError("RF requires nonempty spans and 128-row KV blocks")
        previous_end = 0
        for start, shape in config.spans:
            if len(shape) != 3 or min(shape) < 1 or start < previous_end:
                raise ValueError("invalid or overlapping RF span")
            previous_end = start + prod(shape)
            if previous_end > config.valid_seq_len:
                raise ValueError("RF span exceeds valid_seq_len")
        if len(config.spans) == 1 and previous_end != config.valid_seq_len:
            raise ValueError("single RF span must end at valid_seq_len")

    def __init__(
        self,
        plan,
        *,
        pool_capacity,
        device,
        mask_builder,
        attention_backend,
        local_pool=None,
        protected_mask=None,
    ):
        self.plan = plan
        self._mask_builder = mask_builder
        self._attention_backend = attention_backend
        self._local_pool = local_pool
        self._protected_mask = protected_mask
        mapping = plan.pool_mapping
        if mapping is None:
            raise ValueError("RF pooling requires a source-to-cell mapping")
        self.mapping = mapping
        self.cell_ids, self.counts, slots = mapping.build_pool_slot_mapping(pool_capacity)
        self.slot_to_cell = torch.tensor(slots, device=device, dtype=torch.long)
        self.valid_row_divisors = torch.tensor(self.counts, device=device, dtype=torch.float32).unsqueeze(1)

    def attention(self, q, window, mask, *, scale, inner_precise):
        return self._attention_backend(q, window, mask, scale=scale, inner_precise=inner_precise)

    def compute_local_pool_sums(self, q, k):
        if self._local_pool is None:
            raise NotImplementedError("RF local pooling is not registered")
        cfg = self.plan.config
        if len(self.mapping.rows) != cfg.ulysses_size:
            raise ValueError("RF source count differs from the U group")
        row = self.mapping.rows[cfg.ulysses_rank]
        ids = self.mapping.cell_ids[cfg.ulysses_rank]
        counts = self.mapping.counts[cfg.ulysses_rank]
        if row.physical_stop - row.start != cfg.local_seq_len:
            raise ValueError("RF physical source length differs from the plan")
        # Check ownership once per layer, before stripping metadata for the wire.
        fields = []
        for operand in (q, k):
            partial = self._local_pool(operand, self.plan)
            if (
                partial.form != "sum"
                or partial.rows != (row,)
                or partial.cell_ids != ids
                or partial.counts != counts
                or partial.values.shape != (len(ids), cfg.heads, cfg.dim)
            ):
                raise ValueError("RF partial sums must match the source cell order and counts")
            fields.append(partial.values)
        return tuple(fields)

    def reconstruct_pool_means(self, q_sum, k_sum):
        """Rebuild U-local means. Strategy must supply full K coverage before selection."""
        values = torch.stack((q_sum, k_sum)).flatten(1, 2)
        sums = values.new_zeros((2, len(self.cell_ids) + 1, values.shape[-1]))
        sums.index_add_(1, self.slot_to_cell, values)
        means = (sums[:, :-1] / self.valid_row_divisors).to(torch.bfloat16)
        return tuple(BlockPoolSummary(value, self.cell_ids, self.counts, self.mapping.rows, "mean") for value in means)

    def build_mask(self, q_summary, full_k_summary, *, sparsity):
        pool = full_k_summary
        if pool is None or pool.form != "mean" or not pool.covers(self.plan.config.valid_seq_len):
            raise ValueError("RF mask requires the full K domain and normalized summary")
        return self._mask_builder(q_summary, pool, self._protected_mask, sparsity)


class PlaceholderConsumer:
    mask_type = None
    validate_layout = staticmethod(RainFusionConsumer.validate_layout)

    def compute_local_pool_sums(self, q, k):
        return None, None

    def reconstruct_pool_means(self, q_sum, k_sum):
        return None, None

    def build_mask(self, q_summary, full_k_summary, *, sparsity):
        return None

    def attention(self, q, window, mask, *, scale, inner_precise):
        # The head ID makes an incorrect U destination visible after the return A2A.
        return q.payload.bfloat16() + 2 * window.k.payload.bfloat16() + window.v.payload.bfloat16() + window.head_id


class PlaceholderMixConsumer(RainFusionConsumer):
    """Keep pool reconstruction and K coverage checks, but skip mask and attention kernels."""

    mask_type = None

    def __init__(self, plan, *, pool_capacity, device):
        super().__init__(
            plan,
            pool_capacity=pool_capacity,
            device=device,
            local_pool=self._sum_cells,
            mask_builder=lambda q, k, protected, sparsity: None,
            attention_backend=PlaceholderConsumer().attention,
        )

    @staticmethod
    def _sum_cells(tensor, plan):
        rank = plan.config.ulysses_rank
        mapping = plan.pool_mapping
        row = mapping.rows[rank]
        counts = mapping.counts[rank]
        valid = tensor[0, : row.stop - row.start].float()
        sums = torch.stack([cell.sum(0) for cell in valid.split(counts)]) if counts else valid
        return BlockPoolSummary(sums, mapping.cell_ids[rank], counts, (row,), "sum")

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Prepare the key domain for one head and write its output for reverse A2A."""

from dataclasses import dataclass
from typing import Any, Protocol


from .consumer import BlockPoolSummary


from .distributed_quant import AttentionTensor
from .topology import get_cp_window


@dataclass(frozen=True)
class HeadInputs:
    """Single global head after unpacking, scale reconstruction and U-group pooling."""

    format: str
    round_id: int
    head_id: int
    q: AttentionTensor
    k: AttentionTensor
    v: AttentionTensor
    q_summary: BlockPoolSummary | None
    k_summary: BlockPoolSummary | None


@dataclass
class HeadExecutionContext:
    """Summaries for mask selection and strategy-private attention data."""

    q_summary: BlockPoolSummary | None
    full_k_summary: BlockPoolSummary | None
    window_data: Any


class CPStrategy(Protocol):
    expected_max_reductions: int

    def align_quant_stats(self, stats, transport): ...

    def prepare_head_context(self, head: HeadInputs, transport) -> HeadExecutionContext: ...

    def compute_head(self, ctx, mask, consumer, head_output_buffer, *, scale, inner_precise): ...


class PlaceholderStrategy:
    expected_max_reductions = 0

    def align_quant_stats(self, stats, transport):
        return stats

    def prepare_head_context(self, head, transport):
        return HeadExecutionContext(head.q_summary, head.k_summary, head)

    def compute_head(self, ctx, mask, consumer, head_output_buffer, *, scale, inner_precise):
        head = ctx.window_data
        head_output_buffer.copy_(consumer.attention(head.q, head, mask, scale=scale, inner_precise=inner_precise))


def _write_head_output(buffer, result, valid_rows):
    slot = buffer.flatten(0, 1)
    slot[:valid_rows].copy_(result[0, 0])
    slot[valid_rows:].zero_()


class NoCPStrategy:
    """One U group owns every valid row after the forward A2A."""

    expected_max_reductions = 1

    def __init__(self, plan, quantizer):
        self.window = get_cp_window(plan.config, 0)
        self.quantizer = quantizer

    def align_quant_stats(self, stats, transport):
        return transport.all_reduce_max(stats)

    def prepare_head_context(self, head, transport):
        return HeadExecutionContext(head.q_summary, head.k_summary, head)

    def compute_head(self, ctx, mask, consumer, head_output_buffer, *, scale, inner_precise):
        head = ctx.window_data
        query = self.quantizer.prepare_query_input(head.q, self.window)
        kv = self.quantizer.prepare_kv_inputs(head.k, head.v, self.window)
        result, _ = consumer.attention(query, kv, mask, scale=scale, inner_precise=inner_precise)
        _write_head_output(head_output_buffer, result, self.window.valid_rows)

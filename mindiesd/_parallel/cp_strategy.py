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

import torch
import torch.distributed as dist
from torch import Tensor

from .consumer import BlockPoolSummary
from .distributed_quant import AttentionTensor
from .packet import pack_key_metadata, unpack_key_metadata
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
    hops_per_head: int

    def align_quant_stats(self, stats, transport): ...

    def prepare_head_context(self, head: HeadInputs, transport) -> HeadExecutionContext: ...

    def compute_head(self, ctx, mask, consumer, head_output_buffer, *, scale, inner_precise): ...


class PlaceholderStrategy:
    hops_per_head = 0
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
    hops_per_head = 0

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


def merge_partial(left, a, right, b):
    """Accumulate in FP32. Empty segments have zero weight even when O contains NaNs."""
    a, b = a.float(), b.float()
    empty_left, empty_right = a.isneginf(), b.isneginf()
    empty = empty_left & empty_right

    # Subtract a common maximum before exponentiation, including fully masked rows.
    anchor = torch.maximum(a, b).masked_fill(empty, 0)
    wa = (a - anchor).exp()
    wb = (b - anchor).exp()
    denominator = (wa + wb).masked_fill(empty, 1)

    # Keep intermediate results in FP32 until the final write to the reverse A2A slot.
    left = left.float().masked_fill(empty_left, 0)
    right = right.float().masked_fill(empty_right, 0)
    output = (wa * left + wb * right) / denominator
    lse = (anchor + denominator.log()).masked_fill(empty, -torch.inf)
    return output, lse


@dataclass(frozen=True)
class RingHeadData:
    head: HeadInputs
    owner_scales: Tensor


class RingStrategy:
    """Keep Q local. Select once against global K, then rotate KV by owner."""

    expected_max_reductions = 1

    def __init__(self, plan, quantizer, state, transport):
        cfg = plan.config
        self.transport = transport
        self.quantizer = quantizer
        self.group = state.cp_group
        self.phase = cfg.cp_rank
        self.hops_per_head = cfg.cp_size - 1
        self.windows = tuple(get_cp_window(cfg, p) for p in range(cfg.cp_size))
        self.block = cfg.block_size_kv
        self.cell_capacity = cfg.ulysses_size * cfg.local_seq_len // self.block
        self.counts = tuple(min(self.block, cfg.valid_seq_len - i) for i in range(0, cfg.valid_seq_len, self.block))

    def align_quant_stats(self, stats, transport):
        # Topology validation guarantees WORLD contains exactly this sequence.
        return transport.all_reduce_max(stats, group=dist.group.WORLD)

    def prepare_head_context(self, head, transport):
        means = head.k_summary.values
        scales = self.quantizer.select_key_scales_for_exchange(head.k.scale, self.windows[self.phase])
        packet = pack_key_metadata(means, scales, self.cell_capacity)
        table = transport.all_gather_metadata(packet, group=self.group)
        cells = len(self.counts)
        pool, owner_scales = unpack_key_metadata(table, means, scales, self.cell_capacity, cells)
        summary = BlockPoolSummary(pool, tuple(range(cells)), self.counts, self.windows, "mean")
        return HeadExecutionContext(head.q_summary, summary, RingHeadData(head, owner_scales))

    def _rotate(self, packet):
        incoming = torch.empty_like(packet)
        return incoming, self.transport.rotate_kv(packet, incoming, group=self.group)

    def _wait_receive(self, requests):
        for request in requests:
            request.wait()

    def compute_head(self, ctx, mask, consumer, head_output_buffer, *, scale, inner_precise):
        data = ctx.window_data
        head = data.head
        packet = torch.stack([t.payload.view(torch.uint8) for t in (head.k, head.v)])
        local = self.windows[self.phase]
        query = self.quantizer.prepare_query_input(head.q, local)
        for step in range(len(self.windows)):
            # Each receive advances KV by one phase. Its scales and mask columns
            # follow the original owner, while Q and the global V scale stay local.
            owner = (self.phase - step) % len(self.windows)
            window = self.windows[owner]
            if step < self.hops_per_head:
                incoming, requests = self._rotate(packet)
            key = AttentionTensor(packet[0], data.owner_scales[owner])
            value = AttentionTensor(packet[1], head.v.scale)
            kv = self.quantizer.prepare_kv_inputs(key, value, window)
            part_mask = mask[
                ..., window.start // self.block : (window.stop + self.block - 1) // self.block
            ].contiguous()
            partial, norm = consumer.attention(query, kv, part_mask, scale=scale, inner_precise=inner_precise)
            if step == 0:
                result, lse = partial, norm
            else:
                result, lse = merge_partial(result, lse, partial, norm)
            if step < self.hops_per_head:
                self._wait_receive(requests)
                packet = incoming
        _write_head_output(head_output_buffer, result, local.valid_rows)

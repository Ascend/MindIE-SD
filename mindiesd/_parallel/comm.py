# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Collectives on the caller-owned U group and counts of actual calls."""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class CommunicationCounts:
    max_reductions: int
    forward_a2a: int
    reverse_a2a: int
    metadata_gathers: int = 0
    ring_hops: int = 0

    def delta(self, previous):
        """Subtract the snapshot taken before this layer from the cumulative counts."""
        return CommunicationCounts(
            self.max_reductions - previous.max_reductions,
            self.forward_a2a - previous.forward_a2a,
            self.reverse_a2a - previous.reverse_a2a,
            self.metadata_gathers - previous.metadata_gathers,
            self.ring_hops - previous.ring_hops,
        )

    def check(self, expected):
        if self != expected:
            raise RuntimeError(f"collective tally {self} differs from {expected}")


class Transport:
    """Send each forward packet separately and return one O tensor per round."""

    def __init__(self, group):
        self.group = group
        self._max = self._forward = self._reverse = self._metadata = self._hops = 0

    def get_communication_counts(self):
        return CommunicationCounts(self._max, self._forward, self._reverse, self._metadata, self._hops)

    def all_reduce_max(self, value, *, group=None):
        dist.all_reduce(value, op=dist.ReduceOp.MAX, group=self.group if group is None else group)
        self._max += 1
        return value

    def all_gather_metadata(self, local, *, group):
        table = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
        dist.all_gather(table, local, group=group)
        self._metadata += 1
        return torch.stack(table)

    def rotate_kv(self, send, recv, *, group):
        size, phase = dist.get_world_size(group), dist.get_rank(group)
        target = dist.get_global_rank(group, (phase + 1) % size)
        source = dist.get_global_rank(group, (phase - 1) % size)
        requests = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send, target, group),
                dist.P2POp(dist.irecv, recv, source, group),
            ]
        )
        self._hops += 1
        return requests

    def _all_to_all(self, packet):
        received = torch.empty_like(packet, memory_format=torch.contiguous_format)
        dist.all_to_all_single(received, packet.contiguous(), group=self.group)
        return received

    def a2a_forward(self, packets):
        received = []
        for packet in packets:
            received.append(self._all_to_all(packet))
            self._forward += 1
        return tuple(received)

    def a2a_reverse(self, head_output_buffer):
        received = self._all_to_all(head_output_buffer)
        self._reverse += 1
        return received

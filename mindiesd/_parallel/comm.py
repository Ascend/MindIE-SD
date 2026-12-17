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

    def delta(self, previous):
        """Subtract the snapshot taken before this layer from the cumulative counts."""
        return CommunicationCounts(
            self.max_reductions - previous.max_reductions,
            self.forward_a2a - previous.forward_a2a,
            self.reverse_a2a - previous.reverse_a2a,
        )

    def check(self, expected):
        if self != expected:
            raise RuntimeError(f"collective tally {self} differs from {expected}")


class Transport:
    """Send each forward packet separately and return one O tensor per round."""

    def __init__(self, group):
        self.group = group
        self._max = self._forward = self._reverse = 0

    def get_communication_counts(self):
        return CommunicationCounts(self._max, self._forward, self._reverse)

    def all_reduce_max(self, value):
        dist.all_reduce(value, op=dist.ReduceOp.MAX, group=self.group)
        self._max += 1
        return value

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

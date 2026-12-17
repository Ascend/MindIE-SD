# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Wire format only. The caller supplies views with destination rank on axis zero."""

from dataclasses import dataclass
from typing import NamedTuple, Protocol

from torch import Tensor


@dataclass(frozen=True)
class PacketFields:
    """One operand. Axis 0 indexes destinations before A2A and sources afterwards."""

    payload: Tensor
    scale: Tensor | None = None
    pool_sum: Tensor | None = None


class A2ASendPackets(NamedTuple):
    """Three messages for one forward round, in collective order."""

    q: Tensor
    k: Tensor
    v: Tensor


class PacketWire(Protocol):
    packets_per_round: int

    def pack_for_a2a(self, *, q: PacketFields, k: PacketFields, v: PacketFields) -> A2ASendPackets: ...

    def unpack_after_a2a(self, received) -> tuple[PacketFields, PacketFields, PacketFields]: ...


class PlaceholderWire:
    """Transmit contiguous payloads only. Preserve the input dtype and element order."""

    packets_per_round = len(A2ASendPackets._fields)

    def pack_for_a2a(self, *, q, k, v):
        return A2ASendPackets(*(field.payload.contiguous() for field in (q, k, v)))

    def unpack_after_a2a(self, received):
        q, k, v = received
        return PacketFields(q), PacketFields(k), PacketFields(v)

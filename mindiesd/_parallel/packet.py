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

import torch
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


@dataclass(frozen=True)
class PacketLayout:
    """Byte geometry of one destination's Q or K message."""

    local_seq_len: int
    dim: int
    num_scale_values: int
    pool_capacity: int

    def __post_init__(self):
        if min(self.local_seq_len, self.dim, self.num_scale_values, self.pool_capacity) < 1 or self.payload_bytes % 4:
            raise ValueError("invalid mixed packet dimensions or unaligned FP32 scale")

    @property
    def payload_bytes(self):
        return self.local_seq_len * self.dim

    @property
    def scale_bytes(self):
        return self.num_scale_values * 4

    @property
    def pool_offset_bytes(self):
        # Pad the scale field length, not the absolute starting offset of the pool.
        return self.payload_bytes + (self.scale_bytes + 511) // 512 * 512

    @property
    def packet_size_bytes(self):
        return self.pool_offset_bytes + self.pool_bytes

    @property
    def pool_bytes(self):
        return self.pool_capacity * self.dim * 4

    def field_views(self, packet):
        """Typed, strided views across destinations (or sources after A2A)."""
        if packet.dtype != torch.uint8 or packet.ndim != 2 or packet.shape[1] != self.packet_size_bytes:
            raise ValueError("expected one flat mixed byte packet per rank")
        payload = packet[:, : self.payload_bytes].view(torch.int8).unflatten(1, (self.local_seq_len, self.dim))
        scales = packet[:, self.payload_bytes : self.payload_bytes + self.scale_bytes].view(torch.float32)
        pool = packet[:, self.pool_offset_bytes :].view(torch.float32).unflatten(1, (self.pool_capacity, self.dim))
        return PacketFields(payload, scale=scales, pool_sum=pool)


def derive_packet_layout(*, local_seq_len, dim, num_scale_values, max_live_cells):
    """Reserve the two spare mixed pool slots after the largest source field."""
    return PacketLayout(local_seq_len, dim, num_scale_values, max_live_cells + 2)


class Packer:
    """Write rank-first tensor views directly into the three mixed fields."""

    def __init__(self, layout):
        self.layout = layout

    def pack(self, fields: PacketFields):
        payload, scales, pool = fields.payload, fields.scale, fields.pool_sum
        if scales is None or pool is None:
            raise ValueError("mixed Q/K require both scale and pool_sum")
        ranks = payload.size(0)
        if payload.shape != (ranks, self.layout.local_seq_len, self.layout.dim) or payload.dtype != torch.int8:
            raise ValueError("mixed Q/K payload must be INT8 [U,S,D]")
        if scales.shape != (ranks, self.layout.num_scale_values) or scales.dtype != torch.float32:
            raise ValueError("mixed scales must be FP32 [U,num_scale_values]")
        if (
            pool.ndim != 3
            or pool.shape[0] != ranks
            or pool.shape[2] != self.layout.dim
            or pool.shape[1] > self.layout.pool_capacity
            or pool.dtype != torch.float32
        ):
            raise ValueError("mixed pool must fit FP32 [U,cell,D]")
        packet = payload.new_zeros((ranks, self.layout.packet_size_bytes), dtype=torch.uint8)
        destination = self.layout.field_views(packet)
        destination.payload.copy_(payload)
        destination.scale.copy_(scales)
        destination.pool_sum[:, : pool.shape[1]].copy_(pool)
        return packet


class Unpacker:
    """Return typed views, preserving source order and padding slots."""

    def __init__(self, layout):
        self.layout = layout

    def unpack(self, packet):
        return self.layout.field_views(packet)


class MixWire:
    """Send Q/K payload, scale and pool sum. V carries only E4M3 payload bytes."""

    packets_per_round = len(A2ASendPackets._fields)

    def __init__(self, layout):
        self.layout = layout
        self.packer = Packer(layout)
        self.unpacker = Unpacker(layout)

    def pack_for_a2a(self, *, q, k, v):
        if v.scale is not None or v.pool_sum is not None:
            raise ValueError("mixed V carries only its payload")
        if (
            v.payload.dtype != torch.float8_e4m3fn
            or v.payload.shape != q.payload.shape
            or k.payload.shape != q.payload.shape
        ):
            raise ValueError("mixed V requires E4M3 with the same rank-first shape as Q/K")
        return A2ASendPackets(self.packer.pack(q), self.packer.pack(k), v.payload.view(torch.uint8).contiguous())

    def unpack_after_a2a(self, received):
        q, k, v = received
        if (
            v.dtype != torch.uint8
            or v.shape != (q.shape[0], self.layout.local_seq_len, self.layout.dim)
            or q.shape != k.shape
        ):
            raise ValueError("mixed packets must retain the same U source axis")
        return (
            self.unpacker.unpack(q),
            self.unpacker.unpack(k),
            PacketFields(v.view(torch.float8_e4m3fn)),
        )


def pack_key_metadata(means, scales, capacity):
    """Fixed-size CP message: padded FP32 K means followed by opaque scale bytes."""
    offset = capacity * means.size(-1) * 4
    raw = scales.contiguous().view(torch.uint8).flatten()
    packet = raw.new_zeros(offset + raw.numel())
    packet[: means.numel() * 4].view(torch.float32).copy_(means.flatten())
    packet[offset:].copy_(raw)
    return packet


def unpack_key_metadata(table, means, scales, capacity, num_cells):
    offset = capacity * means.size(-1) * 4
    pool = table[:, :offset].view(torch.float32).reshape(-1, means.size(-1))[:num_cells]
    steps = table[:, offset:].view(scales.dtype).reshape(table.size(0), *scales.shape)
    return pool.to(means.dtype), steps

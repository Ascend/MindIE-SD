# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Pure CPU checks for layout, wire fields and numerical reconstruction."""

import struct
import unittest
from importlib import import_module
from dataclasses import replace
from unittest.mock import Mock, sentinel

import torch

support = import_module("._support" if __package__ else "_support", __package__)
pkg = support.pkg


class TestDataContracts(unittest.TestCase):
    world = 4

    def test_topology_views_and_tally(self):
        chunks = 56 // self.world
        for shape, axis in (((3, 56, 128), 1), ((56, 7), 0), ((2, 56, 128), 1)):
            src = torch.arange(torch.Size(shape).numel()).reshape(shape)
            for chunk in range(chunks):
                heads = pkg.topology.get_heads_for_round(chunk, chunks)
                view = pkg.topology.select_heads_by_destination(src, heads, head_dim=axis)
                self.assertEqual(view.untyped_storage().data_ptr(), src.untyped_storage().data_ptr())
                for rank in range(self.world):
                    self.assertTrue(torch.equal(view[rank], src.select(axis, rank * chunks + chunk)))
        tally = pkg.comm.CommunicationCounts(1, 5, 2)
        tally.check(pkg.comm.CommunicationCounts(1, 5, 2))
        with self.assertRaises(RuntimeError):
            tally.check(pkg.comm.CommunicationCounts(1, 6, 2))

    def test_misordered_cell_sums_rejected_before_pack(self):
        cfg = pkg.config.ParallelConfig(1, 0, 1, 3, 1, 128, 1, (), 3, "mix", "rf_v3", 128)
        plan = pkg.geometry.derive_plan(cfg)
        rows = (pkg.topology.RowShard(0, 0, 3, 3),)
        mapping = pkg.geometry.PoolMapping(rows, ((0, 1),), ((1, 2),))
        swapped = pkg.consumer.BlockPoolSummary(torch.zeros(2, 1, 128), (1, 0), (2, 1), rows, "sum")
        consumer = pkg.consumer.RainFusionConsumer(
            replace(plan, pool_mapping=mapping),
            mask_builder=Mock(),
            attention_backend=Mock(),
            pool_capacity=4,
            device="cpu",
            local_pool=Mock(return_value=swapped),
        )
        with self.assertRaisesRegex(ValueError, "source cell order"):
            consumer.compute_local_pool_sums(sentinel.q, sentinel.k)

    def test_rf_summary_contract(self):
        builder = Mock(return_value=sentinel.mask)
        rows = (pkg.topology.RowShard(0, 0, 3, 4),)
        mapping = pkg.geometry.PoolMapping(rows, ((0,),), ((3,),))
        cfg = pkg.config.ParallelConfig(1, 0, 1, 4, 1, 128, 1, (), 3, "mix", "rf_v3", 128)
        plan = pkg.geometry.derive_plan(cfg, pool_mapping=mapping)
        consumer = pkg.consumer.RainFusionConsumer(
            plan,
            mask_builder=builder,
            attention_backend=Mock(),
            pool_capacity=3,
            device="cpu",
            protected_mask=sentinel.protected,
        )

        def summary(form):
            return pkg.consumer.BlockPoolSummary(torch.zeros(1, 128), (0,), (3,), rows, form)

        partial = replace(summary("mean"), rows=(pkg.topology.RowShard(0, 0, 2, 4),))
        for invalid in (None, summary("sum"), partial):
            with self.assertRaisesRegex(ValueError, "full K domain"):
                consumer.build_mask(sentinel.q_pool, invalid, sparsity=0.2, scale=0.5)
        builder.assert_not_called()
        full = summary("mean")
        self.assertIs(consumer.build_mask(sentinel.q_pool, full, sparsity=0.2, scale=0.5), sentinel.mask)
        builder.assert_called_once_with(sentinel.q_pool, full, sentinel.protected, 0.2, scale=0.5)

    def test_payload_only_preserves_dtype_and_order(self):
        fields = pkg.packet.PacketFields
        wire = pkg.packet.PlaceholderWire()
        x = torch.arange(12, dtype=torch.int32).view(3, 4).T
        sends = wire.pack_for_a2a(q=fields(x), k=fields(x + 1), v=fields(x + 2))
        for i, field in enumerate(wire.unpack_after_a2a(tuple(sends))):
            torch.testing.assert_close(field.payload, x + i)
            self.assertTrue(field.payload.is_contiguous())
            self.assertIsNone(field.scale)
            self.assertIsNone(field.pool_sum)

    def test_scale_max_is_per_block_not_concatenation(self):
        cfg = pkg.config.ParallelConfig(2, 0, 1, 64, 1, 4, 1, (), 128, "mix", "rf_v3", 128)
        restorer = pkg.distributed_quant.MixScaleRestorer(pkg.geometry.derive_plan(cfg))
        received = pkg.distributed_quant.QKVScales(
            q=torch.tensor([[2.0, 0.0], [3.0, 4.0]]), k=torch.tensor([[6.0, 1.0], [0.0, 9.0]])
        )
        scales = restorer.restore_quant_scales(received, pkg.distributed_quant.QKVScales(v=torch.ones(1, 1, 4)), 0)
        torch.testing.assert_close(scales.q, torch.tensor([3.0, 4.0]))
        torch.testing.assert_close(scales.k, torch.tensor([6.0, 9.0]))

    def test_mixed_packet_bytes(self):
        # Independent byte oracle: 12 payload bytes, 516 scale bytes, 508 pad
        # bytes, then one live and two unused FP32 pool rows (4 channels each).
        layout = pkg.packet.PacketLayout(3, 4, 129, 3)
        cfg = pkg.config.ParallelConfig(1, 0, 1, 3, 1, 4, 1, (), 3, "mix", "rf_v3", 128)
        plan = pkg.geometry.derive_plan(cfg)
        row = pkg.topology.RowShard(0, 0, 3, 3)
        mapping = pkg.geometry.PoolMapping((row,), ((7,),), ((3,),))
        consumer = pkg.consumer.RainFusionConsumer(
            replace(plan, pool_mapping=mapping),
            mask_builder=Mock(),
            attention_backend=Mock(),
            pool_capacity=layout.pool_capacity,
            device="cpu",
        )
        wire = pkg.packet.MixWire(layout)
        payload = torch.arange(-6, 6, dtype=torch.int8).reshape(1, 3, 4)
        scales = torch.arange(129, dtype=torch.float32).view(1, -1) + 0.5
        values = torch.tensor([3.0, -6.0, 9.0, 12.0]).view(1, 1, 4)
        raw_v = torch.tensor([0, 128, 1, 129, 56, 184, 64, 192, 126, 254, 127, 255], dtype=torch.uint8)
        local = pkg.distributed_quant.QKVScales(v=torch.ones(1, 1, 4))
        fields = pkg.packet.PacketFields
        packets = wire.pack_for_a2a(
            q=fields(payload, scale=scales, pool_sum=values),
            k=fields(-payload, scale=scales + 1, pool_sum=-values),
            v=fields(raw_v.view(torch.float8_e4m3fn).view_as(payload)),
        )
        reference = []
        for packet, sign, delta in ((packets.q, 1, 0), (packets.k, -1, 1)):
            fields = (
                struct.pack("12b", *(sign * n for n in range(-6, 6))),
                struct.pack("<129f", *(i + 0.5 + delta for i in range(129))),
                bytes(508),
                struct.pack("<4f", *(sign * n for n in (3, -6, 9, 12))),
                bytes(32),
            )
            self.assertEqual(bytes(packet.flatten().tolist()), b"".join(fields))
            # A receiver must ignore alignment bytes and unused pool slots.
            ref = bytearray(b"".join(fields))
            ref[528:1036] = bytes([255]) * 508
            ref[-32:] = bytes([255]) * 32
            reference.append(torch.tensor(list(ref), dtype=torch.uint8).unsqueeze(0))
        self.assertEqual(bytes(packets.v.flatten().tolist()), bytes(raw_v.tolist()))
        q, k, v = wire.unpack_after_a2a((*reference, raw_v.view(1, 3, 4)))
        received = pkg.distributed_quant.QKVScales(q=q.scale, k=k.scale)
        restored = pkg.distributed_quant.MixScaleRestorer(plan).restore_quant_scales(received, local, 0)
        pools = consumer.reconstruct_pool_means(q.pool_sum, k.pool_sum)
        data = (q.payload, k.payload, v.payload)
        for index, sign, scale in ((0, 1, restored.q), (1, -1, restored.k)):
            torch.testing.assert_close(data[index], sign * payload)
            torch.testing.assert_close(scale, scales[0] + index)
            torch.testing.assert_close(pools[index].values, (sign * values[:, 0] / 3).bfloat16())
        self.assertTrue(torch.equal(data[2].view(torch.uint8).flatten(), raw_v))
        self.assertEqual(restored.v.data_ptr(), local.v.data_ptr())

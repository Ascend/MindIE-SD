# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Check partitioned encoding against independent, unsharded quantization."""

import unittest
from importlib import import_module

import torch

pkg = import_module("._support" if __package__ else "_support", __package__).pkg


class TestMix(unittest.TestCase):
    def test_global_codes(self):
        # The 64-row block at 64 spans three ranks, and padding must not change any scale.
        n, rows, valid, h, d = 4, 35, 129, 4, 128
        rng = torch.Generator().manual_seed(19)
        inputs = [torch.randn(1, n * rows, h, d, generator=rng).bfloat16() for _ in range(3)]
        for x in inputs:
            x[:, valid:] = 500
        pending = []
        for rank in range(n):
            cfg = pkg.config.ParallelConfig(n, rank, 1, rows, h, d, 1, (), valid, "mix", "rf_v3", 128)
            plan = pkg.geometry.derive_plan(cfg, quant_block_size=64, pool_mapping=pkg.geometry.build_pool_mapping(cfg))
            codec = pkg.distributed_quant.MixQuantizer(plan)
            part = codec.prepare_local_quantization(*(x[:, rank * rows : (rank + 1) * rows] for x in inputs))
            pending.append((codec, part))
        stats = torch.stack([p.stats for _, p in pending]).amax(0)
        chunks = [c.finalize_quantization(p, stats) for c, p in pending]
        for name, x in zip(("q", "k", "v"), inputs):
            actual = torch.cat([getattr(c.payload, name).view(torch.uint8) for c in chunks], 1)
            data = x[:, :valid].float()
            if name == "v":
                scale = data.abs().amax(1) / 448
                target = (data / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                for c in chunks:
                    torch.testing.assert_close(c.retained_scales.v, scale)
            else:
                groups = data.split(64, 1)
                # Match V5 FP32 multiplication by the reciprocal at rounding ties.
                scale = torch.stack([g.abs().amax((0, 1, 3)) * (1 / 127) for g in groups], 1)
                target = torch.cat([torch.round(g / scale[:, i, None]) for i, g in enumerate(groups)], 1).to(torch.int8)
                for i, c in enumerate(chunks):
                    for j in range(i * rows // 64, (min(valid, (i + 1) * rows) + 63) // 64):
                        torch.testing.assert_close(getattr(c.scales_to_send, name)[:, j], scale[:, j])
            self.assertTrue(torch.equal(actual[:, :valid], target.view(torch.uint8)), name)
            self.assertFalse(actual[:, valid:].any())

    @unittest.skipUnless(hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend")
    def test_mix_encoders(self):
        encoders = pkg.distributed_quant._layers.resolve_mix_encoding(torch.device("npu"))
        if encoders is None:
            self.skipTest("requires A5 Triton")
        for rows, valid in [(128, 125), (72, 139), (35, 129), (65, 67)]:
            with self.subTest(rows=rows):
                self._check_shards(rows, valid, encoders)

    def _check_shards(self, rows, valid, encoders):
        # Aligned, split on both ends, a group spanning three ranks, and an empty shard.
        from unittest.mock import patch

        n, heads = 4, 5
        x = torch.arange(n * rows * 3 * heads * 128).remainder(97).sub(48).bfloat16()
        x = x.view(1, n * rows, 3, heads, 128)
        x[:, :, :, 0] = 0
        x[0, 0, 2, 0, 0] = -0.0
        x[:, valid:] = 500
        x = x.to("npu")
        inputs = []
        for rank in range(n):
            cfg = pkg.config.ParallelConfig(n, rank, 1, rows, heads, 128, 1, (), valid, "mix", "rf_v3", 128)
            plan = pkg.geometry.derive_plan(cfg, quant_block_size=64, pool_mapping=pkg.geometry.build_pool_mapping(cfg))
            shard = x[:, rank * rows : (rank + 1) * rows].unbind(2)
            self.assertFalse(shard[0].is_contiguous())
            inputs.append((pkg.distributed_quant.MixQuantizer(plan), shard))

        def encode(backend):
            with patch.object(pkg.distributed_quant._layers, "resolve_mix_encoding", return_value=backend):
                parts = [codec.prepare_local_quantization(*shard) for codec, shard in inputs]
                stats = torch.stack([p.stats for p in parts]).amax(0)
                return [codec.finalize_quantization(p, stats) for (codec, _), p in zip(inputs, parts)]

        for actual, ref in zip(encode(encoders), encode(None)):
            for name in "qkv":
                a, b = getattr(actual.payload, name), getattr(ref.payload, name)
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name)
            for name in "qk":
                self.assertTrue(torch.equal(getattr(actual.scales_to_send, name), getattr(ref.scales_to_send, name)))
            self.assertTrue(torch.equal(actual.retained_scales.v, ref.retained_scales.v))

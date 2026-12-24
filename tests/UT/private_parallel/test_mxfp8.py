# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Verify MXFP8 V reduction, shared scales and E4M3 bytes against the native path."""

import unittest
from importlib import import_module
from unittest.mock import patch

import torch

pkg = import_module("._support" if __package__ else "_support", __package__).pkg


@unittest.skipUnless(hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend")
class TestMxfp8V(unittest.TestCase):
    def test_v_shards(self):
        layers = pkg.distributed_quant._layers
        backend = layers.resolve_mxfp8_v(torch.device("npu"))
        if backend is None:
            self.skipTest("requires A5 Triton")
        for rows, valid in [(64, 231), (40, 137), (13, 36)]:
            with self.subTest(rows=rows):
                self._compare(backend, rows, valid)

    def _compare(self, backend, rows, valid):
        n, heads = 4, 5
        x = torch.randn(1, n * rows, 3, heads, 128, generator=torch.Generator().manual_seed(42)).bfloat16()
        x[:, :, 2, 0] = 0
        x[0, 0, 2, 0, 0] = -0.0
        x[:, valid:] = 512
        x = x.to("npu")
        shards = []
        for rank in range(n):
            cfg = pkg.config.ParallelConfig(n, rank, 1, rows, heads, 128, 1, (), valid, "mxfp8", "rf_v3", 128)
            plan = pkg.geometry.derive_plan(cfg, quant_block_size=32, pool_mapping=pkg.geometry.build_pool_mapping(cfg))
            shards.append(
                (
                    pkg.distributed_quant.Mxfp8Quantizer(plan),
                    x[:, rank * rows : (rank + 1) * rows].unbind(2),
                )
            )

        def run(impl):
            with patch.object(pkg.distributed_quant._layers, "resolve_mxfp8_v", return_value=impl):
                local = [q.prepare_local_quantization(*inputs) for q, inputs in shards]
                stats = torch.stack([item.stats for item in local])
                aligned = stats.amax(0)
                return stats, [q.finalize_quantization(item, aligned) for (q, _), item in zip(shards, local)]

        reference, native = run(None)
        actual, fused = run(backend)
        self.assertTrue(torch.equal(reference, actual))
        for ref, result in zip(native, fused):
            self.assertTrue(torch.equal(ref.retained_scales.v, result.retained_scales.v))
            self.assertTrue(torch.equal(ref.payload.v.view(torch.uint8), result.payload.v.view(torch.uint8)))

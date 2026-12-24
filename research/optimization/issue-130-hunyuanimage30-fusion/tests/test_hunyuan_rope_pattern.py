#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if (REPO_ROOT / "mindiesd").is_dir() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

npu_available = (
    hasattr(torch, "npu")
    and hasattr(torch.npu, "is_available")
    and torch.npu.is_available()
)
if npu_available:
    import torch_npu  # noqa: F401


class HunyuanRopeModel(torch.nn.Module):
    def forward(self, x, cos, sin):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        return x * cos + rotated * sin


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU" or not npu_available,
    "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU or NPU is unavailable.",
)
class TestHunyuanRopePatternCompilationCase(unittest.TestCase):
    def _require_registered_pattern(self):
        from mindiesd.compilation.compiliation_config import CompilationConfig

        if not hasattr(CompilationConfig.fusion_patterns, "enable_hunyuan_rope"):
            self.skipTest(
                "CompilationConfig.fusion_patterns.enable_hunyuan_rope is not registered on "
                "unpatched experimental; apply PR !618 (commit 43db9a3b45) core changes to run."
            )

    def _run_case(self, dtype):
        self._require_registered_pattern()
        from mindiesd.compilation import MindieSDBackend

        class CaptureBackend(MindieSDBackend):
            targets = []

            @classmethod
            def apply_pattern_match_passes(cls, graph, inputs):
                super().apply_pattern_match_passes(graph, inputs)
                cls.targets.extend(str(node.target) for node in graph.graph.nodes)

        generator = torch.Generator(device="cpu").manual_seed(130)
        x = torch.randn(1, 4, 16, 128, generator=generator, dtype=torch.float32).to(
            dtype=dtype, device="npu"
        )
        cos = torch.randn(1, 16, 128, generator=generator, dtype=torch.float32, device="cpu").to(
            device="npu"
        )
        sin = torch.randn(1, 16, 128, generator=generator, dtype=torch.float32, device="cpu").to(
            device="npu"
        )
        model = HunyuanRopeModel()
        CaptureBackend.targets = []
        compiled = torch.compile(model, backend=CaptureBackend())

        out_compiled = compiled(x, cos, sin)
        out_eager = model(x, cos, sin)
        torch.npu.synchronize()
        self.assertEqual(out_compiled.dtype, torch.float32)
        torch.testing.assert_close(out_compiled, out_eager, rtol=1e-6, atol=1e-6)
        self.assertIn("npu.npu_rotary_mul.default", CaptureBackend.targets)
        self.assertNotIn("mindiesd.residual_gate_add.default", CaptureBackend.targets)

    def test_hunyuan_rope_pattern_bfloat16(self):
        self._run_case(torch.bfloat16)

    def test_hunyuan_rope_pattern_float32(self):
        self._run_case(torch.float32)


if __name__ == "__main__":
    unittest.main()

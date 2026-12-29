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


def _make_non_uniform_weight(dim: int, seed: int = 127) -> torch.Tensor:
    """Build reproducible non-uniform, non-unit affine weights so omitted weight multiplications fail."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.empty(dim, dtype=torch.float32).uniform_(0.5, 2.0, generator=generator)


class HunyuanVideoRmsNormModel(torch.nn.Module):
    """魔乐社区 HunyuanVideo 1.5 的 qk RMSNorm 形态。

    对应 hyvideo/models/transformers/modules/norm_layers.py 的 RMSNorm.forward:
        output = self._norm(x.float()).type_as(x)
        output = output * self.weight
    重点是权重乘法排在 type_as 降转**之后**, 既有 rms_norm pattern 匹配不到这一形态。
    """

    def __init__(self, dim, eps=1e-6, seed=127):
        super().__init__()
        self.weight = torch.nn.Parameter(_make_non_uniform_weight(dim, seed=seed))
        self.eps = eps

    def forward(self, x: torch.Tensor):
        hidden_states_fp32 = x.float()
        normalized = hidden_states_fp32 * torch.rsqrt(
            hidden_states_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normalized.type_as(x) * self.weight


def _count_targets(graph, op_name):
    return sum(
        1
        for node in graph.graph.nodes
        if node.op == "call_function" and op_name in str(getattr(node, "target", ""))
    )


class TestHunyuanVideoRmsNormModelWeightsCPU(unittest.TestCase):
    """Verify the RMSNorm test fixture uses reproducible non-uniform, non-unit affine weights."""

    def test_reproducible_non_uniform_non_unit_weights(self):
        dim = 128
        for dtype in (torch.bfloat16, torch.float16):
            model_a = HunyuanVideoRmsNormModel(dim).to(dtype=dtype).eval()
            model_b = HunyuanVideoRmsNormModel(dim).to(dtype=dtype).eval()
            self.assertTrue(torch.equal(model_a.weight, model_b.weight))
            w_f32 = model_a.weight.detach().float()
            self.assertFalse(torch.allclose(w_f32, torch.ones_like(w_f32)))
            self.assertGreater(w_f32.std().item(), 0.1)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU" or not npu_available,
    "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU or NPU is unavailable.",
)
class TestHunyuanVideoRmsNormPatternCompilationCase(unittest.TestCase):
    def _require_registered_pattern(self):
        from mindiesd.compilation.compiliation_config import CompilationConfig

        if not hasattr(CompilationConfig.fusion_patterns, "enable_hunyuanvideo_rmsnorm"):
            self.skipTest(
                "CompilationConfig.fusion_patterns.enable_hunyuanvideo_rmsnorm is not registered "
                "on unpatched experimental; apply PR !617 (commit dc125a3702) core changes to run."
            )

    def _run_case(self, dtype, tol):
        self._require_registered_pattern()
        from mindiesd.compilation import MindieSDBackend
        from tests.compilation.test_bench_utils import benchmark

        class _RmsNormGraphBackend(MindieSDBackend):
            captured_graphs = []

            @classmethod
            def apply_pattern_match_passes(cls, graph, inputs):
                super().apply_pattern_match_passes(graph, inputs)
                cls.captured_graphs.append(graph)

        dim = 128
        model = HunyuanVideoRmsNormModel(dim, seed=127).to(dtype=dtype, device="npu").eval()
        weight_f32 = model.weight.detach().float().cpu()
        self.assertFalse(torch.allclose(weight_f32, torch.ones(dim)))
        self.assertGreater(weight_f32.std().item(), 0.1)

        generator = torch.Generator(device="cpu").manual_seed(127)
        x = torch.randn(1, 1024, 16, dim, generator=generator, dtype=torch.float32).to(
            dtype=dtype, device="npu"
        )

        _RmsNormGraphBackend.captured_graphs = []
        compiled = torch.compile(model, backend=_RmsNormGraphBackend())
        # 推理都在 no_grad 下跑: 梯度模式下 AOTAutograd 会把归一化结果额外作为前向图的输出
        # (反传算 weight 的梯度要用它), 该节点的 user 数变为 2, pattern_matcher 要求 user 数
        # 完全相等, 会以 multiple_users 拒绝匹配(见 pattern 文件顶部「推理前提」)。
        with torch.no_grad():
            compiled(x)
            torch.npu.synchronize()

            out_c = compiled(x.clone())
            out_o = model(x.clone())
            torch.npu.synchronize()

        self.assertGreater(
            torch.cosine_similarity(out_c.reshape(1, -1).to(torch.float32),
                                    out_o.reshape(1, -1).to(torch.float32))[0],
            2 ** -7,
            msg="HunyuanVideo RMSNorm pattern replacement output mismatch!",
        )
        # 余弦相似度 2 ** -7 的门槛非常松, 恒等映射也能通过, 所以这里再按对应精度的舍入误差
        # 做逐元素比对: 非单位非均匀权重下，若融合遗漏仿射乘法会立刻超出阈值。
        self.assertTrue(
            torch.allclose(out_c.to(torch.float32), out_o.to(torch.float32),
                           rtol=tol, atol=tol),
            msg="HunyuanVideo RMSNorm pattern replacement is not close to eager: "
                f"max_abs_diff={(out_c.to(torch.float32) - out_o.to(torch.float32)).abs().max().item()}",
        )

        self.assertTrue(_RmsNormGraphBackend.captured_graphs, msg="pattern pass was never applied.")
        rms_hits = sum(_count_targets(g, "rms_norm")
                       for g in _RmsNormGraphBackend.captured_graphs)
        leftover = sum(_count_targets(g, "rsqrt")
                       for g in _RmsNormGraphBackend.captured_graphs)
        self.assertGreater(rms_hits, 0,
                           msg="npu_rms_norm was not enabled by the pattern pass.")
        self.assertEqual(leftover, 0,
                         msg="the decomposed rms_norm chain survived the pattern replacement.")

        with torch.no_grad():
            compiled_time = benchmark(compiled, (x,))
            original_time = benchmark(model, (x,))
        print(f"{dtype}: compiled={compiled_time:.4f}s original={original_time:.4f}s rms_hits={rms_hits}")

    def test_hunyuanvideo_rmsnorm_pattern_bfloat16(self):
        self._run_case(torch.bfloat16, tol=2 ** -5)

    def test_hunyuanvideo_rmsnorm_pattern_float16(self):
        self._run_case(torch.float16, tol=2 ** -6)


if __name__ == "__main__":
    unittest.main()

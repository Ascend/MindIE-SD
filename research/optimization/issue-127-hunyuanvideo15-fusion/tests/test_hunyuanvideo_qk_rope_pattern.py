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

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ARCHIVE_DIR = Path(__file__).resolve().parents[1]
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


def _load_archived_pattern_module():
    module_path = (ARCHIVE_DIR / "patterns" / "hunyuanvideo_qk_rope_pattern.py").resolve()
    mod_name = "_issue127_archive_hunyuanvideo_qk_rope_pattern"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load pattern module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


class HunyuanVideoInternalQkRopeModel(torch.nn.Module):
    """HunyuanVideo 1.5 注意力块中 q/k 经内部算子产出后各自做 rotated_half RoPE 的形态。

    图内新产出的 q/k 不与调用方输入共享别名且仅有单张量 rope 消费者，允许配对替换且不改写调用方输入。
    """

    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        q = x_q + 0.0
        k = x_k + 0.0
        q_out = torch_npu.npu_rotary_mul(q, cos, sin, "half")
        k_out = torch_npu.npu_rotary_mul(k, cos, sin, "half")
        return q_out, k_out


class HunyuanVideoDirectInputQkRopeModel(torch.nn.Module):
    """调用方输入直接进入 npu_rotary_mul 的形态：配对原地替换必须被守卫拒绝以保护调用方输入。"""

    def forward(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        q_out = torch_npu.npu_rotary_mul(q, cos, sin, "half")
        k_out = torch_npu.npu_rotary_mul(k, cos, sin, "half")
        return q_out, k_out


def _count_targets(graph, op_name):
    return sum(
        1
        for node in graph.graph.nodes
        if node.op == "call_function" and op_name in str(getattr(node, "target", ""))
    )


class TestHunyuanVideoQkRopeAliasGuardCPU(unittest.TestCase):
    """Pure-CPU FX graph checks ensuring paired in-place RoPE never mutates inputs or aliases."""

    def _dummy_rotary(self, x, cos, sin):
        return x

    def test_rejects_graph_input_placeholders(self):
        pattern_mod = _load_archived_pattern_module()
        graph = torch.fx.Graph()
        q = graph.placeholder("q")
        k = graph.placeholder("k")
        cos = graph.placeholder("cos")
        sin = graph.placeholder("sin")
        q_rot = graph.call_function(self._dummy_rotary, (q, cos, sin))
        k_rot = graph.call_function(self._dummy_rotary, (k, cos, sin))
        graph.output((q_rot, k_rot))

        match = SimpleNamespace(kwargs={"q": q, "k": k}, nodes=[q_rot, k_rot])
        self.assertFalse(pattern_mod.is_safe_inplace_qk_match(match))

    def test_rejects_view_or_alias_of_graph_input(self):
        pattern_mod = _load_archived_pattern_module()
        graph = torch.fx.Graph()
        q_in = graph.placeholder("q_in")
        k_in = graph.placeholder("k_in")
        cos = graph.placeholder("cos")
        sin = graph.placeholder("sin")
        q_view = graph.call_function(torch.ops.aten.view.default, (q_in, [1, 16, 40, 128]))
        k_internal = graph.call_function(torch.ops.aten.add.Tensor, (k_in, 1.0))
        q_rot = graph.call_function(self._dummy_rotary, (q_view, cos, sin))
        k_rot = graph.call_function(self._dummy_rotary, (k_internal, cos, sin))
        graph.output((q_rot, k_rot))

        match = SimpleNamespace(kwargs={"q": q_view, "k": k_internal}, nodes=[q_rot, k_rot])
        self.assertFalse(pattern_mod.is_safe_inplace_qk_match(match))

    def test_rejects_internal_node_with_multiple_users(self):
        pattern_mod = _load_archived_pattern_module()
        graph = torch.fx.Graph()
        q_in = graph.placeholder("q_in")
        k_in = graph.placeholder("k_in")
        cos = graph.placeholder("cos")
        sin = graph.placeholder("sin")
        q_internal = graph.call_function(torch.ops.aten.add.Tensor, (q_in, 1.0))
        k_internal = graph.call_function(torch.ops.aten.add.Tensor, (k_in, 1.0))
        q_rot = graph.call_function(self._dummy_rotary, (q_internal, cos, sin))
        k_rot = graph.call_function(self._dummy_rotary, (k_internal, cos, sin))
        # q_internal is also returned in graph output, so mutating it would corrupt that output.
        graph.output((q_rot, k_rot, q_internal))

        match = SimpleNamespace(kwargs={"q": q_internal, "k": k_internal}, nodes=[q_rot, k_rot])
        self.assertFalse(pattern_mod.is_safe_inplace_qk_match(match))

    def test_accepts_non_aliased_graph_internal_nodes(self):
        pattern_mod = _load_archived_pattern_module()
        graph = torch.fx.Graph()
        q_in = graph.placeholder("q_in")
        k_in = graph.placeholder("k_in")
        cos = graph.placeholder("cos")
        sin = graph.placeholder("sin")
        q_internal = graph.call_function(torch.ops.aten.add.Tensor, (q_in, 1.0))
        k_internal = graph.call_function(torch.ops.aten.add.Tensor, (k_in, 2.0))
        q_view = graph.call_function(torch.ops.aten.transpose.int, (q_internal, 1, 2))
        q_rot = graph.call_function(self._dummy_rotary, (q_view, cos, sin))
        k_rot = graph.call_function(self._dummy_rotary, (k_internal, cos, sin))
        graph.output((q_rot, k_rot))

        match = SimpleNamespace(kwargs={"q": q_view, "k": k_internal}, nodes=[q_rot, k_rot])
        self.assertTrue(pattern_mod.is_safe_inplace_qk_match(match))


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU" or not npu_available,
    "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU or NPU is unavailable.",
)
class TestHunyuanVideoQkRopePatternCompilationCase(unittest.TestCase):
    def _require_registered_pattern(self):
        from mindiesd.compilation.compiliation_config import CompilationConfig

        if not hasattr(CompilationConfig.fusion_patterns, "enable_hunyuanvideo_qk_rope"):
            self.skipTest(
                "CompilationConfig.fusion_patterns.enable_hunyuanvideo_qk_rope is not registered "
                "on unpatched experimental; apply PR !617 (commit dc125a3702) core changes to run."
            )

    def _run_case(self, dtype):
        self._require_registered_pattern()
        from mindiesd.compilation import MindieSDBackend
        from tests.compilation.test_bench_utils import benchmark

        class _QkRopeGraphBackend(MindieSDBackend):
            captured_graphs = []

            @classmethod
            def apply_pattern_match_passes(cls, graph, inputs):
                super().apply_pattern_match_passes(graph, inputs)
                cls.captured_graphs.append(graph)

        B, S, H, D = 1, 16, 40, 128
        model = HunyuanVideoInternalQkRopeModel()
        q = torch.randn(B, S, H, D, dtype=dtype, device="npu")
        k = torch.randn(B, S, H, D, dtype=dtype, device="npu")
        cos = torch.rand(B, S, 1, D, dtype=dtype, device="npu")
        sin = torch.rand(B, S, 1, D, dtype=dtype, device="npu")
        q_before = q.clone()
        k_before = k.clone()

        _QkRopeGraphBackend.captured_graphs = []
        compiled = torch.compile(model, backend=_QkRopeGraphBackend())
        q_c, k_c = compiled(q, k, cos, sin)
        torch.npu.synchronize()

        # 编译前后调用方输入必须严格不变，不允许被配对 RoPE 原地改写。
        self.assertTrue(
            torch.equal(q, q_before),
            msg=f"Compiled QK RoPE mutated caller input q in-place for {dtype}!",
        )
        self.assertTrue(
            torch.equal(k, k_before),
            msg=f"Compiled QK RoPE mutated caller input k in-place for {dtype}!",
        )

        q_o, k_o = model(q_before, k_before, cos, sin)
        for name, out_c, out_o in (("q", q_c, q_o), ("k", k_c, k_o)):
            self.assertGreater(
                torch.cosine_similarity(out_c.reshape(1, -1).to(torch.float32),
                                        out_o.reshape(1, -1).to(torch.float32))[0],
                2 ** -7,
                msg=f"HunyuanVideo QK RoPE pattern replacement output mismatch on {name}!",
            )
            self.assertTrue(
                torch.allclose(out_c.to(torch.float32), out_o.to(torch.float32),
                               rtol=2 ** -5, atol=2 ** -5),
                msg=f"HunyuanVideo QK RoPE pattern replacement is not close to eager on {name}: "
                    f"max_abs_diff={(out_c.to(torch.float32) - out_o.to(torch.float32)).abs().max().item()}",
            )

        self.assertTrue(_QkRopeGraphBackend.captured_graphs, msg="pattern pass was never applied.")
        paired_hits = sum(_count_targets(g, "apply_rotary_pos_emb")
                          for g in _QkRopeGraphBackend.captured_graphs)
        leftover_muls = sum(_count_targets(g, "npu_rotary_mul")
                            for g in _QkRopeGraphBackend.captured_graphs)
        self.assertGreater(paired_hits, 0,
                           msg="the QK-paired RoPE operator was not enabled by the pattern pass.")
        self.assertEqual(leftover_muls, 0,
                         msg="npu_rotary_mul survived the QK-paired RoPE pattern replacement.")

        # Direct graph-input model must keep caller q/k unmodified even after compiled execution.
        direct_model = HunyuanVideoDirectInputQkRopeModel()
        direct_q = q_before.clone()
        direct_k = k_before.clone()
        direct_compiled = torch.compile(direct_model, backend=_QkRopeGraphBackend())
        dq_c, dk_c = direct_compiled(direct_q, direct_k, cos, sin)
        torch.npu.synchronize()
        self.assertTrue(
            torch.equal(direct_q, q_before),
            msg=f"Direct-input compiled QK RoPE mutated caller input q in-place for {dtype}!",
        )
        self.assertTrue(
            torch.equal(direct_k, k_before),
            msg=f"Direct-input compiled QK RoPE mutated caller input k in-place for {dtype}!",
        )
        dq_o, dk_o = direct_model(q_before, k_before, cos, sin)
        self.assertTrue(torch.allclose(dq_c.to(torch.float32), dq_o.to(torch.float32), rtol=2 ** -5, atol=2 ** -5))
        self.assertTrue(torch.allclose(dk_c.to(torch.float32), dk_o.to(torch.float32), rtol=2 ** -5, atol=2 ** -5))

        compiled_time = benchmark(compiled, (q, k, cos, sin))
        original_time = benchmark(model, (q, k, cos, sin))
        print(f"{dtype}: compiled={compiled_time:.4f}s original={original_time:.4f}s "
              f"paired_hits={paired_hits}")

    def test_hunyuanvideo_qk_rope_pattern_bfloat16(self):
        self._run_case(torch.bfloat16)

    def test_hunyuanvideo_qk_rope_pattern_float32(self):
        self._run_case(torch.float32)


if __name__ == "__main__":
    unittest.main()

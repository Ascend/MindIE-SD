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

"""CPU-only negative controls for multi-card evidence acceptance."""

import copy
import json
import tempfile
import unittest
from importlib import util
from pathlib import Path

import torch

SPEC = util.spec_from_file_location(
    "multicard_support", Path(__file__).with_name("multicard_support.py")
)
SUPPORT = util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPPORT)


def reports(world_size=2, layer_count=1):
    def make_layer(layer_idx):
        return {
            "layer": layer_idx,
            "weight_identity": True,
            "migration_changed": True,
            "on_off": {"passed": True},
            "on_reference": {"passed": True},
            "off_reference": {"passed": True},
            "dispatch_call_count": 4,
        }

    result = []
    for rank in range(world_size):
        configuration = {
            "rank": rank,
            "world_size": world_size,
            "layers": layer_count,
            "configuration_hash": "fixture-hash",
            "model_identity": {"name": "fixture"},
            "warmup": 1,
            "repeats": 3,
        }
        phases = [
            {"phase": phase_idx, "layers": [make_layer(i) for i in range(layer_count)]}
            for phase_idx in range(2)
        ]
        result.append(
            {
                "rank": rank,
                "status": "passed",
                "configuration": copy.deepcopy(configuration),
                "phases": phases,
                "counters": {
                    "profile_received": 2 * layer_count,
                    "update_consumed": 2 * layer_count,
                    "dispatch_calls": 2 * layer_count * 4,
                },
            }
        )
    return result


class TestMulticardEvidenceGate(unittest.TestCase):
    def test_layout_owner_and_slot(self):
        self.assertEqual(SUPPORT.validate_layout([[0, 2], [1, 3]], 4)[2], (0, 1))

    def test_invalid_layouts_fail(self):
        for layout in ([[0, 0], [1, 2]], [[0], [1]], [[0, 1], [2, 4]], [[0, 1], [1, 2]]):
            with self.subTest(layout=layout), self.assertRaises(AssertionError):
                SUPPORT.validate_layout(layout, 4)

    def test_timing_uses_bracketed_control(self):
        result = SUPPORT.timing_summary([10, 10, 10], [8, 8, 8], [12, 12, 12])
        self.assertEqual(result["control_mean_ms"], 11)
        self.assertAlmostEqual(result["speedup"], 11 / 8)
        self.assertEqual(result["verdict"], "indistinguishable")

    def test_invalid_latency_fails(self):
        for values in ([1, 2], [1, -2, 3], [1, float("nan"), 3], [1, float("inf"), 3]):
            with self.subTest(values=values), self.assertRaises(AssertionError):
                SUPPORT.timing_summary(values, [8, 8, 8], [10, 10, 10])

    def test_complete_reports_pass(self):
        self.assertEqual(SUPPORT.validate_reports(reports(), 2, 1)["status"], "passed")

    def test_missing_or_duplicate_rank_fails(self):
        for value in (reports()[:1], [reports()[0], reports()[0]]):
            with self.subTest(value=value), self.assertRaises(AssertionError):
                SUPPORT.validate_reports(value, 2, 1)

    def test_weight_and_forward_corruption_fail(self):
        for key in ("weight_identity", "migration_changed", "on_off", "on_reference", "off_reference"):
            value = reports()
            layer = value[0]["phases"][1]["layers"][0]
            layer[key] = {"passed": False} if key.startswith(("on_", "off_")) else False
            with self.subTest(key=key), self.assertRaises(AssertionError):
                SUPPORT.validate_reports(value, 2, 1)

    def test_missing_off_reference_fails(self):
        value = reports()
        del value[0]["phases"][1]["layers"][0]["off_reference"]
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(value, 2, 1)

    def test_truncated_four_card_reports_fail_as_two_card(self):
        four_card = reports(world_size=4, layer_count=1)
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(four_card[:2], 2, 1)

    def test_configuration_rank_mismatch_fails(self):
        value = reports()
        value[1]["configuration"]["rank"] = 0
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(value, 2, 1)

    def test_duplicate_phase_and_layer_ids_fail(self):
        dup_phase = reports()
        dup_phase[0]["phases"][1] = copy.deepcopy(dup_phase[0]["phases"][0])
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(dup_phase, 2, 1)

        dup_layer = reports(world_size=2, layer_count=2)
        dup_layer[1]["phases"][0]["layers"][1] = copy.deepcopy(
            dup_layer[1]["phases"][0]["layers"][0]
        )
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(dup_layer, 2, 2)

    def test_bitwise_equal_distinguishes_signed_zero(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            pos_zero = torch.tensor([0.0, 1.0], dtype=dtype)
            neg_zero = torch.tensor([-0.0, 1.0], dtype=dtype)
            with self.subTest(dtype=dtype):
                self.assertTrue(torch.equal(pos_zero, neg_zero))
                self.assertFalse(SUPPORT.tensors_bitwise_equal(pos_zero, neg_zero))
                self.assertTrue(SUPPORT.tensors_bitwise_equal(pos_zero, pos_zero.clone()))
        self.assertFalse(
            SUPPORT.tensors_bitwise_equal(
                torch.zeros(2, dtype=torch.float32), torch.zeros(2, dtype=torch.float16)
            )
        )
        self.assertFalse(
            SUPPORT.tensors_bitwise_equal(
                torch.zeros(2, 1, dtype=torch.float32), torch.zeros(1, 2, dtype=torch.float32)
            )
        )

    def test_summary_write_failure_marks_report_failed(self):
        value = reports()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)

            def failing_write(path, payload):
                if Path(path).name == "summary.json":
                    raise OSError("simulated summary write failure")
                SUPPORT.write_json(path, payload)

            with self.assertRaisesRegex(OSError, "simulated summary write failure"):
                SUPPORT.finalize_and_write_reports(
                    value[0], value, 0, 2, 1, out_dir, write_fn=failing_write
                )
            persisted = json.loads((out_dir / "rank-0.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["status"], "failed")
            self.assertIn("simulated summary write failure", persisted["error"])
            with self.assertRaises(AssertionError):
                SUPPORT.validate_reports([persisted, value[1]], 2, 1)

    def test_offline_summary_infers_single_layer_and_rejects_layer_mismatch(self):
        value = reports(world_size=2, layer_count=1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for item in value:
                SUPPORT.write_json(tmp_dir / f"rank-{item['rank']}.json", item)
            summary = SUPPORT.summarize_directory(tmp_dir, 2, tmp_dir / "summary.json")
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["layer_count"], 1)

            value[1]["configuration"]["layers"] = 2
            SUPPORT.write_json(tmp_dir / "rank-1.json", value[1])
            with self.assertRaises(AssertionError):
                SUPPORT.summarize_directory(tmp_dir, 2, tmp_dir / "summary-bad.json")

    def test_missing_consumption_fails(self):
        value = reports()
        value[1]["counters"]["update_consumed"] = 1
        with self.assertRaises(AssertionError):
            SUPPORT.validate_reports(value, 2, 1)


if __name__ == "__main__":
    unittest.main()

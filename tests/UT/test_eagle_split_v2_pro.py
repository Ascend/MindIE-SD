# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check the production CLI without registering a device operator."""

from dataclasses import replace
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.ops.eagle_split_norm_rope_concat_v2.batch import Batch
from tests.ops.eagle_split_norm_rope_concat_v2.cases import custom_profile_case, flags, parse, selected
from tests.ops.eagle_split_norm_rope_concat_v2.performance import measurement, summary
from tests.ops.eagle_split_norm_rope_concat_v2.runtime import options


class TestProductionPlans(unittest.TestCase):
    def test_comparison_baselines(self):
        from tests.ops.eagle_split_norm_rope_concat_v2.compare_performance import comparison_cases

        cases = comparison_cases()
        self.assertEqual(
            [(c.mode, c.sections, c.baseline) for c in cases],
            [(1, (128,), "v1"), (1, (96,), "v1"), (1, (48, 48), "composed"), (0, (48, 48), "v1")],
        )
        for case in cases:
            self.assertEqual(case.shape, (1, 5672, 168, 128))
            self.assertEqual(case.outputs, [(1, 56, 5672, 128)] * 3)
            if case.baseline == "v1":
                self.assertEqual(case.attrs(legacy=True)["rotary_dim"], case.r)

    def test_paired_timing(self):
        from tests.ops.eagle_split_norm_rope_concat_v2.compare_performance import paired_timings

        order = []

        def sample(path):
            order.append(path)
            return [2.0, 4.0, 90.0] if path == "composed" else [1.0, 2.0, 40.0]

        result = paired_timings("composed", 2, sample)
        self.assertEqual(order, ["composed", "v2", "v2", "composed"])
        self.assertEqual(result["composed"]["median_us"], 4.0)
        self.assertEqual(result["v2"]["median_us"], 2.0)
        with self.assertRaises(ValueError):
            paired_timings("v1", 2, lambda path: [float("nan")])

    @patch.dict(os.environ, {"MSPROF_WARMUP": "20", "TEST_COUNT": "3"})
    def test_paired_presets(self):
        accuracy, plan = options(parse("accuracy", []), False)
        perf, timing = options(parse("perf", []), True)
        self.assertEqual(len(perf), 10)
        self.assertEqual(len({c.shape for c in perf.values()}), 6)
        self.assertEqual((plan["mode"], plan["stress_runs"]), ("all", 1000))
        self.assertEqual((timing["warmup"], timing["runs"]), (20, 3))
        self.assertEqual(sum(c.distribution == "uniform" for c in accuracy.values()), 5)
        self.assertEqual({i: replace(c, distribution="normal") for i, c in accuracy.items()}, perf)
        self.assertEqual({c.k_cache_mode for c in perf.values()}, {None, 0, 1, 2})
        self.assertEqual({c.index_groups for c in perf.values() if c.expected_key == 20012}, {1, 3})
        for kind, cases, saved in (("accuracy", accuracy, plan), ("perf", perf, timing)):
            self.assertEqual(options(parse(kind, []), kind == "perf", saved)[0], cases)
            for i, case in cases.items():
                args = parse(kind, flags(case).split())
                self.assertEqual(selected(args, kind == "perf"), {i: case})
                profile = parse("profile", [*flags(case, profile=True).split(), "--dry-run"])
                self.assertEqual(selected(profile, True), {i: perf[i]})

    def test_physical_parameters(self):
        for kind in ("accuracy", "perf"):
            for suite, count in (("pro", 4), ("v2", 4), ("indexed", 2)):
                self.assertEqual(len(selected(parse(kind, ["--suite", suite]), kind == "perf")), count)
            for groups in (1, 3):
                args = parse(kind, f"--qkv-shape 28908 72 128 --weight-groups {groups}".split())
                result = selected(args, kind == "perf")
                self.assertEqual(len(result), 1)
                case = next(iter(result.values()))
                self.assertEqual(case.expected_key, 20012)
                self.assertEqual(case.attrs()["rotary_dim"], [96])
                self.assertEqual(case.cache, (28908, 48))
                self.assertEqual(case.outputs, [(28908, 24, 128)] * 3)
                self.assertEqual(case.index_counts, (28644, 250, 14))
            for suffix in ("--rope-fused 1", "--cache-dtype bf16", "--output-layout bnsd", "--k-cache-mode 0"):
                with self.assertRaises(ValueError):
                    selected(parse(kind, ["--suite", "indexed", *suffix.split()]), kind == "perf")

    def test_profile_rotary_dim(self):
        argv = "--dry-run --qkv-shape 3 5 128 --heads 3 1 1 --cache-width half".split()
        for widths, expected in (("96", [96]), ("48,48", [48, 48])):
            case = custom_profile_case(parse("profile", [*argv, "--rotary-dim", widths]))
            self.assertEqual(case.attrs()["rotary_dim"], expected)
            self.assertEqual(case.cache, (3, 48))
        for invalid in ("0", "31,65", "32,32,80", "32,"):
            with self.assertRaises(ValueError):
                custom_profile_case(parse("profile", [*argv, "--rotary-dim", invalid]))

    def test_report_layouts(self):
        cases = selected(parse("perf", []), True)
        packed = next(case for case in cases.values() if case.shape == (1, 5672, 168, 128))
        for case, layout, shapes in (
            (packed, "BNSD", ["[1,56,5672,128]"] * 3),
            (replace(packed, bnsd=False), "BSND", ["[1,5672,56,128]"] * 3),
            (
                replace(packed, batch=0, bnsd=False, heads=(8, 2, 2)),
                "SND",
                ["[5672,8,128]", "[5672,2,128]", "[5672,2,128]"],
            ),
        ):
            row = measurement(case, 1.0, "v2")
            self.assertEqual(row["output_bnsd"], case.bnsd)
            self.assertEqual(row["output_layout"], layout)
            self.assertEqual([row[f"{name} shape"] for name in "QKV"], shapes)
        for case in cases.values():
            row = measurement(case, 1.0, "v2")
            self.assertEqual(row["k_cache layout"], "SND" if case.k_cache_mode else "")
            self.assertEqual(row["k_cache shape"], row["K shape"] if case.k_cache_mode else "")

    def test_partial_and_complete_summary(self):
        args = parse("perf", "--suite pro --k-cache-mode 2 --runs 3".split())
        cases, plan = options(args, True)
        self.assertEqual(len(cases), 1)
        index = next(iter(cases))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "perf"
            with Batch("perf", output=path) as batch:
                summary(batch, cases, plan, False)
                for r, duration in enumerate((57.2, 54.0, 63.0), 1):
                    batch.commit(
                        f"{index}-v2-{r}",
                        {"device": 1},
                        task_us=duration,
                        tiling_keys=[11032],
                        data=str(path / f"round{r}"),
                    )
                    summary(batch, cases, plan, r == 3)
                    report = (path / "final_summary.txt").read_text(encoding="utf-8")
                    self.assertIn(f"{r}/3", report)
                    self.assertIn(str(path / f"round{r}"), report)
                    self.assertEqual("PARTIAL" in report, r != 3)
                self.assertIn("WARNING", report)
                self.assertIn("54.0", report)
                self.assertNotIn("Tiling Key", report)
                self.assertNotIn("11032", report)
                with (path / "final_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                    winner = next(csv.DictReader(stream))
                self.assertEqual(winner["QKV shape"], "[3096,8,3,128]")
                self.assertEqual((winner["input_layout"], winner["output_bnsd"]), ("SH3D", "False"))
                self.assertEqual((winner["output_layout"], winner["K shape"]), ("SND", "[3096,8,128]"))
                self.assertEqual((winner["k_cache layout"], winner["k_cache shape"]), ("SND", "[3096,8,128]"))
                self.assertEqual(winner["rotary_dim"], "[32,48,48]")
                self.assertEqual(winner["k_cache_mode"], "2")
                self.assertEqual(winner["Task Duration(us)"], "54.0")
                self.assertFalse({"Round", "DataDir", "Tiling Key", "Max(us)", "Spread(%)", "Scenario"} & winner.keys())
                details = json.loads((path / "final_summary.json").read_text(encoding="utf-8"))["results"][0]
                self.assertEqual((details["round"], details["data_dir"]), (2, str(path / "round2")))

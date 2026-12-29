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
"""Exercise the public trigger-eval CLI with isolated repository fixtures."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_trigger_evals.py"


class TriggerEvalCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="trigger-eval-cli-"))
        self.addCleanup(shutil.rmtree, self.root)
        self.skills = []
        for name in ("skill-a", "skill-b"):
            path = self.root / ".agents/skills" / name / "SKILL.md"
            path.parent.mkdir(parents=True)
            path.write_text(f"---\nname: {name}\ndescription: {name} tasks\n---\nBody\n", encoding="utf-8")
            self.skills.append(path)
        self.cases = [
            {"id": "negative-source", "category": "negative", "prompt": "Other task", "acceptable_primary": []},
            {
                "id": "positive-source",
                "category": "positive",
                "prompt": "Skill task",
                "acceptable_primary": ["skill-a", "skill-b"],
            },
        ]
        self.case_path = self.root / ".agents/evals/trigger-routing.json"
        self.case_path.parent.mkdir(parents=True)
        self.save(self.case_path, self.cases)
        self.pack_path = self.root / "pack.json"
        packed = self.run_cli("--pack", "--out", self.pack_path)
        self.assertEqual(packed.returncode, 0, packed.stderr)
        self.pack = json.loads(self.pack_path.read_text(encoding="utf-8"))
        self.results = {
            "schema": 1,
            "model": "cli-test-fixture",
            "suite_sha256": self.pack["suite_sha256"],
            "catalog_sha256": self.pack["catalog_sha256"],
            "results": [
                {"id": "case-002", "primary": "skill-b", "reason": "Matches skill B"},
                {"id": "case-001", "primary": None, "reason": "Outside catalog"},
            ],
        }
        self.result_path = self.root / "results.json"

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), *map(str, args)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def check_results(self, *args, results=None):
        self.save(self.result_path, self.results if results is None else results)
        return self.run_cli("--check", "--results", self.result_path, *args)

    def test_pack_is_label_free_and_uses_opaque_ids(self):
        self.assertEqual([x["id"] for x in self.pack["cases"]], ["case-001", "case-002"])
        self.assertTrue(all(set(x) == {"id", "prompt"} for x in self.pack["cases"]))
        self.assertNotIn("negative-source", json.dumps(self.pack))
        self.assertNotIn("positive-source", json.dumps(self.pack))
        self.assertEqual([x["prompt"] for x in self.pack["cases"]], [x["prompt"] for x in self.cases])

    def test_complete_results_map_back_to_sources_in_any_order(self):
        output = self.root / "score.json"
        result = self.check_results("--out", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        score = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(score["positive"], {"matched": 1, "total": 1})
        self.assertEqual(score["negative"], {"false_positives": 0, "total": 1})
        self.assertEqual([x["id"] for x in score["checks"]], ["negative-source", "positive-source"])
        self.assertEqual([x["primary"] for x in score["checks"]], [None, "skill-b"])
        self.assertTrue(all(x["passed"] for x in score["checks"]))

    def test_wrong_routes_return_one_and_count_both_errors(self):
        rows = copy.deepcopy(self.results)
        rows["results"][0]["primary"] = None
        rows["results"][1]["primary"] = "skill-a"
        result = self.check_results(results=rows)
        self.assertEqual(result.returncode, 1, result.stderr)
        score = json.loads(result.stdout)
        self.assertEqual(score["positive"], {"matched": 0, "total": 1})
        self.assertEqual(score["negative"], {"false_positives": 1, "total": 1})

    def test_changed_cases_reject_old_results(self):
        self.cases[0]["prompt"] = "Changed task"
        self.save(self.case_path, self.cases)
        result = self.check_results()
        self.assertEqual(result.returncode, 2)
        self.assertIn("suite_sha256", result.stderr)

    def test_changed_metadata_rejects_old_results(self):
        self.skills[0].write_text("---\nname: skill-a\ndescription: Changed\n---\nBody\n", encoding="utf-8")
        result = self.check_results()
        self.assertEqual(result.returncode, 2)
        self.assertIn("catalog_sha256", result.stderr)

    def test_inline_dashes_in_description_affect_catalog_digest(self):
        self.skills[0].write_text(
            "---\nname: skill-a\ndescription: handle A --- initial details\n---\nBody\n",
            encoding="utf-8",
        )
        pack_before_path = self.root / "pack-inline-before.json"
        packed_before = self.run_cli("--pack", "--out", pack_before_path)
        self.assertEqual(packed_before.returncode, 0, packed_before.stderr)
        pack_before = json.loads(pack_before_path.read_text(encoding="utf-8"))
        self.assertIn("initial details", pack_before["catalog"][0]["metadata"])

        results_before = {
            **self.results,
            "suite_sha256": pack_before["suite_sha256"],
            "catalog_sha256": pack_before["catalog_sha256"],
        }
        self.skills[0].write_text(
            "---\nname: skill-a\ndescription: handle A --- updated details\n---\nBody\n",
            encoding="utf-8",
        )
        pack_after_path = self.root / "pack-inline-after.json"
        packed_after = self.run_cli("--pack", "--out", pack_after_path)
        self.assertEqual(packed_after.returncode, 0, packed_after.stderr)
        pack_after = json.loads(pack_after_path.read_text(encoding="utf-8"))
        self.assertIn("updated details", pack_after["catalog"][0]["metadata"])
        self.assertNotEqual(pack_before["catalog_sha256"], pack_after["catalog_sha256"])

        stale_check = self.check_results(results=results_before)
        self.assertEqual(stale_check.returncode, 2)
        self.assertIn("catalog_sha256", stale_check.stderr)

    def test_invalid_results_return_two(self):
        for kind in ("missing", "duplicate", "extra", "unknown", "absent-primary", "empty-reason", "schema"):
            with self.subTest(kind=kind):
                rows = copy.deepcopy(self.results)
                if kind == "missing":
                    rows["results"].pop()
                elif kind == "duplicate":
                    rows["results"].append(rows["results"][0])
                elif kind == "extra":
                    rows["results"].append({"id": "case-999", "primary": None, "reason": "Extra"})
                elif kind == "unknown":
                    rows["results"][0]["primary"] = "missing-skill"
                elif kind == "absent-primary":
                    del rows["results"][0]["primary"]
                elif kind == "empty-reason":
                    rows["results"][0]["reason"] = " "
                else:
                    rows["schema"] = True
                result = self.check_results(results=rows)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertTrue(result.stderr.strip())

    def test_invalid_arguments_and_json_return_two(self):
        for args in ((), ("--pack",), ("--check",), ("--pack", "--check")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args).returncode, 2)
        self.case_path.write_text("invalid JSON", encoding="utf-8")
        self.assertEqual(self.run_cli("--pack", "--out", self.pack_path).returncode, 2)

    def test_missing_and_malformed_catalog_return_two(self):
        self.skills[0].write_text("No frontmatter", encoding="utf-8")
        malformed = self.run_cli("--pack", "--out", self.pack_path)
        self.assertEqual(malformed.returncode, 2)
        self.assertIn("frontmatter", malformed.stderr)
        for path in self.skills:
            path.unlink()
        missing = self.run_cli("--pack", "--out", self.pack_path)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("catalog is empty", missing.stderr)

    def test_selftest_command(self):
        result = self.run_cli("--selftest")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS", result.stdout)
        optimized = subprocess.run(
            [sys.executable, "-O", str(SCRIPT), "--selftest"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(optimized.returncode, 0, optimized.stderr)
        self.assertIn("PASS", optimized.stdout)


if __name__ == "__main__":
    unittest.main()

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Exercise the device scripts' configuration paths without importing NPU libraries."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "tests/ops/eagle_rms_norm_indexed_scale_shift"


class TestIndexModulationCli(unittest.TestCase):
    def run_cli(self, script, *args):
        env = dict(os.environ)
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        return subprocess.run(
            [sys.executable, str(SCRIPTS / script), *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_public_width_boundary(self):
        for script in ("profile_index_modulation_prod.py", "check_index_modulation_prod_accuracy.py"):
            with self.subTest(script=script):
                accepted = self.run_cli(script, "--hidden-size", "8192", "--validate-only")
                self.assertEqual(accepted.returncode, 0, accepted.stderr)
                self.assertIn("hidden=8192", accepted.stdout)
                for width in ("0", "8193"):
                    rejected = self.run_cli(script, "--hidden-size", width, "--validate-only")
                    self.assertEqual(rejected.returncode, 2, rejected.stderr)

    def test_production_scenes_preserved(self):
        for script in ("profile_index_modulation_prod.py", "check_index_modulation_prod_accuracy.py"):
            with self.subTest(script=script):
                result = self.run_cli(script, "--suite", "production", "--list-scenes")
                self.assertEqual(result.returncode, 0, result.stderr)
                scenes = [tuple(map(int, line.split()[:3])) for line in result.stdout.splitlines()]
                self.assertEqual(
                    scenes,
                    [(n, h, k) for n, k in ((13640, 3), (5672, 12)) for h in (2048, 5376, 6656, 7168)],
                )

    def test_production_rejects_shape_override(self):
        result = self.run_cli(
            "profile_index_modulation_prod.py", "--suite", "production", "--rows", "1", "--list-scenes"
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("cannot be combined", result.stderr)

    def test_profile_modes(self):
        for pattern in ("random", "repeated"):
            result = self.run_cli("profile_index_modulation_prod.py", "--index-pattern", pattern, "--validate-only")
            self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_cli(
            "profile_index_modulation_prod.py", "--public-strided", "--iterations", "0", "--validate-only"
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--iterations", result.stderr)


if __name__ == "__main__":
    unittest.main()

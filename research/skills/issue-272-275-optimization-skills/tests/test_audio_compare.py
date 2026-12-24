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
import json
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/audio_compare.py'
SPEC = importlib.util.spec_from_file_location('audio_compare', SCRIPT)
AUDIO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIO)


def write_audio(path, values, rate=16000, subtype='FLOAT'):
    sf.write(path, np.asarray(values), rate, subtype=subtype)
    return path


def run_cli(pair, output, *args):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            '--baseline',
            str(pair[0]),
            '--candidate',
            str(pair[1]),
            '--output',
            str(output),
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
    )


class TestAudioCompare(unittest.TestCase):
    def setUp(self):
        self.tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp_path)
        values = np.array([[0.1, -0.2], [0.25, 0.4], [-0.5, 0.0]])
        self.pair = (
            write_audio(self.tmp_path / 'baseline.wav', values),
            write_audio(self.tmp_path / 'candidate.wav', values),
        )

    def test_identical_audio(self):
        for mode in ('bytes', 'samples', 'numeric'):
            with self.subTest(mode=mode):
                report = AUDIO.compare(*self.pair, mode=mode, max_abs=0.0 if mode == 'numeric' else None)
                self.assertEqual(report['status'], 'pass')
                self.assertEqual(report['metrics']['max_abs'], 0.0)
                self.assertEqual(report['baseline']['channels'], 2)
                self.assertEqual(report['perceptual_quality'], 'not_evaluated')

    def test_container_bytes_and_decoded_samples_are_distinct(self):
        values = [0.0, 0.25, -0.5]
        write_audio(self.pair[0], values, subtype='PCM_16')
        write_audio(self.pair[1], values, subtype='FLOAT')
        self.assertEqual(AUDIO.compare(*self.pair, mode='bytes')['status'], 'fail')
        self.assertEqual(AUDIO.compare(*self.pair, mode='samples')['status'], 'pass')

    def test_numeric_threshold_and_exact_samples(self):
        write_audio(self.pair[0], [0.1, 0.2])
        write_audio(self.pair[1], [0.1, 0.21])
        self.assertEqual(AUDIO.compare(*self.pair, mode='numeric', max_abs=0.011)['status'], 'pass')
        self.assertEqual(AUDIO.compare(*self.pair, mode='numeric', max_abs=0.009)['status'], 'fail')
        self.assertEqual(AUDIO.compare(*self.pair, mode='samples')['status'], 'fail')

    def test_metadata_mismatch_fails(self):
        cases = [(8000, [[0.1, 0.2]] * 3), (16000, [0.1] * 3), (16000, [[0.1, 0.2]] * 4)]
        for rate, values in cases:
            with self.subTest(rate=rate, values=values):
                write_audio(self.pair[1], values, rate=rate)
                report = AUDIO.compare(*self.pair, mode='numeric', max_abs=1.0)
                self.assertEqual(report['status'], 'fail')
                self.assertIn('metadata', report['reason'])

    def test_nonfinite_samples_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                write_audio(self.pair[1], [value, 0.1])
                with self.assertRaisesRegex(ValueError, 'finite'):
                    AUDIO.compare(*self.pair, mode='samples')

    def test_numeric_requires_finite_nonnegative_threshold(self):
        for limit in (None, -1.0, np.nan, np.inf):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, 'max_abs'):
                    AUDIO.compare(*self.pair, mode='numeric', max_abs=limit)

    def test_empty_audio_rejected(self):
        path = write_audio(self.tmp_path / 'empty.wav', np.empty((0, 1)))
        with self.assertRaisesRegex(ValueError, 'empty'):
            AUDIO.compare(path, path, mode='samples')

    def test_silence_and_clipping_are_reported(self):
        path = write_audio(self.tmp_path / 'health.wav', [0.0, 1.0, -1.0, 0.5])
        report = AUDIO.compare(path, path, mode='samples')
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['baseline']['health']['silent_fraction'], 0.25)
        self.assertEqual(report['baseline']['health']['clipped_fraction'], 0.5)
        self.assertEqual(report['perceptual_quality'], 'not_evaluated')

    def test_cli_pass_fail_error_and_json(self):
        output = self.tmp_path / 'result.json'
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 0)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['status'], 'pass')
        write_audio(self.pair[1], [[0.9, 0.1]] * 3)
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 1)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['status'], 'fail')
        self.pair[1].unlink()
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 2)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['status'], 'error')

    def test_cli_requires_threshold_and_explicit_mode(self):
        output = self.tmp_path / 'result.json'
        self.assertEqual(run_cli(self.pair, output, '--mode', 'numeric').returncode, 2)
        self.assertEqual(run_cli(self.pair, output).returncode, 2)

    def test_cli_preserves_input_files(self):
        original = self.pair[0].read_bytes()
        self.assertEqual(run_cli(self.pair, self.pair[0], '--mode', 'samples').returncode, 2)
        self.assertEqual(self.pair[0].read_bytes(), original)

    def test_cli_nonfinite_is_error_with_valid_json(self):
        write_audio(self.pair[1], [np.nan, 0.0])
        output = self.tmp_path / 'error.json'
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 2)
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'error')
        self.assertEqual(report['perceptual_quality'], 'not_evaluated')

    def test_cli_preserves_hardlinked_input(self):
        output = self.tmp_path / 'linked-report.json'
        output.hardlink_to(self.pair[0])
        original = self.pair[0].read_bytes()
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 2)
        self.assertEqual(self.pair[0].read_bytes(), original)

    def test_cli_preserves_hardlinked_input_via_missing_subdir_parent(self):
        linked = self.tmp_path / 'linked-report.json'
        linked.hardlink_to(self.pair[0])
        output = self.tmp_path / 'missing-subdir' / '..' / linked.name
        original = self.pair[0].read_bytes()
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 2)
        self.assertEqual(self.pair[0].read_bytes(), original)

    def test_integer_positive_full_scale_is_reported(self):
        for subtype in ('PCM_16', 'PCM_24', 'PCM_32'):
            with self.subTest(subtype=subtype):
                path = self.tmp_path / 'full-scale.wav'
                values = np.array([np.iinfo(np.int32).max, 0], dtype=np.int32)
                sf.write(path, values, 16000, subtype=subtype)
                report = AUDIO.compare(path, path, mode='samples')
                self.assertEqual(report['baseline']['health']['clipped_fraction'], 0.5)

    def test_cli_symlink_loop_returns_input_error(self):
        output = self.tmp_path / 'loop.json'
        output.symlink_to(output.name)
        self.assertEqual(run_cli(self.pair, output, '--mode', 'samples').returncode, 2)


if __name__ == '__main__':
    unittest.main()

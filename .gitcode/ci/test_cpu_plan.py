# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline checks for the GitCode CPU UT decision and exit status."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cpu_plan


UT = 'tests/UT/test_existing.py'
NEW = 'tests/UT/layers/test_changed.py'
NPU = 'tests/ops/test_device.py'
SOURCE = 'mindiesd/layers/layer.py'


class TestCPUPlan(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root)
        for name in (UT, NEW, NPU, SOURCE):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.directory = self.root / 'cpu-selection'
        self.directory.mkdir()
        self.report = dict(
            status='success',
            pr_number='42',
            base_branch='dev',
            precision_repo='mindiesd',
            merge_sha='a' * 40,
            baseline_sha='b' * 40,
            selector_version='1.1.7',
            recommended_count=1,
        )
        self.metadata = dict(
            baseline_branch='dev',
            precision_repo='mindiesd',
            selector_version='1.1.7',
            selector_action=cpu_plan.ACTION,
            commit='b' * 40,
            created_at=100,
            source_sha256={SOURCE: hashlib.sha256(b'old').hexdigest(), UT: hashlib.sha256(b'').hexdigest()},
        )
        self.tracked = [UT]
        self.parent_line = b'a' * 40 + b' parent1 parent2'
        self.diff = f'M\0{SOURCE}\0'.encode()
        self.write_artifact()

    def write_artifact(self, paths=(UT,)):
        self.report['recommended_count'] = len(paths)
        for name, data in (('summary.json', self.report), ('baseline-metadata.json', self.metadata)):
            (self.directory / name).write_text(json.dumps(data), encoding='utf-8')
        (self.directory / 'test_files.txt').write_text('\n'.join(paths), encoding='utf-8')

    def plan(self, mode='enforce', **settings):
        def git(root, command, *args):
            if command == 'ls-tree':
                self.assertIn('HEAD^1', args)
                return ''.join(f'{name}\0' for name in self.tracked).encode()
            return {'rev-list': self.parent_line, 'diff': self.diff, 'show': b'old'}[command]

        env = dict(PR_NUMBER='42', BASE_BRANCH='dev', SELECTION_DOWNLOAD='success', PRECISION_TEST_MODE=mode)
        with patch.object(cpu_plan, 'git', git):
            return cpu_plan.plan_for_run(self.root, {**env, **settings}, 101)

    def test_excludes_npu_and_forces_direct_ut(self):
        self.write_artifact([UT, NPU])
        for status in ('A', 'M'):
            self.diff = f'M\0{SOURCE}\0{status}\0{NEW}\0M\0{NPU}\0'.encode()
            plan = self.plan()
            self.assertEqual(plan['mode'], 'precise')
            self.assertEqual(plan['files'], sorted([UT, NEW]))
            self.assertEqual(plan['excluded'], [NPU])

    def test_includes_target_tests_added_or_modified_since_nightly(self):
        self.tracked.extend([NEW, NPU])
        hashes = self.metadata['source_sha256']
        for case, previous, expected in (
            ('added', {}, sorted([UT, NEW])),
            ('modified', {NEW: hashlib.sha256(b'old').hexdigest()}, sorted([UT, NEW])),
            ('unchanged', {NEW: hashlib.sha256(b'').hexdigest()}, [UT]),
        ):
            with self.subTest(case=case), patch.dict(hashes, previous):
                self.write_artifact()
                plan = self.plan()
                self.assertEqual(plan['files'], expected)
                self.assertEqual(plan['recommended_count'], 1)
                self.assertEqual(self.plan('shadow')['candidates'], expected)

    def test_uncertain_target_test_changes_require_full_suite(self):
        hashes = self.metadata['source_sha256']
        helper = 'tests/conftest.py'
        (self.root / helper).touch()
        for case, tracked, baseline in (
            ('deleted', [UT], {**hashes, NEW: hashes[UT]}),
            ('missing test hashes', [UT], {SOURCE: hashes[SOURCE]}),
            ('shared helper', [UT, helper], {**hashes, helper: hashlib.sha256(b'old').hexdigest()}),
        ):
            with self.subTest(case=case), patch.dict(hashes, baseline, clear=True):
                self.tracked = tracked
                self.write_artifact()
                self.assertEqual(self.plan()['mode'], 'full')

    def test_repeated_path_counts_as_one_recommendation(self):
        (self.directory / 'test_files.txt').write_text(f'{UT}\n{UT}\n', encoding='utf-8')
        plan = self.plan()
        self.assertEqual(plan['files'], [UT])
        self.assertEqual(plan['recommended_count'], 1)
        self.write_artifact([UT, UT])
        self.assertEqual(self.plan()['reason'], 'recommended_count mismatch')

    def test_only_enforce_can_reduce_the_suite(self):
        self.assertEqual(self.plan()['mode'], 'precise')
        for mode in ('off', 'enabled'):
            self.assertEqual(self.plan(mode)['mode'], 'full')
        for env in ({'BASE_BRANCH': 'master'}, {'PR_NUMBER': '43'}, {'SELECTION_DOWNLOAD': 'failure'}):
            self.assertEqual(self.plan(**env)['mode'], 'full')

    def test_default_shadow_keeps_candidates_but_executes_full_suite(self):
        for mode in ('shadow', '', '${{ vars.PRECISION_TEST_MODE }}'):
            with self.subTest(mode=mode):
                plan = self.plan(mode)
                self.assertEqual((plan['mode'], plan['reason']), ('full', 'shadow'))
                self.assertEqual(plan['candidates'], [UT])
                self.assertEqual(plan['files'], ['tests/UT'])

    def test_untrusted_or_empty_recommendations(self):
        for paths in (
            [],
            [NPU],
            ['tests/UT/test_missing.py'],
            ['tests/UT/../ops/test_device.py'],
            [UT, '--help'],
            [UT, SOURCE],
            [UT, 'tests/UT/conftest.py'],
            [str(self.root / UT)],
        ):
            with self.subTest(paths=paths):
                self.write_artifact(paths)
                self.assertEqual(self.plan()['mode'], 'full')
        self.write_artifact()
        (self.root / UT).unlink()
        (self.root / UT).symlink_to(self.root / NPU)
        self.assertEqual(self.plan()['mode'], 'full')

    def test_broken_or_stale_artifact(self):
        for target, fields in (
            (
                self.report,
                {
                    'status': 'failed',
                    'merge_sha': 'stale',
                    'baseline_sha': 'old',
                    'base_branch': 'master',
                    'selector_version': None,
                },
            ),
            (
                self.metadata,
                {
                    'created_at': 102,
                    'selector_action': 'unsupported',
                    'source_sha256': {},
                    'precision_repo': 'other',
                    'selector_version': 'old',
                },
            ),
        ):
            for key, value in fields.items():
                with self.subTest(key=key), patch.dict(target, {key: value}):
                    self.write_artifact()
                    self.assertEqual(self.plan()['mode'], 'full')
        self.metadata['created_at'] = 100 - 48 * 3600
        self.write_artifact()
        self.assertIn('baseline', self.plan()['reason'])
        self.metadata['created_at'] = 100
        self.write_artifact()
        (self.directory / 'test_files.txt').write_text(UT + '\n' + NEW, encoding='utf-8')
        self.assertEqual(self.plan()['mode'], 'full')
        (self.directory / 'summary.json').write_text('{', encoding='utf-8')
        self.assertEqual(self.plan()['mode'], 'full')
        (self.directory / 'summary.json').unlink()
        self.assertEqual(self.plan()['mode'], 'full')

    def test_unsupported_changes_or_missing_parents(self):
        for change in (
            '',
            'A\0' + SOURCE,
            'D\0' + UT,
            'M\0tests/conftest.py',
            'M\0build/build.sh',
            'M\0mindiesd/__init__.py',
            'M\0.gitcode/ci/cpu_plan.py',
            'M\0csrc/op.cpp',
        ):
            self.diff = change.encode() + b'\0'
            self.assertEqual(self.plan()['mode'], 'full')
        self.diff = f'M\0{SOURCE}\0'.encode()
        self.parent_line = b'a' * 40
        self.assertEqual(self.plan()['mode'], 'full')

    def test_only_empty_collection_retries_and_propagates_full_exit(self):
        for code in (0, 1, 2, 3, 4, 5, 137):
            with self.subTest(code=code), patch.object(cpu_plan.subprocess, 'call', side_effect=[code, 7]) as run:
                plan = self.plan()
                self.assertEqual(cpu_plan.execute(plan), 7 if code == 5 else code)
                self.assertEqual(run.call_args_list[0].args[0][1:], ['tests/scripts/run_suites.py', '--cpu_only', UT])
                self.assertEqual(run.call_count, 2 if code == 5 else 1)
                if code == 5:
                    self.assertEqual(run.call_args.args[0][-1], 'tests/run_UT_test.sh')
        with patch.object(cpu_plan.subprocess, 'call', return_value=5) as run:
            self.assertEqual(cpu_plan.execute(self.plan('off')), 5)
            run.assert_called_once()

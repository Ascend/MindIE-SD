# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression checks for PR-only coverage accounting and CPU retry rules."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.scripts import check_diff_coverage as gate
from tests.scripts import run_suites


SOURCE = 'mindiesd/layers/example.py'


def record(lines, missing=(), branches=(), missing_branches=()):
    return dict(
        executed_lines=list(lines),
        missing_lines=list(missing),
        executed_branches=list(branches),
        missing_branches=list(missing_branches),
        summary=dict(
            num_statements=len(lines) + len(missing),
            covered_lines=len(lines),
            num_branches=len(branches) + len(missing_branches),
            covered_branches=len(branches),
        ),
    )


def report(**rows):
    return {'meta': {'branch_coverage': True}, 'files': rows}


class TestDiffCoverage(unittest.TestCase):
    def test_pr_total_includes_only_changed_lines_and_outgoing_branches(self):
        second = 'mindiesd/example.py'
        data = report(
            **{
                SOURCE: record([2, 3, 9], [8], [[2, 4]], [[2, -1], [9, 2]]),
                second: record([4]),
            }
        )
        result = gate.measure(data, {SOURCE: {2, 3}, second: {4}})
        self.assertEqual((result['covered'], result['total'], result['status']), (4, 5, 'passed'))
        self.assertEqual(result['files'][SOURCE]['missing_branches'], [[2, -1]])

    def test_native_report_paths_match_git_paths(self):
        data = report(**{SOURCE.replace('/', '\\'): record([2], [3])})
        with patch.object(os, 'sep', '\\'):
            result = gate.measure(data, {SOURCE: {3}})
            self.assertEqual(result['files'][SOURCE]['missing_lines'], [3])
            with self.assertRaises(KeyError):
                gate.measure(data, {'mindiesd/other/example.py': {3}})

    def test_below_threshold_is_not_rounded_up(self):
        row = record(range(1, 8001), range(8001, 10002))
        result = gate.measure(report(**{SOURCE: row}), {SOURCE: set(range(1, 10002))})
        self.assertEqual(result['status'], 'failed')

    def test_unmodified_lines_cannot_fail_or_rescue_a_patch(self):
        for hits, total, changed, expected in (
            (4, 6, {1, 2, 3, 4, 5}, 'passed'),
            (23, 25, {21, 22, 23, 24, 25}, 'failed'),
        ):
            with self.subTest(file_coverage=(hits, total)):
                row = record(range(1, hits + 1), range(hits + 1, total + 1))
                result = gate.measure(report(**{SOURCE: row}), {SOURCE: changed})
                self.assertEqual(result['status'], expected)

    def test_no_executable_change(self):
        data = report(**{SOURCE: record([1], [3])})
        for diff in ({}, {SOURCE: {2}}):
            self.assertEqual(gate.measure(data, diff)['status'], 'skipped')

    def test_invalid_records_fail_with_or_without_executable_changes(self):
        for invalid in (None, dict(record([1]), executed_lines=[])):
            data = report(**{SOURCE: record([1]), 'mindiesd/other.py': invalid})
            for diff in ({}, {SOURCE: {2}}, {SOURCE: {1}}):
                with self.subTest(invalid=invalid, diff=diff), self.assertRaises((TypeError, ValueError)):
                    gate.measure(data, diff)

    def test_empty_diff_still_requires_a_valid_files_mapping(self):
        self.assertEqual(gate.measure(report(), {})['status'], 'skipped')
        for data in ({'meta': {'branch_coverage': True}}, {**report(), 'files': []}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                gate.measure(data, {})

    def test_missing_or_inconsistent_data_is_not_a_pass(self):
        row = record([1], [2])
        for data in (
            {},
            report(),
            report(**{SOURCE: {}}),
            report(**{SOURCE: dict(row, executed_lines=[])}),
            report(**{SOURCE: dict(row, missing_lines=[1])}),
            {'meta': {'branch_coverage': False}, 'files': {SOURCE: row}},
        ):
            with self.subTest(data=data), self.assertRaises((ValueError, KeyError)):
                gate.measure(data, {SOURCE: {2}})

    def test_variable_default_and_explicit_modes(self):
        for value in (None, '', '${{ vars.PR_COVERAGE_MODE }}'):
            self.assertEqual(gate.requested_mode(value), 'enforce')
        for value in ('off', 'shadow', 'enforce'):
            self.assertEqual(gate.requested_mode(value), value)

    def test_waived_exits_are_checked_from_the_report_alone(self):
        row = record([1, 2], [3], branches=[[1, 2]])
        row['summary'].update(num_branches=2, covered_branches=2)
        # A waived exit counts in each summary but has no executed arc.
        row['functions'] = row['classes'] = {'': row.copy()}
        result = gate.measure(report(**{SOURCE: row}), {SOURCE: {1}})
        self.assertEqual((result['status'], result['covered'], result['total']), ('passed', 2, 2))
        for change in (
            dict(executed_branches=[]),
            dict(executed_branches=[[2, 3]]),
            dict(summary=dict(row['summary'], num_branches=4, covered_branches=4)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.measure(report(**{SOURCE: dict(row, **change)}), {SOURCE: {1}})

    def test_extra_hits_without_matching_statements_are_invalid(self):
        row = dict(record([2]), executed_lines=[1, 2])
        with self.assertRaises(ValueError):
            gate.measure(report(**{SOURCE: row}), {SOURCE: {1}})

    def test_missing_events_must_agree_with_function_details(self):
        row = record([1, 2], [3], [[2, -1]], [[2, 3]])
        row['functions'] = {'f': row.copy()}
        for change in (dict(missing_lines=[4]), dict(missing_branches=[[1, 3]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate.measure(report(**{SOURCE: dict(row, **change)}), {SOURCE: {2, 3}})

    def test_diff_uses_new_side_and_the_target_parent(self):
        statuses = b'A\0mindiesd/ops/triton/a b.py\0M\0mindiesd/layer.py\0R100\0mindiesd/b.py\0mindiesd/moved.py\0'
        statuses += b'M\0mindiesd/ops/vendors/generated.py\0M\0mindiesd/README.md\0'
        patch_text = b'@@ -1 +1,2 @@\n@@ -5,2 +6,0 @@\n@@ -9 +8 @@\n'
        responses = [b'head target topic', statuses, b'x = 1\n# comment\n', patch_text, b'y=2\n' * 8, b'y=1\n' * 9, b'']
        with patch.object(gate, 'read_git', side_effect=responses) as git:
            self.assertEqual(
                gate.changed_lines(git), {'mindiesd/ops/triton/a b.py': {1, 2}, 'mindiesd/layer.py': {1, 2, 8}}
            )
            self.assertIn('HEAD^1', git.call_args_list[1].args)
            self.assertIn('HEAD^1:mindiesd/b.py', git.call_args.args)

    def test_multiline_condition_counts_the_decision_but_not_comment_changes(self):
        source = b'if (\n    a\n    # comment\n    and b\n):\n    work()\n'
        data = report(**{SOURCE: record([1, 6], branches=[[1, 6]], missing_branches=[[1, -1]])})
        for line, old, expected in (
            (4, source.replace(b'and b', b'and c'), ('failed', 2, 3)),
            (3, source.replace(b'# comment', b'# old'), ('skipped', 0, 0)),
            (4, source.replace(b'and b', b'and b  # old'), ('skipped', 0, 0)),
        ):
            patch_text = f'@@ -{line} +{line} @@\n'.encode()
            responses = [b'head target topic', f'M\0{SOURCE}\0'.encode(), patch_text, source, old]
            with self.subTest(line=line), patch.object(gate, 'read_git', side_effect=responses) as git:
                result = gate.measure(data, gate.changed_lines(git))
                self.assertEqual((result['status'], result['covered'], result['total']), expected)

    def test_inline_comments_do_not_hide_code_changes(self):
        new = b'if ok:  # check first\n    work("#b")  # changed\n'
        for old, expected in (
            (b'if ok:\n    work("#b")\n', set()),
            (b'if ok:  # pragma: no cache\n    work("#b")\n', set()),
            (b'# check first\nif ok:\n    work("#b")\n', set()),
            (b'if ok:\n    work("#a")\n', {2}),
            (b'if ok:  # pragma: no cover\n    work("#b")\n', {1}),
            (b'"""\nif ok:\n    work("#b")\n"""\n', {1, 2}),
        ):
            hunk = f'@@ -1,{len(old.splitlines())} +1,2 @@\n'.encode()
            responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), hunk, new, old]
            with self.subTest(old=old), patch.object(gate, 'read_git', side_effect=responses) as git:
                self.assertEqual(gate.changed_lines(git), {SOURCE: expected})

    def test_reused_lines_in_a_new_function_count_with_or_without_comments(self):
        old = b'def f():\n    return 1\n'
        new = b'def f():\n    return 2\ndef g():\n    return 1'
        for suffix, hunk in ((b'\n', b'@@ -1,0 +2,2 @@\n'), (b'  # moved\n', b'@@ -2 +2,3 @@\n')):
            responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), hunk, new + suffix, old]
            with self.subTest(suffix=suffix), patch.object(gate, 'read_git', side_effect=responses) as git:
                self.assertEqual(gate.changed_lines(git), {SOURCE: {2, 3, 4}})

    def test_reordered_blocks_are_not_comment_only_edits(self):
        old = b'if a:\n    x()\nif b:\n    y()\n'
        new = b'if b:  # first\n    y()  # b\nif a:  # second\n    x()  # a\n'
        responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), b'@@ -1,4 +1,4 @@\n', new, old]
        with patch.object(gate, 'read_git', side_effect=responses) as git:
            self.assertEqual(gate.changed_lines(git), {SOURCE: {1, 2, 3, 4}})

    def test_extra_comment_lines_do_not_change_the_decision(self):
        old = b'# old\nif ok:\n    work()\n'
        new = b'# first\n# second\nif ok:  # note\n    work()\n'
        responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), b'@@ -1,2 +1,3 @@\n', new, old]
        with patch.object(gate, 'read_git', side_effect=responses) as git:
            self.assertNotIn(3, gate.changed_lines(git)[SOURCE])

    def test_removing_only_string_delimiters_exposes_executable_lines(self):
        old = b'def f(a):\n    """\n    if a:\n        return 1\n    """\n    return 0\n'
        new = old.replace(b'    """\n', b'')
        hunks = b'@@ -2 +1,0 @@\n@@ -5 +3,0 @@\n'
        responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), hunks, new, old]
        with patch.object(gate, 'read_git', side_effect=responses) as git:
            self.assertEqual(gate.changed_lines(git), {SOURCE: {2, 3}})

    def test_removed_condition_counts_the_decision_but_removed_comments_do_not(self):
        source = b'if (\n    a\n%s):\n    work()\n'
        for old, new, expected in (
            (b'and b', b'', {1}),
            (b'and b', b'# b', {1, 3}),
            (b'# note', b'', set()),
            (b'', b'', set()),
        ):
            hunk = b'@@ -3 +3 @@\n' if new else b'@@ -3 +2,0 @@\n'
            current = source % (new + b'\n' if new else b'')
            responses = [b'head base topic', f'M\0{SOURCE}\0'.encode(), hunk, current, source % (old + b'\n')]
            with self.subTest(old=old, new=new), patch.object(gate, 'read_git', side_effect=responses) as git:
                self.assertEqual(gate.changed_lines(git).get(SOURCE, set()), expected)

    def test_missing_parent_and_bad_configuration(self):
        with self.assertRaises(ValueError):
            gate.changed_lines(lambda *args: b'head topic')
        with self.assertRaises(ValueError):
            gate.requested_mode('enfore')

    def test_report_is_bound_to_the_current_attempt(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'ATOMGIT_STEP_SUMMARY': ''}):
            root = Path(folder)
            old = root / 'old'
            old.mkdir()
            (old / 'coverage.json').write_text(json.dumps(report()), encoding='utf-8')
            current = root / 'coverage.json'
            self.assertEqual(gate.check(current, 'shadow', False), 'error')
            current.write_text(json.dumps(report(**{SOURCE: record([1], [2])})), encoding='utf-8')
            with patch.object(gate, 'changed_lines', return_value={SOURCE: {1, 2}}):
                self.assertEqual(gate.check(current, 'enforce', True), 'failed')
            evidence = json.loads((root / 'diff-coverage.json').read_text(encoding='utf-8'))
            self.assertEqual(evidence['files'][SOURCE]['missing_lines'], [2])
            self.assertEqual(evidence['suite'], 'full')


class TestGateExecution(unittest.TestCase):
    def run_plan(self, mode, values, codes, *, full=False, branch='dev', number='42'):
        env = dict(PR_NUMBER=number, BASE_BRANCH=branch, PR_COVERAGE_MODE=mode)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, env),
            patch.object(run_suites, 'TESTS', Path(folder).resolve()),
            patch.object(gate, 'check', side_effect=values) as check,
            patch.object(
                run_suites, 'run_selected', side_effect=[(rc, Path(str(i))) for i, rc in enumerate(codes)]
            ) as run,
        ):
            ut = run_suites.TESTS / 'UT'
            ut.mkdir()
            selected = ut / 'test_a.py'
            selected.touch()
            (ut / 'test_b.py').touch()
            result = run_suites.main(['--cpu_only', str(ut if full else selected)])
            self.assertEqual(run.call_count, len(codes))
            self.assertEqual(check.call_count, len(values))
            for index, call in enumerate(check.call_args_list):
                self.assertEqual(call.args, (Path(str(index)), mode, full or index == 1))
            if len(codes) == 2:
                self.assertEqual(run.call_args.args[2], [selected, ut / 'test_b.py'])
        return result

    def test_only_a_coverage_shortfall_can_request_one_full_recheck(self):
        self.assertEqual(self.run_plan('enforce', ['failed', 'passed'], [0, 0]), 0)
        self.assertEqual(self.run_plan('enforce', ['failed', 'failed'], [0, 0]), 1)
        self.assertEqual(self.run_plan('enforce', ['failed'], [0, 7]), 7)
        self.assertEqual(self.run_plan('enforce', ['failed'], [0, 5]), 1)
        self.assertEqual(self.run_plan('enforce', ['failed'], [0], full=True), 1)

    def test_test_failures_are_final_and_observation_never_retries(self):
        for mode in ('off', 'shadow', 'enforce'):
            self.assertEqual(self.run_plan(mode, [], [1]), 1)
            self.assertEqual(self.run_plan(mode, [], [5]), 5)
        self.assertEqual(self.run_plan('off', [], [0]), 0)
        self.assertEqual(self.run_plan('shadow', ['failed'], [0]), 0)
        self.assertEqual(self.run_plan('enforce', ['skipped'], [0]), 0)

    def test_report_errors_do_not_trigger_a_recheck(self):
        for mode, expected in (('shadow', 0), ('enforce', 1)):
            self.assertEqual(self.run_plan(mode, ['error'], [0]), expected)

    def test_non_dev_or_local_runs_do_not_check_pr_coverage(self):
        self.assertEqual(self.run_plan('enforce', [], [0], branch='master'), 0)
        self.assertEqual(self.run_plan('enforce', [], [0], number=''), 0)

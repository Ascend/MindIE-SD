# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2

# pylint: disable=redefined-outer-name

import pytest

from tests.scripts import run_suites


@pytest.fixture
def suites(tmp_path, monkeypatch):
    root = tmp_path / 'tests'
    (root / 'ops').mkdir(parents=True)
    (root / 'UT').mkdir()
    (root / 'UT/test_frontend.py').touch()
    (root / 'ops/test_kernel.py').touch()
    monkeypatch.setattr(run_suites, 'TESTS', root)
    monkeypatch.setenv('MINDIE_TEST_RESULTS', str(tmp_path / 'results'))
    monkeypatch.delenv('PR_NUMBER', raising=False)
    calls = []

    def execute(command, **kwargs):
        calls.append((command, kwargs))
        return 0

    monkeypatch.setattr(run_suites.subprocess, 'call', execute)
    return root, calls


def test_explicit_root_directory_runs_both_partitions(suites):
    root, calls = suites
    assert run_suites.main(['--all', str(root)]) == 0
    pytest_calls = [(command, kwargs) for command, kwargs in calls if 'pytest' in command]
    assert len(pytest_calls) == 2
    assert '--test-mode=CPU' in pytest_calls[0][0]
    assert str(root / 'UT/test_frontend.py') in pytest_calls[0][0]
    assert str(root / 'ops/test_kernel.py') not in pytest_calls[0][0]
    assert '--test-mode=NPU' in pytest_calls[1][0]
    assert str(root / 'ops/test_kernel.py') in pytest_calls[1][0]
    assert str(root / 'UT/test_frontend.py') not in pytest_calls[1][0]


def test_repeated_runs_use_disjoint_coverage_artifacts(suites):
    root, calls = suites
    for _ in range(2):
        assert run_suites.main(['--cpu_only', str(root)]) == 0
    data_paths = [kwargs['env']['COVERAGE_FILE'] for command, kwargs in calls if 'pytest' in command]
    assert len(set(data_paths)) == 2


def test_unavailable_npu_fails_before_operator_collection(suites, monkeypatch):
    root, calls = suites
    (root / 'test_misplaced.py').touch()

    def fail_preflight(command, **kwargs):
        calls.append((command, kwargs))
        return 23

    monkeypatch.setattr(run_suites.subprocess, 'call', fail_preflight)
    assert run_suites.main(['--npu_only', str(root / 'ops')]) == 23
    assert not any('pytest' in command for command, _ in calls)


def test_cpu_entry_rejects_operator_selection(suites):
    root, _ = suites
    with pytest.raises(SystemExit) as error:
        run_suites.main(['--cpu_only', str(root / 'ops')])
    assert error.value.code == 2


def test_misplaced_test_is_rejected_before_selection(suites, capsys):
    root, calls = suites
    (root / 'examples').mkdir()
    (root / 'examples/test_merge.py').touch()
    with pytest.raises(SystemExit) as error:
        run_suites.main(['--cpu_only', str(root / 'UT')])
    assert error.value.code == 2
    assert 'tests/examples/test_merge.py' in capsys.readouterr().err
    assert not calls


def test_partial_cpu_selection_only_runs_requested_files(suites):
    root, calls = suites
    (root / 'UT/test_other.py').touch()
    assert run_suites.main(['--cpu_only', str(root / 'UT/test_frontend.py')]) == 0
    command = next(command for command, _ in calls if 'pytest' in command)
    assert str(root / 'UT/test_frontend.py') in command
    assert str(root / 'UT/test_other.py') not in command


@pytest.mark.parametrize('mode', ['--all', '--cpu_only'])
@pytest.mark.parametrize('report_exit', [0, 17])
def test_full_run_finishes_with_coverage_report(suites, monkeypatch, mode, report_exit):
    root, calls = suites

    def execute(command, **kwargs):
        calls.append((command, kwargs))
        return report_exit if command[2:4] == ['coverage', 'json'] else 0

    monkeypatch.setattr(run_suites.subprocess, 'call', execute)
    selection = root / 'UT' if mode == '--cpu_only' else root
    assert run_suites.main([mode, str(selection)]) == report_exit
    assert calls[-1][0][2:4] == ['coverage', 'json']

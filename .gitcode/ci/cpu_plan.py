# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate the standard selector's artifact against the ARM checkout and run CPU UT."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
ACTION = 'openlibing/test-action/precision-test@v1.0.14'
MAX_AGE_SECONDS = 48 * 3600


def git(root, *args):
    executable = shutil.which('git')
    if not executable:
        raise FileNotFoundError('git unavailable')
    return subprocess.check_output([executable, *args], cwd=root)


def full(reason):
    return {'mode': 'full', 'reason': reason, 'files': ['tests/UT'], 'excluded': []}


def is_test(root, name):
    path = root / name
    return (
        name.startswith(('tests/UT/', 'tests/ops/'))
        and path.match('test_*.py')
        and path.relative_to(root).as_posix() == name
        and path.is_file()
        and path.resolve() == path
    )


def target_test_changes(root, hashes, pr_changes):
    # The shallow checkout contains HEAD^1 but may not contain the Nightly commit.
    tracked = git(root, 'ls-tree', '-r', '-z', '--name-only', 'HEAD^1', '--', 'tests')
    current = set(tracked.decode().split('\0')[:-1])
    baseline = {name for name in hashes if name.startswith('tests/')}
    if not any(name.startswith('tests/UT/') for name in baseline) or baseline - current:
        return None

    # Outside the PR diff the merged checkout has the same files as HEAD^1.
    extra = set()
    for name in current - pr_changes.keys():
        path = root / name
        if path.is_symlink():
            return None
        if hashes.get(name) == hashlib.sha256(path.read_bytes()).hexdigest():
            continue
        if not is_test(root, name):
            return None
        if name.startswith('tests/UT/'):
            extra.add(name)
    return extra


def select_files(root, paths, hashes, target_changed):
    if not all(is_test(root, name) for name in paths):
        return full('missing or invalid test path')
    selected = {name for name in paths if name.startswith('tests/UT/')}
    excluded = sorted(paths - selected)
    if not selected:
        return {**full('no CPU recommendation'), 'excluded': excluded}

    # The merge ref's first parent is the exact target revision used for this PR.
    diff = git(root, 'diff', '--no-renames', '--name-status', '-z', 'HEAD^1', 'HEAD', '--')
    fields = diff.decode().rstrip('\0').split('\0')
    if not diff or len(fields) % 2:
        return full('missing PR diff')
    changed = dict(zip(fields[1::2], fields[::2]))
    for name, status in changed.items():
        if status in ('A', 'M') and is_test(root, name):
            if name.startswith('tests/UT/'):
                selected.add(name)
            continue
        if (
            status != 'M'
            or not name.startswith('mindiesd/')
            or not name.endswith('.py')
            or name.endswith('/__init__.py')
            or (root / name).is_symlink()
        ):
            return full(f'change requires full suite: {name}')
        # Line-based mappings are valid only for the same pre-change source.
        if hashes.get(name) != hashlib.sha256(git(root, 'show', f'HEAD^1:{name}')).hexdigest():
            return full(f'baseline mismatch: {name}')
    if target_changed:
        extra = target_test_changes(root, hashes, changed)
        if extra is None:
            return full('cannot isolate target test changes since Nightly')
        selected.update(extra)
    return dict(mode='precise', reason='validated', files=sorted(selected), excluded=excluded, changed=changed)


def validate(root, env, now):
    directory = root / 'cpu-selection'
    report = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if report['status'] != 'success':
        return full('recommendation failed')
    metadata = json.loads((directory / 'baseline-metadata.json').read_text(encoding='utf-8'))
    paths = set((directory / 'test_files.txt').read_text(encoding='utf-8').splitlines())
    parents = git(root, 'rev-list', '--parents', '-1', 'HEAD').decode().split()
    if len(parents) != 3:
        return full('expected a two-parent merge')
    if not (env['PR_NUMBER'] and env['BASE_BRANCH'] and report['selector_version'] and metadata['commit']):
        return full('missing PR or baseline identity')
    for field, actual, expected in (
        ('pr_number', report['pr_number'], env['PR_NUMBER']),
        ('merge_sha', report['merge_sha'], parents[0]),
        ('base_branch', report['base_branch'], env['BASE_BRANCH']),
        ('baseline_branch', metadata['baseline_branch'], env['BASE_BRANCH']),
        ('precision_repo', report['precision_repo'], 'mindiesd'),
        ('baseline adapter', metadata['precision_repo'], 'mindiesd'),
        ('baseline_sha', report['baseline_sha'], metadata['commit']),
        ('selector_action', metadata['selector_action'], ACTION),
        ('selector_version', report['selector_version'], metadata['selector_version']),
        ('recommended_count', report['recommended_count'], len(paths)),
    ):
        if actual != expected:
            return full(f'{field} mismatch')
    if not 0 <= now - metadata['created_at'] <= MAX_AGE_SECONDS:
        return full('baseline outside 48h window')
    plan = select_files(root, paths, metadata['source_sha256'], metadata['commit'] != parents[1])
    plan.update(merge_sha=parents[0], baseline_sha=metadata['commit'], recommended_count=len(paths))
    return plan


def requested_mode(env):
    # GitCode can pass an unset repository variable through as the literal expression.
    mode = env.get('PRECISION_TEST_MODE')
    return 'shadow' if not mode or mode == '${{ vars.PRECISION_TEST_MODE }}' else mode


def plan_for_run(root, env, now):
    mode = requested_mode(env)
    if mode not in ('shadow', 'enforce'):
        return full('precision disabled or unknown mode')
    if env.get('SELECTION_DOWNLOAD') != 'success':
        return full('selection artifact unavailable')
    try:
        plan = validate(root, env, now)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        return full(f'cannot validate selection: {type(exc).__name__}')
    if mode == 'shadow' and plan['mode'] == 'precise':
        plan.update(candidates=plan['files'], files=['tests/UT'], mode='full', reason='shadow')
    return plan


def execute(plan):
    print(f"CPU UT: {plan['mode']} ({plan['reason']})", flush=True)
    if plan['mode'] == 'precise':
        command = [sys.executable, 'tests/scripts/run_suites.py', '--cpu_only', *plan['files']]
        rc = subprocess.call(command, cwd=ROOT)
        # Only pytest's empty collection may be retried. Keep every actual test failure.
        if rc != 5:
            return rc
        plan.update(candidates=plan['files'], mode='full', reason='no tests collected', files=['tests/UT'])
        print('No tests collected, running full CPU UT', flush=True)
    bash = shutil.which('bash')
    if not bash:
        raise FileNotFoundError('bash unavailable')
    return subprocess.call([bash, 'tests/run_UT_test.sh'], cwd=ROOT)


def main():
    output = Path(os.environ['MINDIE_TEST_RESULTS'])
    output.mkdir(parents=True, exist_ok=True)
    plan = plan_for_run(ROOT, os.environ, time.time())
    plan['requested_mode'] = requested_mode(os.environ)
    plan['exit_code'] = execute(plan)
    (output / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    selected = len(plan['files']) if plan['mode'] == 'precise' else 'all'
    summary = (
        f"CPU UT **{plan['mode']}** ({plan['reason']}) | recommended: {plan.get('recommended_count', 'n/a')} "
        f"| selected: {selected} | excluded: {len(plan['excluded'])} | exit: {plan['exit_code']}"
    )
    print(summary)
    if os.environ.get('ATOMGIT_STEP_SUMMARY'):
        with open(os.environ['ATOMGIT_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
            stream.write(summary + '\n')
    return plan['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Measure executable changes in the pre-merge revision against its first parent."""

import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tokenize


MINIMUM = 80
GENERATED = 'mindiesd/ops/vendors/'
HUNK = re.compile(rb'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', re.MULTILINE)
DIRECTIVE = re.compile(r'#\s*pragma[:\s]?\s*no\s*(cover|branch)', re.I)


def requested_mode(value):
    if not value or value == '${{ vars.PR_COVERAGE_MODE }}':
        return 'enforce'
    if value not in ('off', 'shadow', 'enforce'):
        raise ValueError('PR_COVERAGE_MODE must be off, shadow or enforce')
    return value


def read_git(*args):
    executable = shutil.which('git')
    if not executable:
        raise FileNotFoundError('git unavailable')
    return subprocess.check_output([executable, *args], cwd=Path(__file__).resolve().parents[2])


def source_lines(git, revision):
    source = git('show', revision) + b'\n'
    code = {}
    starts = {}
    parents = {}
    blocks = []
    # coverage.py attributes a continued statement and its exits to its first line.
    first = header = None
    for token in tokenize.tokenize(io.BytesIO(source).readline):
        line, column = token.start
        if token.type == tokenize.INDENT:
            blocks.append(header)
        elif token.type == tokenize.DEDENT:
            blocks.pop()
        elif token.type == tokenize.COMMENT:
            # Removing a coverage directive can make a line executable again.
            marker = DIRECTIVE.search(token.string)
            code[line] = (token.line[:column].rstrip(), marker.group(1).lower() if marker else '')
        elif token.type in (tokenize.NEWLINE, tokenize.NL):
            code.setdefault(line, (token.line.rstrip(), ''))
            if token.type == tokenize.NEWLINE:
                header, first = first, None
        elif token.type not in (tokenize.ENCODING, tokenize.ENDMARKER):
            if first is None:
                first = line
                parents[line] = tuple(blocks)
            for n in range(max(first + 1, line), token.end[0] + 1):
                starts[n] = first
    # Index by Git line number. String interiors have no newline token and must never match.
    return [code.get(n, object()) for n in range(source.count(b'\n') + 1)], starts, parents


def edited_lines(git, old, name, hunks):
    current, starts, parents = source_lines(git, 'HEAD:' + name)
    previous, old_starts, old_parents = source_lines(git, 'HEAD^1:' + old)
    lines = {n for _, _, start, size in hunks for n in range(start, start + size)}
    removed = {n for start, size, _, _ in hunks for n in range(start, start + size)}
    for a, prev, b, size in hunks:
        if not prev or not size:
            continue
        # Only ignore comments when the shared code stays in the same order.
        shared = set(previous[a : a + prev]) & set(current[b : b + size])
        shared.discard(('', ''))
        left = [n for n in range(a, a + prev) if previous[n] in shared]
        right = [n for n in range(b, b + size) if current[n] in shared]
        if [previous[n] for n in left] == [current[n] for n in right]:
            removed.difference_update(left)
            lines.difference_update(right)

    # Git can reuse text from a string or another block as unchanged context.
    old_context = (n for n in range(1, len(previous)) if n not in removed)
    new_context = (n for n in range(1, len(current)) if n not in lines)
    kept = dict(zip(old_context, new_context))
    for before, after in kept.items():
        if after in parents and (
            before not in old_parents or any(p in kept and kept[p] not in parents[after] for p in old_parents[before])
        ):
            lines.add(after)
    lines.update(starts[n] for n in starts.keys() & lines)
    lines.update(kept[old_starts[n]] for n in old_starts.keys() & removed if old_starts[n] in kept)
    return lines


def changed_lines(git):
    if len(git('rev-list', '--parents', '-1', 'HEAD').split()) != 3:
        raise ValueError('Expected a two-parent PR merge')
    # NUL-separated paths keep spaces and non-ASCII filenames intact. Compare the
    # original and new blobs on rename so an unchanged move has no new lines.
    raw = git('diff', '-M', '--name-status', '-z', '--diff-filter=AMRT', 'HEAD^1', 'HEAD', '--', 'mindiesd/')
    fields = iter(raw.decode().split('\0'))
    changed = {}
    for status in fields:
        if not status:
            break
        old = next(fields)
        name = next(fields) if status.startswith('R') else old
        if not name.endswith('.py') or name.startswith(GENERATED):
            continue
        if status == 'A' or not old.endswith('.py') or old.startswith(GENERATED):
            lines = set(range(1, len(git('show', 'HEAD:' + name).splitlines()) + 1))
        else:
            patch = git(
                'diff', '--no-ext-diff', '--no-textconv', '--no-color', '--text', '-U0', 'HEAD^1:' + old, 'HEAD:' + name
            )
            hunks = [tuple(int(n or 1) for n in hunk) for hunk in HUNK.findall(patch)]
            if not hunks:
                continue
            lines = edited_lines(git, old, name, hunks)
        # A comment-only edit still needs a valid file record in the report.
        changed[name] = lines
    return changed


def events(row, kind, key):
    def integer(value):
        return isinstance(value, int) and not isinstance(value, bool)

    entries = row[key + '_' + kind]
    if not isinstance(entries, list):
        raise ValueError('Invalid coverage entries')
    if kind == 'lines':
        if not all(integer(line) and line > 0 for line in entries):
            raise ValueError('Invalid coverage line')
        return set(entries)
    if not all(isinstance(pair, list) and len(pair) == 2 and all(map(integer, pair)) for pair in entries):
        raise ValueError('Invalid coverage branch')
    return {tuple(pair) for pair in entries}


def checked_events(row, kind, total):
    summary = row['summary']
    hits = events(row, kind, 'executed')
    gaps = events(row, kind, 'missing')
    covered = summary['covered_' + kind]
    if hits & gaps or covered + len(gaps) != summary[total] or len(gaps) != summary.get('missing_' + kind, len(gaps)):
        raise ValueError('Inconsistent coverage counts')
    # Older reports can omit duplicate function names, so check inclusion, not equality.
    for region in row.get('functions', {}).values():
        if not events(region, kind, 'executed') <= hits or not events(region, kind, 'missing') <= gaps:
            raise ValueError('Missing coverage events')
    return hits, gaps, covered


def file_result(row, lines):
    executed, missing, line_count = checked_events(row, 'lines', 'num_statements')
    branches, missed, covered = checked_events(row, 'branches', 'num_branches')
    executed.difference_update(row.get('excluded_lines', []))
    if len(executed) != line_count or not all(start in executed for start, _ in branches):
        raise ValueError('Inconsistent executed lines')
    if len(branches) > covered:
        raise ValueError('Inconsistent executed branches')
    if len(branches) < covered:
        # Waived exits count only in summaries. Check the arcs against each complete breakdown.
        for key in ('functions', 'classes'):
            regions = row[key].values()
            # Older reports can lose regions with duplicate names.
            if regions and sum(r['summary']['num_statements'] for r in regions) < row['summary']['num_statements']:
                continue
            if (
                sum(r['summary']['covered_branches'] for r in regions) != covered
                or {arc for r in regions for arc in events(r, 'branches', 'executed')} != branches
                or {arc for r in regions for arc in events(r, 'branches', 'missing')} != missed
            ):
                raise ValueError('Inconsistent branch details')

    # Only actual exits of changed decisions contribute to the incremental count.
    missing_lines = sorted(lines & missing)
    missing_branches = sorted([a, b] for a, b in missed if a in lines)
    hits = len(lines & executed) + sum(start in lines for start, _ in branches)
    total = hits + len(missing_lines) + len(missing_branches)
    return dict(covered=hits, total=total, missing_lines=missing_lines, missing_branches=missing_branches)


def measure(report, changed):
    if report['meta']['branch_coverage'] is not True:
        raise ValueError('Expected branch coverage')
    records = report.get('files')
    if not isinstance(records, dict):
        raise ValueError('Expected a coverage files mapping')
    records = {name.replace(os.sep, '/'): row for name, row in records.items()}
    files = {name: file_result(records[name], lines) for name, lines in changed.items()}
    covered = sum(item['covered'] for item in files.values())
    total = sum(item['total'] for item in files.values())
    for name in records.keys() - files.keys():
        file_result(records[name], set())
    status = 'skipped' if not total else 'passed' if covered * 100 >= total * MINIMUM else 'failed'
    return dict(status=status, covered=covered, total=total, files=files)


def check(report, mode, full):
    suite = 'full' if full else 'precise'
    try:
        data = json.loads(report.read_text(encoding='utf-8'))
        result = measure(data, changed_lines(read_git))
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        StopIteration,
        AttributeError,
        SyntaxError,
        tokenize.TokenError,
        subprocess.CalledProcessError,
    ) as exc:
        result = dict(status='error', error=f'{type(exc).__name__}: {exc}')

    result.update(mode=mode, suite=suite, minimum=MINIMUM)
    detail = result.get('error', 'no executable changes')
    if result.get('total'):
        detail = f"{result['covered']}/{result['total']} ({100 * result['covered'] / result['total']:.2f}%)"
    summary = f"PR coverage ({mode}, {suite}): {result['status']} {detail}"
    print(summary, flush=True)
    try:
        report.with_name('diff-coverage.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        if os.environ.get('ATOMGIT_STEP_SUMMARY'):
            with open(os.environ['ATOMGIT_STEP_SUMMARY'], 'a', encoding='utf-8') as stream:
                stream.write(summary + '\n')
    except OSError as exc:
        print(f'Cannot save PR coverage evidence: {exc}', flush=True)
        return 'error'
    return result['status']

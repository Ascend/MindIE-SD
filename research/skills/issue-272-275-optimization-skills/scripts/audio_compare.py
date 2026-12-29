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

"""Compare audio files without resampling; waveform gates do not assess perceptual quality."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

PCM_POSITIVE_FULL_SCALE = {
    'PCM_U8': 1 - 2**-7,
    'PCM_S8': 1 - 2**-7,
    'PCM_16': 1 - 2**-15,
    'PCM_24': 1 - 2**-23,
    'PCM_32': 1 - 2**-31,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_audio(path):
    path = Path(path)
    with sf.SoundFile(path) as stream:
        samples = stream.read(dtype='float64', always_2d=True)
        metadata = {
            'path': str(path),
            'sample_rate': stream.samplerate,
            'channels': stream.channels,
            'frames': stream.frames,
            'format': stream.format,
            'subtype': stream.subtype,
        }
    if samples.size == 0:
        raise ValueError(f'empty audio: {path}')
    if not np.isfinite(samples).all():
        raise ValueError(f'audio samples must be finite: {path}')
    with np.errstate(over='raise', invalid='raise'):
        positive_limit = PCM_POSITIVE_FULL_SCALE.get(metadata['subtype'], 1.0)
        metadata['health'] = {
            'peak': float(np.max(np.abs(samples))),
            'rms': float(np.sqrt(np.mean(samples**2))),
            'silent_fraction': float(np.mean(samples == 0.0)),
            'clipped_fraction': float(np.mean((samples >= positive_limit) | (samples <= -1.0))),
            'positive_full_scale': positive_limit,
        }
    metadata.update(
        duration_seconds=metadata['frames'] / metadata['sample_rate'], sha256=sha256(path), bytes=path.stat().st_size
    )
    return samples, metadata


def validate_mode(mode, max_abs):
    if mode not in ('bytes', 'samples', 'numeric'):
        raise ValueError('mode must be bytes, samples or numeric')
    if mode == 'numeric':
        if max_abs is None or not math.isfinite(max_abs) or max_abs < 0:
            raise ValueError('numeric mode requires a finite nonnegative max_abs')
    elif max_abs is not None:
        raise ValueError('max_abs applies only to numeric mode')


def compare(baseline, candidate, mode, max_abs=None):
    validate_mode(mode, max_abs)
    base, base_meta = load_audio(baseline)
    target, target_meta = load_audio(candidate)
    report = {
        'schema_version': 1,
        'mode': mode,
        'max_abs_threshold': max_abs,
        'baseline': base_meta,
        'candidate': target_meta,
        'status': 'fail',
        'perceptual_quality': 'not_evaluated',
    }
    fields = ('sample_rate', 'channels', 'frames')
    mismatches = [field for field in fields if base_meta[field] != target_meta[field]]
    if mismatches:
        report['reason'] = 'metadata mismatch: ' + ', '.join(mismatches)
        return report
    with np.errstate(over='raise', invalid='raise'):
        delta = target - base
        error = float(np.max(np.abs(delta)))
        report['metrics'] = {'max_abs': error, 'rmse': float(np.sqrt(np.mean(delta**2)))}
    exact = bool(np.array_equal(base, target))
    byte_equal = base_meta['sha256'] == target_meta['sha256'] and base_meta['bytes'] == target_meta['bytes']
    passed = {'bytes': byte_equal, 'samples': exact, 'numeric': error <= (max_abs or 0.0)}[mode]
    report.update(
        status='pass' if passed else 'fail', reason='waveform gate passed' if passed else f'{mode} gate failed'
    )
    return report


def is_input_target(output, inputs):
    return any(
        output.resolve() == path.resolve() or (output.exists() and path.exists() and output.samefile(path))
        for path in inputs
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('bytes', 'samples', 'numeric'))
    parser.add_argument('--max-abs', type=float)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if is_input_target(args.output, (args.baseline, args.candidate)):
            raise ValueError('output must differ from both audio inputs, including hard links')
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        report = compare(args.baseline, args.candidate, args.mode, args.max_abs)
        code = 0 if report['status'] == 'pass' else 1
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        report = {
            'schema_version': 1,
            'mode': args.mode,
            'max_abs_threshold': args.max_abs,
            'status': 'error',
            'reason': str(exc),
            'perceptual_quality': 'not_evaluated',
        }
        code = 2
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if is_input_target(args.output, (args.baseline, args.candidate)):
            raise ValueError('output must differ from both audio inputs, including hard links')
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'report write failed: {exc}', file=sys.stderr)
        return 2
    print(f"waveform={report['status']}; perceptual_quality=not_evaluated")
    return code


if __name__ == '__main__':
    raise SystemExit(main())

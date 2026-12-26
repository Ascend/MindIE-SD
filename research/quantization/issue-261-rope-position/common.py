# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Shared evidence and timing helpers for the issue 261 experiment matrix."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time

import torch


DEFAULT_SAMPLES = 32


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def tensor_identity(tensor):
    cpu = tensor.detach().cpu().contiguous()
    return {
        'shape': list(tensor.shape),
        'stride': list(tensor.stride()),
        'dtype': str(tensor.dtype),
        'contiguous': tensor.is_contiguous(),
        'sha256': hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest(),
    }


def identity(source_files):
    packages = {}
    for name in ('torch', 'torch-npu', 'triton', 'triton-ascend', 'mindiesd'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'hostname': platform.node(),
        'pid': os.getpid(),
        'python': sys.version,
        'executable': sys.executable,
        'command': sys.argv,
        'packages': packages,
        'device': torch.npu.get_device_name(torch.npu.current_device()),
        'environment': runtime_environment(),
        'source_sha256': {str(p): sha(p) for p in source_files},
    }


def runtime_environment():
    try:
        distribution = platform.freedesktop_os_release().get('PRETTY_NAME')
    except OSError:
        distribution = None

    cann = {'runtime_version': None, 'toolkit_install_version': None}
    try:
        version = torch.npu.get_cann_version()
        if version:
            cann['runtime_version'] = str(version)
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        cann['runtime_version_error'] = str(error)

    ascend_home = os.environ.get('ASCEND_HOME_PATH')
    if ascend_home:
        install_info = Path(ascend_home) / f'{platform.machine()}-linux' / 'ascend_toolkit_install.info'
        try:
            for line in install_info.read_text(encoding='utf-8').splitlines():
                key, _, value = line.partition('=')
                if key.strip().lower() == 'version':
                    cann['toolkit_install_version'] = value.strip() or None
                    break
        except OSError as error:
            cann['toolkit_install_error'] = str(error)

    return {
        'os_distribution': distribution,
        'kernel_release': platform.release(),
        'architecture': platform.machine(),
        'cann': cann,
    }


def telemetry():
    executable = shutil.which('npu-smi')
    if executable is None:
        return {'error': 'npu-smi unavailable'}
    try:
        result = subprocess.run(
            [str(Path(executable).resolve()), 'info'], capture_output=True, text=True, timeout=15, check=False
        )
        return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': str(error)}


def measure(arms, *, seed, samples=DEFAULT_SAMPLES, inner=10, warmup=10, before=None):
    for fn in arms.values():
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    rng = random.Random(seed)  # nosec B311 - reproducible benchmark order
    names = list(arms)
    rows = []
    order_base = names[:]
    rng.shuffle(order_base)
    for sample in range(samples):
        offset = sample % len(names)
        if offset == 0:
            rng.shuffle(order_base)
        order = order_base[offset:] + order_base[:offset]
        values = {}
        for name in order:
            if before:
                before()
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(inner):
                arms[name]()
            torch.npu.synchronize()
            values[name] = (time.perf_counter() - start) * 1000 / inner
        rows.append({'sample': sample, 'order': order, 'ms': values})
    summary = {}
    for name in names:
        values = [row['ms'][name] for row in rows]
        quartiles = statistics.quantiles(values, n=4)
        summary[name] = {
            'median_ms': statistics.median(values),
            'q1_ms': quartiles[0],
            'q3_ms': quartiles[2],
            'min_ms': min(values),
            'max_ms': max(values),
        }
    return {
        'samples': rows,
        'summary': summary,
        'inner': inner,
        'warmup': warmup,
        'clock': 'host perf_counter; inner calls between two NPU synchronizations',
        'order': 'random base permutation with cyclic rotation across samples',
    }


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

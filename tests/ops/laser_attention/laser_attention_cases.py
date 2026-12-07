# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device-independent scenario selection for LaserAttention tests."""

import argparse

from itertools import product

DEFAULTS = dict(
    batch_size=1,
    num_heads=24,
    query_seq_len=5376,
    kv_seq_len=8960,
    head_dim=None,
    seed=20260921,
    dtype=None,
    device_id=None,
    mode="all",
    stress_runs=1000,
)


def make_parser():
    parser = argparse.ArgumentParser(
        description="LaserAttention BNSD large-shape accuracy and fixed-input stress.",
        epilog="Default Q=[1,24,5376,D], K/V=[1,24,8960,D], D=128 and 256. "
        "Each dtype and dimension runs uniform and normal inputs. Baseline excluded from repeat count.",
    )
    for name in ("batch-size", "num-heads", "query-seq-len", "kv-seq-len", "seed", "stress-runs"):
        parser.add_argument("--" + name, type=int, help=f"Default: {DEFAULTS[name.replace('-', '_')]}")
    parser.add_argument("--head-dim", choices=(128, 256), type=int)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), help="Select Q/K dtype; V is FP16.")
    parser.add_argument("--mode", choices=("all", "accuracy", "stress"), help="Default: all (accuracy then stress).")
    parser.add_argument("--device-id", type=int, nargs="+", help="One or more logical NPU device IDs.")
    parser.add_argument(
        "--output-dir", help="New batch directory (default: logs/laser_attention/accuracy_<timestamp>)."
    )
    parser.add_argument("--resume", help="Resume an existing batch from its last committed results.")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without accessing NPU.")
    return parser


def resolve_options(args, saved=None):
    if args.resume and args.output_dir:
        raise ValueError("--resume and --output-dir are mutually exclusive")
    options = dict(DEFAULTS if saved is None else saved)
    for key in DEFAULTS:
        value = getattr(args, key)
        if key == "device_id" and isinstance(value, list) and len(value) == 1:
            value = value[0]
        if value is not None:
            if saved and key != "device_id" and value != saved[key]:
                raise ValueError(f"resume conflict: {key}={value}, saved={saved[key]}")
            options[key] = value
    if any(options[key] <= 0 for key in ("batch_size", "num_heads", "query_seq_len", "kv_seq_len", "stress_runs")):
        raise ValueError("size and stress-runs must be positive")
    if any(options[key] % 256 for key in ("query_seq_len", "kv_seq_len")):
        raise ValueError("Q/KV sequence lengths must be multiples of 256")
    devices = options["device_id"]
    if devices is not None:
        devices = devices if isinstance(devices, list) else [devices]
        if min(devices) < 0 or len(set(devices)) != len(devices):
            raise ValueError("--device-id requires distinct nonnegative IDs")
    return options


def production_cases(options):
    dimensions = (options["head_dim"],) if options["head_dim"] else (128, 256)
    dtypes = (options["dtype"],) if options["dtype"] else ("fp16", "bf16")
    return [dict(head_dim=d, dtype=t, distribution=p) for d, t, p in product(dimensions, dtypes, ("uniform", "normal"))]


def case_key(case):
    return f"d{case['head_dim']}_{case['dtype']}_{case['distribution']}"


def describe(options, case):
    b, n, q, k = (options[x] for x in ("batch_size", "num_heads", "query_seq_len", "kv_seq_len"))
    d = case["head_dim"]
    return (
        f"Q=[{b},{n},{q},{d}] K/V=[{b},{n},{k},{d}] layout=BNSD Q/K={case['dtype']} V=fp16 "
        f"is_highPrecision=True scale={d**-0.5} distribution={case['distribution']} seed={options['seed']}"
    )


def assign_devices(cases, devices, pending_keys=None):
    devices = devices if isinstance(devices, list) else [devices]
    loads = {device: 0 for device in devices}
    assignments = {}
    for case in sorted(cases, key=lambda c: -c["head_dim"]):
        key = case_key(case)
        device = min(devices, key=loads.get)
        assignments[key] = device
        if pending_keys is None or key in pending_keys:
            loads[device] += case["head_dim"]
    return assignments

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

"""Probe the host tiling argument guards of ada_relu2_block_estimate.

The operator template fixes a handful of values: D=128, sparse_size=128,
stride in {8, 16}, Nq % Nkv == 0, num_heads/num_key_value_heads matching the BNSD
shapes, and threshold in [0, 1]. This script drives the host tiling guards that
enforce them, one field at a time.

Why the switch is needed: _probe_common.validate_common_args() rejects these
values on the host side so that a typo does not degrade into an opaque tiling
failure that a probe would count as a legitimate rejection. That protection also
keeps the tiling guards from ever running, so this script passes
--allow-unsupported and forwards the values untouched.

Reading the verdicts: every case changes exactly one field, so a rejection is
attributable to that field as long as the baseline still runs. The aclnn error
text is the same "Failed to execute tiling function" for all of them -- the
message that names the field and the offending value is written by OP_LOGE and
only shows up in the plog:

    grep OP_TILING ~/ascend/log/debug/plog/plog-<pid>_*.log

Reported verdicts:

  ARG_GUARD=PRESENT  every case with an unsupported value was rejected
  ARG_GUARD=ABSENT   at least one unsupported value was accepted

Usage:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_arg_guard_probe.py

Regression gate:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_arg_guard_probe.py \
        --expect-guard rejected
"""

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mindiesd  # noqa: E402, F401  pylint: disable=wrong-import-position,unused-import
from _probe_common import (  # noqa: E402  pylint: disable=wrong-import-position
    add_guard_bypass_argument,
    require_accepted,
    run_case,
    validate_common_args,
)

DEVICE_ID = 0
GUARD_PRESENT = "PRESENT"
GUARD_ABSENT = "ABSENT"
BASELINE = "baseline"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def case_specs() -> list:
    """One case per tiling constraint, each changing a single field.

    overrides go to the operator arguments, shape_overrides to the tensor shapes,
    so num_heads can disagree with the BNSD shape without touching anything else.
    """
    return [
        (BASELINE, "D=128 sparse=128 stride=8 threshold=0.5", {}, {}),
        ("head_dim_64", "head_dim=64", {"head_dim": 64}, {}),
        ("head_dim_256", "head_dim=256", {"head_dim": 256}, {}),
        ("sparse_size_64", "sparse_size=64", {"sparse_size": 64}, {}),
        ("sparse_size_256", "sparse_size=256", {"sparse_size": 256}, {}),
        ("stride_4", "stride=4", {"stride": 4}, {}),
        ("stride_32", "stride=32", {"stride": 32}, {}),
        ("threshold_above_1", "threshold=1.5", {"force_sparse": 1.5}, {}),
        ("threshold_below_0", "threshold=-0.5", {"force_sparse": -0.5}, {}),
        (
            "num_heads_mismatch",
            "num_heads=4 for a query with N=2",
            {"query_heads": 4},
            {"heads": 2},
        ),
        (
            "heads_not_multiple",
            "num_heads=3 num_key_value_heads=2",
            {"query_heads": 3, "key_heads": 2},
            {"heads": 3, "kv_heads": 2},
        ),
    ]


def make_tensors(args, heads=None, kv_heads=None) -> tuple:
    """Build the BNSD pair for one case, optionally overriding the head counts."""
    dtype = DTYPES[args.dtype]
    heads = args.query_heads if heads is None else heads
    kv_heads = args.key_heads if kv_heads is None else kv_heads
    query = torch.randn((args.batch, heads, args.query_seq_len, args.head_dim), dtype=dtype).npu()
    key = torch.randn((args.batch, kv_heads, args.key_seq_len, args.head_dim), dtype=dtype).npu()
    return query, key


def run_probe(args) -> dict:
    """Run every case and return the results keyed by case name."""
    cases = {}
    for case_key, label, overrides, shape_overrides in case_specs():
        case_args = copy.copy(args)
        for name, value in overrides.items():
            setattr(case_args, name, value)
        query, key = make_tensors(case_args, **shape_overrides)
        cases[case_key] = run_case(f"{case_key} [{label}]", case_args, query, key)
    return cases


def report(args) -> bool:
    """Run the matrix, print the verdicts and return whether anything was accepted."""
    torch.manual_seed(args.seed)
    cases = run_probe(args)

    print("--- one unsupported field per case (expected: REJECTED, baseline excepted) ---")
    for case_key, case in cases.items():
        if case_key == BASELINE:
            continue
        outcome = "UNEXPECTED_ACCEPT" if case.ok else "REJECTED_AS_EXPECTED"
        detail = f" : {case.detail}" if case.detail else ""
        print(f"case[{case_key:20s}]={case.verdict:8s} {outcome}{detail}")

    # A guard verdict is meaningless when the operator rejects valid input too:
    # a broken environment would then look exactly like a working guard.
    require_accepted(cases, (BASELINE,))
    print(f"case[{BASELINE:20s}]=ACCEPTED (reference run; the cases above differ by one field)")

    accepted = [case_key for case_key, case in cases.items() if case_key != BASELINE and case.ok]
    checked = len(cases) - 1
    print(
        f"ARG_GUARD={GUARD_ABSENT if accepted else GUARD_PRESENT} "
        f"({len(accepted)} of {checked} unsupported cases were accepted)"
    )
    if accepted:
        print(f"[NOTE] unsupported values reached the kernel for: {accepted}")
    print(
        "[NOTE] every rejection carries the same aclnn text; which guard fired, and with which "
        "value, is only in the plog: grep OP_TILING ~/ascend/log/debug/plog/plog-<pid>_*.log"
    )
    if args.expect_guard == "rejected":
        if accepted:
            raise AssertionError(f"unsupported argument values were accepted for: {accepted}")
        print("EXPECTATION=PASS")
    return bool(accepted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device-id", type=int, default=DEVICE_ID)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--query-heads", type=int, default=2)
    parser.add_argument("--key-heads", type=int, default=1)
    parser.add_argument("--query-seq-len", type=int, default=256)
    parser.add_argument("--key-seq-len", type=int, default=256)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    # No choices= here: an out-of-range stride is one of the cases being probed,
    # and validate_common_args() already guards it for the other probes.
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sparse-size", type=int, default=128)
    parser.add_argument("--force-sparse", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--expect-guard",
        choices=("auto", "rejected"),
        default="auto",
        help="'rejected' fails the run when an unsupported value is accepted",
    )
    add_guard_bypass_argument(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.npu.set_device(args.device_id)
    if not args.allow_unsupported:
        raise SystemExit(
            "this probe exists to drive the host tiling guards, which validate_common_args() "
            "shields by default; rerun with --allow-unsupported"
        )
    validate_common_args(args)
    return 1 if report(args) else 0


if __name__ == "__main__":
    sys.exit(main())

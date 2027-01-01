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

"""Probe how ada_relu2_block_estimate resolves the quantization mode (qmode).

The operator supports two exclusive input conventions:

  qmode 0 (regular)  : FP16/BF16 query and key, no scale involved.
  qmode 1 (int8)     : INT8 query and key plus per-64-token q_scale / k_scale.

This script feeds the ambiguous combination -- BF16 (or FP16) query/key together
with the qmode-1 scales -- and reports which of the two qmodes the operator
actually executed:

  RESOLVED_MODE=QMODE0_SCALE_IGNORED   the float path ran, scales were dropped
  RESOLVED_MODE=QMODE1_SCALE_CONSUMED  the scales changed the result
  RESOLVED_MODE=REJECTED               the host side refused the mixed input

The verdict is decided by two independent probes:

  1. exact comparison against the same float input without any scale, and
  2. a perturbed-scale run (scales scaled by --perturb) on the same input.

A float path that never reads the scale tensors yields bitwise identical output
for both probes; any deviation means the scale tensors reached the kernel.

Note on reading the case list: a case is ACCEPTED or REJECTED by the operator,
which is not the same as being correct. The invalid combinations are expected to
be REJECTED; while a host-side check is missing they are ACCEPTED, meaning the
bad input ran silently. No exception is raised in that situation, and that
absence is the finding rather than a test failure.

The gate is only trusted when the valid cases still run: if the operator rejects
fp_no_scale or int8_with_scale, the script raises instead of reporting a mode,
because a rejection caused by a broken environment would otherwise look exactly
like a rejection caused by the qmode check.

--expect rejected asserts the whole invalid matrix rather than the resolved mode
alone. resolve_mode() reads fp_with_scale only, so a run in which that single
case is still rejected while another host-side check has regressed would report
RESOLVED_MODE=REJECTED and pass, even though MIXED_INPUT_GUARD=ABSENT is printed
just above it. Every case in EXPECTED_REJECTS therefore has to be rejected for
the gate to pass, which is the same rule the scale-shape and argument-guard
probes apply.

Usage:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_mixed_qmode_probe.py
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_mixed_qmode_probe.py \
        --device-id 0 --query-seq-len 512 --key-seq-len 1024

Regression gate after the host-side interception is in place:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_mixed_qmode_probe.py \
        --expect rejected

The case matrix covers every input combination that must be rejected:

1. mismatched query/key dtypes -- already rejected by the OpDef, no extra tiling check needed;
2. floating point query/key carrying scales -- rejected by the tiling check;
3. INT8 query/key without scales -- rejected by the tiling check.
"""

import argparse
import math
import sys
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mindiesd  # noqa: E402, F401  pylint: disable=wrong-import-position,unused-import
from _probe_common import (  # noqa: E402  pylint: disable=wrong-import-position
    CaseResult,
    add_guard_bypass_argument,
    identical,
    max_abs_diff,
    require_accepted,
    run_case,
    validate_common_args,
)
from ada_relu2_block_estimate_golden import (  # noqa: E402  pylint: disable=wrong-import-position
    QUANT_BLOCK_SIZE,
    perblock_quant_int8,
    squared_relu_intermediates_cpu,
)

DEVICE_ID = 0
QPATH_REGULAR = "qmode0"
QPATH_INT8 = "qmode1"
MODE_SCALE_IGNORED = "QMODE0_SCALE_IGNORED"
MODE_SCALE_CONSUMED = "QMODE1_SCALE_CONSUMED"
MODE_REJECTED = "REJECTED"
GUARD_PRESENT = "PRESENT"
GUARD_ABSENT = "ABSENT"
# Valid inputs. If the operator cannot even run these, every rejection below is
# meaningless and the gate must not be trusted.
REQUIRED_ACCEPTED = ("fp_no_scale", "int8_with_scale")
# Case keys whose input combination is invalid: float query/key carrying qmode-1
# scales, a one-sided scale, INT8 without scales, or mismatched query/key dtypes.
# A working host-side check rejects them, so an ACCEPTED verdict here is an
# unexpected acceptance.
EXPECTED_REJECTS = (
    "fp_with_scale",
    "fp_with_perturbed_scale",
    "fp_only_q_scale",
    "int8_no_scale",
    "dtype_mismatch",
)


def check_regular_baseline(args, baseline: CaseResult, query, key) -> None:
    """Print the float baseline deviation from the CPU reference.

    require_accepted() has already established that the baseline ran, so this
    function has no failure branch.
    """
    golden_score, golden_row_sum = squared_relu_intermediates_cpu(
        query.cpu().float(), key.cpu().float(), args.sparse_size, args.stride
    )
    golden = CaseResult(name="cpu_reference", ok=True, score=golden_score, row_sum=golden_row_sum)
    print(f"{QPATH_REGULAR}_vs_cpu_max_abs_diff={max_abs_diff(baseline, golden):.8e}")


def resolve_mode(mixed: CaseResult, plain: CaseResult, perturbed: CaseResult) -> tuple[str, str]:
    """Decide which qmode the mixed input executed and explain why."""
    if not mixed.ok:
        return MODE_REJECTED, f"the operator refused the call: {mixed.detail}"
    if identical(mixed, plain) and identical(mixed, perturbed):
        return (
            MODE_SCALE_IGNORED,
            "output is bitwise identical with and without scales, so the operator ran the "
            f"{QPATH_REGULAR} float path and silently dropped q_scale/k_scale",
        )
    if identical(mixed, perturbed):
        return (
            MODE_SCALE_CONSUMED,
            f"the scales changed the output relative to {QPATH_REGULAR} (max_abs_diff="
            f"{max_abs_diff(mixed, plain):.6e}) but are insensitive to perturbation, "
            "investigate further",
        )
    return (
        MODE_SCALE_CONSUMED,
        f"the scales changed the output relative to {QPATH_REGULAR} (max_abs_diff="
        f"{max_abs_diff(mixed, plain):.6e}) and perturbation altered it again by "
        f"{max_abs_diff(mixed, perturbed):.6e}, so the {QPATH_INT8} math consumed them",
    )


def report(args) -> str:
    """Run the full case matrix and return the resolved mode."""
    torch.manual_seed(args.seed)
    shape_q = (args.batch, args.query_heads, args.query_seq_len, args.head_dim)
    shape_k = (args.batch, args.key_heads, args.key_seq_len, args.head_dim)
    float_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    query_f = torch.randn(shape_q, dtype=float_dtype).npu()
    key_f = torch.randn(shape_k, dtype=float_dtype).npu()

    query_i8, q_scale = perblock_quant_int8(query_f)
    key_i8, k_scale = perblock_quant_int8(key_f)
    print(
        f"INPUT_DTYPE={args.dtype} q_scale={tuple(q_scale.shape)} "
        f"k_scale={tuple(k_scale.shape)} quant_block={QUANT_BLOCK_SIZE}"
    )

    cases = {
        "fp_no_scale": run_case(f"{args.dtype}_no_scale", args, query_f, key_f),
        "fp_with_scale": run_case(f"{args.dtype}_with_scale", args, query_f, key_f, q_scale, k_scale),
        "fp_with_perturbed_scale": run_case(
            f"{args.dtype}_with_perturbed_scale",
            args,
            query_f,
            key_f,
            q_scale * args.perturb,
            k_scale * args.perturb,
        ),
        "fp_only_q_scale": run_case(f"{args.dtype}_only_q_scale", args, query_f, key_f, q_scale, None),
        "int8_with_scale": run_case("int8_with_scale", args, query_i8, key_i8, q_scale, k_scale),
        "int8_no_scale": run_case("int8_no_scale", args, query_i8, key_i8),
        "dtype_mismatch": run_case("dtype_mismatch", args, query_f, key_i8, q_scale, k_scale),
    }
    print("--- input combinations the operator must accept ---")
    for key, case in cases.items():
        if key not in EXPECTED_REJECTS:
            detail = f" : {case.detail}" if case.detail else ""
            print(f"case[{case.name:32s}]={case.verdict}{detail}")
    print("--- invalid input combinations (expected: REJECTED by the host) ---")
    for key, case in cases.items():
        if key in EXPECTED_REJECTS:
            outcome = "UNEXPECTED_ACCEPT" if case.ok else "REJECTED_AS_EXPECTED"
            detail = f" : {case.detail}" if case.detail else ""
            print(f"case[{case.name:32s}]={case.verdict:8s} {outcome}{detail}")

    require_accepted(cases, REQUIRED_ACCEPTED)

    check_regular_baseline(args, cases["fp_no_scale"], query_f, key_f)
    if cases["fp_with_scale"].ok:
        scale_effect = max_abs_diff(cases["fp_with_scale"], cases["fp_no_scale"])
        print(f"fp_with_scale_vs_no_scale_max_abs_diff={scale_effect:.8e}")

    mode, reason = resolve_mode(cases["fp_with_scale"], cases["fp_no_scale"], cases["fp_with_perturbed_scale"])
    print(f"RESOLVED_MODE={mode}")
    print(f"REASON={reason}")

    accepted_invalid = [key for key in EXPECTED_REJECTS if key in cases and cases[key].ok]
    checked_invalid = sum(1 for key in EXPECTED_REJECTS if key in cases)
    print(
        f"MIXED_INPUT_GUARD={GUARD_ABSENT if accepted_invalid else GUARD_PRESENT} "
        f"({len(accepted_invalid)} of {checked_invalid} invalid-input cases were accepted)"
    )

    if cases["int8_no_scale"].ok:
        print("[WARN] INT8 query/key without scales was accepted; qmode-1 scale validation is missing.")
    else:
        print("int8_without_scale_is_rejected=YES")
    print(f"one_sided_scale_is_rejected={'NO' if cases['fp_only_q_scale'].ok else 'YES'}")
    print(f"mixed_dtype_is_rejected={'NO' if cases['dtype_mismatch'].ok else 'YES'}")

    expect = args.expect
    if expect != "auto":
        missing = [key for key in EXPECTED_REJECTS if key not in cases]
        if missing:
            raise AssertionError(f"invalid-input cases were not exercised: {missing}")
        expected_mode = MODE_REJECTED if expect == "rejected" else MODE_SCALE_IGNORED
        if mode != expected_mode:
            raise AssertionError(f"expected RESOLVED_MODE={expected_mode}, got {mode}")
        # resolve_mode() reads fp_with_scale alone, so the mode alone cannot catch a missing check:
        # the other invalid combinations may still be accepted while the mode reads REJECTED.
        # --expect ignored is exempt: it expects fp_with_scale to be accepted on purpose.
        if expect == "rejected" and accepted_invalid:
            raise AssertionError(f"the host accepted input combinations that must be rejected: {accepted_invalid}")
        print("EXPECTATION=PASS")
    return mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device-id", type=int, default=DEVICE_ID)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--query-heads", type=int, default=1)
    parser.add_argument("--key-heads", type=int, default=1)
    parser.add_argument("--query-seq-len", type=int, default=512)
    parser.add_argument("--key-seq-len", type=int, default=1024)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16", help="floating point dtype under probe")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sparse-size", type=int, default=128)
    parser.add_argument("--force-sparse", type=float, default=0.5)
    parser.add_argument("--perturb", type=float, default=1e3, help="scale multiplier for the sensitivity probe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--expect",
        choices=("auto", "ignored", "rejected"),
        default="auto",
        help="auto: only report; ignored/rejected: assert the resolved mode as a regression gate",
    )
    add_guard_bypass_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_common_args(args)
    if args.perturb <= 0.0 or args.perturb == 1.0:
        raise ValueError("perturb must be positive and differ from 1 to be a sensitivity probe")
    torch_npu.npu.set_device(args.device_id)
    print(
        f"QUERY_BLOCKS={math.ceil(args.query_seq_len / args.sparse_size)} "
        f"KEY_BLOCKS={math.ceil(args.key_seq_len / args.sparse_size)}"
    )
    report(args)


if __name__ == "__main__":
    main()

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

"""Probe the INT8 scale shape contract of ada_relu2_block_estimate.

The INT8 path (qmode 1) pairs an INT8 query/key with q_scale/k_scale that hold
exactly one value per 64-token quantization block, so the contract is

    scale.shape == (*query.shape[:2], ceil(query_seq_len / QUANT_BLOCK_SIZE))

This script asks whether the operator enforces it. It builds the scales the way
production code does -- with torch_npu.npu_dynamic_quant -- then hands the
operator deliberately inconsistent INT8/scale pairs.

How npu_dynamic_quant shapes its scale (default quant_mode="pertoken"): pertoken
means one scale per row, so the scale keeps every dimension of the input except
the last one.

    input (B, N, S, D)      -> scale (B, N, S)        one value per token
    input (B, N, S/64, 64D) -> scale (B, N, S/64)     one value per block   <- operator input

Folding every 64 tokens into a single row is what turns per-token scales into
the per-block scales this operator requires; that fold is what the golden
reference does in perblock_quant_int8(). The operator only accepts the per-block
form, so every case below feeds scales of that granularity.

Reported verdicts:

  SHAPE_MISMATCH_GUARD=PRESENT  the host side refused an inconsistent pair
  SHAPE_MISMATCH_GUARD=ABSENT   every inconsistent pair was accepted

Note on reading the case list: a case is ACCEPTED or REJECTED by the operator,
which is not the same as being correct. The contract-violating cases are
expected to be REJECTED; while the guard is missing they are ACCEPTED, meaning
the wrong pair ran silently. The rel_diff / mask_match_rate lines quantify the
damage. No exception is raised in that situation, and that absence is the
finding rather than a test failure.

A tail truncation only shortens the INT8 tensor, and the kernel reads just
ceil(seq_len/64) scales, so the leftover scale tail is ignored. A head
truncation shifts every scale by one block, so the kernel silently reads the
wrong values. Uniform data keeps neighbouring block scales nearly equal and
hides the damage; --block-spread 10 gives each 64-token block its own magnitude,
which is when the wrong scales flip the block selection.

The gate is only trusted when the contract-satisfying cases still run: if the
operator rejects them, the script raises instead of reporting a guard verdict,
because a rejection caused by a broken environment would otherwise look exactly
like a rejection caused by the shape check.

Usage:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_scale_shape_probe.py
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_scale_shape_probe.py \
        --block-spread 10

Regression gate once a host-side shape check exists:
    python tests/ops/ada_relu2_block_estimate/ada_relu2_block_estimate_scale_shape_probe.py \
        --expect-shape-guard rejected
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
    sparse_mask_from_intermediates,
    squared_relu_intermediates_cpu,
)

DEVICE_ID = 0
GUARD_PRESENT = "PRESENT"
GUARD_ABSENT = "ABSENT"
# Case keys whose INT8 tensor and scales deliberately disagree. A working host-side
# shape guard rejects them, so an ACCEPTED verdict here is an unexpected acceptance.
CONTRACT_VIOLATIONS = ("tail_full_scale", "head_full_scale")
# Contract-satisfying cases. If the operator cannot run these, the guard verdict is
# meaningless: an unrelated failure would look like a correct rejection.
REQUIRED_ACCEPTED = ("aligned", "tail_aligned", "head_aligned")


def expected_scale_shape(tensor: torch.Tensor) -> tuple:
    """Shape the operator contract demands for the scales of this INT8 tensor."""
    return (*tensor.shape[:2], math.ceil(tensor.shape[2] / QUANT_BLOCK_SIZE))


def shape_matches(tensor: torch.Tensor, scales: torch.Tensor) -> str:
    """Whether a scale tensor satisfies the per-64-token contract."""
    return "YES" if tuple(scales.shape) == expected_scale_shape(tensor) else "NO"


def relative_diff(left: CaseResult, right: CaseResult) -> float:
    """Largest deviation normalised by the magnitude of the reference output."""
    if not left.ok or not right.ok:
        return float("nan")
    magnitude = max(left.score.abs().max().item(), left.row_sum.abs().max().item(), 1e-9)
    return max_abs_diff(left, right) / magnitude


def mask_match_rate(left: CaseResult, right: CaseResult, key_blocks: int, force_sparse: float) -> float:
    """Fraction of key blocks whose sparse/dense decision survives.

    key_blocks is the physical block count ceil(key_seq_len / sparse_size). It is
    passed in rather than derived from the score tensor so that the operator's
    "drop the last key block" rule is not hardcoded into the comparison.
    """
    if not left.ok or not right.ok or left.score.shape != right.score.shape:
        return float("nan")
    left_mask = sparse_mask_from_intermediates(left.score, left.row_sum, key_blocks, force_sparse)
    right_mask = sparse_mask_from_intermediates(right.score, right.row_sum, key_blocks, force_sparse)
    return (left_mask == right_mask).float().mean().item()


def slice_scale(scales: torch.Tensor, start_tokens: int, kept_tokens: int) -> torch.Tensor:
    """Return the scale slice that belongs to a truncated INT8 tensor."""
    start_block = start_tokens // QUANT_BLOCK_SIZE
    block_count = math.ceil(kept_tokens / QUANT_BLOCK_SIZE)
    return scales[..., start_block : start_block + block_count].contiguous()


def apply_block_spread(tensor: torch.Tensor, spread: float) -> torch.Tensor:
    """Give every 64-token block its own magnitude so a one-block shift shows up.

    Uniformly distributed data hides the misalignment: neighbouring blocks end up
    with nearly equal scales, so the ranking survives. Real activations do not,
    hence the knob.
    """
    if spread <= 1.0:
        return tensor
    batch, heads, seq_len, head_dim = tensor.shape
    block_count = math.ceil(seq_len / QUANT_BLOCK_SIZE)
    padded = torch.nn.functional.pad(tensor, (0, 0, 0, (-seq_len) % QUANT_BLOCK_SIZE))
    view = padded.view(batch, heads, block_count, QUANT_BLOCK_SIZE, head_dim)
    factor = (torch.rand(batch, heads, block_count, 1, 1) * (spread - 1.0) + 1.0).to(tensor.dtype)
    return (view * factor).reshape(batch, heads, -1, head_dim)[:, :, :seq_len, :].contiguous()


def report_scale_shapes(query_i8, key_i8, q_scale, k_scale) -> None:
    """Print the produced scale shapes against the contract."""
    print(
        f"SCALE_SHAPE_EXPECTED  q={expected_scale_shape(query_i8)} "
        f"k={expected_scale_shape(key_i8)}  (one value per {QUANT_BLOCK_SIZE}-token block)"
    )
    print(
        f"SCALE_SHAPE_ACTUAL    q={tuple(q_scale.shape)} k={tuple(k_scale.shape)}  "
        f"match={shape_matches(query_i8, q_scale)}/{shape_matches(key_i8, k_scale)}"
    )


def run_truncation_probe(args, query_i8, key_i8, q_scale, k_scale) -> tuple[dict, list]:
    """Truncate the INT8 tensors but keep the untruncated scales and see what the host does.

    q_scale/k_scale hold one value per 64-token quantization block, so a truncated
    INT8 tensor no longer matches the scale length it was produced with. Every
    truncated case is paired with an aligned twin that uses the matching scale
    slice, so a deviation is real corruption rather than a different output shape.
    """
    cut = args.cut_tokens
    q_len, kv_len = query_i8.shape[2], key_i8.shape[2]
    cases = {}
    notes = []
    for edge in ("tail", "head"):
        if edge == "tail":
            q_trim = query_i8[..., : q_len - cut, :].contiguous()
            k_trim = key_i8[..., : kv_len - cut, :].contiguous()
            start = 0
        else:
            q_trim = query_i8[..., cut:, :].contiguous()
            k_trim = key_i8[..., cut:, :].contiguous()
            start = cut
        q_ref = slice_scale(q_scale, start, q_trim.shape[2])
        k_ref = slice_scale(k_scale, start, k_trim.shape[2])
        cases[f"{edge}_aligned"] = run_case(f"int8_{edge}_trunc_aligned_scale", args, q_trim, k_trim, q_ref, k_ref)
        cases[f"{edge}_full_scale"] = run_case(f"int8_{edge}_trunc_full_scale", args, q_trim, k_trim, q_scale, k_scale)
        notes.append(
            f"int8_{edge}_trunc_shape q={tuple(q_trim.shape)} "
            f"q_scale_full={tuple(q_scale.shape)} q_scale_aligned={tuple(q_ref.shape)}"
        )
        golden_score, golden_row_sum = squared_relu_intermediates_cpu(
            q_trim, k_trim, args.sparse_size, args.stride, q_ref, k_ref
        )
        golden = CaseResult(name="cpu_reference", ok=True, score=golden_score, row_sum=golden_row_sum)
        notes.append(f"int8_{edge}_aligned_vs_cpu_max_abs_diff={max_abs_diff(cases[f'{edge}_aligned'], golden):.8e}")
    return cases, notes


def report(args) -> bool:
    """Run the full case matrix and return whether an inconsistent pair was accepted."""
    torch.manual_seed(args.seed)
    shape_q = (args.batch, args.query_heads, args.query_seq_len, args.head_dim)
    shape_k = (args.batch, args.key_heads, args.key_seq_len, args.head_dim)
    float_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    query_f = apply_block_spread(torch.randn(shape_q, dtype=float_dtype), args.block_spread).npu()
    key_f = apply_block_spread(torch.randn(shape_k, dtype=float_dtype), args.block_spread).npu()

    query_i8, q_scale = perblock_quant_int8(query_f)
    key_i8, k_scale = perblock_quant_int8(key_f)
    report_scale_shapes(query_i8, key_i8, q_scale, k_scale)

    cases = {"aligned": run_case("int8_aligned_scale", args, query_i8, key_i8, q_scale, k_scale)}
    trunc_cases, trunc_notes = run_truncation_probe(args, query_i8, key_i8, q_scale, k_scale)
    cases.update(trunc_cases)

    print("--- scale shapes that satisfy the contract (expected: ACCEPTED) ---")
    for key, case in cases.items():
        if key not in CONTRACT_VIOLATIONS:
            detail = f" : {case.detail}" if case.detail else ""
            print(f"case[{case.name:32s}]={case.verdict}{detail}")
    print("--- scale shapes that violate the contract (expected: REJECTED) ---")
    for key, case in cases.items():
        if key in CONTRACT_VIOLATIONS:
            outcome = "UNEXPECTED_ACCEPT" if case.ok else "REJECTED_AS_EXPECTED"
            detail = f" : {case.detail}" if case.detail else ""
            print(f"case[{case.name:32s}]={case.verdict:8s} {outcome}{detail}")
    for note in trunc_notes:
        print(note)

    require_accepted(cases, REQUIRED_ACCEPTED)

    # Both truncations keep the same number of tokens, so one block count covers both.
    kept_kv = key_i8.shape[2] - args.cut_tokens
    key_blocks = math.ceil(kept_kv / args.sparse_size)
    accepted = []
    for edge in ("tail", "head"):
        aligned = cases[f"{edge}_aligned"]
        mismatched = cases[f"{edge}_full_scale"]
        if not mismatched.ok:
            print(f"int8_{edge}_trunc_full_scale=REJECTED")
            continue
        accepted.append(f"{edge}_truncation")
        match_rate = mask_match_rate(aligned, mismatched, key_blocks, args.force_sparse)
        print(
            f"int8_{edge}_trunc_full_scale=ACCEPTED aligned_ref_match="
            f"{'YES' if identical(mismatched, aligned) else 'NO'} "
            f"rel_diff={relative_diff(aligned, mismatched):.2%} "
            f"mask_match_rate={match_rate:.4%}"
        )

    checked = sum(1 for key in CONTRACT_VIOLATIONS if key in cases)
    print(
        f"SHAPE_MISMATCH_GUARD={GUARD_ABSENT if accepted else GUARD_PRESENT} "
        f"({len(accepted)} of {checked} contract-violating cases were accepted)"
    )
    if accepted:
        print(
            "[NOTE] no contract-violating case raised an error, and that is the finding: the "
            "operator has no scale-shape check, so the wrong pair runs silently. ACCEPTED means "
            "the call went through, not that the result is correct; see rel_diff and "
            "mask_match_rate above."
        )
    if accepted and args.block_spread <= 1.0:
        print("[HINT] uniform data hides the damage; rerun with --block-spread 10 for the worst case.")
    if args.expect_shape_guard == "rejected":
        missing = [key for key in CONTRACT_VIOLATIONS if key not in cases]
        if missing:
            raise AssertionError(f"contract-violating cases were not exercised: {missing}")
        if accepted:
            raise AssertionError(f"shape-mismatched INT8/scale pair was accepted for: {accepted}")
        print("EXPECTATION=PASS")
    return bool(accepted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device-id", type=int, default=DEVICE_ID)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--query-heads", type=int, default=1)
    parser.add_argument("--key-heads", type=int, default=1)
    parser.add_argument("--query-seq-len", type=int, default=512)
    parser.add_argument("--key-seq-len", type=int, default=1024)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16", help="dtype quantized to INT8")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sparse-size", type=int, default=128)
    parser.add_argument("--force-sparse", type=float, default=0.5)
    parser.add_argument(
        "--cut-tokens",
        type=int,
        default=QUANT_BLOCK_SIZE,
        help="how many tokens to truncate from the INT8 tensors while keeping the full scales",
    )
    parser.add_argument(
        "--block-spread",
        type=float,
        default=1.0,
        help="per-64-token magnitude range; 1.0 keeps uniform data, 10.0 exposes the worst case",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--expect-shape-guard",
        choices=("auto", "rejected"),
        default="auto",
        help="auto: report only; rejected: fail if an inconsistent pair is accepted",
    )
    add_guard_bypass_argument(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_common_args(args)
    if args.block_spread < 1.0:
        raise ValueError("block_spread must be at least 1.0")
    if args.cut_tokens <= 0 or args.cut_tokens % QUANT_BLOCK_SIZE:
        raise ValueError(f"cut_tokens must be a positive multiple of {QUANT_BLOCK_SIZE}")
    if args.cut_tokens >= min(args.query_seq_len, args.key_seq_len):
        raise ValueError("cut_tokens must stay below both sequence lengths")
    torch_npu.npu.set_device(args.device_id)
    print(
        f"INPUT_DTYPE={args.dtype} QUERY_BLOCKS={math.ceil(args.query_seq_len / args.sparse_size)} "
        f"KEY_BLOCKS={math.ceil(args.key_seq_len / args.sparse_size)}"
    )
    report(args)


if __name__ == "__main__":
    main()

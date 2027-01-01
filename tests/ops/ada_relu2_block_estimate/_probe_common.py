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

"""Helpers shared by the ada_relu2_block_estimate probe scripts.

Both probes feed deliberately invalid input combinations to the operator and
classify each outcome as ACCEPTED or REJECTED, so the case runner, the tensor
comparisons and the argument contract live here instead of being copied into
every script.
"""

from dataclasses import dataclass

import torch

# Contract enforced by the host tiling in ada_relu2_block_estimate_tiling.cpp.
HEAD_DIM = 128
SPARSE_SIZE = 128
SUPPORTED_STRIDES = (8, 16)


@dataclass
class CaseResult:
    """Outcome of a single invocation of the operator."""

    name: str
    ok: bool
    detail: str = ""
    score: torch.Tensor | None = None
    row_sum: torch.Tensor | None = None

    @property
    def verdict(self) -> str:
        """Whether the operator accepted the call, not whether the result is correct."""
        return "ACCEPTED" if self.ok else "REJECTED"


def validate_common_args(args) -> None:
    """Reject argument values the operator cannot handle before touching the device.

    The host tiling accepts only BNSD, D=128, sparseSize=128, stride in {8, 16},
    Nq % Nkv == 0 and threshold in [0, 1]. Anything else fails deep inside the
    operator with an opaque "Failed to execute tiling function", which a probe
    would otherwise count as a legitimate rejection and turn into a false pass.

    --allow-unsupported turns those checks off and forwards the values untouched,
    so a probe can drive the host tiling guards themselves. Without it the tiling
    guards would never be reached and would silently rot. Sequence lengths stay
    validated either way: a non-positive length cannot even be materialised into
    a tensor, so it would fail before the operator sees it.
    """
    if args.query_seq_len <= 0 or args.key_seq_len <= 0:
        raise ValueError("sequence lengths must be positive")
    if getattr(args, "allow_unsupported", False):
        return
    if args.head_dim != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}, got {args.head_dim}")
    if args.sparse_size != SPARSE_SIZE:
        raise ValueError(f"sparse_size must be {SPARSE_SIZE}, got {args.sparse_size}")
    if args.stride not in SUPPORTED_STRIDES:
        raise ValueError(f"stride must be one of {SUPPORTED_STRIDES}, got {args.stride}")
    if args.query_heads % args.key_heads:
        raise ValueError("query_heads must be divisible by key_heads")
    if not 0.0 <= args.force_sparse <= 1.0:
        raise ValueError("force_sparse must be in [0, 1]")


def add_guard_bypass_argument(parser) -> None:
    """Register the switch that lets a probe reach the host tiling guards.

    validate_common_args() protects the probes from their own typos, which also
    means a probe that wants to test those guards has to switch it off. Kept in
    one place so every probe spells the flag the same way.
    """
    parser.add_argument(
        "--allow-unsupported",
        action="store_true",
        help="forward head_dim/sparse_size/stride/threshold/head-count values the host tiling "
        "is expected to reject, so the tiling guards are exercised instead of being "
        "short-circuited by validate_common_args",
    )


def call_op(
    query,
    key,
    *,
    stride,
    sparse_size,
    num_heads,
    num_key_value_heads,
    scale_value,
    force_sparse,
    q_scale=None,
    k_scale=None,
):
    """Invoke the operator, deriving the sequence lengths from the tensor shapes.

    Reading them from the tensors keeps a truncated or padded input
    self-consistent for the host tiling instead of reporting a length the tensor
    no longer has. A one-sided scale is still forwarded, because probing exactly
    that combination is one of the cases.
    """
    omit_scales = q_scale is None and k_scale is None
    scale_kwargs = {} if omit_scales else {"q_scale": q_scale, "k_scale": k_scale}
    return torch.ops.mindiesd.ada_relu2_block_estimate(
        query=query,
        key=key,
        actual_seq_lengths=[query.shape[2]] * query.shape[0],
        actual_seq_lengths_kv=[key.shape[2]] * key.shape[0],
        input_layout="BNSD",
        stride=stride,
        sparse_size=sparse_size,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        scale_value=scale_value,
        threshold=force_sparse,
        **scale_kwargs,
    )


def run_case(name, args, query, key, q_scale=None, k_scale=None) -> CaseResult:
    """Run one case and capture either the outputs or the raised error."""
    try:
        score, row_sum = call_op(
            query,
            key,
            stride=args.stride,
            sparse_size=args.sparse_size,
            num_heads=args.query_heads,
            num_key_value_heads=args.key_heads,
            scale_value=args.head_dim**-0.5 / args.stride,
            force_sparse=args.force_sparse,
            q_scale=q_scale,
            k_scale=k_scale,
        )
        torch.npu.synchronize()
    except Exception as exc:  # pylint: disable=broad-except
        lines = str(exc).strip().splitlines()
        return CaseResult(name=name, ok=False, detail=lines[0] if lines else repr(exc))
    return CaseResult(name=name, ok=True, score=score.cpu(), row_sum=row_sum.cpu())


def identical(left: CaseResult, right: CaseResult) -> bool:
    """Bitwise comparison of the two operator outputs."""
    if not left.ok or not right.ok:
        return False
    if left.score.shape != right.score.shape or left.row_sum.shape != right.row_sum.shape:
        return False
    return torch.equal(left.score, right.score) and torch.equal(left.row_sum, right.row_sum)


def max_abs_diff(left: CaseResult, right: CaseResult) -> float:
    """Largest absolute deviation between two successful runs."""
    if not left.ok or not right.ok or left.score.shape != right.score.shape:
        return float("nan")
    return max(
        left.score.sub(right.score).abs().max().item(),
        left.row_sum.sub(right.row_sum).abs().max().item(),
    )


def require_accepted(cases: dict, required: tuple) -> None:
    """Fail loudly when the operator cannot run on valid input at all.

    A gate built on "the invalid cases were rejected" is worthless if the valid
    cases were rejected too: a wrong device, an out-of-memory condition or an
    unsupported argument makes every case fail, and the gate would then pass for
    an entirely unrelated reason.
    """
    broken = [key for key in required if key in cases and not cases[key].ok]
    if not broken:
        return
    details = "; ".join(f"{cases[key].name}: {cases[key].detail}" for key in broken)
    raise RuntimeError(
        "the operator rejected valid input, so every rejection below is meaningless "
        f"({details}); fix the environment or the arguments first"
    )

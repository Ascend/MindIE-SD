# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Merge two attention outputs normalized over disjoint KV segments."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_attention_partials_kernel(
    LEFT,
    LEFT_LSE,
    RIGHT,
    RIGHT_LSE,
    OUT,
    OUT_LSE,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    valid = rows < N
    offsets = rows[:, None] * D + tl.arange(0, D)[None, :]

    # A common anchor keeps the weights finite even when both segments are empty.
    a = tl.load(LEFT_LSE + rows, mask=valid, other=-float("inf")).to(tl.float32)
    b = tl.load(RIGHT_LSE + rows, mask=valid, other=-float("inf")).to(tl.float32)
    has_left = a != -float("inf")
    has_right = b != -float("inf")
    has_any = has_left | has_right
    anchor = tl.where(has_any, tl.maximum(a, b), 0.0)
    wa = tl.exp(a - anchor)
    wb = tl.exp(b - anchor)
    denominator = tl.where(has_any, wa + wb, 1.0)

    # An empty segment can contain NaNs. Zero its output before multiplying by zero.
    left = tl.load(LEFT + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    right = tl.load(RIGHT + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    left = tl.where(has_left[:, None], left, 0.0)
    right = tl.where(has_right[:, None], right, 0.0)
    out = (left * wa[:, None] + right * wb[:, None]) / denominator[:, None]
    lse = tl.where(has_any, anchor + tl.log(denominator), -float("inf"))

    tl.store(OUT + offsets, out, mask=valid[:, None])
    tl.store(OUT_LSE + rows, lse, mask=valid)


def merge_attention_partials(left, left_lse, right, right_lse):
    """Merge [..., 128] outputs and [..., 1] natural-log LSEs into two FP32 tensors."""
    if left.shape != right.shape or left.shape[-1] != 128:
        raise ValueError("expected matching attention outputs with head dimension 128")
    if left_lse.shape != right_lse.shape or left_lse.shape != (*left.shape[:-1], 1):
        raise ValueError("expected one LSE per attention row")

    out = torch.empty(left.shape, device=left.device, dtype=torch.float32)
    lse = torch.empty(left_lse.shape, device=left.device, dtype=torch.float32)
    rows = left_lse.numel()
    if rows:
        block_rows = 32
        _merge_attention_partials_kernel[(triton.cdiv(rows, block_rows),)](
            left.contiguous(),
            left_lse.contiguous(),
            right.contiguous(),
            right_lse.contiguous(),
            out,
            lse,
            rows,
            left.shape[-1],
            block_rows,
        )
    return out, lse

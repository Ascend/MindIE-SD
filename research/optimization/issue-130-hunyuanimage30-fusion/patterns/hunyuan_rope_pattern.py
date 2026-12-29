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

"""HunyuanImage RoPE fusion for the full-dimension ``rotate_half`` form.

HunyuanImage attention uses ``[B, N, S, D]`` query/key tensors and position
frequencies shaped ``[B, S, D]``.  Unlike the interleaved RoPE pattern, its
rotation swaps the two contiguous halves of each head:

    x * cos + cat([-x[..., D/2:], x[..., :D/2]], -1) * sin

The source frequencies are float32 while the model runs in bfloat16.  The
original operation therefore computes in float32 and casts the result back to
the model dtype; the replacement keeps that precision boundary intact.
"""

import sys

import torch

try:
    from mindiesd.compilation.passes.register_pattern_to_pass import PatternBase
except ModuleNotFoundError:
    from abc import ABC

    class PatternBase(ABC):
        """Fallback base class when MindIE-SD/torch_npu is unavailable on CPU."""

_INT64_MAX = sys.maxsize

npu_available = (
    hasattr(torch, "npu")
    and hasattr(torch.npu, "is_available")
    and torch.npu.is_available()
)
if npu_available:
    import torch_npu  # noqa: F401

    import mindiesd


def create(dtype):
    class HunyuanRopePattern(PatternBase):
        @staticmethod
        def name():
            return __class__.__name__ + f"-{dtype}"

        @staticmethod
        def inputs():
            x = torch.empty(1, 4, 56, 128, dtype=dtype, device="meta")
            cos = torch.empty(1, 1, 56, 128, dtype=torch.float32, device="meta")
            sin = torch.empty(1, 1, 56, 128, dtype=torch.float32, device="meta")
            return [x, cos, sin]

        @staticmethod
        def pattern(x, cos, sin):
            def func(x, cos, sin):
                half = x.shape[-1] // 2
                x1 = torch.ops.aten.slice.Tensor(x, 3, 0, half)
                x2 = torch.ops.aten.slice.Tensor(x, 3, half, _INT64_MAX)
                rotated = torch.ops.aten.cat.default(
                    [torch.ops.aten.neg.default(x2), x1], -1
                )
                out = torch.ops.aten.add.Tensor(
                    torch.ops.aten.mul.Tensor(x, cos),
                    torch.ops.aten.mul.Tensor(rotated, sin),
                )
                return out

            return func(x, cos, sin)

        @staticmethod
        def replacement(x, cos, sin):
            def func(x, cos, sin):
                return mindiesd.layers.rotary_position_embedding(
                    x.to(cos.dtype),
                    cos,
                    sin,
                    rotated_mode="rotated_half",
                    head_first=True,
                    fused=True,
                )

            return func(x, cos, sin)

    return HunyuanRopePattern


HunyuanRopePatternGroup = [
    create(dtype=torch.bfloat16),
    create(dtype=torch.float32),
]

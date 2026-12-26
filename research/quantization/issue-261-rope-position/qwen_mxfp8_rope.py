# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""RoPE and text/image concatenation for the guarded Qwen MXFP8 processor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_concat(
    query,
    key,
    frequency,
    output,
    length: tl.constexpr,
    total: tl.constexpr,
    start: tl.constexpr,
    heads: tl.constexpr = 24,
    dim: tl.constexpr = 128,
    block: tl.constexpr = 1,
    head_block: tl.constexpr = 32,
):
    t = tl.arange(0, block)
    h = tl.arange(0, head_block)
    d = tl.arange(0, dim)
    for base in range(tl.program_id(0) * block, length, tl.num_programs(0) * block):
        token = base + t
        off = (token[:, None, None] * heads + h[None, :, None]) * dim + d[None, None, :]
        valid = (token[:, None, None] < length) & (h[None, :, None] < heads)
        q = tl.load(query + off, valid, other=0).to(tl.float32)
        k = tl.load(key + off, valid, other=0).to(tl.float32)
        f = tl.load(
            frequency + token[:, None, None] * dim + d[None, None, :],
            token[:, None, None] < length,
            other=0,
        )
        qr, qi = tl.split(tl.reshape(q, (block, head_block, dim // 2, 2)))
        kr, ki = tl.split(tl.reshape(k, (block, head_block, dim // 2, 2)))
        c, s = tl.split(tl.reshape(f, (block, 1, dim // 2, 2)))
        # Keep explicit token/head/feature axes: dropping the unit token axis
        # regressed with the measured Ascend950 compiler. Preserve BF16 rounding.
        qp = tl.reshape(tl.join(qi, qr), (block, head_block, dim))
        kp = tl.reshape(tl.join(ki, kr), (block, head_block, dim))
        cc = tl.reshape(tl.join(c, c), (block, 1, dim))
        ss = tl.reshape(tl.join(s, s), (block, 1, dim))
        qm = q * cc
        qs = qp * ss
        km = k * cc
        ks = kp * ss
        qo = tl.where((d[None, None, :] & 1) == 0, qm - qs, qm + qs)
        ko = tl.where((d[None, None, :] & 1) == 0, km - ks, km + ks)
        dst = off + start * heads * dim
        tl.store(output + dst, qo.to(tl.bfloat16), valid)
        tl.store(output + total * heads * dim + dst, ko.to(tl.bfloat16), valid)


class QwenRopeConcat:
    """Cache compiled launchers, never input tensors or frequency values.

    The caller guards device, dtype, contiguous storage and supported shapes.
    Each call owns its output; frequency values may change between calls.
    """

    def __init__(self):
        self.runners = {}

    def __call__(self, inputs, frequencies):
        image_q, image_k, text_q, text_k = inputs
        image_freq, text_freq = frequencies
        image_length, text_length = image_q.shape[1], text_q.shape[1]
        total = image_length + text_length
        output = torch.empty((2, total, 24, 128), dtype=image_q.dtype, device=image_q.device)
        streams = (
            (image_q, image_k, image_freq, text_length),
            (text_q, text_k, text_freq, 0),
        )
        for query, key, frequency, start in streams:
            length = query.shape[1]
            real_frequency = torch.view_as_real(frequency).reshape(length, 128)
            args = (query, key, real_frequency, output)
            cache_key = (query.device, length, total, start)
            if cache_key not in self.runners:
                grid = (min(128, length), 1, 1)
                kernel = _rope_concat[grid](*args, length, total, start, enable_fp_fusion=False)
                self.runners[cache_key] = kernel[grid]
            else:
                self.runners[cache_key](*args)
        return output[:1], output[1:]

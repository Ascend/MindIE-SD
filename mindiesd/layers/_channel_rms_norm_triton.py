# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted for MindIE-SD from vllm-project/vllm-omni#12359 (4c4502af).
# Source: vllm_omni/diffusion/models/magi2/layers/npu/turbo_vae_norm.py
# Use MindIE-SD's Triton loader and validated activation codes.

import torch

from .triton_utils import tl, triton


@triton.jit
def _channel_rms(
    input_ptr,
    output_ptr,
    size,
    eps: tl.constexpr,
    channels: tl.constexpr,
    block: tl.constexpr,
    act: tl.constexpr,
    exact: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    blocks = tl.cdiv(size, block)
    for tile in range(pid, blocks, step):
        spatial = tile * block + tl.arange(0, block)
        offsets = tl.arange(0, channels)[:, None] * size + spatial[None, :]
        if exact:
            x = tl.load(input_ptr + offsets).to(tl.float32)
        else:
            x = tl.load(input_ptr + offsets, mask=spatial[None, :] < size, other=0.0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / channels) + eps)
        y = (x * scale[None, :]).to(tl.bfloat16)
        if act == 1:
            z = y.to(tl.float32)
            y = (z * tl.sigmoid(z)).to(tl.bfloat16)
        elif act == 2:
            y = tl.maximum(y.to(tl.float32), 0.0).to(tl.bfloat16)
        if exact:
            tl.store(output_ptr + offsets, y)
        else:
            tl.store(output_ptr + offsets, y, mask=spatial[None, :] < size)


def launch_channel_rms(x: torch.Tensor, eps: float, act: int) -> torch.Tensor:
    """Launch one grid per batch item to keep intra-sample offsets in int32."""
    n, c, t, h, w = x.shape
    size = t * h * w
    block = min(128, 16384 // c)
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = (min(128, triton.cdiv(size, block)),)
    with torch.npu.device(x.device):
        for i in range(n):
            _channel_rms[grid](x[i], out[i], size, eps, c, block, act, size % block == 0)
    return out

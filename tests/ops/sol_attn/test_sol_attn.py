# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import math
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from mindiesd import sol_attn
from mindiesd.utils.get_platform import NPUDevice, get_npu_device
from tests.ops.device_support import init_test_device


@pytest.fixture(scope="module", name="device_and_platform")
def npu_device_and_platform():
    device = init_test_device()
    platform = get_npu_device()
    if platform not in (NPUDevice.A2, NPUDevice.A5):
        pytest.skip("Sol-Attn requires Ascend 910B or 950")
    return device, platform


def _reference(inputs, rows, scale, tau, sink_start, sink_tokens, platform):
    q, k, v = (x.transpose(1, 2).float() for x in inputs)
    tokens = q.size(-2)
    token_blocks = torch.arange(tokens) // 64
    lengths = torch.bincount(token_blocks)
    blocks = lengths.numel()
    sums = [F.pad(x, (0, 0, 0, blocks * 64 - tokens)).unflatten(-2, (blocks, 64)).sum(dim=-2) for x in (q, k, v)]
    q_mean, k_mean = (block_sum / lengths[:, None] for block_sum in sums[:2])
    if platform is NPUDevice.A2:
        q_mean, k_mean = q_mean.bfloat16().float(), k_mean.bfloat16().float()
    mean_key = k_mean.mean(dim=-2, keepdim=True)
    var_key = (k_mean.square().mean(dim=-2, keepdim=True) - mean_key.square()).clamp_min(0)
    scale_log2 = scale * math.log2(math.e)
    cutoff = (q_mean * mean_key).sum(dim=-1) * scale_log2
    cutoff += tau * ((q_mean.square() * var_key).sum(dim=-1) * scale_log2**2 + 1e-6).sqrt()
    exact = (q_mean @ k_mean.transpose(-1, -2)) * scale_log2 > cutoff.unsqueeze(-1)
    cols = torch.arange(blocks)
    exact |= (cols[:, None] - cols[None, :]).abs() <= 1
    if sink_tokens:
        exact[..., sink_start // 64 : (sink_start + sink_tokens + 63) // 64] = True
    first = rows // 128 * 2
    selected = exact[..., first, :] | exact[..., (first + 1).clamp_max(blocks - 1), :]
    exact_logits = (q[..., rows, :] @ k.transpose(-1, -2)) * scale
    approx_logits = (q[..., rows, :] @ k_mean.bfloat16().float().transpose(-1, -2)) * scale + lengths.log()
    logits = torch.cat(
        (
            exact_logits.masked_fill(~selected[..., token_blocks], -torch.inf),
            approx_logits.masked_fill(selected, -torch.inf),
        ),
        dim=-1,
    )
    value_mean = sums[2].bfloat16().float() / lengths[:, None]
    values = torch.cat((v, value_mean), dim=-2)
    return (logits.softmax(dim=-1) @ values).transpose(1, 2), logits.logsumexp(dim=-1) * math.log2(math.e)


@pytest.mark.parametrize(
    ("tokens", "tau", "sink_start", "sink_tokens"),
    [
        (1, 1.0, 0, 1),
        (145, -100.0, 0, 0),
        (4161, 2.5, 4050, 66),
        (3073, 100.0, 131, 41),
        (4097, 100.0, 131, 41),
    ],
    ids=["one-token", "all-exact", "mixed-with-tail", "tail-3073", "tail-4097"],
)
def test_sol_attn(device_and_platform, monkeypatch, tokens, tau, sink_start, sink_tokens):
    device, platform = device_and_platform
    ops = torch.ops.mindiesd
    launch = Mock(wraps=ops.sol_attn)
    monkeypatch.setattr(ops, "sol_attn", launch)
    generator = torch.Generator().manual_seed(27)
    inputs = tuple(torch.randn((2, tokens, 2, 128), generator=generator).bfloat16() for _ in range(3))
    rows = torch.arange(tokens) if tokens < 145 else torch.tensor([0, 63, 64, 127, 128, tokens // 2, tokens - 1])
    scale = 0.125
    expected, expected_lse = _reference(inputs, rows, scale, tau, sink_start, sink_tokens, platform)
    out, lse = sol_attn(
        *(x.to(device) for x in inputs),
        scale=scale,
        tau=tau,
        sink_start=sink_start,
        sink_tokens=sink_tokens,
        return_lse=True,
    )

    launch.assert_called_once()
    assert out.shape == inputs[0].shape and out.dtype == torch.bfloat16
    assert lse.shape == (2, 2, tokens) and lse.dtype == torch.float32
    actual = out.cpu()[:, rows].float()
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 6e-3
    torch.testing.assert_close(lse.cpu()[..., rows], expected_lse, atol=3e-3, rtol=0)

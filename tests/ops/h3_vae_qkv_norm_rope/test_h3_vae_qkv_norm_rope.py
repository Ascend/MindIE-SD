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

"""NPU accuracy and layout tests for the H3 VAE QKV norm/RoPE operator."""

import os

import pytest
import torch

from tests.ops.device_support import identify_device, init_test_device

HEADS = 32
HEAD_DIM = 64
ROTARY_DIM = 48
QKV_WIDTH = 3 * HEAD_DIM
EPS = 1e-5


@pytest.fixture(scope="module", name="device")
def device_fixture():
    if os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU":
        pytest.skip("h3_vae_qkv_norm_rope requires an NPU")
    selected = init_test_device()
    import mindiesd  # noqa: F401
    import torch_npu

    if identify_device(torch_npu.npu.get_soc_version()) == "A5":
        pytest.skip("h3_vae_qkv_norm_rope is registered on ascend910b/ascend910_93 only")
    return selected


@pytest.fixture(scope="module", name="registered_op")
def registered_op_fixture(device):
    return torch.ops.mindiesd.h3_vae_qkv_norm_rope.default


def _pair_index():
    index = torch.arange(ROTARY_DIM)
    index[: ROTARY_DIM // 2] += ROTARY_DIM // 2
    index[ROTARY_DIM // 2 :] -= ROTARY_DIM // 2
    return index


def _reference(x, cos_rows, sin_rows, eps):
    xf = x.float()
    variance = (xf * xf).mean(-1, keepdim=True)
    inverse = torch.ones_like(variance) / torch.sqrt(variance + eps)
    normalized = (xf * inverse).half()
    prefix = normalized[..., :ROTARY_DIM]
    partner = prefix[..., _pair_index()]
    signed_sin = sin_rows.clone()
    signed_sin[..., : ROTARY_DIM // 2] = -signed_sin[..., : ROTARY_DIM // 2]
    rotated = (prefix.float() * cos_rows[:, None, :] + partner.float() * signed_sin[:, None, :]).half()
    return torch.cat((rotated, normalized[..., ROTARY_DIM:]), dim=-1)


def _reference_all(qkv, cos, sin, eps=EPS):
    batch, seq = qkv.shape[:2]
    packed = qkv.reshape(batch * seq, HEADS, 3, HEAD_DIM)
    cos_rows = cos.reshape(-1, ROTARY_DIM).float()
    sin_rows = sin.reshape(-1, ROTARY_DIM).float()
    if cos.shape[0] == 1:
        cos_rows = cos_rows.expand(batch, seq, ROTARY_DIM).reshape(batch * seq, ROTARY_DIM)
    if sin.shape[0] == 1:
        sin_rows = sin_rows.expand(batch, seq, ROTARY_DIM).reshape(batch * seq, ROTARY_DIM)
    expected = []
    for branch in range(2):
        value = _reference(packed[:, :, branch, :], cos_rows, sin_rows, eps)
        expected.append(value.reshape(batch, seq, HEADS, HEAD_DIM))
    expected.append(packed[:, :, 2, :].reshape(batch, seq, HEADS, HEAD_DIM).contiguous())
    return tuple(expected)


def _make_inputs(batch, seq, rope_batch, seed):
    generator = torch.Generator().manual_seed(seed)
    qkv = torch.randn((batch, seq, HEADS, QKV_WIDTH), generator=generator).half()
    cos = torch.rand((rope_batch, seq, 1, ROTARY_DIM), generator=generator).half()
    sin = (torch.rand((rope_batch, seq, 1, ROTARY_DIM), generator=generator) - 0.5).half()
    return qkv, cos, sin


def _assert_bitwise(actual, expected, message):
    assert actual.shape == expected.shape, message
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), message


# Q/K keep FP32 through RMSNorm and RoPE and round once to FP16; the CPU reference
# sums in a different order than the vector unit, so allow one rounding step.
QK_ATOL = 2**-10
QK_RTOL = 2**-10
QK_REQUIRED_MATCHED_RATIO = 0.99
QK_MAX_ABS = 0.1


def _assert_qk(actual, expected, message):
    assert actual.shape == expected.shape, message
    a, g = actual.float(), expected.float()
    diff = (a - g).abs()
    matched = float((diff <= QK_ATOL + QK_RTOL * g.abs()).float().mean())
    assert matched >= QK_REQUIRED_MATCHED_RATIO, f"{message}: matched ratio {matched:.6f}"
    assert float(diff.max()) <= QK_MAX_ABS, f"{message}: max abs diff {float(diff.max()):.6f}"


@pytest.mark.parametrize("batch,seq", [(1, 1), (1, 2), (4, 1), (4, 1797)])
@pytest.mark.parametrize("rope_batch", ["shared", "per_batch"])
def test_accuracy_against_fp32_reference(device, registered_op, batch, seq, rope_batch):
    rope_batch = 1 if rope_batch == "shared" else batch
    qkv, cos, sin = _make_inputs(batch, seq, rope_batch, seed=20261202)
    expected_q, expected_k, expected_v = _reference_all(qkv, cos, sin)
    out = registered_op(qkv.to(device), cos.to(device), sin.to(device), EPS, True)
    assert out.shape == (3, batch, HEADS, seq, HEAD_DIM)
    assert out.dtype == torch.float16 and out.device == torch.device(device)
    logical = out.cpu().transpose(2, 3)
    _assert_qk(logical[0], expected_q, "Q")
    _assert_qk(logical[1], expected_k, "K")
    _assert_bitwise(logical[2], expected_v, "V")


@pytest.mark.parametrize("rope_batch", ["shared", "per_batch"])
def test_qk_only(device, registered_op, rope_batch):
    batch, seq = 4, 257
    rope_batch = 1 if rope_batch == "shared" else batch
    qkv, cos, sin = _make_inputs(batch, seq, rope_batch, seed=20261203)
    expected_q, expected_k, _ = _reference_all(qkv, cos, sin)
    out = registered_op(qkv.to(device), cos.to(device), sin.to(device), EPS, False)
    assert out.shape == (2, batch, HEADS, seq, HEAD_DIM)
    logical = out.cpu().transpose(2, 3)
    _assert_qk(logical[0], expected_q, "Q")
    _assert_qk(logical[1], expected_k, "K")


def test_bnsd_layout_mapping(device, registered_op):
    batch, seq = 2, 3
    qkv, cos, sin = _make_inputs(batch, seq, 1, seed=20261204)
    out = registered_op(qkv.to(device), cos.to(device), sin.to(device), EPS, True)
    assert out.is_contiguous()
    assert out.stride() == (batch * HEADS * seq * HEAD_DIM, HEADS * seq * HEAD_DIM, seq * HEAD_DIM, HEAD_DIM, 1)
    logical = out.transpose(2, 3)
    assert logical.shape == (3, batch, seq, HEADS, HEAD_DIM)
    for branch in range(3):
        bnsd = logical[branch].transpose(1, 2)
        assert bnsd.is_contiguous()
        assert bnsd.contiguous().data_ptr() == bnsd.data_ptr()


def test_repeatability(device, registered_op):
    qkv, cos, sin = _make_inputs(1, 1797, 1, seed=20261205)
    device_qkv, device_cos, device_sin = qkv.to(device), cos.to(device), sin.to(device)
    baseline = registered_op(device_qkv, device_cos, device_sin, EPS, True)
    for _ in range(1000):
        out = registered_op(device_qkv, device_cos, device_sin, EPS, True)
        assert torch.equal(out.view(torch.int16), baseline.view(torch.int16))
    assert torch.equal(device_qkv.cpu().view(torch.int16), qkv.view(torch.int16))


@pytest.mark.parametrize(
    "case",
    ["qkv_dtype", "qkv_shape", "qkv_noncontiguous", "cos_shape", "cos_dtype", "eps_zero", "eps_nan"],
)
def test_registered_op_rejects_invalid_inputs(device, registered_op, case):
    qkv, cos, sin = _make_inputs(1, 3, 1, seed=20261206)
    eps = EPS
    if case == "qkv_dtype":
        qkv = qkv.float()
    elif case == "qkv_shape":
        qkv = torch.zeros((1, 3, HEADS, HEAD_DIM), dtype=torch.float16)
    elif case == "qkv_noncontiguous":
        qkv = torch.zeros((1, 3, HEADS, QKV_WIDTH * 2), dtype=torch.float16, device=device)[..., ::2]
    elif case == "cos_shape":
        cos = torch.zeros((1, 3, 1, ROTARY_DIM // 2), dtype=torch.float16)
    elif case == "cos_dtype":
        cos = cos.float()
    elif case == "eps_zero":
        eps = 0.0
    elif case == "eps_nan":
        eps = float("nan")
    with pytest.raises(RuntimeError):
        registered_op(qkv.to(device), cos.to(device), sin.to(device), eps, True)


def test_dispatcher_contract(registered_op):
    schema = registered_op._schema
    assert [arg.name for arg in schema.arguments] == ["qkv", "cos", "sin", "eps", "copy_value"]
    assert [arg.default_value for arg in schema.arguments[3:]] == [EPS, True]
    assert len(schema.returns) == 1

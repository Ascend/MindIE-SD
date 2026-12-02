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

"""CPU contract tests for the H3 VAE QKV norm/RoPE operator."""

import pytest
import torch

from mindiesd.layers.h3_vae_qkv_norm_rope import (
    HEAD_DIM,
    HEADS,
    QKV_WIDTH,
    ROTARY_DIM,
    h3_vae_qkv_norm_rope,
    h3_vae_qkv_norm_rope_fake,
)
from mindiesd.utils import ParametersInvalid


def _inputs(batch, seq, rope_batch=1, dtype=torch.float16):
    qkv = torch.zeros((batch, seq, HEADS, QKV_WIDTH), dtype=dtype)
    cos = torch.zeros((rope_batch, seq, 1, ROTARY_DIM), dtype=dtype)
    sin = torch.zeros((rope_batch, seq, 1, ROTARY_DIM), dtype=dtype)
    return qkv, cos, sin


@pytest.mark.parametrize("batch,seq", [(1, 1), (4, 1), (4, 1797)])
@pytest.mark.parametrize("copy_value", [True, False])
def test_fake_output_contract(batch, seq, copy_value):
    qkv, cos, sin = _inputs(batch, seq, rope_batch=batch)
    out = h3_vae_qkv_norm_rope_fake(qkv, cos, sin, copy_value=copy_value)
    assert out.shape == ((3 if copy_value else 2), batch, HEADS, seq, HEAD_DIM)
    assert out.dtype == torch.float16 and out.device == qkv.device


def test_fake_meta_contract():
    qkv = torch.empty((2, 5, HEADS, QKV_WIDTH), dtype=torch.float16, device="meta")
    rope = torch.empty((1, 5, 1, ROTARY_DIM), dtype=torch.float16, device="meta")
    out = h3_vae_qkv_norm_rope_fake(qkv, rope, rope)
    assert out.shape == (3, 2, HEADS, 5, HEAD_DIM) and out.device.type == "meta"


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf")])
def test_rejects_invalid_eps(eps):
    qkv, cos, sin = _inputs(1, 3)
    with pytest.raises(ParametersInvalid, match="eps"):
        h3_vae_qkv_norm_rope_fake(qkv, cos, sin, eps=eps)


@pytest.mark.parametrize(
    "case",
    [
        "qkv_dtype",
        "qkv_bfloat16",
        "qkv_rank",
        "qkv_heads",
        "qkv_width",
        "qkv_noncontiguous",
        "qkv_empty",
        "cos_dtype",
        "cos_shape",
        "cos_batch",
        "cos_sequence",
        "copy_value",
    ],
)
def test_rejects_invalid_inputs(case):
    qkv, cos, sin = _inputs(2, 4)
    if case == "qkv_dtype":
        qkv = qkv.float()
    elif case == "qkv_bfloat16":
        qkv = qkv.bfloat16()
    elif case == "qkv_rank":
        qkv = qkv.reshape(2, 4, -1)
    elif case == "qkv_heads":
        qkv = torch.zeros((2, 4, HEADS // 2, QKV_WIDTH))
    elif case == "qkv_width":
        qkv = torch.zeros((2, 4, HEADS, HEAD_DIM))
    elif case == "qkv_noncontiguous":
        qkv = torch.zeros((2, 4, HEADS, QKV_WIDTH * 2))[..., ::2]
    elif case == "qkv_empty":
        qkv = torch.zeros((0, 4, HEADS, QKV_WIDTH))
    elif case == "cos_dtype":
        cos = cos.float()
    elif case == "cos_shape":
        cos = torch.zeros((1, 4, 1, ROTARY_DIM // 2))
    elif case == "cos_batch":
        cos = torch.zeros((3, 4, 1, ROTARY_DIM))
    elif case == "cos_sequence":
        cos = torch.zeros((1, 5, 1, ROTARY_DIM))
    kwargs = {"copy_value": 1} if case == "copy_value" else {}
    with pytest.raises(ParametersInvalid):
        h3_vae_qkv_norm_rope_fake(qkv, cos, sin, **kwargs)


def test_wrapper_requires_npu():
    qkv, cos, sin = _inputs(1, 3)
    with pytest.raises(ParametersInvalid, match="NPU"):
        h3_vae_qkv_norm_rope(qkv, cos, sin)

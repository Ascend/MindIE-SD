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

import os

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("dtype,delta", [(torch.float16, 2**-12), (torch.bfloat16, 2**-9)])
def test_residual_fusion_must_preserve_linear_rounding(dtype, delta):
    """Removing Linear's output rounding changes cancellation in the residual path."""
    accumulator = torch.tensor([1.0 + delta], dtype=torch.float32)
    residual = torch.tensor([-1.0], dtype=dtype)
    baseline = accumulator.to(dtype) + residual
    single_round = (accumulator + residual.float()).to(dtype)
    assert baseline.item() == 0.0
    assert single_round.item() == delta


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(8, 128), (2, 4, 128)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w8a8_linear_residual_matches_dequantized_integer_reference(dtype, shape, with_bias):
    """Exercise the real quantized Linear and its caller-owned residual on NPU."""
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    torch_npu = pytest.importorskip("torch_npu")
    from mindiesd.quantization.layer import W8A8QuantLinear

    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")

    class Weights(dict):
        def get_tensor(self, key):
            return self[key]

    generator = torch.Generator().manual_seed(251)
    weight_dict = {
        "linear.weight": torch.randint(-8, 9, (64, 128), generator=generator, dtype=torch.int8),
        "linear.weight_scale": torch.linspace(0.002, 0.02, 64),
    }
    if with_bias:
        weight_dict["linear.bias"] = torch.randn(64, generator=generator).to(dtype)
    weights = Weights(weight_dict)
    layer = W8A8QuantLinear(
        128, 64, bias=with_bias, weights=weights, prefix="linear", dtype=dtype, is_dynamic=True
    ).to("npu")
    x = torch.randn(shape, generator=generator).to(device="npu", dtype=dtype)
    residual = torch.randn((*shape[:-1], 64), generator=generator).to(device="npu", dtype=dtype)
    saved = residual.clone()
    quantized, token_scale = torch_npu.npu_dynamic_quant(x.reshape(-1, 128))
    accum = torch.from_numpy(
        quantized.detach().cpu().numpy().astype(np.int64)
        @ layer.weight.detach().cpu().numpy().astype(np.int64)
    )
    reference = accum.double() * token_scale.cpu().double().reshape(-1, 1)
    reference = reference * layer.weight_scale.cpu().double()
    if with_bias:
        reference = reference + layer.bias.cpu().double()
    reference = reference.to(dtype).reshape_as(residual.cpu()) + residual.cpu()
    actual = layer(x) + residual
    torch.npu.synchronize()
    assert actual.shape == residual.shape
    assert actual.dtype == dtype
    torch.testing.assert_close(residual.cpu(), saved.cpu(), rtol=0, atol=0)
    tolerance = 0.004 if dtype == torch.float16 else 0.03
    torch.testing.assert_close(actual.cpu(), reference, rtol=tolerance, atol=tolerance)

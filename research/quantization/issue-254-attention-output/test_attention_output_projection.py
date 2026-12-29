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
import statistics
import time

import pytest
import torch


class Weights(dict):
    def get_tensor(self, key):
        return self[key]


def make_projection(dtype):
    from mindiesd.quantization.layer import W8A8QuantLinear

    generator = torch.Generator().manual_seed(254)
    weights = Weights(
        {
            "out.weight": torch.randint(-8, 9, (64, 128), generator=generator, dtype=torch.int8),
            "out.weight_scale": torch.linspace(0.002, 0.02, 64),
            "out.bias": torch.randn(64, generator=generator).to(dtype),
        }
    )
    return W8A8QuantLinear(128, 64, weights=weights, prefix="out", dtype=dtype, is_dynamic=True).to("npu")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_output_projection_dequant_before_residual(dtype):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    generator = torch.Generator().manual_seed(254)
    layer = make_projection(dtype)
    x = torch.randn((2, 17, 128), generator=generator, dtype=dtype).to("npu")
    residual = torch.randn((2, 17, 64), generator=generator, dtype=dtype).to("npu")
    saved = residual.clone()
    output = layer(x)
    actual = output + residual
    quantized, token_scale = torch_npu.npu_dynamic_quant(x.reshape(-1, 128))
    integer = quantized.cpu().int() @ layer.weight.cpu().int()
    reference = integer.double() * token_scale.cpu().double().reshape(-1, 1)
    reference *= layer.weight_scale.cpu().double()
    reference += layer.bias.cpu().double()
    reference = reference.to(dtype).reshape_as(residual.cpu()) + residual.cpu()
    torch.npu.synchronize()
    tolerance = 0.004 if dtype == torch.float16 else 0.03
    torch.testing.assert_close(actual.cpu(), reference, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(residual.cpu(), saved.cpu(), atol=0, rtol=0)
    assert actual.shape == residual.shape and actual.dtype == dtype


def test_attention_output_projection_synchronized_timing():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    layer = make_projection(torch.bfloat16)
    x = torch.randn((2, 256, 128), device="npu", dtype=torch.bfloat16)
    residual = torch.randn((2, 256, 64), device="npu", dtype=torch.bfloat16)
    for _ in range(10):
        _ = layer(x) + residual
    torch.npu.synchronize()
    samples = []
    for _ in range(20):
        start = time.perf_counter_ns()
        _ = layer(x) + residual
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
    median_us = statistics.median(samples)
    print({"median_us": median_us, "samples": len(samples)})
    assert len(samples) == 20 and min(samples) > 0 and median_us > 0

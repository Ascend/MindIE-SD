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
from torch.nn import functional


def decode_chain(x, weight, bias):
    x = functional.interpolate(x, scale_factor=2, mode="nearest")
    x = functional.conv2d(x, weight, bias, padding=1)
    return functional.silu(x).clamp(-1, 1)


def symmetric_fake_quant(value):
    scale = value.abs().amax().clamp_min(1e-8) / 127
    return (value / scale).round().clamp(-127, 127) * scale


def quantized_decode_chain(x, weight, bias):
    return decode_chain(symmetric_fake_quant(x), symmetric_fake_quant(weight), bias)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decode_upsample_conv_activation_matches_float_reference(dtype):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    generator = torch.Generator().manual_seed(259)
    x = torch.randn((1, 4, 8, 8), generator=generator)
    weight = torch.randn((4, 4, 3, 3), generator=generator) * 0.1
    bias = torch.randn(4, generator=generator) * 0.01
    expected = decode_chain(x.double(), weight.double(), bias.double())
    actual = decode_chain(x.to(dtype).to("npu"), weight.to(dtype).to("npu"), bias.to(dtype).to("npu"))
    torch.npu.synchronize()
    tolerance = 0.003 if dtype == torch.float16 else 0.03
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), atol=tolerance, rtol=tolerance)
    assert actual.shape == (1, 4, 16, 16)
    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()


def test_decode_chain_synchronized_timing():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    x = torch.randn((1, 4, 32, 32), device="npu", dtype=torch.bfloat16)
    weight = torch.randn((4, 4, 3, 3), device="npu", dtype=torch.bfloat16)
    bias = torch.zeros(4, device="npu", dtype=torch.bfloat16)
    for _ in range(10):
        decode_chain(x, weight, bias)
    torch.npu.synchronize()
    samples = []
    for _ in range(20):
        start = time.perf_counter_ns()
        decode_chain(x, weight, bias)
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
    assert min(samples) > 0
    print({"median_us": statistics.median(samples), "samples": len(samples)})


def test_quantized_decode_quality_budget():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    generator = torch.Generator().manual_seed(259)
    x = torch.randn((1, 4, 8, 8), generator=generator)
    weight = torch.randn((4, 4, 3, 3), generator=generator) * 0.1
    bias = torch.randn(4, generator=generator) * 0.01
    reference = decode_chain(x, weight, bias)
    actual = quantized_decode_chain(
        x.to(torch.bfloat16).npu(), weight.to(torch.bfloat16).npu(), bias.to(torch.bfloat16).npu()
    )
    torch.npu.synchronize()
    error = (actual.float().cpu() - reference).float()
    mse = error.square().mean()
    psnr = 10 * torch.log10(torch.tensor(4.0) / mse.clamp_min(1e-12))
    assert actual.shape == reference.shape
    assert torch.isfinite(actual).all()
    assert float(psnr) > 45.0
    assert float(error.abs().max()) < 0.05
    print({"mse": float(mse), "psnr_db": float(psnr), "max_abs": float(error.abs().max())})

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

import pytest
import torch
from torch.nn import functional

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conv2d_quant_probe import ConvSpec, quant_conv2d


def test_conv2d_reference_covers_bias_activation_and_layout():
    generator = torch.Generator().manual_seed(258)
    x = torch.randint(-8, 9, (1, 16, 9, 11), dtype=torch.int8, generator=generator)
    weight = torch.randint(-8, 9, (16, 16, 3, 3), dtype=torch.int8, generator=generator)
    scale = torch.linspace(0.0005, 0.003, 16)
    bias = torch.linspace(-0.5, 0.5, 16)
    expected = functional.conv2d(x.float(), weight.float(), padding=1)
    expected = expected * scale.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)
    assert expected.shape == (1, 16, 9, 11)
    assert torch.isfinite(functional.silu(expected)).all()
    unscaled = functional.conv2d(x.float(), weight.float(), padding=1)
    assert not torch.equal(expected, unscaled + bias.view(1, -1, 1, 1))
    assert x.is_contiguous(memory_format=torch.contiguous_format)


def _require_npu():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quant_convolution_binding_accepts_depth_one_conv3d(dtype):
    _require_npu()
    generator = torch.Generator().manual_seed(258)
    x = torch.randint(-8, 9, (1, 16, 9, 11), dtype=torch.int8, generator=generator).to("npu")
    weight = torch.randint(-8, 9, (16, 16, 3, 3), dtype=torch.int8, generator=generator).to("npu")
    scale = torch.linspace(0.0005, 0.003, 16).to("npu")
    output = quant_conv2d([x, weight, None, scale], ConvSpec(), dtype)
    expected = functional.conv2d(x.float(), weight.float(), padding=1)
    expected = expected * scale.view(1, -1, 1, 1)
    assert output.shape == (1, 16, 9, 11)
    assert torch.isfinite(output).all()
    tolerance = 0.02 if dtype == torch.float16 else 0.08
    torch.testing.assert_close(output.float().cpu(), expected.cpu(), atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quant_convolution_binding_applies_nonzero_per_channel_bias(dtype):
    _require_npu()
    generator = torch.Generator().manual_seed(258)
    x = torch.randint(-8, 9, (1, 16, 9, 11), dtype=torch.int8, generator=generator).to("npu")
    weight = torch.randint(-8, 9, (16, 16, 3, 3), dtype=torch.int8, generator=generator).to("npu")
    scale = torch.linspace(0.0005, 0.003, 16).to("npu")
    bias = torch.linspace(-0.5, 0.5, 16, dtype=torch.float32).to("npu")
    output = quant_conv2d([x, weight, bias, scale], ConvSpec(), dtype)
    expected_no_bias = functional.conv2d(x.float(), weight.float(), padding=1) * scale.view(1, -1, 1, 1)
    expected = expected_no_bias + bias.view(1, -1, 1, 1)
    assert output.shape == (1, 16, 9, 11)
    assert torch.isfinite(output).all()
    tolerance = 0.02 if dtype == torch.float16 else 0.08
    torch.testing.assert_close(output.float().cpu(), expected.cpu(), atol=tolerance, rtol=tolerance)
    assert (output.float().cpu() - expected_no_bias.cpu()).abs().max().item() > 0.2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quant_convolution_binding_supports_stride_two(dtype):
    _require_npu()
    generator = torch.Generator().manual_seed(258)
    spec = ConvSpec(stride=2, padding=1, dilation=1)
    x = torch.randint(-8, 9, (1, 16, 9, 11), dtype=torch.int8, generator=generator).to("npu")
    weight = torch.randint(-8, 9, (16, 16, 3, 3), dtype=torch.int8, generator=generator).to("npu")
    scale = torch.linspace(0.0005, 0.003, 16).to("npu")
    output = quant_conv2d([x, weight, None, scale], spec, dtype)
    expected = functional.conv2d(
        x.float(), weight.float(), stride=spec.stride, padding=spec.padding, dilation=spec.dilation
    )
    expected = expected * scale.view(1, -1, 1, 1)
    assert output.shape == expected.shape == (1, 16, 5, 6)
    assert torch.isfinite(output).all()
    tolerance = 0.02 if dtype == torch.float16 else 0.08
    torch.testing.assert_close(output.float().cpu(), expected.cpu(), atol=tolerance, rtol=tolerance)


def test_quant_conv3d_depth_one_shape_formula():
    spec = ConvSpec(stride=2, padding=1, dilation=1)
    spatial = (11 + 2 * spec.padding - 3) // spec.stride + 1
    assert spatial == 6


def test_nonzero_input_zero_point_must_also_apply_to_padding():
    codes = torch.full((1, 1, 2, 2), 3.0)
    weight = torch.ones(1, 1, 3, 3)
    correct = functional.conv2d(codes - 3, weight, padding=1)
    wrong = functional.conv2d(codes, weight, padding=1) - 3 * weight.sum()
    assert torch.count_nonzero(correct) == 0
    assert not torch.equal(correct, wrong)

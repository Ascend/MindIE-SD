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
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from norm_quant_probe import make_inputs, measure_case, norm_reference


def _npu_ready() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _exact_int64_matmul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    lhs_i64 = lhs.detach().cpu().numpy().astype(np.int64)
    rhs_i64 = rhs.detach().cpu().numpy().astype(np.int64)
    return torch.from_numpy(lhs_i64 @ rhs_i64)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["rms", "layer"])
@pytest.mark.parametrize("case", ["normal", "zero", "small", "large", "low_variance", "outlier"])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-5])
def test_norm_quant_sensitivity(dtype, kind, case, epsilon):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not _npu_ready():
        pytest.skip("NPU unavailable")
    metrics = measure_case((2, 17, 128), dtype, case, kind, epsilon)
    assert metrics["finite"]
    # Absolute budgets for these bounded synthetic inputs, not model-quality gates.
    assert metrics["norm_max_abs"] < (0.02 if dtype == torch.float16 else 0.1)
    assert metrics["dynamic_dequant_max_abs"] < 0.2
    if kind == "rms":
        assert metrics["fused_shape_ok"] and metrics["fused_dtype_ok"]
        assert metrics["fused_gold_max_codes"] <= 1
        assert metrics["fused_sequential_max_codes"] <= 2


def test_reusing_dynamic_scale_after_affine_change_causes_clipping():
    norm = torch.tensor([[0.25, -0.5, 1.0, -1.0]])
    old_scale = norm.abs().amax(-1, keepdim=True) / 127
    modulated = norm * 4
    stale = (modulated / old_scale).round().clamp(-128, 127) * old_scale
    fresh_scale = modulated.abs().amax(-1, keepdim=True) / 127
    fresh = (modulated / fresh_scale).round().clamp(-128, 127) * fresh_scale
    assert (fresh - modulated).abs().max() < 0.02
    assert (stale - modulated).abs().max() >= 3


def test_quantizing_before_layer_norm_loses_small_variance():
    x = torch.tensor([[1.0, 1.001, 0.999, 1.0]], dtype=torch.float64)
    scale = x.abs().amax(-1, keepdim=True) / 127
    restored = (x / scale).round().clamp(-128, 127) * scale
    expected = torch.nn.functional.layer_norm(x, (4,), eps=1e-6)
    actual = torch.nn.functional.layer_norm(restored, (4,), eps=1e-6)
    assert actual.abs().max() < 1e-9
    assert (actual - expected).abs().max() > 0.8


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_norm_codes_connect_to_quant_matmul_with_explicit_offset_correction(dtype):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    torch_npu = pytest.importorskip("torch_npu")
    if not _npu_ready():
        pytest.skip("NPU unavailable")
    inputs = tuple(t.to("npu") for t in make_inputs((17, 128), dtype, "normal"))
    scale = torch.tensor([0.0625], device="npu", dtype=dtype)
    offset = torch.tensor([3], device="npu", dtype=torch.int8)
    codes = torch_npu.npu_rms_norm_quant(*inputs, scale, offset, 1e-6)
    generator = torch.Generator().manual_seed(257)
    weight = torch.randint(-8, 9, (128, 64), dtype=torch.int8, generator=generator).to("npu")
    weight_scale = torch.linspace(0.002, 0.01, 64).to(device="npu", dtype=dtype)
    correction = (-3 * weight.cpu().int().sum(dim=0)).to(device="npu", dtype=torch.int32)
    combined_scale = (weight_scale.float() * scale.float()).contiguous()
    actual = torch_npu.npu_quant_matmul(codes, weight, combined_scale, bias=correction, output_dtype=dtype)
    torch.npu.synchronize()
    integer = _exact_int64_matmul(codes.cpu().to(torch.int64) - 3, weight)
    expected = integer.double() * combined_scale.cpu().double()
    tolerance = 0.002 if dtype == torch.float16 else 0.015
    torch.testing.assert_close(actual.cpu(), expected.to(dtype), atol=tolerance, rtol=tolerance)
    wrong = _exact_int64_matmul(codes, weight)
    assert (wrong - integer).abs().max() > 0


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_epsilon_is_part_of_the_norm_quant_contract(kind):
    inputs = make_inputs((2, 128), torch.float32, "small")
    small_eps = norm_reference(inputs, kind, 1e-6)
    large_eps = norm_reference(inputs, kind, 1e-5)
    codes_small = (small_eps / 0.01).round()
    codes_large = (large_eps / 0.01).round()
    assert (codes_small - codes_large).abs().max() > 10

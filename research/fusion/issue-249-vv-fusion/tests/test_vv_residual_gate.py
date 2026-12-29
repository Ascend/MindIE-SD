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

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from residual_gate import fused_residual_gate, reference_residual_gate


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 31, 65), (1, 0, 8)])
def test_contract(dtype, shape):
    residual = torch.randn(shape, dtype=dtype)
    branch = torch.randn_like(residual)
    gate = torch.randn(shape[0], 1, shape[-1], dtype=dtype)
    result = fused_residual_gate(residual, branch, gate)
    assert result.shape == residual.shape
    assert result.dtype == dtype
    assert result.device == residual.device
    assert result.is_contiguous()
    assert result.data_ptr() != residual.data_ptr() or result.numel() == 0
    assert torch.equal(result, fused_residual_gate(residual, branch, gate))


def test_float32_exact_fixture():
    residual = torch.ones(2, 3, 4)
    branch = torch.full_like(residual, 2)
    gate = torch.full((2, 1, 4), 3.0)
    assert torch.equal(fused_residual_gate(residual, branch, gate), torch.full_like(residual, 7))


def test_low_precision_rounding_counterexample():
    residual = torch.tensor([[[-1.0]]], dtype=torch.bfloat16)
    branch = torch.tensor([[[1.015625]]], dtype=torch.bfloat16)
    gate = torch.tensor([[[1.0078125]]], dtype=torch.bfloat16)
    reference = reference_residual_gate(residual, branch, gate)
    fused = fused_residual_gate(residual, branch, gate)
    assert reference.item() == 0.0234375
    assert fused.item() == 0.0235595703125
    assert not torch.equal(reference, fused)


@pytest.mark.parametrize("invalid", ["rank", "branch", "gate", "dtype"])
def test_invalid_inputs(invalid):
    residual = torch.randn(2, 3, 4)
    branch = torch.randn_like(residual)
    gate = torch.randn(2, 1, 4)
    if invalid == "rank":
        residual = residual[0]
    elif invalid == "branch":
        branch = branch[:, :2]
    elif invalid == "gate":
        gate = torch.randn(2, 2, 4)
    else:
        gate = gate.to(torch.float16)
    with pytest.raises(ValueError):
        fused_residual_gate(residual, branch, gate)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_wan_fp32_compute_contract(dtype):
    from residual_gate import wan_residual_gate

    residual = torch.full((2, 31, 65), -1.0, dtype=dtype)
    branch = torch.full_like(residual, 1.015625)
    gate = torch.full((2, 1, 65), 1.0078125, dtype=torch.float32)
    expected = (residual.float() + branch.float() * gate).to(dtype)
    actual = wan_residual_gate(residual, branch, gate)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("function_name", ["reference_wan_residual_gate", "wan_residual_gate"])
@pytest.mark.parametrize("invalid", ["int64", "float64", "branch", "gate-fp16", "gate-bf16", "gate-fp64"])
def test_wan_invalid_dtypes(function_name, invalid):
    import residual_gate

    residual = torch.ones(2, 3, 4)
    branch = torch.ones_like(residual)
    gate = torch.ones(2, 1, 4)
    if invalid in ("int64", "float64"):
        residual = residual.to(getattr(torch, invalid))
        branch = branch.to(residual.dtype)
    elif invalid == "branch":
        branch = branch.to(torch.float16)
    else:
        gate = gate.to({"gate-fp16": torch.float16, "gate-bf16": torch.bfloat16, "gate-fp64": torch.float64}[invalid])
    with pytest.raises(ValueError):
        getattr(residual_gate, function_name)(residual, branch, gate)


def test_wan_view_inputs():
    from residual_gate import reference_wan_residual_gate, wan_residual_gate

    residual = torch.arange(48, dtype=torch.bfloat16).reshape(2, 3, 8)[:, :, ::2]
    branch = torch.ones_like(residual)
    gate = torch.ones(2, 1, 8)[:, :, ::2]
    result = wan_residual_gate(residual, branch, gate)
    assert torch.equal(result, reference_wan_residual_gate(residual, branch, gate))
    assert result.is_contiguous()
    assert result.data_ptr() != residual.data_ptr()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gate_shape", [(), (4,), (1, 4), (2, 1, 4), (1, 3, 4), (2, 3, 4), (2, 3, 1)])
@pytest.mark.parametrize(
    "function_name",
    ["reference_residual_gate", "fused_residual_gate", "reference_wan_residual_gate", "wan_residual_gate"],
)
def test_gate_broadcast_preserves_output_contract(dtype, gate_shape, function_name):
    import residual_gate

    residual = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).to(dtype)
    branch = torch.full((2, 3, 4), 2.0, dtype=dtype)
    gate_dtype = torch.float32 if "wan" in function_name else dtype
    gate_numel = 1
    for dim in gate_shape:
        gate_numel *= dim
    gate = (torch.arange(1, gate_numel + 1, dtype=torch.float32) * 0.5).reshape(gate_shape).to(gate_dtype)
    result = getattr(residual_gate, function_name)(residual, branch, gate)
    assert result.shape == residual.shape
    assert result.dtype == dtype
    assert result.device == residual.device
    assert result.is_contiguous()
    assert result.data_ptr() != residual.data_ptr()
    broadcast_gate = torch.broadcast_to(gate, residual.shape)
    expected = (residual.float() + branch.float() * broadcast_gate.float()).to(dtype)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("gate_shape", [(2, 2, 4), (1, 2, 3, 4), (3, 3, 4)])
@pytest.mark.parametrize(
    "function_name",
    ["reference_residual_gate", "fused_residual_gate", "reference_wan_residual_gate", "wan_residual_gate"],
)
def test_gate_invalid_broadcast_rejected(gate_shape, function_name):
    import residual_gate

    residual = torch.ones(2, 3, 4)
    with pytest.raises(ValueError, match="gate"):
        getattr(residual_gate, function_name)(residual, residual, torch.ones(gate_shape))

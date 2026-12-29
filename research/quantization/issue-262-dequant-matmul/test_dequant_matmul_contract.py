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


@pytest.fixture
def torch_npu_backend():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    module = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    return module


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["tensor", "channel", "group"])
@pytest.mark.parametrize("with_offset", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_weight_dequant_matmul_contract(torch_npu_backend, dtype, mode, with_offset, transposed):
    """Compare W8A16 NPU output with materialized CPU dequantization."""
    rows, inner, columns = 3, 128, 64
    generator = torch.Generator().manual_seed(262)
    x = (torch.randn(rows, inner, generator=generator) / 8).to(dtype)
    weight = torch.randint(-127, 128, (columns, inner), generator=generator, dtype=torch.int8)
    group_size = 64 if mode == "group" else 0
    scale_shape = {"tensor": (1,), "channel": (columns,), "group": (inner // 64, columns)}[mode]
    scale = (
        torch.linspace(0.002, 0.02, torch.Size(scale_shape).numel()).reshape(scale_shape).to(dtype)
    )
    offset = (
        torch.randint(-4, 5, scale.shape, generator=generator).to(dtype) if with_offset else None
    )
    bias = torch.randn(columns, generator=generator).to(
        torch.float32 if dtype == torch.bfloat16 else dtype
    )
    expanded_scale = scale.repeat_interleave(group_size, dim=0) if group_size else scale
    expanded_offset = offset
    if offset is not None and group_size:
        expanded_offset = offset.repeat_interleave(group_size, dim=0)
    dequantized = weight.T.to(dtype)
    if expanded_offset is not None:
        dequantized = dequantized + expanded_offset
    reference = (x.double() @ (dequantized * expanded_scale).double() + bias.double()).to(dtype)
    device_weight = weight.npu().T if transposed else weight.T.contiguous().npu()
    device_scale = scale.T.contiguous().npu().T if transposed and group_size else scale.npu()
    device_offset = None if offset is None else offset.npu()
    if transposed and group_size and offset is not None:
        device_offset = offset.T.contiguous().npu().T
    actual = torch_npu_backend.npu_weight_quant_batchmatmul(
        x.npu(),
        device_weight,
        device_scale,
        antiquant_offset=device_offset,
        bias=bias.npu(),
        antiquant_group_size=group_size,
    )
    torch.npu.synchronize()
    assert actual.shape == (rows, columns)
    assert actual.dtype == dtype
    tolerance = 0.002 if dtype == torch.float16 else 0.02
    torch.testing.assert_close(actual.cpu(), reference, rtol=tolerance, atol=tolerance)

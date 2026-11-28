#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Native Ascend 950 indexed RMSNorm accuracy, layout, and metadata checks."""

import os

import pytest
import torch

from tests.ops.device_support import init_test_device, require_support
from tests.ops.layers.index_modulation.index_modulation_accuracy_common import (
    EPS,
    check_output_contract,
    compare,
    golden,
    log_inputs,
    make_inputs,
)


@pytest.fixture(name="device", scope="module")
def fixture_device():
    if os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU":
        pytest.skip("Native kernel requires an Ascend 950 NPU")
    selected = init_test_device()
    require_support("eagle_rms_norm_indexed_scale_shift")
    import mindiesd  # noqa: F401

    return selected


@pytest.mark.parametrize("distribution", ["normal", "uniform"])
@pytest.mark.parametrize("rows,hidden,index_dtype", [(513, 65, torch.int32), (2, 8192, torch.int64)])
def test_native_accuracy(device, rows, hidden, index_dtype, distribution):
    inputs = make_inputs(rows, hidden, 3, torch.bfloat16, device, distribution, index_dtype=index_dtype)
    log_inputs(*inputs, eps=EPS)
    expected = golden(*(value.cpu() for value in inputs))
    native = torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift
    first = native(*inputs, EPS)
    check_output_contract(first, inputs)
    compare(first.cpu(), expected)
    assert torch.equal(first.view(torch.int16), native(*inputs, EPS).view(torch.int16))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("distribution", ["normal", "uniform"])
def test_native_invalid_indices_are_isolated(device, index_dtype, distribution):
    groups = 3
    # Reuse and replace each slot, including reuse after an invalid row in the same slot.
    pattern = [0, 1, 0, 1, -1, groups, 0, 1, 2, 0, 2, 2]
    indices = torch.tensor(pattern * 103, dtype=index_dtype)
    x, weight, shift, scale, _ = make_inputs(
        indices.numel(), 65, groups, torch.bfloat16, "cpu", distribution, index_dtype=index_dtype
    )
    valid = (indices >= 0) & (indices < groups)
    expected = golden(x[valid], weight, shift, scale, indices[valid])
    inputs = tuple(value.to(device) for value in (x, weight, shift, scale, indices))
    log_inputs(*inputs, eps=EPS)
    native = torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift
    output = native(*inputs, EPS)
    check_output_contract(output, inputs)
    actual = output.cpu()
    assert torch.isnan(actual[~valid]).all(), "Every element of each invalid row must be NaN"
    compare(actual[valid], expected)

    # Give each valid row its own identical table entry to force a fresh load for the bitwise reference.
    table_rows = indices.clamp(0, groups - 1).long()
    unique_indices = torch.arange(indices.numel(), dtype=index_dtype).masked_fill(~valid, -1)
    reference = native(
        inputs[0], inputs[1], shift[table_rows].to(device), scale[table_rows].to(device), unique_indices.to(device), EPS
    )
    assert torch.equal(actual.view(torch.int16), reference.cpu().view(torch.int16))


@pytest.mark.parametrize("row_stride", [0, 37, 72], ids=["broadcast", "overlap", "row-gap"])
def test_native_x_row_stride(device, row_stride):
    rows, hidden, offset = 513, 65, 3
    _, weight, shift, scale, indices = make_inputs(rows, hidden, 3, torch.bfloat16, device, "uniform")
    backing = torch.randn(offset + (rows - 1) * row_stride + hidden, dtype=torch.bfloat16).to(device)
    x = backing.as_strided((rows, hidden), (row_stride, 1), offset)
    native = torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift
    actual = native(x, weight, shift, scale, indices, EPS)
    expected = native(x.contiguous(), weight, shift, scale, indices, EPS)
    check_output_contract(actual, (x, weight, shift, scale, indices))
    assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))


@pytest.mark.parametrize("rows,hidden", [(0, 8193), (1, 0)])
def test_native_rejects_invalid_width(device, rows, hidden):
    inputs = make_inputs(rows, hidden, 1, torch.bfloat16, device, "uniform")
    with pytest.raises(RuntimeError, match="hidden_size"):
        torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift(*inputs, EPS)


def test_native_meta(device):
    inputs = make_inputs(2, 17, 3, torch.bfloat16, "meta", "uniform")
    output = torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift(*inputs, EPS)
    check_output_contract(output, inputs)

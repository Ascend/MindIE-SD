#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os

import pytest
import torch

from tests.ops.device_support import init_test_device, require_support
from tests.ops.eagle_indexed_gate_norm_modulate.accuracy_cases import (
    ACCURACY_CASES,
    DEFAULT_OUTPUT_CASES,
    DEFAULT_EPS_CASES,
)

from tests.ops.eagle_indexed_gate_norm_modulate.eagle_indexed_gate_norm_modulate_accuracy_common import (
    call_dut,
    compare,
    golden,
    make_inputs,
)


@pytest.fixture(name="device", scope="module")
def npu_device():
    if os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU":
        pytest.skip("eagle_indexed_gate_norm_modulate requires an NPU")
    selected = init_test_device()
    import mindiesd  # noqa: F401

    return selected


@pytest.fixture(name="supported_soc", scope="module")
def supported_soc_fixture(device):
    require_support("eagle_indexed_gate_norm_modulate", kind="positive")


@pytest.mark.parametrize("distribution,input_dtype,output_dtype,rows,hidden,index_dtype,strided", ACCURACY_CASES)
@pytest.mark.usefixtures("supported_soc")
def test_accuracy(device, distribution, input_dtype, output_dtype, rows, hidden, index_dtype, strided):
    inputs = make_inputs(rows, hidden, input_dtype, device, distribution, index_dtype=index_dtype, strided=strided)
    print("golden=CPU FP32 arithmetic with BF16 RMSNorm input and FP32 weighted output; metrics=CPU FP64")
    expected = golden(tuple(x.cpu() for x in inputs), output_dtype)
    actual = call_dut(inputs, output_dtype)
    compare(tuple(x.cpu() for x in actual), expected)


@pytest.mark.parametrize(
    "hidden,input_dtype,output_dtype,index_dtype",
    [
        (64, torch.float16, torch.bfloat16, torch.int32),
        (129, torch.bfloat16, torch.float16, torch.int64),
        (257, torch.float16, torch.float16, torch.int64),
        (7167, torch.bfloat16, torch.bfloat16, torch.int32),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_interleaved_invalid_and_repeated_indices(device, hidden, input_dtype, output_dtype, index_dtype):
    rows, indexed_rows = 257, 5
    inputs = make_inputs(
        rows, hidden, input_dtype, device, "uniform", index_dtype=index_dtype, indexed_rows=indexed_rows
    )
    # Truncating the oversized int64 index to 32 bits would select valid row 2.
    oversized = (1 << 32) + 2 if index_dtype == torch.int64 else torch.iinfo(torch.int32).max
    pattern = (4, 4, -1, 0, 3, indexed_rows, 1, 0, oversized, 2)
    indices = torch.tensor([pattern[row % len(pattern)] for row in range(rows)], dtype=index_dtype)
    inputs[-1].copy_(indices)
    valid = (indices >= 0) & (indices < indexed_rows)
    residual, gate, branch, weight, shift, scale, _ = (x.cpu() for x in inputs)
    expected = golden((residual[valid], gate, branch[valid], weight, shift, scale, indices[valid]), output_dtype)
    actual = tuple(value.cpu() for value in call_dut(inputs, output_dtype))
    for value in actual:
        assert torch.isnan(value[~valid]).all(), "Both outputs must be NaN on each invalid row"
    compare(tuple(value[valid] for value in actual), expected)


@pytest.mark.parametrize("distribution,dtype,eps", DEFAULT_OUTPUT_CASES)
@pytest.mark.usefixtures("supported_soc")
def test_default_output_dtype(device, distribution, dtype, eps):
    inputs = make_inputs(3, 129, dtype, device, distribution)
    print("golden=CPU FP32 arithmetic with BF16 RMSNorm input and FP32 weighted output; metrics=CPU FP64")
    expected = golden(tuple(x.cpu() for x in inputs), dtype, eps)
    actual = call_dut(inputs, None, eps)
    compare(tuple(x.cpu() for x in actual), expected)


@pytest.mark.parametrize("dtype,distribution,explicit_bias", DEFAULT_EPS_CASES)
@pytest.mark.usefixtures("supported_soc")
def test_default_eps(device, dtype, distribution, explicit_bias):
    inputs = make_inputs(3, 129, dtype, device, distribution)
    expected = golden(tuple(x.cpu() for x in inputs), dtype, 1e-6)
    residual, gate, branch, weight, shift, scale, indices = inputs
    kwargs = {"bias": None} if explicit_bias else {}
    actual = torch.ops.mindiesd.eagle_indexed_gate_norm_modulate(
        residual, gate, branch, shift, scale, indices, weight=weight, **kwargs
    )
    assert len(actual) == 2
    for value in actual:
        assert value.shape == residual.shape and value.dtype == dtype and value.is_contiguous()
    compare(tuple(x.cpu() for x in actual), expected)


@pytest.mark.parametrize("invalid", ["omitted_weight", "none_weight", "norm_type", "bias"])
def test_norm_contract(device, invalid):
    residual, gate, branch, weight, shift, scale, indices = make_inputs(3, 129, torch.float16, device, "uniform")
    kwargs = {} if invalid == "omitted_weight" else {"weight": weight}
    if invalid == "none_weight":
        kwargs["weight"] = None
    elif invalid == "norm_type":
        kwargs["norm_type"] = 1
    elif invalid == "bias":
        kwargs["bias"] = torch.zeros_like(weight)
    message = "only norm_type=0" if invalid == "norm_type" else "weight is required"
    if invalid == "bias":
        message = "bias must be None"
    with pytest.raises((RuntimeError, ValueError), match=message):
        torch.ops.mindiesd.eagle_indexed_gate_norm_modulate(residual, gate, branch, shift, scale, indices, **kwargs)


@pytest.mark.parametrize("invalid", ["hidden", "eps", "dtype", "shape", "indices"])
def test_invalid_contract(device, invalid):
    inputs = list(make_inputs(3, 129, torch.float16, device, "uniform"))
    eps, output_dtype = 1e-6, torch.float16
    if invalid == "hidden":
        inputs = list(make_inputs(3, 7169, torch.float16, device, "uniform"))
    elif invalid == "eps":
        eps = 0.0
    elif invalid == "dtype":
        output_dtype = torch.float32
    elif invalid == "shape":
        inputs[2] = inputs[2][:2]
    else:
        inputs[-1] = inputs[-1].to(torch.float32)
    with pytest.raises((RuntimeError, ValueError)):
        call_dut(tuple(inputs), output_dtype, eps)


@pytest.mark.usefixtures("supported_soc")
@pytest.mark.parametrize(
    "hidden,input_dtype,output_dtype",
    [
        (2, torch.float16, torch.float16),
        (5376, torch.bfloat16, torch.float16),
        (7168, torch.float16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("norm_in_fp32", [False, True])
@pytest.mark.parametrize("norm_out_fp32", [False, True])
def test_norm_precision_boundaries(device, hidden, input_dtype, output_dtype, norm_in_fp32, norm_out_fp32):
    from mindiesd import indexed_gate_rms_norm_scale_shift

    x = torch.ones((1, hidden), dtype=input_dtype, device=device)
    gate = torch.zeros_like(x)
    gate[:, ::2] = 1 / 32
    branch = torch.full_like(x, 3 / 32)
    indices = torch.zeros(1, dtype=torch.int64, device=device)
    # u alternates between 1+3/1024 and 1. BF16 rounds both to 1, FP16 distinguishes them.
    updated, modulated = indexed_gate_rms_norm_scale_shift(
        x,
        gate,
        branch,
        x[0],
        -x,
        torch.zeros_like(x),
        indices,
        1e-6,
        output_dtype=output_dtype,
        norm_in_fp32=norm_in_fp32,
        norm_out_fp32=norm_out_fp32,
    )
    expected = torch.tensor([1 + 3 / 1024 if norm_in_fp32 else 1.0, 1.0], dtype=torch.float64)
    normalized = expected * torch.rsqrt(expected.square().mean() + 1e-6)
    if not norm_out_fp32:
        normalized = normalized.to(torch.bfloat16).double()
    expected_modulated = normalized - 1.0
    torch.testing.assert_close(updated.cpu(), expected.to(output_dtype).repeat(1, hidden // 2), rtol=0, atol=0)
    # Allow a few FP32 ulps for rsqrt vs sqrt/div cancellation near zero.
    torch.testing.assert_close(
        modulated.cpu(),
        expected_modulated.to(output_dtype).repeat(1, hidden // 2),
        rtol=0.01,
        atol=3e-7,
    )


@pytest.mark.usefixtures("supported_soc")
@pytest.mark.parametrize(
    "options,constant,pair",
    [
        ({}, 1.2265625, (1.3125, 1.1484375)),
        ({"norm_out_fp32": True}, 1.2265625, (1.3125, 1.1484375)),
        ({"norm_out_fp32": False}, 1.234375, (1.3046875, 1.1484375)),
    ],
)
def test_weighted_rmsnorm_rounding_before_affine(device, options, constant, pair):
    from mindiesd import indexed_gate_rms_norm_scale_shift

    x = torch.ones((2, 5376), dtype=torch.bfloat16, device=device)
    x[1, 1::2] = 0.875
    shift = x.new_zeros((1, 5376))
    updated, modulated = indexed_gate_rms_norm_scale_shift(
        x,
        shift,
        x,
        torch.full_like(x[0], 1.125),
        shift,
        torch.full_like(shift, 0.09375),
        x.new_zeros((2,), dtype=torch.int64),
        1e-6,
        **options,
    )
    assert torch.equal(updated, x)
    # Row 0 straddles an affine rounding boundary. In row 1 rounding before weight
    # instead of after weight would give 1.140625 in the odd columns.
    assert torch.equal(modulated[0], torch.full_like(x[0], constant))
    assert torch.equal(modulated[1], x.new_tensor(pair).repeat(x.shape[-1] // 2))


@pytest.mark.usefixtures("supported_soc")
@pytest.mark.parametrize(
    "layout,hidden,indexed_rows,input_dtype,output_dtype,norm_in_fp32,norm_out_fp32",
    [
        ("same", 5376, 3, torch.bfloat16, torch.bfloat16, False, False),
        ("cross", 7167, 5, torch.float16, torch.bfloat16, False, True),
        ("same", 129, 1, torch.bfloat16, torch.float16, True, False),
        ("custom", 6657, 3, torch.float16, torch.float16, True, True),
    ],
)
def test_packed_tables(device, layout, hidden, indexed_rows, input_dtype, output_dtype, norm_in_fp32, norm_out_fp32):
    from mindiesd import indexed_gate_rms_norm_scale_shift_packed

    x, _, branch, weight, _, _, ids = make_inputs(7, hidden, input_dtype, device, "uniform", indexed_rows=indexed_rows)
    width = 6 * hidden
    current = x.new_empty((indexed_rows, width)).uniform_(-2, 2)
    previous = None
    options = {}
    gate_start, shift_start, scale_start = 2 * hidden, 3 * hidden, 4 * hidden
    if layout == "cross":
        previous = torch.empty_like(current).uniform_(-2, 2)
        gate_start, shift_start, scale_start = 5 * hidden, 0, hidden
    elif layout == "custom":
        # Two independent padded parents, a nonzero storage offset, and nonunit column stride.
        current = x.new_empty((indexed_rows, 2 * hidden + 15)).uniform_(-2, 2)[:, 3:-2]
        previous = x.new_empty((indexed_rows, 2 * (hidden + 7))).uniform_(-2, 2)[:, 1::2]
        gate_start, shift_start, scale_start = 7, hidden + 10, 1
        options["column_starts"] = (gate_start, shift_start, scale_start)
    gate_parent = current if previous is None else previous
    gate = gate_parent.narrow(1, gate_start, hidden)
    shift = current.narrow(1, shift_start, hidden)
    scale = current.narrow(1, scale_start, hidden)
    # The compact operator runs identical arithmetic on independently materialized slices.
    inputs = (x, gate.contiguous(), branch, weight, shift.contiguous(), scale.contiguous(), ids)
    precision = {"norm_in_fp32": norm_in_fp32, "norm_out_fp32": norm_out_fp32}
    expected = call_dut(inputs, output_dtype, log=False, **precision)
    actual = indexed_gate_rms_norm_scale_shift_packed(
        x,
        current,
        branch,
        weight,
        ids,
        previous_adaln=previous,
        output_dtype=output_dtype,
        **precision,
        **options,
    )
    for output, reference in zip(actual, expected):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
    compare(
        actual,
        golden(tuple(v.cpu() for v in inputs), output_dtype, **precision),
    )

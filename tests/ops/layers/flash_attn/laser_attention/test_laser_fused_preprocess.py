#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from unittest.mock import patch

import pytest
import torch
import torch_npu

from mindiesd import attention_forward
from mindiesd.layers import _custom_ops as ops
from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
from tests.ops.device_support import init_test_device, require_support


@pytest.fixture(scope="module", name="device")
def _npu_device():
    require_support("la_preprocess")
    return init_test_device()


def _assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
    if actual.dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))


@pytest.mark.parametrize(
    "batch,heads,q_len,kv_len",
    [
        (1, 2, 256, 256),
        (1, 7, 257, 129),
        (2, 14, 513, 257),
        (1, 14, 37760, 37724),
    ],
)
def test_fused_inputs_are_bitwise_equal_to_legacy(device, batch, heads, q_len, kv_len):
    torch.manual_seed(1101)
    shapes = [(batch, length, heads, 128) for length in (q_len, kv_len, kv_len)]
    inputs = [torch.randn(shape, device=device, dtype=torch.float16) for shape in shapes]
    for tensor in inputs:
        tensor[0, 0, 0, 0] = -0.0
        tensor[0, 0, 0, 1] = 0.0
    reference = AscendLaserAttention.la_preprocess_input(*(tensor.transpose(1, 2) for tensor in inputs))
    first = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    second = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    assert first is not None and second is not None
    for expected, actual, repeated in zip(reference, first, second):
        _assert_bit_equal(actual, expected)
        _assert_bit_equal(actual, repeated)


@pytest.mark.parametrize(
    "dtype,heads,width,q_len,kv_len,offsets",
    [
        (torch.bfloat16, 20, 256, 2048, 4131, (18, 0, 0)),
        (torch.float16, 7, 128, 257, 129, (1, 2, 3)),
    ],
)
def test_fused_preprocess_reads_token_aligned_views(device, dtype, heads, width, q_len, kv_len, offsets):
    if dtype == torch.bfloat16 and not AscendLaserAttention._supports_native_explicit_dtypes():
        pytest.skip("Installed native la_preprocess does not support explicit BF16 output dtypes")

    def token_view(length, offset):
        base = torch.randn((1, offset + length, heads, width), device=device, dtype=dtype)
        view = base[:, offset:]
        assert view.is_contiguous() and view.storage_offset() == offset * heads * width
        return view

    inputs = [token_view(length, offset) for length, offset in zip((q_len, kv_len, kv_len), offsets)]
    reference = AscendLaserAttention.la_preprocess_input(*(t.clone().transpose(1, 2) for t in inputs))
    actual = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    assert actual is not None
    for expected, got in zip(reference, actual):
        _assert_bit_equal(got, expected)


def test_bf16_npu_inputs_keep_original_qk_precision(device):
    inputs = [torch.full((1, 256, 2, 128), 131072.0, dtype=torch.bfloat16, device=device) for _ in range(3)]
    inputs[1].neg_()
    inputs[2].fill_(3.25)
    for tensor in inputs:
        tensor[0, 0, 0, 0] = -0.0
    reference = AscendLaserAttention.la_preprocess_input(*(tensor.transpose(1, 2) for tensor in inputs))
    fused = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    if AscendLaserAttention._supports_native_explicit_dtypes():
        assert fused is not None
        assert fused[0].dtype == fused[1].dtype == torch.bfloat16
        assert fused[2].dtype == torch.float16
        for expected, actual in zip(reference, fused):
            _assert_bit_equal(actual, expected)
    else:
        assert fused is None
        q, k, _ = reference
        assert q.dtype == k.dtype == torch.bfloat16
        _assert_bit_equal(q, inputs[0].transpose(1, 2).contiguous())
        _assert_bit_equal(k, inputs[1].transpose(1, 2).contiguous())


@pytest.mark.parametrize(
    "batch,heads,q_len,kv_len,head_dim",
    [
        (1, 7, 4200, 4200, 128),
        (1, 14, 4096, 4096, 128),
        (2, 7, 513, 513, 128),
        (1, 24, 5280, 8800, 128),
        (1, 24, 5280, 8800, 256),
    ],
)
def test_bf16_fused_inputs_are_bitwise_equal_to_legacy(device, batch, heads, q_len, kv_len, head_dim):
    if not AscendLaserAttention._supports_native_explicit_dtypes():
        pytest.skip("Installed native la_preprocess does not support explicit BF16 output dtypes")
    torch.manual_seed(1101)
    shapes = [(batch, length, heads, head_dim) for length in (q_len, kv_len, kv_len)]
    inputs = [torch.randn(shape, device=device, dtype=torch.bfloat16) * 2.0 for shape in shapes]
    for tensor in inputs:
        tensor[0, 0, 0, 0] = -0.0
        tensor[0, 0, 0, 1] = 0.0
    reference = AscendLaserAttention.la_preprocess_input(*(tensor.transpose(1, 2) for tensor in inputs))
    actual = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    assert actual is not None
    assert actual[0].dtype == actual[1].dtype == torch.bfloat16
    assert actual[2].dtype == torch.float16
    for expected, got in zip(reference, actual):
        _assert_bit_equal(got, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_complete_attention_matches_with_fusion_enabled(device, dtype):
    require_support("laser_attention")
    torch.manual_seed(1101)
    inputs = [torch.randn((1, 4097, 7, 128), device=device, dtype=dtype) / 256 for _ in range(3)]
    options = dict(opt_mode="manual", op_type="ascend_laser_attention", use_env_override=False)
    expect_native = dtype == torch.float16 or AscendLaserAttention._supports_native_explicit_dtypes()
    with patch.object(ops, "laser_attention_preprocess", wraps=ops.laser_attention_preprocess) as native:
        reference = attention_forward(*inputs, **options)
        native.assert_not_called()
        actual = attention_forward(*inputs, fused_preprocess=True, **options)
        if expect_native:
            native.assert_called_once()
        else:
            native.assert_not_called()
    assert actual.shape == reference.shape == inputs[0].shape
    assert actual.dtype == reference.dtype == dtype
    assert torch.equal(actual.contiguous().view(torch.int16), reference.contiguous().view(torch.int16))


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
def test_la_postprocess_output_direct_cast_then_slice_on_npu(device, out_dtype):
    torch.manual_seed(3030)
    la_out = torch.randn((2, 7, 4352, 128), device=device, dtype=torch.float32) * 3.0
    la_out[:, :, 4200:, :] = float("nan")
    got = AscendLaserAttention.la_postprocess_output(la_out, out_dtype, 4200, 128)
    expected = la_out[:, :, :4200, :].to(out_dtype)
    assert got.shape == (2, 7, 4200, 128) and got.dtype == out_dtype
    assert torch.equal(got.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
    if out_dtype == torch.bfloat16:
        large = torch.full((1, 4, 512, 128), 131072.0, device=device, dtype=torch.float32)
        large[:, :, 300:, :] = float("nan")
        got_large = AscendLaserAttention.la_postprocess_output(large, torch.bfloat16, 300, 128)
        exp_large = torch.full((1, 4, 300, 128), 131072.0, device=device, dtype=torch.bfloat16)
        assert torch.equal(got_large.contiguous().view(torch.int16), exp_large.contiguous().view(torch.int16))


def test_aclgraph_capture_falls_back_without_fused_preprocessing(device):
    inputs = [torch.zeros((1, 256, 2, 128), device=device, dtype=torch.float16) for _ in range(3)]
    expected = inputs[0] + 1
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
        actual = inputs[0] + 1
    graph.replay()
    torch.npu.synchronize()
    assert result is None
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("align_len", [None, 256, 512], ids=["omitted", "explicit-default", "non-default"])
def test_registered_meta_kernel_accepts_schema_default_alignment(align_len):
    # The dispatcher omits arguments equal to the schema default before a Python Meta kernel runs.
    require_support("la_preprocess")
    query = torch.empty(2, 65, 8, 128, dtype=torch.float16, device="meta")
    args = (query, query, query) if align_len is None else (query, query, query, align_len)
    outputs = torch.ops.mindiesd.la_preprocess(*args)
    step = align_len or 256
    assert all(tuple(output.shape) == (2, 8, step, 128) for output in outputs)
    assert all(output.dtype == torch.float16 and output.device.type == "meta" for output in outputs)


def test_registered_meta_kernel_rejects_mismatched_heads():
    require_support("la_preprocess")
    query = torch.empty(2, 65, 8, 128, dtype=torch.float16, device="meta")
    key_value = torch.empty(2, 65, 2, 128, dtype=torch.float16, device="meta")
    with pytest.raises(ValueError, match="head_num of query/key/value must match"):
        torch.ops.mindiesd.la_preprocess(query, key_value, key_value, 256)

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

from contextlib import contextmanager
import importlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu

from mindiesd import attention_forward
from mindiesd.layers import _custom_ops as ops
from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
from mindiesd.layers.flash_attn.common import AttentionParam, lru_cache_by_attn_param
from mindiesd.utils import ParametersInvalid

laser = importlib.import_module("mindiesd.layers.flash_attn.ascend_laser_attention")


def metadata(shape=(1, 17, 14, 128), dtype=torch.float16):
    tensor = Mock(spec=torch.Tensor)
    tensor.shape = torch.Size(shape)
    tensor.dtype = dtype
    tensor.device = torch.device("privateuseone:0")
    tensor.requires_grad = False
    tensor.dim.return_value = len(shape)
    tensor.is_contiguous.return_value = True
    tensor.storage_offset.return_value = 0
    return tensor


@pytest.fixture(name="fused_context")
def _fused_context():
    with (
        patch.object(torch_npu, "get_npu_format", return_value=2, create=True),
        patch.object(torch.npu, "is_current_stream_capturing", return_value=False, create=True),
        patch.object(torch.ops.mindiesd, "la_preprocess", create=True),
        patch.object(ops, "laser_attention_preprocess") as native,
    ):
        native.return_value = tuple(torch.empty(1, 14, 256, 128, dtype=torch.float16) for _ in range(3))
        yield native


def test_supported_fp16_inputs_use_native_preprocessing(fused_context):
    q, k, v = metadata(), metadata((1, 13, 14, 128)), metadata((1, 13, 14, 128))
    result = AscendLaserAttention._try_fused_preprocess(q, k, v, False, None)
    assert result is fused_context.return_value
    fused_context.assert_called_once_with(q, k, v, 256)


@pytest.mark.parametrize("offset,eligible", [(18 * 20 * 256, True), (256, False), (128, False)])
def test_query_view_requires_whole_token_offset(fused_context, offset, eligible):
    q = metadata((1, 2048, 20, 256))
    q.storage_offset.return_value = offset
    k, v = metadata((1, 4131, 20, 256)), metadata((1, 4131, 20, 256))
    with patch.object(torch.ops.mindiesd, "la_preprocess", _explicit_dtype_schema(), create=True):
        result = AscendLaserAttention._try_fused_preprocess(q, k, v, False, None)
    if eligible:
        assert result is fused_context.return_value
        fused_context.assert_called_once_with(q, k, v, 256)
    else:
        assert result is None
        fused_context.assert_not_called()


@pytest.mark.parametrize("alignment,sequence,eligible", [(512, 129, False), (128, 257, True)])
def test_overflow_guard_uses_native_alignment(fused_context, monkeypatch, alignment, sequence, eligible):
    # Changing alignment must affect both the flattened-index bound and native call.
    monkeypatch.setattr(laser, "SEQLEN_BASE", alignment)
    inputs = [metadata((65536, sequence, 1, 128)) for _ in range(3)]
    result = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    if eligible:
        assert result is fused_context.return_value
        fused_context.assert_called_once_with(*inputs, alignment)
    else:
        assert result is None
        fused_context.assert_not_called()


def test_aclgraph_capture_falls_back_before_format_query(fused_context):
    with (
        patch.object(torch.npu, "is_current_stream_capturing", return_value=True),
        patch.object(torch_npu, "get_npu_format", side_effect=AssertionError("format queried during capture")) as fmt,
    ):
        result = AscendLaserAttention._try_fused_preprocess(metadata(), metadata(), metadata(), False, None)
    assert result is None
    fused_context.assert_not_called()
    fmt.assert_not_called()


def test_public_api_opts_in_per_call():
    q = torch.empty((1, 4096, 2, 128), dtype=torch.float16, device="meta")
    bnsd = q.transpose(1, 2)
    options = dict(opt_mode="manual", op_type="ascend_laser_attention", use_env_override=False)
    dispatcher = importlib.import_module("mindiesd.layers.flash_attn.attention_func")
    with (
        patch.object(dispatcher, "get_npu_device", return_value=dispatcher.NPUDevice.A2),
        patch("mindiesd.layers.flash_attn.attention_forward.is_a5_device", return_value=False),
        patch.object(laser, "is_a5_device", return_value=False),
        patch.object(AscendLaserAttention, "_try_fused_preprocess", return_value=(bnsd,) * 3) as attempt,
        patch.object(AscendLaserAttention, "la_preprocess_input", return_value=(bnsd,) * 3) as legacy,
        patch.object(ops, "laser_attention", return_value=(None, bnsd)),
    ):
        attention_forward(q, q, q, **options)
        attempt.assert_not_called()
        attention_forward(q, q, q, fused_preprocess=True, **options)
        attempt.assert_called_once()
        attention_forward(q, q, q, fused_preprocess=False, **options)
        attempt.assert_called_once()
        assert legacy.call_count == 2


@pytest.mark.parametrize("invalid", ["false", 1, None])
def test_fused_preprocess_requires_bool(invalid):
    q = torch.empty((1, 17, 2, 128), dtype=torch.float16)
    with pytest.raises(ParametersInvalid, match="fused_preprocess"):
        attention_forward(q, q, q, fused=False, fused_preprocess=invalid)


def test_runtime_cache_separates_preprocessing_without_changing_static_key():
    @lru_cache_by_attn_param()
    def select(param):
        return param.fused_preprocess

    args = (1, 2, 128, 4096, 4096, torch.float16, False)
    off = AttentionParam(*args)
    on = AttentionParam(*args, fused_preprocess=True)
    assert off.to_hash() == on.to_hash()
    assert [select(p) for p in (off, on, off)] == [False, True, False]


@pytest.mark.parametrize(
    "case",
    [
        "bf16",
        "mixed_dtype",
        "cpu",
        "mixed_device",
        "rank",
        "head_dim",
        "batch",
        "heads",
        "kv_length",
        "sequence_limit",
        "empty",
        "noncontiguous",
        "offset",
        "grad",
        "head_first",
        "mask",
        "format",
        "missing_operator",
        "compiling",
        "index_overflow",
    ],
)
def test_unsupported_inputs_fall_back_without_calling_native(case, fused_context, monkeypatch):
    q, k, v = metadata(), metadata(), metadata()
    head_first, mask = False, None
    if case == "bf16":
        q.dtype = k.dtype = v.dtype = torch.bfloat16
    elif case == "mixed_dtype":
        v.dtype = torch.bfloat16
    elif case == "cpu":
        q.device = k.device = v.device = torch.device("cpu")
    elif case == "mixed_device":
        k.device = torch.device("privateuseone:1")
    elif case == "rank":
        q.dim.return_value = 3
    elif case == "head_dim":
        q.shape = torch.Size((1, 17, 14, 64))
    elif case == "batch":
        k.shape = torch.Size((2, 17, 14, 128))
    elif case == "heads":
        k.shape = torch.Size((1, 17, 7, 128))
    elif case == "kv_length":
        v.shape = torch.Size((1, 13, 14, 128))
    elif case == "sequence_limit":
        q.shape = torch.Size((1, 131073, 14, 128))
    elif case == "empty":
        q.shape = torch.Size((1, 0, 14, 128))
    elif case == "noncontiguous":
        k.is_contiguous.return_value = False
    elif case == "offset":
        v.storage_offset.return_value = 1
    elif case == "grad":
        q.requires_grad = True
    elif case == "head_first":
        head_first = True
    elif case == "mask":
        mask = torch.ones(17, 17, dtype=torch.bool)
    elif case == "format":
        monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 29)
    elif case == "missing_operator":
        monkeypatch.setattr(torch.ops, "mindiesd", SimpleNamespace())
    elif case == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif case == "index_overflow":
        q.shape = k.shape = v.shape = torch.Size((33, 8192, 128, 128))
    assert AscendLaserAttention._try_fused_preprocess(q, k, v, head_first, mask) is None
    fused_context.assert_not_called()


def test_native_failure_is_not_silently_retried(fused_context):
    fused_context.side_effect = RuntimeError("native execution failed")
    with pytest.raises(RuntimeError, match="native execution failed"):
        AscendLaserAttention._try_fused_preprocess(metadata(), metadata(), metadata(), False, None)


def test_opt_in_keeps_legacy_path_for_bf16(fused_context):
    param = AttentionParam(1, 2, 128, 17, 17, torch.bfloat16, False, fused_preprocess=True)
    q = torch.ones(1, 17, 2, 128, dtype=torch.bfloat16)
    with (
        patch.object(laser, "is_a5_device", return_value=False),
        patch.object(ops, "laser_attention", return_value=(None, q.transpose(1, 2))) as attention,
    ):
        AscendLaserAttention.forward_attn_bnsd(param, q, q, q)
    fused_context.assert_not_called()
    query, key, value = attention.call_args.args[:3]
    assert query.dtype == key.dtype == torch.bfloat16
    assert value.dtype == torch.float16
    assert query.shape == key.shape == value.shape == (1, 2, 256, 128)


def test_forward_uses_fused_bnsd_and_restores_bsnd(fused_context):
    param = AttentionParam(1, 14, 128, 17, 13, torch.float16, False, fused_preprocess=True)
    inputs = metadata(), metadata((1, 13, 14, 128)), metadata((1, 13, 14, 128))
    output = torch.empty(1, 14, 256, 128, dtype=torch.float16)
    with (
        patch.object(laser, "is_a5_device", return_value=False),
        patch.object(AscendLaserAttention, "la_preprocess_input") as legacy,
        patch.object(ops, "laser_attention", return_value=(None, output)) as attention,
    ):
        result = AscendLaserAttention.forward_attn_bnsd(param, *inputs, scale=0.125)
    legacy.assert_not_called()
    assert result.shape == (1, 17, 14, 128)
    assert result.dtype == torch.float16
    assert all(actual is expected for actual, expected in zip(attention.call_args.args[:3], fused_context.return_value))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("align_len", [None, 256], ids=["schema-default", "explicit-default"])
def test_preprocess_fake_matches_native_output_contract(dtype, align_len):
    q = torch.empty(2, 257, 7, 128, dtype=dtype, device="meta")
    kv = torch.empty(2, 129, 7, 128, dtype=dtype, device="meta")
    args = (q, kv, kv) if align_len is None else (q, kv, kv, align_len)
    outputs = ops.attention_preprocess_fake(*args)
    assert [tuple(x.shape) for x in outputs] == [(2, 7, 512, 128), (2, 7, 256, 128), (2, 7, 256, 128)]
    assert all(x.dtype == torch.float16 and x.is_contiguous() for x in outputs)


@pytest.mark.parametrize("align_len", [0, -1])
def test_preprocess_fake_rejects_invalid_alignment(align_len):
    q = torch.empty(1, 17, 14, 128, device="meta")
    with pytest.raises(ValueError, match="positive"):
        ops.attention_preprocess_fake(q, q, q, align_len)


@pytest.mark.parametrize("field", ["head_num", "head_dim"])
def test_preprocess_fake_rejects_mismatched_heads(field):
    # Native rejects differing heads; query and key/value sequence lengths may still differ.
    q = torch.empty(2, 257, 8, 128, device="meta")
    kv = torch.empty((2, 129, 2, 128) if field == "head_num" else (2, 129, 8, 64), device="meta")
    with pytest.raises(ValueError, match=f"{field} of query/key/value must match"):
        ops.attention_preprocess_fake(q, kv, kv, 256)


def _explicit_dtype_schema():
    names = ("query", "key", "value", "align_len", "q_dtype", "k_dtype", "v_dtype")
    return SimpleNamespace(
        default=SimpleNamespace(_schema=SimpleNamespace(arguments=[SimpleNamespace(name=n) for n in names]))
    )


@pytest.mark.parametrize(
    "dtype,shape_q,shape_kv",
    [
        (torch.bfloat16, (1, 4200, 14, 128), (1, 4200, 14, 128)),
        (torch.bfloat16, (1, 5280, 24, 128), (1, 8800, 24, 128)),
        (torch.bfloat16, (1, 5280, 24, 256), (1, 8800, 24, 256)),
        (torch.float16, (1, 5280, 24, 256), (1, 8800, 24, 256)),
    ],
)
def test_bf16_and_d256_use_native_explicit_dtypes_when_supported(fused_context, dtype, shape_q, shape_kv):
    q, k, v = metadata(shape_q, dtype), metadata(shape_kv, dtype), metadata(shape_kv, dtype)
    with patch.object(torch.ops.mindiesd, "la_preprocess", _explicit_dtype_schema(), create=True):
        result = AscendLaserAttention._try_fused_preprocess(q, k, v, False, None)
    assert result is fused_context.return_value
    if dtype == torch.bfloat16:
        fused_context.assert_called_once_with(
            q,
            k,
            v,
            256,
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
            v_dtype=torch.float16,
        )
    else:
        fused_context.assert_called_once_with(q, k, v, 256)


def test_bf16_and_d256_fall_back_when_native_lacks_explicit_dtype_support(fused_context):
    old_schema = SimpleNamespace(
        default=SimpleNamespace(
            _schema=SimpleNamespace(arguments=[SimpleNamespace(name=n) for n in ("query", "key", "value", "align_len")])
        )
    )
    bf16_inputs = tuple(metadata((1, 4200, 7, 128), torch.bfloat16) for _ in range(3))
    fp16_d256 = tuple(metadata((1, 4200, 7, 256), torch.float16) for _ in range(3))
    with patch.object(torch.ops.mindiesd, "la_preprocess", old_schema, create=True):
        assert AscendLaserAttention._try_fused_preprocess(*bf16_inputs, False, None) is None
        assert AscendLaserAttention._try_fused_preprocess(*fp16_d256, False, None) is None

    def old_wrapper(query, key, value, align_len=256):
        raise AssertionError(f"old wrapper must not be called: {(query, key, value, align_len)}")

    with (
        patch.object(torch.ops.mindiesd, "la_preprocess", _explicit_dtype_schema(), create=True),
        patch.object(ops, "laser_attention_preprocess", old_wrapper),
    ):
        assert AscendLaserAttention._try_fused_preprocess(*bf16_inputs, False, None) is None
        assert AscendLaserAttention._try_fused_preprocess(*fp16_d256, False, None) is None
    fused_context.assert_not_called()


@pytest.mark.parametrize("heads,eligible", [(122, True), (123, False)])
def test_bf16_d256_respects_ub_head_budget(fused_context, heads, eligible):
    inputs = tuple(metadata((1, 256, heads, 256), torch.bfloat16) for _ in range(3))
    with patch.object(torch.ops.mindiesd, "la_preprocess", _explicit_dtype_schema(), create=True):
        result = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    if eligible:
        assert result is fused_context.return_value
        fused_context.assert_called_once()
    else:
        assert result is None
        fused_context.assert_not_called()


@pytest.mark.parametrize(
    "capturing_by_device,expect_launch", [({0: False, 1: True}, False), ({0: True, 1: False}, True)]
)
def test_cross_device_aclgraph_capture_checks_input_device_and_restores(
    fused_context, monkeypatch, capturing_by_device, expect_launch
):
    active_device = 0
    launch_devices = []

    @contextmanager
    def device_context(device):
        nonlocal active_device
        previous = active_device
        active_device = getattr(device, "index", device)
        try:
            yield
        finally:
            active_device = previous

    def record_launch(*args, **kwargs):
        launch_devices.append(active_device)
        return fused_context.return_value

    q, k, v = (metadata((1, 256, 4, 128), torch.bfloat16) for _ in range(3))
    for tensor in (q, k, v):
        tensor.device = torch.device("privateuseone:1")

    monkeypatch.setattr(torch.npu, "current_device", lambda: active_device)
    monkeypatch.setattr(torch.npu, "device", device_context, raising=False)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing_by_device[active_device])
    fused_context.side_effect = record_launch

    with (
        patch.object(torch.ops.mindiesd, "la_preprocess", _explicit_dtype_schema(), create=True),
        patch.object(torch_npu, "get_npu_format", return_value=2, create=True) as fmt,
    ):
        result = AscendLaserAttention._try_fused_preprocess(q, k, v, False, None)

    assert active_device == 0
    if expect_launch:
        assert result is fused_context.return_value
        assert launch_devices == [1]
        assert fmt.call_count == 3
    else:
        assert result is None
        assert not launch_devices
        fmt.assert_not_called()


def test_la_postprocess_output_direct_cast_then_slice():
    # FP32 -> FP16 casts the contiguous buffer directly, then slices valid tokens without leaking tail NaNs.
    fp32_for_fp16 = torch.full((1, 2, 256, 128), 1.5, dtype=torch.float32)
    fp32_for_fp16[:, :, 200:, :] = float("nan")
    fp16_out = AscendLaserAttention.la_postprocess_output(fp32_for_fp16, torch.float16, 200, 128)
    assert fp16_out.shape == (1, 2, 200, 128) and fp16_out.dtype == torch.float16
    assert torch.equal(fp16_out, torch.full((1, 2, 200, 128), 1.5, dtype=torch.float16))

    # Defensive coverage: FP32 -> BF16 casts directly without FP16 overflow or double rounding.
    fp32_large = torch.full((1, 2, 256, 128), 131072.0, dtype=torch.float32)
    fp32_large[:, :, 200:, :] = float("nan")
    bf16_out = AscendLaserAttention.la_postprocess_output(fp32_large, torch.bfloat16, 200, 128)
    assert bf16_out.shape == (1, 2, 200, 128) and bf16_out.dtype == torch.bfloat16
    assert torch.equal(bf16_out, torch.full((1, 2, 200, 128), 131072.0, dtype=torch.bfloat16))

    fp32_round = torch.full((1, 1, 256, 128), 1.00392, dtype=torch.float32)
    out_round = AscendLaserAttention.la_postprocess_output(fp32_round, torch.bfloat16, 200, 64)
    assert torch.equal(out_round, fp32_round[:, :, :200, :64].to(torch.bfloat16))


def test_forward_mask_routes_to_flash_attention_without_fused_preprocess():
    param = AttentionParam(1, 7, 128, 4200, 4200, torch.bfloat16, False, fused_preprocess=True)
    param.has_mask = True
    q = torch.empty((1, 4200, 7, 128), dtype=torch.bfloat16, device="meta")
    mask = torch.ones((1, 1, 16, 16), dtype=torch.bool, device="meta")
    sentinel = object()
    with (
        patch.object(laser, "is_a5_device", return_value=False),
        patch.object(laser.FlashAttentionScore, "forward_attn_bnsd", return_value=sentinel) as fa_forward,
        patch.object(AscendLaserAttention, "_try_fused_preprocess") as fused_pre,
    ):
        result = AscendLaserAttention.forward_attn_bnsd(param, q, q, q, mask=mask, scale=128**-0.5)
    assert result is sentinel
    fa_forward.assert_called_once()
    fused_pre.assert_not_called()

# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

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

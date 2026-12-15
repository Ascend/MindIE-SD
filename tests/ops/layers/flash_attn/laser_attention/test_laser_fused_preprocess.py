# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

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
    reference = AscendLaserAttention.la_preprocess_input(*(tensor.transpose(1, 2) for tensor in inputs))
    first = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    second = AscendLaserAttention._try_fused_preprocess(*inputs, False, None)
    assert first is not None and second is not None
    for expected, actual, repeated in zip(reference, first, second):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)
        assert torch.equal(actual, repeated)


def test_bf16_npu_inputs_keep_original_qk_precision(device):
    inputs = [torch.full((1, 256, 2, 128), 131072.0, dtype=torch.bfloat16, device=device) for _ in range(3)]
    assert AscendLaserAttention._try_fused_preprocess(*inputs, False, None) is None
    q, k, _ = AscendLaserAttention.la_preprocess_input(*(tensor.transpose(1, 2) for tensor in inputs))
    assert q.dtype == k.dtype == torch.bfloat16
    assert torch.equal(q, inputs[0].transpose(1, 2))
    assert torch.equal(k, inputs[1].transpose(1, 2))


def test_complete_attention_matches_with_fusion_enabled(device):
    require_support("laser_attention")
    torch.manual_seed(1101)
    inputs = [torch.randn((1, 4097, 7, 128), device=device, dtype=torch.float16) / 256 for _ in range(3)]
    options = dict(opt_mode="manual", op_type="ascend_laser_attention", use_env_override=False)
    with patch.object(ops, "laser_attention_preprocess", wraps=ops.laser_attention_preprocess) as native:
        reference = attention_forward(*inputs, **options)
        native.assert_not_called()
        actual = attention_forward(*inputs, fused_preprocess=True, **options)
        native.assert_called_once()
    assert actual.shape == reference.shape == inputs[0].shape
    assert actual.dtype == reference.dtype == torch.float16
    assert torch.equal(actual, reference)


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

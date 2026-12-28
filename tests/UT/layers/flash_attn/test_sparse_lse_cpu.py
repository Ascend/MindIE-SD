# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the real RF packing, grouping and masks with CPU doubles only for native NPU calls."""

import importlib
import inspect
from unittest.mock import patch

import pytest
import torch

from mindiesd import sparse_attention
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice

v3 = importlib.import_module("mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3")
platform = importlib.import_module("mindiesd.utils.get_platform")

SPANS = [{"start": 7, "latent_shape": [5, 8, 16]}]
ROWS = 653


def _args(layout="BSND", heads=8, mode=0):
    precision = "mix" if mode else "bf16"
    return dict(sparse_type="rf_v3", input_layout=layout, head_num=heads, inner_precise=mode, precision=precision)


def _inputs(layout="BSND", heads=8, kv_heads=1, rows=ROWS):
    rng = torch.Generator().manual_seed(1234)

    def tensor(n):
        data = torch.randint(-6, 7, (1, rows, n, 128), generator=rng).bfloat16()
        return data if layout == "BSND" else data.transpose(1, 2).contiguous()

    return tensor(heads), tensor(kv_heads), tensor(kv_heads)


def _quantize(x, **kwargs):
    return x.to(torch.int8), torch.ones(x.shape[:-1])


def _native(**kwargs):
    # Encode a distinct value per row and head so a missing inverse is visible on either output.
    query = kwargs["query"]
    return query.bfloat16(), query[..., :1].float() + 0.25


@pytest.mark.parametrize("device,mode", [(NPUDevice.A2, 0), (NPUDevice.A3, 0), *[(NPUDevice.A5, m) for m in (4, 6)]])
@pytest.mark.parametrize("layout,heads,kv_heads", [("BSND", 8, 1), ("BNSD", 16, 2)])
def test_gqa_optional_lse_and_dynamic_mask(device, mode, layout, heads, kv_heads):
    q, k, v = _inputs(layout, heads, kv_heads)
    options = _args(layout, heads, mode)
    options.update(sparsity=0.8, video_spans=SPANS)
    op = "eagle_quant_block_sparse_attention" if mode else "block_sparse_attention"

    with (
        patch.object(platform, "PLATFORM", device),
        patch.object(v3.torch_npu, "npu_dynamic_quant", side_effect=_quantize),
        patch.object(torch.ops.mindiesd, op, side_effect=_native, create=True) as kernel,
    ):
        out, lse = sparse_attention(q, k, v, return_lse=True, num_key_value_heads=kv_heads, **options)
        single = sparse_attention(q, k, v, **options)
        sparse_attention(q, -k, v, **options)

    assert kernel.call_count == 3
    requested, default, changed = [call.kwargs for call in kernel.call_args_list]
    assert requested["softmax_lse_flag"] == 1 and default["softmax_lse_flag"] == 0
    assert requested["num_key_value_heads"] == kv_heads and requested["inner_precise"] == mode
    assert requested["key"].shape == requested["value"].shape == (1, kv_heads, ROWS, 128)
    assert requested["actual_seq_lengths"] == requested["actual_seq_lengths_kv"] == [ROWS]
    if mode:
        assert requested["query_scale"].shape == (1, heads, 11)
        assert requested["key_scale"].shape == (1, kv_heads, 11)
        assert requested["value_scale"].shape == (1, kv_heads, 128)
    q_bnsd = q.transpose(1, 2) if layout == "BSND" else q
    assert not torch.equal(requested["query"], q_bnsd)
    torch.testing.assert_close(single, q)
    torch.testing.assert_close(out, q)
    torch.testing.assert_close(lse, q_bnsd[..., 0].float() + 0.25)
    mask = requested["block_sparse_mask"]
    assert mask.shape == (1, heads, 6, 6)
    assert mask[:, :, [0, 5], :].all() and mask[..., [0, 5]].all()
    assert not mask.all() and not torch.equal(mask[:, 0], mask[:, 1])
    assert torch.equal(mask, default["block_sparse_mask"])
    assert not torch.equal(mask, changed["block_sparse_mask"])


def test_gqa_grouped_topk_and_mixed_context_rows_and_columns():
    # A 600-token clip leaves block 4 mixed with context. For unprotected queries each
    # group of eight Q heads should select only the peak of its own K head (block 1 or 3).
    q = torch.ones((1, ROWS, 16, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, ROWS, 2, 128), dtype=torch.bfloat16)
    k[:, 127:247, 0] = 1
    k[:, 367:487, 1] = 1
    spans = [{"start": 7, "latent_shape": [5, 8, 15]}]
    with (
        patch.object(platform, "PLATFORM", NPUDevice.A3),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", side_effect=_native, create=True) as kernel,
    ):
        sparse_attention(q, k, k, sparsity=0.9, video_spans=spans, return_lse=True, **_args(heads=16))
    mask = kernel.call_args.kwargs["block_sparse_mask"]
    expected = torch.zeros_like(mask)
    expected[:, :, [0, 4, 5], :] = 1
    expected[:, :, :, [0, 4, 5]] = 1
    expected[:, :8, :, 1] = 1
    expected[:, 8:, :, 3] = 1
    torch.testing.assert_close(mask, expected)


@pytest.mark.parametrize("kv_heads", [None, 1])
def test_full_blocks_without_layout_skip_rf_but_zero_drop_with_spans_preserves_packing(kv_heads):
    q, k, v = _inputs(heads=1)
    with (
        patch.object(platform, "PLATFORM", NPUDevice.A2),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", side_effect=_native, create=True) as kernel,
    ):
        with (
            patch.object(v3, "get_multi_span_blockwise_mask", side_effect=AssertionError),
            patch.object(v3, "do_tensor_rearrange_pooling", side_effect=AssertionError),
        ):
            out, lse = sparse_attention(q, k, v, return_lse=True, **_args(heads=1))
            single = sparse_attention(q, k, v, num_key_value_heads=kv_heads, **_args(heads=1))
        legacy = sparse_attention(q, k, v, video_spans=SPANS, bsa_backend="cann", **_args(heads=1))
        (packed, packed_lse), mask = v3.bsa_sparse_attention_v3(
            q, k, v, None, sparsity=0.0, video_spans=SPANS, inner_precise=0, bsa_backend="cann", return_lse=True
        )

    dense, default, old, new = [call.kwargs for call in kernel.call_args_list]
    assert torch.equal(dense["query"], q.transpose(1, 2))
    assert torch.equal(default["query"], dense["query"])
    assert torch.equal(old["query"], new["query"]) and not torch.equal(new["query"], dense["query"])
    assert dense["block_sparse_mask"].all() and mask.all()
    for result in (out, single, legacy, packed):
        torch.testing.assert_close(result, q)
    torch.testing.assert_close(lse, packed_lse)


@pytest.mark.parametrize(
    "invalid",
    [
        {"return_lse": 1},
        {"sparse_type": None},
        {"sparse_type": "rf_v2", "bsa_backend": None, "inner_precise": 1},
        {"sparse_type": "rf_v2", "bsa_backend": "eagle"},
        {"bsa_backend": "eagle"},
        {"exec_kernel": "eagle_bsa"},
        {"precision": "mix", "inner_precise": 4},
        {"inner_precise": 5},
        {"inner_precise": False},
        {"num_key_value_heads": 2},
        {"num_key_value_heads": True},
        {"head_num": 7},
        {"block_size": 64},
        {"is_causal": True},
        {"attn_mask": torch.ones(1)},
        {"sparsity": 0.5},
        {"sparsity": 1.0, "video_spans": SPANS},
        {"video_spans": SPANS, "pre_rearranged": True},
        {"video_spans": SPANS, "image_spans": [{"start": 6, "latent_shape": [2, 2]}], "image_sparsity": 0.0},
        {"latent_shape_q": (1, 1, ROWS)},
    ],
)
def test_reject_unsupported_requests(invalid):
    with patch.object(platform, "PLATFORM", NPUDevice.A3), pytest.raises(ParametersInvalid):
        sparse_attention(*_inputs(), **dict(_args(), return_lse=True) | invalid)


@pytest.mark.parametrize(
    "q_shape,k_shape",
    [
        ((1, 32, 8, 128), (1, 32, 3, 128)),
        ((1, 32, 8, 128), (1, 31, 1, 128)),
        ((2, 32, 8, 128), (2, 32, 1, 128)),
        ((1, 32, 8, 64), (1, 32, 1, 64)),
        ((1, 0, 8, 128), (1, 0, 1, 128)),
    ],
)
def test_reject_invalid_rf_shapes(q_shape, k_shape):
    q, k = (torch.zeros(shape, dtype=torch.bfloat16) for shape in (q_shape, k_shape))
    with patch.object(platform, "PLATFORM", NPUDevice.A3), pytest.raises(ParametersInvalid):
        sparse_attention(q, k, k, return_lse=True, **_args())


@pytest.mark.parametrize("mode", [4, 6])
def test_full_blocks_mix_preserves_native_mode_and_propagates_failure(mode):
    q, k, v = _inputs()
    op = "eagle_quant_block_sparse_attention"

    with (
        patch.object(platform, "PLATFORM", NPUDevice.A5),
        patch.object(v3.torch_npu, "npu_dynamic_quant", side_effect=_quantize),
        patch.object(torch.ops.mindiesd, op, side_effect=_native, create=True) as kernel,
    ):
        out, lse = sparse_attention(q, k, v, return_lse=True, **_args(mode=mode))
        single = sparse_attention(q, k, v, **_args(mode=mode))
        kernel.side_effect = RuntimeError("unsupported native mode")
        with pytest.raises(RuntimeError, match="unsupported native mode"):
            sparse_attention(q, k, v, return_lse=True, **_args(mode=mode))
    assert kernel.call_count == 3
    for call in kernel.call_args_list:
        assert call.kwargs["block_sparse_mask"].all()
        assert call.kwargs["inner_precise"] == mode
        assert torch.equal(call.kwargs["query"], q.transpose(1, 2))
    torch.testing.assert_close(single, q)
    torch.testing.assert_close(out, q)
    torch.testing.assert_close(lse, q.transpose(1, 2)[..., 0].float() + 0.25)


def test_reject_invalid_native_lse():
    q, k, v = _inputs()
    with (
        patch.object(platform, "PLATFORM", NPUDevice.A3),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", return_value=(q, None), create=True),
        pytest.raises(RuntimeError, match="LSE"),
    ):
        sparse_attention(q, k, v, return_lse=True, **_args())


@pytest.mark.parametrize("sink", [None, torch.ones(8)])
def test_reject_unsupported_learnable_sink(sink):
    with pytest.raises(ParametersInvalid, match="learnable_sink"):
        sparse_attention(*_inputs(), learnable_sink=sink, **_args(mode=4))


@pytest.mark.parametrize("mode", [6, 7])
@pytest.mark.parametrize(
    "invalid",
    [{"sparse_type": kind} for kind in ("rf_v2", None, "vsa2")] + [{"precision": "bf16"}, {"bsa_backend": "cann"}],
)
def test_explicit_mix_mode_must_not_be_ignored_or_remapped(mode, invalid):
    options = _args(heads=1, mode=mode) | {"video_spans": SPANS} | invalid
    with patch.object(platform, "PLATFORM", NPUDevice.A5), pytest.raises(ParametersInvalid):
        sparse_attention(*_inputs(heads=1), **options)


def test_optional_rf_features_are_explicit_keyword_only_arguments():
    params = inspect.signature(sparse_attention).parameters
    assert "learnable_sink" not in params
    for name, default in (("return_lse", False), ("num_key_value_heads", None)):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY and params[name].default is default


@pytest.mark.parametrize("mode", [6, 7])
def test_bf16_device_rejects_a5_precision_modes(mode):
    options = _args(mode=mode)
    with patch.object(platform, "PLATFORM", NPUDevice.A2), pytest.raises(ParametersInvalid):
        sparse_attention(*_inputs(), **options)


def test_default_attention_without_layout_keeps_legacy_dispatch():
    q = torch.ones(1, 1, 17, 16)
    with patch.object(v3.torch_npu, "npu_fusion_attention", return_value=(q,)) as fusion:
        assert sparse_attention(q, q, q) is q
    fusion.assert_called_once()


def test_mismatched_gqa_tensors_and_device_recipes():
    q, k, v = _inputs()
    with patch.object(platform, "PLATFORM", NPUDevice.A3):
        with pytest.raises(ParametersInvalid, match="rank-4 BF16"):
            sparse_attention(q.float(), k, v, **_args())
        with pytest.raises(ParametersInvalid, match="matching shapes"):
            sparse_attention(q, k, v[:, :-1], **_args())
    with patch.object(platform, "PLATFORM", NPUDevice.A5):
        with pytest.raises(ParametersInvalid, match="requires precision"):
            sparse_attention(q, k, v, **(_args(mode=4) | {"precision": "bf16"}))
        with pytest.raises(ParametersInvalid, match="explicit"):
            sparse_attention(q, k, v, sparse_type="rf_v2", input_layout="BSND")


@pytest.mark.parametrize(
    "options,message",
    [
        ({"sparsity": 0.5}, "without a layout"),
        ({"sparsity": 0, "bsa_backend": "cann", "precision": "mix"}, "BF16"),
        ({"video_spans": SPANS, "return_lse": True, "pre_rearranged": True}, "original-order"),
        ({"video_spans": SPANS, "cached_mask": torch.ones(1)}, "dynamic masks"),
    ],
)
def test_internal_gqa_layout_contract(options, message):
    kwargs = dict(head_num=8, num_key_value_heads=1, bsa_backend="eagle") | options
    with pytest.raises(ValueError, match=message):
        v3.bsa_sparse_attention_v3(*_inputs(), latent_shape_q=None, **kwargs)


@pytest.mark.parametrize("device", [NPUDevice.A2, NPUDevice.A3])
@pytest.mark.parametrize("layout,heads,kv", [("BSND", 8, 1), ("BNSD", 16, 2), ("BSND", 1, 1)])
@pytest.mark.parametrize("rf,backend", [("rf_v2", None), ("rf_v3", None), ("rf_v3", "cann")])
def test_cann_full_blocks_and_dynamic_gqa(device, layout, heads, kv, rf, backend):
    q, k, v = _inputs(layout, heads, kv)
    options = dict(sparse_type=rf, head_num=heads, input_layout=layout, return_lse=True, bsa_backend=backend)
    with (
        patch.object(platform, "PLATFORM", device),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", side_effect=_native, create=True) as kernel,
    ):
        with patch.object(v3, "get_multi_span_blockwise_mask", side_effect=AssertionError):
            out, lse = sparse_attention(q, k, v, num_key_value_heads=kv, **options)
        packed, packed_lse = sparse_attention(q, k, v, sparsity=0.8, video_spans=SPANS, **options)
    dense, sparse = [call.kwargs for call in kernel.call_args_list]
    q_bnsd = q.transpose(1, 2) if layout == "BSND" else q
    assert dense["block_sparse_mask"].all() and not sparse["block_sparse_mask"].all()
    assert torch.equal(dense["query"], q_bnsd) and not torch.equal(sparse["query"], q_bnsd)
    assert sparse["num_key_value_heads"] == kv and sparse["softmax_lse_flag"] == dense["softmax_lse_flag"] == 1
    assert torch.equal(out, q) and torch.equal(packed, out)
    assert torch.equal(lse, q_bnsd[..., 0].float() + 0.25) and torch.equal(packed_lse, lse)


@pytest.mark.parametrize("device", [NPUDevice.A2, NPUDevice.A3, NPUDevice.A5])
def test_gqa_reference_image_and_two_clips(device):
    op = "eagle_quant_block_sparse_attention" if device == NPUDevice.A5 else "block_sparse_attention"
    q, k, v = _inputs(rows=781)
    q.fill_(1)
    q[:, :, 1::2].neg_()
    k[:, 519:647] = 1
    k[:, 647:775] = -1
    options = dict(sparse_type="rf_v2", input_layout="BSND", head_num=8)
    if device != NPUDevice.A2:
        options = _args(mode=4 if device == NPUDevice.A5 else 0)
    videos = [{"start": start, "latent_shape": [2, 8, 16]} for start in (7, 263)]
    images = [{"start": 519, "latent_shape": [16, 16]}]
    with (
        patch.object(platform, "PLATFORM", device),
        patch.object(v3.torch_npu, "npu_dynamic_quant", side_effect=_quantize),
        patch.object(torch.ops.mindiesd, op, side_effect=_native, create=True) as kernel,
    ):
        for ratio in (0.0, 0.5):
            sparse_attention(
                q, k, v, video_spans=videos, image_spans=images, image_sparsity=ratio, return_lse=True, **options
            )
    dense, sparse = [call.kwargs["block_sparse_mask"] for call in kernel.call_args_list]
    expected = torch.ones_like(dense)
    expected[:, ::2, [1, 3], 5] = 0
    expected[:, 1::2, [1, 3], 4] = 0
    assert dense.all() and torch.equal(sparse, expected)


@pytest.mark.parametrize("shape", [(4, 4, 32), (4, 32, 4), (9, 5, 7)])
@pytest.mark.parametrize("layout,route", [("BSND", "rf_v2"), ("BNSD", "rf_v3")])
def test_subtile_video_span_preserves_frame_order(shape, layout, route):
    q, k, v = _inputs(layout, rows=shape[0] * shape[1] * shape[2] + 7)
    options = _args(layout)
    options.update(sparse_type=route, sparsity=0.8, video_spans=[{"start": 7, "latent_shape": shape}])

    with (
        patch.object(platform, "PLATFORM", NPUDevice.A3),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", side_effect=_native, create=True) as op,
    ):
        out, lse = sparse_attention(q, k, v, return_lse=True, num_key_value_heads=1, **options)

    bnsd = q.transpose(1, 2) if layout == "BSND" else q
    torch.testing.assert_close(op.call_args.kwargs["query"][:, :, :-7], bnsd[:, :, 7:])
    torch.testing.assert_close(out, q)
    torch.testing.assert_close(lse, bnsd[..., 0].float() + 0.25)
    mask = op.call_args.kwargs["block_sparse_mask"]
    assert mask[..., 0, :].all() and mask[..., :, 0].all()
    # Seven context rows follow the video after packing, possibly in a mixed tail block.
    assert mask[..., -1, :].all() and mask[..., :, -1].all()
    if mask.shape[-1] == 5:
        assert not mask[..., 1:-1, 1:-1].all()
    else:
        assert mask.shape[-1] == 3


@pytest.mark.parametrize("device", [NPUDevice.A2, NPUDevice.A3])
@pytest.mark.parametrize("kv,explicit", [(1, False), (8, True), (8, False)])
def test_rf_v2_dispatch_without_lse(device, kv, explicit):
    q, k, v = _inputs(kv_heads=kv)
    options = dict(sparse_type="rf_v2", head_num=8, input_layout="BSND", sparsity=0.8, video_spans=SPANS)
    if explicit:
        options["num_key_value_heads"] = kv
    with (
        patch.object(platform, "PLATFORM", device),
        patch.object(torch.ops.mindiesd, "block_sparse_attention", side_effect=_native, create=True) as bsa,
        patch(
            "mindiesd.layers.flash_attn.sparse_flash_attn.rain_fusion_attention", side_effect=lambda q, *a, **kw: q
        ) as old,
    ):
        out = sparse_attention(q, k, v, **options)
    torch.testing.assert_close(out, q)
    if kv == 8 and not explicit:
        old.assert_called_once()
        bsa.assert_not_called()
    else:
        old.assert_not_called()
        bsa.assert_called_once()
        assert bsa.call_args.kwargs["softmax_lse_flag"] == 0
        assert bsa.call_args.kwargs["num_key_value_heads"] == kv


def test_mix_rejects_experimental_cast_mode():
    with patch.object(platform, "PLATFORM", NPUDevice.A5), pytest.raises(ParametersInvalid, match="inner_precise"):
        sparse_attention(*_inputs(), **_args(mode=7), return_lse=True)

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# pylint: disable=redefined-outer-name  # pytest fixtures are requested by parameter name.

import contextlib
import importlib
from unittest.mock import patch

import pytest
import torch

vsa = importlib.import_module("mindiesd.layers.flash_attn.vsa_tile_attention")
vsa_backend = importlib.import_module("mindiesd.layers.flash_attn.vsa_backend")
post = importlib.import_module("mindiesd.layers.flash_attn._vsa_post_triton")


@pytest.mark.parametrize("tile_shape", [(4, 4, 4), (4, 4, 8)])
@pytest.mark.parametrize("fused_layout", [False, True, pytest.param(None, id="omitted")])
def test_sparse_gate_and_padding(tile_shape, fused_layout):
    # Two full tiles and one partial tile, with a dense two-token prefix.
    width = tile_shape[2]
    length = 2 + 2 * width + 1
    x = torch.arange(length, dtype=torch.float32).reshape(1, length, 1, 1)
    q = torch.ones_like(x)
    gate = torch.full_like(x, 0.5)
    block = 16 * width

    def fine(query, key, value, mask, sizes, scale, *, block_size):
        assert block_size == block
        assert sizes.tolist() == [2, width, width, 1]
        assert query.shape[1] == 4 * block
        assert mask[0, 0, 0].all()
        assert mask[0, 0, 1:].tolist() == [[True, False, False, True]] * 3
        return torch.zeros_like(query)

    index_copy_dims = []
    original_index_copy = torch.Tensor.index_copy_

    def recording_index_copy(self, dim, index, source):
        index_copy_dims.append(dim)
        return original_index_copy(self, dim, index, source)

    kwargs = dict(
        prefix_segments=(2,),
        video_regions=((2, (1, 1, length - 2)),),
        tile_shape=tile_shape,
        sparsity=0.8,
        gate_compress=gate,
        scale=1.0,
    )
    if fused_layout is not None:
        kwargs["fused_layout"] = fused_layout

    with (
        patch.object(vsa, "quantized_vsa_tile_attention", fine),
        patch.object(torch.Tensor, "index_copy_", recording_index_copy),
    ):
        out = vsa.vsa_attention(q, x, x, **kwargs)

    # index_copy_ must run once per packed tensor (query, key, value, gate) only
    # when fused_layout is enabled; disabling or omitting it keeps the
    # advanced-index assignment path.
    if fused_layout:
        assert index_copy_dims == [1] * 4
    else:
        assert not index_copy_dims
    means = torch.stack([part.mean() for part in x.split([2, width, width, 1], dim=1)])
    torch.testing.assert_close(out, torch.full_like(out, 0.5 * (means.softmax(0) @ means)))


@pytest.mark.parametrize(
    "layout_kwargs, expected_fused_layout",
    [
        pytest.param({"fused_layout": True}, True, id="enabled"),
        pytest.param({"fused_layout": False}, False, id="disabled"),
        pytest.param({}, False, id="omitted"),
    ],
)
def test_fasth3_ref2va_attention_forwards_fused_layout(layout_kwargs, expected_fused_layout):
    x = torch.ones(1, 1, 1, 1)
    with patch.object(vsa, "vsa_attention", return_value=x) as attention:
        out = vsa.fasth3_ref2va_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (1, 1, 1)),),
            mode="vsa",
            scale=1.0,
            **layout_kwargs,
        )

    attention.assert_called_once()
    assert attention.call_args.kwargs["fused_layout"] is expected_fused_layout
    assert out is x


def test_unsupported_geometry():
    x = torch.ones(1, 1, 1, 1)
    with pytest.raises(ValueError, match="tile_shape"):
        vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (1, 1, 1)),),
            tile_shape=(2, 8, 4),
            gate_compress=x,
            scale=1.0,
            sparsity=0.8,
        )


def test_tile64_keeps_independent_kv_blocks_and_corrects_padding():
    sizes = torch.tensor([64, 32], dtype=torch.int32)
    mask = torch.eye(2, dtype=torch.bool)[None, None]
    x = torch.zeros(1, 128, 1, 8, dtype=torch.bfloat16)
    x[:, :64] = 1
    x[:, 64:96] = 2

    def quant(q, k, v, **kwargs):
        assert q.shape[2] == 128
        assert k.shape[2] == 256
        for tensor in (k, v):
            assert (tensor[:, :, :64] == 1).all()
            assert (tensor[:, :, 64:128] == 0).all()
            assert (tensor[:, :, 128:160] == 2).all()
            assert (tensor[:, :, 160:] == 0).all()
        return q, k, v.to(torch.int8), None, None, None

    def kernel(**kwargs):
        assert kwargs["block_shape"] == [64, 128]
        assert kwargs["actual_seq_lengths_kv"] == [256]
        assert torch.equal(kwargs["block_sparse_mask"].bool(), mask)
        # Uniform logits. Both padded blocks have mean 0.5 before correction.
        return torch.full_like(kwargs["query"], 0.5), torch.full((1, 1, 128, 1), 128.0).log()

    with (
        patch.object(vsa, "_eagle_qbsa_quant_qkv", quant),
        patch.object(torch.ops.mindiesd, "eagle_quant_block_sparse_attention", kernel, create=True),
    ):
        out = vsa.quantized_vsa_tile_attention(x, x, x, mask, sizes, 1.0, block_size=64)
    torch.testing.assert_close(out, x)


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("backend", ["cann", "eagle"])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("mode", ["vsa", "bsa", "dense"])
def test_unquantized_attention(width, backend, precision, mode):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    x = torch.ones(1, 3, 1, 8, dtype=dtype)
    block = 16 * width

    def dispatch(kwargs, selected):
        assert selected == backend
        assert kwargs["query"].dtype == dtype
        assert kwargs["block_shape"] == [block, block]
        assert kwargs["softmax_lse_flag"] == 1
        assert kwargs["block_sparse_mask"].all()
        return torch.full_like(kwargs["query"], 3 / block), torch.full((1, 1, block, 1), float(block)).log()

    with (
        patch("mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3._bsa_dispatch", dispatch),
        patch.object(vsa, "_eagle_qbsa_quant_qkv") as quant,
    ):
        out = vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (1, 1, 3)),),
            tile_shape=(4, 4, width),
            mode=mode,
            sparsity=0.8,
            gate_compress=x,
            scale=1.0,
            precision=precision,
            bsa_backend=backend,
        )
    quant.assert_not_called()
    torch.testing.assert_close(out, x * (2 if mode == "vsa" else 1))


@pytest.mark.parametrize("precision, backend", [("invalid", "cann"), ("bf16", "invalid")])
def test_bad_execution_option(precision, backend):
    x = torch.ones(1, 1, 1, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="precision|bsa_backend"):
        vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (1, 1, 1)),),
            tile_shape=(4, 4, 4),
            mode="dense",
            scale=1.0,
            precision=precision,
            bsa_backend=backend,
        )


@pytest.mark.parametrize(
    "sparsity, expected",
    [
        (0.8, 5),
        (0.9, 3),
        (0.85, 4),
    ],
)
def test_bsa_keep_budget(sparsity, expected):
    x = torch.ones(1, 25 * 128, 1, 8, dtype=torch.bfloat16)
    with patch.object(vsa, "vsa_region_attention") as dispatch:
        vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (4, 4, 25 * 8)),),
            tile_shape=(4, 4, 8),
            mode="bsa",
            sparsity=sparsity,
            scale=1.0,
        )
    assert dispatch.call_args.kwargs["keep_blocks"] == (expected,)
    assert dispatch.call_args.kwargs["gate_compress"] is None


class _PostKernelRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(fine, denominator, normalizable, coarse, gate, output, rows, *, APPLY_PADDING_CORRECTION):
            self.calls.append((grid, rows, APPLY_PADDING_CORRECTION))
            if APPLY_PADDING_CORRECTION:
                corrected = torch.where(normalizable, fine.float() / denominator, 0).to(output.dtype)
                fine = corrected.transpose(1, 2)
            output.copy_(fine + coarse.repeat_interleave(128, dim=1) * gate)

        return launch


@pytest.fixture
def fuse_boundary(monkeypatch):
    recorder = _PostKernelRecorder()
    monkeypatch.setattr(post, "_TRITON_ON_ASCEND", True)
    monkeypatch.setattr(post, "_is_npu_device", lambda _tensor: True)
    monkeypatch.setattr(post, "_same_device", lambda _left, _right: True)
    monkeypatch.setattr(post, "is_a5_device", lambda: True)
    monkeypatch.setattr(post, "get_vectorcore_num", lambda: 4)
    monkeypatch.setattr(post, "_fused_vsa_post", recorder, raising=False)
    monkeypatch.setattr(post.torch, "is_grad_enabled", lambda: True)
    monkeypatch.setattr(post.torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(post.torch.npu, "device", lambda *_: contextlib.nullcontext(), raising=False)
    monkeypatch.setattr(post.torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(post.torch_npu, "get_npu_format", lambda _tensor: 0, raising=False)
    return recorder


@pytest.mark.parametrize("route", ["default", "fused", "fallback"])
def test_qbsa_post_preserves_source_order(monkeypatch, fuse_boundary, route):
    x = torch.linspace(0.0, 1.0, 160, dtype=torch.bfloat16).view(1, 160, 1, 1)
    x = x.expand(-1, -1, -1, 128).contiguous()
    gate = x + 0.25

    def qbsa(query, *_):
        out = query.transpose(1, 2).contiguous()
        lse = torch.full_like(out[..., :1], float("inf"), dtype=torch.float32)
        lse[:, :, :2] = float("nan")
        return out, lse

    def run(fuse_post):
        return vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (4, 4, 10)),),
            tile_shape=(4, 4, 8),
            sparsity=0.5,
            scale=1.0,
            gate_compress=gate,
            fuse_post=fuse_post,
        )

    padding_calls = []
    compute_padding = vsa_backend.padding_correction

    def counted_padding(*args):
        padding_calls.append(1)
        return compute_padding(*args)

    can_fuse = vsa.can_fuse_vsa_post
    with patch.object(vsa, "_run_eagle_qbsa", side_effect=qbsa) as raw:
        expected = run(False)
        raw.reset_mock()
        if route == "fallback":
            monkeypatch.setattr(post.torch_npu, "get_npu_format", lambda _tensor: 99, raising=False)
        with (
            patch.object(vsa, "can_fuse_vsa_post", wraps=can_fuse) as can_fuse_spy,
            patch.object(vsa, "_padding_correction", side_effect=counted_padding),
            patch.object(vsa_backend, "padding_correction", side_effect=counted_padding),
        ):
            actual = run(route != "default")
        raw.assert_called_once()
    assert can_fuse_spy.call_count == int(route != "default")
    assert len(padding_calls) == 1
    if route == "fused":
        assert fuse_boundary.calls == [((4,), 256, True)]
    else:
        assert fuse_boundary.calls == []
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fuse_post_skips_64_token(fuse_boundary):
    x = torch.ones(1, 64, 1, 8, dtype=torch.bfloat16)
    gate = torch.full_like(x, 0.5)

    def qbsa(query, *_):
        out = query.transpose(1, 2).contiguous()
        return out, torch.full_like(out[..., :1], float("inf"), dtype=torch.float32)

    def run(fuse_post):
        return vsa.vsa_attention(
            x,
            x,
            x,
            prefix_segments=(),
            video_regions=((0, (4, 4, 4)),),
            tile_shape=(4, 4, 4),
            sparsity=0.5,
            scale=1.0,
            gate_compress=gate,
            fuse_post=fuse_post,
        )

    with patch.object(vsa, "_run_eagle_qbsa", side_effect=qbsa):
        expected = run(False)
    can_fuse = vsa.can_fuse_vsa_post
    with (
        patch.object(vsa, "_run_eagle_qbsa", side_effect=qbsa),
        patch.object(vsa, "can_fuse_vsa_post", wraps=can_fuse) as can_fuse_spy,
    ):
        actual = run(True)
    can_fuse_spy.assert_not_called()
    assert fuse_boundary.calls == []
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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

import contextlib
import functools
import sys
from pathlib import Path

import pytest
import torch
from diffusers.models.transformers import transformer_qwenimage as tq

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.dummy_run.model.common import precision
from examples.dummy_run.model.common.compile_patches import (
    FixedPosEmbed,
    replace_pos_embed_with_buffers,
)
from examples.dummy_run.model.common.precision import (
    _install_tensor_float_patch,
    _rewrite_apply_rotary_emb_qwen,
)


class _NewPosEmbed(torch.nn.Module):
    def forward(self, img_shapes, txt_seq_lens, device):
        del img_shapes, device
        return torch.ones(2, 4), torch.arange(max(txt_seq_lens)).view(-1, 1)


class _OldPosEmbed(torch.nn.Module):
    def forward(self, img_shapes, max_txt_seq_len, device):
        del img_shapes, device
        return torch.ones(2, 4), torch.arange(max_txt_seq_len).view(-1, 1)


class _Transformer(torch.nn.Module):
    def __init__(self, pos_embed):
        super().__init__()
        self.pos_embed = pos_embed


def test_fixed_pos_embed_accepts_sequence_length_list():
    module = FixedPosEmbed(torch.ones(2, 4), torch.arange(8).view(-1, 1))
    image_freqs, text_freqs = module(None, [3, 5], "cpu")
    assert image_freqs.shape == (2, 4)
    assert text_freqs.shape == (5, 1)


def test_replace_pos_embed_supports_current_signature():
    transformer = _Transformer(_NewPosEmbed())
    replace_pos_embed_with_buffers(
        transformer, ([(1, 2, 2)],), {"max_txt_seq_len": 4, "device": "cpu"}
    )
    assert isinstance(transformer.pos_embed, FixedPosEmbed)
    assert transformer.pos_embed.txt_freqs_table.shape == (512, 1)


def test_replace_pos_embed_supports_legacy_signature():
    transformer = _Transformer(_OldPosEmbed())
    replace_pos_embed_with_buffers(
        transformer, ([(1, 2, 2)],), {"max_txt_seq_len": 4, "device": "cpu"}
    )
    assert isinstance(transformer.pos_embed, FixedPosEmbed)
    assert transformer.pos_embed.txt_freqs_table.shape == (4, 1)


# --- apply_rotary_emb_qwen 改写必须同步 ROPE_PER_DEVICE -------------------------
# `ROPE_PER_DEVICE` 在 diffusers 导入时就以 functools.partial 捕获了原函数对象，
# 只重绑 `tq.apply_rotary_emb_qwen` 改不到它。attn processor 取函数的方式是
# `ROPE_PER_DEVICE.get(x.device.type, ROPE_PER_DEVICE["cuda"])`，NPU 上 device.type 为
# "npu" 不在表中 -> 回退到 cuda 的 partial -> 仍是原函数 -> bf16 下
# view_as_complex(bf16) 崩溃，改写等于没生效。


def _snapshot_rope_state():
    """改写函数会动模块级全局，测试前后必须还原，避免污染同进程其它用例。"""
    return (
        tq.apply_rotary_emb_qwen,
        dict(tq.ROPE_PER_DEVICE),
        torch.Tensor.float,
        precision._MINDIE_COMPUTE_DTYPE,
    )


def _restore_rope_state(state):
    rope_func, table, tensor_float, compute_dtype = state
    tq.apply_rotary_emb_qwen = rope_func
    tq.ROPE_PER_DEVICE.clear()
    tq.ROPE_PER_DEVICE.update(table)
    torch.Tensor.float = tensor_float
    precision._MINDIE_COMPUTE_DTYPE = compute_dtype


@contextlib.contextmanager
def _rope_state_restored():
    state = _snapshot_rope_state()
    try:
        yield
    finally:
        _restore_rope_state(state)


def _rope_as_attn_processor_resolves_it(device_type):
    """复刻 diffusers attn processor 的取用方式（transformer_qwenimage.py 内）。"""
    return tq.ROPE_PER_DEVICE.get(device_type, tq.ROPE_PER_DEVICE["cuda"])


def _make_rope_inputs():
    x = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    freqs = torch.randn(4, 4, dtype=torch.float32)
    return x, torch.complex(freqs, freqs)


def test_qwen_rope_rewrite_repoints_rope_per_device():
    with _rope_state_restored():
        original = tq.apply_rotary_emb_qwen
        _rewrite_apply_rotary_emb_qwen(torch.bfloat16)
        rewritten = tq.apply_rotary_emb_qwen
        assert rewritten is not original

        stale = sorted(
            device_type
            for device_type, rope in tq.ROPE_PER_DEVICE.items()
            if isinstance(rope, functools.partial) and rope.func is original
        )
        assert not stale, f"ROPE_PER_DEVICE 仍指向未改写的原函数: {stale}"

        # "npu" 不在表中，实际走 cuda 兜底；这条路径必须已指向改写后的函数
        assert _rope_as_attn_processor_resolves_it("npu").func is rewritten
        assert _rope_as_attn_processor_resolves_it("cuda").func is rewritten


def test_qwen_rope_rewrite_makes_bf16_path_executable():
    """Tensor.float patch 让 `x.float()` 返回 bf16；不同步修表则走 cuda 兜底直接崩。"""
    with _rope_state_restored():
        _install_tensor_float_patch(torch.bfloat16)
        x, freqs_cis = _make_rope_inputs()

        with pytest.raises(RuntimeError, match="view_as_complex"):
            _rope_as_attn_processor_resolves_it("npu")(x, freqs_cis)

        _rewrite_apply_rotary_emb_qwen(torch.bfloat16)
        out = _rope_as_attn_processor_resolves_it("npu")(x, freqs_cis)

        assert out.dtype == torch.bfloat16
        assert out.shape == x.shape

        # 实数域改写与原复数域式子等价: (xr+i*xi)*(cos+i*sin)
        xr, xi = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        cos = freqs_cis.real.unsqueeze(1).to(x.dtype)
        sin = freqs_cis.imag.unsqueeze(1).to(x.dtype)
        expected = torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).flatten(3)
        torch.testing.assert_close(out, expected)

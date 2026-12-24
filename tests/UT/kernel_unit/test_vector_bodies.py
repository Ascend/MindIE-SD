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

"""Numerical CPU execution of Triton vector kernel bodies."""

from collections import Counter
import importlib
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from UT.kernel_unit.triton_cpu import install


def test_mxfp8_v_encoding(monkeypatch):
    from mindiesd._parallel import _layers

    monkeypatch.setattr(_layers, "_has_a5_triton", lambda device: True)
    kernel = _layers.resolve_mxfp8_v.__wrapped__(torch.device("cpu"))
    language = install(monkeypatch, kernel)
    language.cdiv = kernel.triton.cdiv
    # A non-contiguous shard starts inside a group. Its first scale comes from a peer.
    rng = torch.Generator().manual_seed(33)
    x = torch.randn(1, 83, 3, 5, 128, generator=rng).bfloat16()[:, :, 2]
    x[:, :, 0] = 0
    x[0, 0, 0, 7] = -0.0
    x[:, 75:] = 512
    maxima = kernel.reduce_mxfp8_v(x, 56, 75, 5)
    full = torch.zeros(160, 5, 128)
    full[56:131] = x[0, :75].float()
    expected = full.view(5, 32, 5, 128).abs().amax(1)
    assert torch.equal(maxima, expected)
    maxima[1, 1] = 8
    maxima[0, 2, 0] = float("inf")
    scales = kernel.encode_mxfp8_v_scales(maxima)
    raw = _layers.encode_mxfp8_scales(maxima.bfloat16(), scale_dtype=torch.uint8)
    assert scales.is_contiguous()
    assert torch.equal(scales.permute(1, 3, 0, 2).flatten(0, 1)[:5], raw)
    assert not scales[:, -1, :, 1].any()
    factors = (127 - raw.int()).float().exp2().repeat_interleave(32, 0)[56:131]
    ref = (x[:, :75].float() * factors).clamp(-448, 448).to(torch.float8_e4m3fn)
    out = kernel.encode_mxfp8_v(x, scales, 56, 75).view(torch.uint8)
    assert torch.equal(out[:, :75], ref.view(torch.uint8))
    assert not out[:, 75:].any()


def test_mix_encoding(monkeypatch):
    from mindiesd._parallel import _layers

    lib = SimpleNamespace(rint=torch.round)
    monkeypatch.setattr(sys.modules["triton.language.extra.cann"], "libdevice", lib, raising=False)
    monkeypatch.setattr(_layers, "_has_a5_triton", lambda device: True)
    kernel = _layers.resolve_mix_encoding.__wrapped__(torch.device("cpu"))
    language = install(monkeypatch, kernel)
    language.cdiv = kernel.triton.cdiv
    language.fma = lambda a, b, c: (a.double() * b.double() + c.double()).float()

    # The shard intersects two split groups, with a full group between them.
    x = torch.arange(100 * 2 * 5 * 128).remainder(31).bfloat16().reshape(1, 100, 2, 5, 128)[:, :, 0]
    assert not x.is_contiguous()
    x[:, :, 0] = 0
    x[0, 0, 0, 0] = -0.0
    x[:, 98:] = 500
    scales = torch.zeros(6, 5)
    maxima = torch.zeros(4, 2, 5)
    slots = (1, 2)
    qk = kernel.encode_mix_qk(x, scales, maxima, 0, 160, 98, slots)
    assert torch.equal(maxima[1, 0], x[0, :32].abs().amax((0, 2)).float())
    assert torch.equal(maxima[2, 0], x[0, 96:98].abs().amax((0, 2)).float())
    assert torch.equal(scales[3], x[0, 32:96].abs().amax((0, 2)).float() * (1 / 127))
    assert not scales[[0, 1, 2, 4, 5]].any()
    maxima[1:3, 0] = 63.5
    maxima[1:3, 1] = 127
    k8, ks = torch.zeros_like(qk), torch.zeros_like(scales)
    kernel.encode_mix_qk_boundary(x, -x, qk, k8, scales, ks, maxima, 160, 98, slots)
    assert torch.equal(qk[:, :32], (x[:, :32] * 2).to(torch.int8))
    assert torch.equal(k8[:, 96:98], -x[:, 96:98].to(torch.int8))
    assert torch.equal(scales[[2, 4]], torch.full((2, 5), 0.5))
    assert torch.equal(ks[[2, 4]], torch.ones(2, 5))
    assert not qk[:, 98:].any()
    target = torch.round(x[:, 32:96].float() / scales[3].clamp_min(1e-8)[:, None])
    assert torch.equal(qk[:, 32:96], target.to(torch.int8))
    scale = torch.arange(128).remainder(4).add(1).float().expand(1, 5, 128).contiguous()
    v = kernel.encode_mix_v(x, scale, 98).view(torch.uint8)
    expected = (x[:, :98].float() / scale).to(torch.float8_e4m3fn)
    assert torch.equal(v[:, :98], expected.view(torch.uint8)) and not v[:, 98:].any()


def test_ring_merge(monkeypatch):
    from mindiesd._parallel import _layers, cp_strategy
    from mindiesd.layers import _attention_merge_triton as kernel, triton_utils
    from mindiesd.utils import get_platform

    npu = SimpleNamespace(type="npu")
    assert _layers.resolve_ring_merge(torch.device("cpu")) is None
    monkeypatch.setattr(get_platform, "is_a5_device", lambda: True)
    monkeypatch.setattr(triton_utils, "_TRITON_ON_ASCEND", False)
    assert _layers.resolve_ring_merge(npu) is None
    monkeypatch.setattr(triton_utils, "_TRITON_ON_ASCEND", True)
    merge = _layers.resolve_ring_merge(npu)
    assert merge is kernel.merge_attention_partials
    monkeypatch.setattr(get_platform, "is_a5_device", lambda: False)
    assert _layers.resolve_ring_merge(npu) is None

    # Row 33 starts a second tile. Vary both coordinates so a wrong address changes O.
    install(monkeypatch, kernel)
    rows = torch.arange(33).view(1, 1, 33, 1)
    x = (rows + torch.arange(128)).bfloat16()
    args = (x, rows.float() / 16, x + 32, torch.zeros_like(rows, dtype=torch.float32))
    torch.testing.assert_close(merge(*args), cp_strategy.merge_partial(*args))


@pytest.mark.parametrize("width,act", [(128, 0), (129, 1), (63, 2)])
def test_channel_rms_fused_activation(monkeypatch, width, act):
    from mindiesd import channel_rms_norm_act
    from mindiesd.layers import _channel_rms_norm_triton as kernel

    language = install(monkeypatch, kernel)
    language.cdiv = kernel.triton.cdiv
    monkeypatch.setattr(torch.npu, "device", nullcontext)
    x = torch.linspace(-2, 3, 2 * 64 * width).reshape(2, 64, 1, 1, width).bfloat16()
    expected = channel_rms_norm_act(x, 1e-6, (None, "silu", "relu")[act], fused=False)
    torch.testing.assert_close(kernel.launch_channel_rms(x, 1e-6, act), expected, atol=0, rtol=0)


@pytest.mark.parametrize("size,cores", [(7, 1), (1031, 2), (4099, 2)])
@pytest.mark.parametrize("scale", [-1.25, 0.0, 2.0])
def test_muls_add_body(monkeypatch, size, cores, scale):
    module = importlib.import_module("mindiesd.layers.muls_add")
    install(monkeypatch, module)
    x = torch.linspace(-2, 2, size)
    y = x.flip(0).clone() + 0.25
    out = torch.full_like(x, torch.nan)
    before = x.clone(), y.clone()
    module.muls_add_kernel[(cores,)](x, y, out, scale, size, (size + 31) // 32, BLOCK_SIZE=32)
    torch.testing.assert_close(out, x * scale + y)
    assert torch.equal(x, before[0]) and torch.equal(y, before[1])
    with pytest.raises(ValueError, match="same shape"):
        module._muls_add_triton(x, y[:-1], scale)


def test_muls_add_noncontiguous_empty_and_wide(monkeypatch):
    module = importlib.import_module("mindiesd.layers.muls_add")
    install(monkeypatch, module)
    a = torch.linspace(-2, 2, 128).reshape(1, 8, 16).transpose(1, 2)
    b = torch.linspace(-1, 1, 128).reshape(1, 16, 8)
    out = module._muls_add_triton(a, b, 0.5)
    assert out.is_contiguous()
    torch.testing.assert_close(out, a * 0.5 + b)

    empty = torch.empty((0, 16), dtype=torch.bfloat16)
    empty_out = module._muls_add_triton(empty, empty, 0.5)
    assert empty_out.shape == (0, 16) and empty_out.dtype == torch.bfloat16


@pytest.mark.parametrize("rows,width", [(1, 7), (4, 17), (7, 32)])
def test_scale_shift_and_gathers(monkeypatch, rows, width):
    module = importlib.import_module("mindiesd.layers.scale_shift")
    install(monkeypatch, module)
    x = torch.linspace(-2, 2, rows * width).reshape(1, rows, width)
    table = torch.linspace(-0.8, 0.7, 3 * width).reshape(3, width)
    shift = table.flip(0).clone()
    indices = torch.arange(rows) % 3
    scale = table[indices]
    bias = shift[indices]
    torch.testing.assert_close(module._scale_shift_triton(x, scale, bias), x * (1 + scale) + bias)
    torch.testing.assert_close(module._gather_scale_shift_triton(x, table, shift, indices), x * (1 + scale) + bias)
    value = x.flip(-1).clone()
    torch.testing.assert_close(module._gather_residual_gate_triton(x, value, table, indices), x + value * scale)
    proj = torch.cat((x, value), dim=-1)
    torch.testing.assert_close(module._swiglu_triton(proj), x * torch.nn.functional.silu(value))


def test_scale_shift_noncontiguous_bf16_and_empty(monkeypatch):
    module = importlib.import_module("mindiesd.layers.scale_shift")
    install(monkeypatch, module)
    x = torch.linspace(-2, 2, 16 * 8, dtype=torch.bfloat16).reshape(1, 8, 16).transpose(1, 2)
    value = x.flip(-1).clone()
    table = torch.linspace(-0.5, 0.5, 3 * 8, dtype=torch.bfloat16).reshape(3, 8)
    shift = table.flip(0).clone()
    indices = torch.arange(16, dtype=torch.int64) % 3

    out_ss = module._gather_scale_shift_triton(x, table, shift, indices)
    assert out_ss.is_contiguous()
    torch.testing.assert_close(out_ss, x * (1 + table[indices]) + shift[indices])

    out_rg = module._gather_residual_gate_triton(x, value, table, indices)
    assert out_rg.is_contiguous()
    torch.testing.assert_close(out_rg, x + value * table[indices])

    proj = torch.cat((x, value), dim=-1)
    out_sw = module._swiglu_triton(proj)
    expected_sw = (x.float() * torch.nn.functional.silu(value.float())).to(torch.bfloat16)
    torch.testing.assert_close(out_sw, expected_sw, rtol=0, atol=0)

    empty = torch.empty((1, 0, 8), dtype=torch.bfloat16)
    empty_idx = torch.empty((0,), dtype=torch.int64)
    assert module._scale_shift_triton(empty, empty, empty).shape == (1, 0, 8)
    assert module._gather_scale_shift_triton(empty, table, shift, empty_idx).shape == (1, 0, 8)
    assert module._gather_residual_gate_triton(empty, empty, table, empty_idx).shape == (1, 0, 8)
    assert module._swiglu_triton(torch.empty((1, 0, 16), dtype=torch.bfloat16)).shape == (1, 0, 8)


@pytest.mark.parametrize("rows,width,cores", [(1, 1, 1), (7, 17, 2), (3, 128, 1), (2, 6145, 2)])
def test_indexed_rms_body_with_storage_gaps(monkeypatch, rows, width, cores):
    module = importlib.import_module("mindiesd.layers.index_modulation")
    language = install(monkeypatch, module)
    storage = torch.full((rows, width + 7), torch.nan, dtype=torch.bfloat16)
    x = storage[:, 3 : width + 3]
    x.copy_(torch.linspace(-2, 2, rows * width).reshape(rows, width))
    weight = torch.linspace(0.8, 1.2, width).to(torch.bfloat16)
    shift = torch.linspace(-0.4, 0.6, 3 * width).reshape(3, width).to(torch.bfloat16)
    scale = torch.linspace(-0.2, 0.5, 3 * width).reshape(3, width).to(torch.bfloat16)
    indices_storage = torch.full((rows * 2,), 99, dtype=torch.int64)
    indices = indices_storage[::2]
    indices.copy_(torch.arange(rows) % 3)
    out = torch.full_like(x, torch.nan)
    weight_loads = Counter()
    original_load = language.load

    def counting_load(pointer, *args, **kwargs):
        if getattr(pointer, "tensor", None) is weight:
            weight_loads[int(language.program_id(0))] += 1
        return original_load(pointer, *args, **kwargs)

    monkeypatch.setattr(language, "load", counting_load)
    module._rms_norm_indexed_scale_shift_kernel[(cores,)](
        rows,
        width,
        1e-5,
        width,
        x,
        x.stride(0),
        weight,
        shift,
        shift.stride(0),
        scale,
        scale.stride(0),
        indices,
        indices.stride(0),
        out,
    )
    assert weight_loads == dict.fromkeys(range(cores), 1)
    xf = x.float()
    expected = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5) * weight.float()
    expected = expected * (1 + scale[indices].float()) + shift[indices].float()
    torch.testing.assert_close(out, expected.to(out.dtype), rtol=0, atol=0)
    assert torch.isnan(storage[:, :3]).all() and torch.isnan(storage[:, width + 3 :]).all()


def test_rms_norm_indexed_mx_e4m3_full_row_body(monkeypatch):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    rows, hidden = 2, 32
    x = torch.ones((rows, hidden), dtype=torch.bfloat16)
    weight = torch.ones(hidden, dtype=torch.bfloat16)
    shift = torch.ones((3, hidden), dtype=torch.bfloat16)
    scale = torch.zeros((3, hidden), dtype=torch.bfloat16)
    indices = torch.tensor([0, 2], dtype=torch.int64)
    y = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn)
    mxscale = torch.empty((rows, 1, 2), dtype=torch.uint8)
    module._rms_norm_indexed_scale_shift_dynamic_mx_quant_kernel[(rows,)](
        y,
        mxscale,
        x,
        weight,
        shift,
        scale,
        indices,
        0,
        hidden,
        1e-6,
        hidden,
        2,
        3,
        multibuffer=False,
    )
    assert torch.equal(y.float(), torch.full_like(y, 256.0, dtype=torch.float32))
    assert torch.equal(mxscale[:, 0, 0], torch.full((rows,), 120, dtype=torch.uint8))


def _mx_inputs(rows, hidden, dtype, conditions=3):
    x = torch.ones((rows, hidden), dtype=dtype)
    weight = torch.ones(hidden, dtype=dtype)
    shift = torch.ones((conditions, hidden), dtype=dtype)
    scale = torch.full((conditions, hidden), 0.125, dtype=dtype)
    indices = torch.arange(rows, dtype=torch.int64) % conditions
    return x, weight, shift, scale, indices


def _assert_uniform_mx(outputs, rows, hidden, dst_type):
    expected_y = {
        "float8_e4m3fn": 0x78,
        "float8_e5m2": 0x78,
        "float4_e2m1fn_x2": 0x66,
        "float4_e1m2fn_x2": 0x44,
    }[dst_type]
    expected_scale = {
        "float8_e4m3fn": 120,
        "float8_e5m2": 113,
        "float4_e2m1fn_x2": 126,
        "float4_e1m2fn_x2": 128,
    }[dst_type]
    width = hidden // 2 if dst_type.startswith("float4") else hidden
    assert outputs[0].shape == (rows, width)
    assert torch.equal(
        outputs[0].reshape(-1).view(torch.uint8),
        torch.full((rows * width,), expected_y, dtype=torch.uint8),
    )

    n_groups = (hidden + 31) // 32
    n_pad = (n_groups + 1) // 2 * 2
    scale = torch.zeros((rows, n_pad), dtype=torch.uint8)
    for row in range(rows):
        scale[row, :n_groups] = expected_scale
    assert outputs[1].shape == (rows, n_pad // 2, 2)
    assert torch.equal(outputs[1].reshape(-1).view(torch.uint8), scale.reshape(-1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type",
    ["float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2", "float4_e1m2fn_x2"],
)
def test_rms_norm_indexed_mx_general_multirow_body(monkeypatch, dtype, dst_type):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_mx_inputs(32, 32, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 32, 32, dst_type)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type",
    ["float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2", "float4_e1m2fn_x2"],
)
def test_rms_norm_indexed_mx_general_full_row_body(monkeypatch, dtype, dst_type):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_mx_inputs(2, 1000, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 2, 1000, dst_type)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type,hidden",
    [
        ("float8_e4m3fn", 8192),
        ("float8_e5m2", 8192),
        ("float4_e2m1fn_x2", 4098),
        ("float4_e1m2fn_x2", 4098),
    ],
)
def test_rms_norm_indexed_mx_general_tiled_body(monkeypatch, dtype, dst_type, hidden):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_mx_inputs(1, hidden, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 1, hidden, dst_type)


@pytest.mark.parametrize(
    "rows,hidden",
    [(1, 1), (128, 32), (1, 8194), (1, 32769)],
)
def test_rms_norm_indexed_mx_e4m3_branch_bodies(monkeypatch, rows, hidden):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_e4m3(
        *_mx_inputs(rows, hidden, torch.bfloat16),
        1e-6,
        "float8_e4m3fn",
    )
    _assert_uniform_mx(outputs, rows, hidden, "float8_e4m3fn")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden", [1000, 1024])
def test_rms_norm_indexed_mx_hybrid_modulation_body(monkeypatch, dtype, hidden):
    module = importlib.import_module("mindiesd.layers.rms_norm_indexed_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    modulated = []

    def quantize(value, **kwargs):
        del kwargs
        modulated.append(value.clone())
        rows, width = value.shape
        scales = torch.empty(module._mxscale_shape(rows, width), dtype=torch.uint8)
        return torch.empty((rows, width), dtype=torch.float8_e4m3fn), scales

    monkeypatch.setattr(module.torch_npu, "npu_dynamic_mx_quant", quantize)
    outputs = module._hybrid_mx(*_mx_inputs(2, hidden, dtype), 1e-6, "float8_e4m3fn")
    assert outputs[0].shape == (2, hidden)
    assert len(modulated) == 1
    torch.testing.assert_close(modulated[0], torch.full_like(modulated[0], 2.125), rtol=0, atol=0)


def test_indexed_gate_mx_e4m3_full_row_body(monkeypatch):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    rows, hidden = 2, 32
    residual = torch.ones((rows, hidden), dtype=torch.bfloat16)
    gate = torch.zeros((3, hidden), dtype=torch.bfloat16)
    branch = torch.ones((rows, hidden), dtype=torch.bfloat16)
    weight = torch.ones(hidden, dtype=torch.bfloat16)
    shift = torch.ones((3, hidden), dtype=torch.bfloat16)
    scale = torch.zeros((3, hidden), dtype=torch.bfloat16)
    indices = torch.tensor([0, 2], dtype=torch.int64)
    y = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn)
    mxscale = torch.empty((rows, 1, 2), dtype=torch.uint8)
    module._indexed_gate_rms_norm_mx_quant_kernel[(rows,)](
        y,
        mxscale,
        residual,
        gate,
        branch,
        weight,
        shift,
        scale,
        indices,
        0,
        hidden,
        1e-6,
        hidden,
        2,
        multibuffer=False,
    )
    assert torch.equal(y.float(), torch.full_like(y, 256.0, dtype=torch.float32))
    assert torch.equal(mxscale[:, 0, 0], torch.full((rows,), 120, dtype=torch.uint8))


def _gate_mx_inputs(rows, hidden, dtype, conditions=3):
    residual = torch.ones((rows, hidden), dtype=dtype)
    gate = torch.zeros((conditions, hidden), dtype=dtype)
    branch = torch.ones((rows, hidden), dtype=dtype)
    weight = torch.ones(hidden, dtype=dtype)
    shift = torch.ones((conditions, hidden), dtype=dtype)
    scale = torch.full((conditions, hidden), 0.125, dtype=dtype)
    indices = torch.arange(rows, dtype=torch.int64) % conditions
    return residual, gate, branch, weight, shift, scale, indices


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type",
    ["float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2", "float4_e1m2fn_x2"],
)
def test_indexed_gate_mx_general_multirow_body(monkeypatch, dtype, dst_type):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_gate_mx_inputs(32, 32, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 32, 32, dst_type)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type",
    ["float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2", "float4_e1m2fn_x2"],
)
def test_indexed_gate_mx_general_full_row_body(monkeypatch, dtype, dst_type):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_gate_mx_inputs(2, 1000, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 2, 1000, dst_type)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "dst_type,hidden",
    [
        ("float8_e4m3fn", 8192),
        ("float8_e5m2", 8192),
        ("float4_e2m1fn_x2", 4098),
        ("float4_e1m2fn_x2", 4098),
    ],
)
def test_indexed_gate_mx_general_tiled_body(monkeypatch, dtype, dst_type, hidden):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_general_mx(*_gate_mx_inputs(1, hidden, dtype), 1e-6, dst_type)
    _assert_uniform_mx(outputs, 1, hidden, dst_type)


@pytest.mark.parametrize(
    "rows,hidden",
    [(1, 1), (128, 32), (1, 8194), (1, 32769)],
)
def test_indexed_gate_mx_e4m3_branch_bodies(monkeypatch, rows, hidden):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    outputs = module._fused_e4m3(
        *_gate_mx_inputs(rows, hidden, torch.bfloat16),
        1e-6,
        "float8_e4m3fn",
    )
    _assert_uniform_mx(outputs, rows, hidden, "float8_e4m3fn")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden", [1000, 1024])
def test_indexed_gate_mx_hybrid_modulation_body(monkeypatch, dtype, hidden):
    module = importlib.import_module("mindiesd.layers.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant")
    install(monkeypatch, module)
    modulated = []

    def quantize(value, **kwargs):
        del kwargs
        modulated.append(value.clone())
        rows, width = value.shape
        scales = torch.empty(module._mxscale_shape(rows, width), dtype=torch.uint8)
        return torch.empty((rows, width), dtype=torch.float8_e4m3fn), scales

    monkeypatch.setattr(module.torch_npu, "npu_dynamic_mx_quant", quantize)
    outputs = module._hybrid_mx(*_gate_mx_inputs(2, hidden, dtype), 1e-6, "float8_e4m3fn")
    assert outputs[0].shape == (2, hidden)
    assert len(modulated) == 1
    torch.testing.assert_close(modulated[0], torch.full_like(modulated[0], 2.125), rtol=0, atol=0)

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
import importlib
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import mindiesd
from mindiesd import fir_resample1d
from mindiesd.layers import fir_resample1d as layers_fir_resample1d
from mindiesd.layers import is_fir_resample1d_supported
from mindiesd.layers.fir_resample1d import _fir_resample1d_npu
from mindiesd.utils import ParametersInvalid


def _independent_reference(x: torch.Tensor, fir_filter: torch.Tensor) -> torch.Tensor:
    batch, channels, input_length = x.shape
    output = torch.zeros((batch, channels, 2 * input_length), dtype=x.dtype)
    for batch_index in range(batch):
        for channel_index in range(channels):
            for output_index in range(2 * input_length):
                value = 0.0
                for tap in range(12):
                    source_position = output_index + tap - 5
                    if source_position % 2 == 0:
                        source_index = max(0, min(input_length - 1, source_position // 2))
                        value += float(x[batch_index, channel_index, source_index]) * float(fir_filter[tap])
                output[batch_index, channel_index, output_index] = value
    return output


def test_public_exports_are_stable():
    assert mindiesd.fir_resample1d is layers_fir_resample1d
    assert "fir_resample1d" in mindiesd.__all__
    assert "is_fir_resample1d_supported" in mindiesd.__all__


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 3, 7), (2, 2, 31), (1, 2, 129), (2, 3, 257)])
def test_fir_resample1d_matches_independent_reference(shape):
    generator = torch.Generator().manual_seed(2027)
    x = torch.randn(shape, generator=generator, dtype=torch.float32)
    fir_filter = torch.linspace(-0.25, 0.3, 12, dtype=torch.float32)

    expected = _independent_reference(x, fir_filter)
    actual = fir_resample1d(x, fir_filter)

    assert actual.shape == (shape[0], shape[1], 2 * shape[2])
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("tap", "expected"),
    [
        (0, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        (5, [1.0, 0.0, 2.0, 0.0, 4.0, 0.0]),
        (11, [4.0, 0.0, 4.0, 0.0, 4.0, 0.0]),
    ],
)
def test_fir_resample1d_locks_tap_order_and_phase(tap, expected):
    x = torch.tensor([[[1.0, 2.0, 4.0]]])
    fir_filter = torch.zeros(12)
    fir_filter[tap] = 1.0

    expected_tensor = torch.tensor([[expected]])
    torch.testing.assert_close(fir_resample1d(x, fir_filter), expected_tensor, rtol=0, atol=0)


def test_fir_resample1d_does_not_normalize_or_rescale_filter():
    x = torch.ones((1, 1, 3), dtype=torch.float32)
    fir_filter = torch.full((12,), 2.0, dtype=torch.float32)

    expected = _independent_reference(x, fir_filter)
    torch.testing.assert_close(fir_resample1d(x, fir_filter), expected, rtol=0, atol=0)


@pytest.mark.parametrize("special_value", [float("inf"), float("-inf"), float("nan")])
def test_fir_resample1d_nonfinite_tap_affects_only_its_phase(special_value):
    x = torch.tensor([[[1.0, 2.0, 4.0]]], dtype=torch.float32)
    fir_filter = torch.ones(12, dtype=torch.float32)
    fir_filter[0] = special_value

    expected = _independent_reference(x, fir_filter)
    actual = fir_resample1d(x, fir_filter)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.isfinite(actual[..., ::2]).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"up": 1}, "up must be"),
        ({"up": True}, "up must be"),
        ({"down": 2}, "down must be"),
        ({"padding": "reflect"}, "padding must be"),
    ],
)
def test_fir_resample1d_rejects_unsupported_options(kwargs, message):
    with pytest.raises(ParametersInvalid, match=message):
        fir_resample1d(torch.ones(1, 1, 3), torch.ones(12), **kwargs)


@pytest.mark.parametrize(
    ("x", "fir_filter", "message"),
    [
        (torch.ones(2, 3), torch.ones(12), "shape \\[B, C, T\\]"),
        (torch.ones(1, 1, 3), torch.ones(11), "exactly 12"),
        (torch.ones(1, 1, 3), torch.ones(1, 12), "exactly 12"),
        (
            torch.ones(1, 1, 3, dtype=torch.float16),
            torch.ones(12),
            "torch.float32",
        ),
        (
            torch.ones(1, 3, 4).transpose(1, 2),
            torch.ones(12),
            "contiguous",
        ),
    ],
)
def test_fir_resample1d_rejects_unsupported_metadata(x, fir_filter, message):
    with pytest.raises(ParametersInvalid, match=message):
        fir_resample1d(x, fir_filter)


def test_fir_resample1d_rejects_autograd():
    x = torch.ones(1, 2, 3, requires_grad=True)
    with pytest.raises(ParametersInvalid, match="inference-only"):
        fir_resample1d(x, torch.ones(12))


def test_fir_resample1d_rejects_non_tensor_and_empty_dimensions():
    with pytest.raises(ParametersInvalid, match="torch.Tensor"):
        fir_resample1d([1.0], torch.ones(12))
    with pytest.raises(ParametersInvalid, match="positive"):
        fir_resample1d(torch.empty(1, 1, 0), torch.ones(12))


def test_fir_resample1d_rejects_mismatched_devices():
    with pytest.raises(ParametersInvalid, match="same device"):
        fir_resample1d(torch.ones(1, 1, 1), torch.ones(12, device="meta"))


def test_fir_cpu_is_not_reported_as_optimized():
    assert not is_fir_resample1d_supported(torch.ones(1, 2, 3), torch.ones(12))
    assert not is_fir_resample1d_supported(torch.ones(1, 2, 3), torch.ones(11))


def test_triton_ascend_capability_uses_target_device(monkeypatch):
    fir_module = importlib.import_module("mindiesd.layers.fir_resample1d")
    triton_utils = importlib.import_module("mindiesd.layers.triton_utils")
    calls = []

    def get_device_properties(index):
        calls.append(index)
        return {"num_vectorcore": 48}

    fake_triton = SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=get_device_properties))
            )
        )
    )
    monkeypatch.setattr(fir_module, "_HAS_TRITON", True)
    monkeypatch.setattr(triton_utils, "triton", fake_triton)
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "device", lambda _device: contextlib.nullcontext())
    monkeypatch.setattr(torch.npu, "current_device", lambda: 3)
    fir_module._TRITON_ASCEND_DEVICES.clear()
    fir_module._VECTORCORE_COUNTS.clear()

    device = type("FakeNpuDevice", (), {"type": "npu", "index": 3})()
    assert fir_module._is_triton_ascend_available(device)
    assert fir_module._get_vectorcore_num(device) == 48
    assert calls == [3]
    fir_module._TRITON_ASCEND_DEVICES.clear()
    fir_module._VECTORCORE_COUNTS.clear()


def test_triton_ascend_capability_rejects_non_ascend_properties(monkeypatch):
    fir_module = importlib.import_module("mindiesd.layers.fir_resample1d")
    triton_utils = importlib.import_module("mindiesd.layers.triton_utils")
    fake_triton = SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=lambda _index: {}))
            )
        )
    )
    monkeypatch.setattr(fir_module, "_HAS_TRITON", True)
    monkeypatch.setattr(triton_utils, "triton", fake_triton)
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "device", lambda _device: contextlib.nullcontext())
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    fir_module._TRITON_ASCEND_DEVICES.clear()
    fir_module._VECTORCORE_COUNTS.clear()

    device = type("FakeNpuDevice", (), {"type": "npu", "index": 0})()
    assert not fir_module._is_triton_ascend_available(device)
    assert device not in fir_module._TRITON_ASCEND_DEVICES
    fir_module._TRITON_ASCEND_DEVICES.clear()
    fir_module._VECTORCORE_COUNTS.clear()


def test_fir_fake_shape_dtype_and_device():
    x = torch.empty((2, 3, 7), dtype=torch.float32, device="meta")
    result = _fir_resample1d_npu(x, torch.empty(12, device="meta"))
    assert result.shape == (2, 3, 14)
    assert result.dtype == x.dtype
    assert result.device.type == "meta"


def test_fir_fake_tensor_mode_preserves_metadata():
    with FakeTensorMode():
        x = torch.empty((2, 3, 7), dtype=torch.float32)
        result = _fir_resample1d_npu(x, torch.empty(12))
    assert result.shape == (2, 3, 14)
    assert result.dtype == x.dtype


def test_fir_fake_supports_total_output_larger_than_int32_index_range():
    x = torch.empty((3, 1, 2**29), dtype=torch.float32, device="meta")
    result = _fir_resample1d_npu(x, torch.empty(12, device="meta"))
    assert result.shape == (3, 1, 2**30)
    assert result.numel() > 2**31


def test_fir_accepts_maximum_safe_row_output_length():
    max_output_length = (1 << 31) - 12
    x = torch.empty((1, 1, max_output_length // 2), dtype=torch.float32, device="meta")
    result = fir_resample1d(x, torch.empty(12, device="meta"))
    assert result.shape == (1, 1, max_output_length)


def test_fir_rejects_row_output_beyond_safe_int32_index_domain():
    max_output_length = (1 << 31) - 12
    x = torch.empty((1, 1, max_output_length // 2 + 1), dtype=torch.float32, device="meta")
    with pytest.raises(ParametersInvalid, match=r"2\*T must not exceed"):
        fir_resample1d(x, torch.empty(12, device="meta"))


def test_private_fir_npu_op_rejects_invalid_filter_metadata():
    x = torch.empty((1, 1, 3), device="meta")
    with pytest.raises(ParametersInvalid, match="exactly 12"):
        _fir_resample1d_npu(x, torch.empty(11, device="meta"))


def test_private_fir_npu_op_rejects_cpu():
    with pytest.raises(RuntimeError, match="requires Ascend NPU"):
        _fir_resample1d_npu(torch.ones(1, 1, 1), torch.ones(12))


def _install_fir_kernel_cpu(monkeypatch):
    fir_module = importlib.import_module("mindiesd.layers.fir_resample1d")
    if not hasattr(fir_module, "fir_resample1d_kernel"):
        pytest.fail("fir_resample1d_kernel is missing from mindiesd.layers.fir_resample1d")

    from UT.kernel_unit.triton_cpu import install

    language = install(monkeypatch, fir_module)
    monkeypatch.setattr(
        language,
        "arange",
        lambda start, end: torch.arange(start, end, dtype=torch.int32),
    )
    monkeypatch.setattr(
        language,
        "num_programs",
        lambda axis=0: torch.tensor(language.grid[axis], dtype=torch.int32),
    )
    return fir_module, language


@pytest.mark.parametrize("shape", [(1, 2, 129), (2, 3, 257)])
def test_fir_resample1d_kernel_hoists_filter_loads_across_output_blocks(monkeypatch, shape):
    generator = torch.Generator().manual_seed(2028)
    x = torch.randn(shape, generator=generator, dtype=torch.float32).contiguous()
    fir_filter = torch.linspace(-0.35, 0.45, 12, dtype=torch.float32)
    expected = _independent_reference(x, fir_filter)

    fir_module, language = _install_fir_kernel_cpu(monkeypatch)
    original_load = language.load
    filter_vector_loads = 0

    def counting_load(pointer, mask=None, other=0, boundary_check=(), **kwargs):
        nonlocal filter_vector_loads
        if getattr(pointer, "tensor", None) is fir_filter and torch.as_tensor(pointer.offset).ndim >= 1:
            filter_vector_loads += 1
        return original_load(pointer, mask=mask, other=other, boundary_check=boundary_check, **kwargs)

    monkeypatch.setattr(language, "load", counting_load)

    batch, channels, input_length = x.shape
    output_length = 2 * input_length
    block_size = 64
    grid_size = 2
    time_blocks = (output_length + block_size - 1) // block_size
    n_blocks = batch * channels * time_blocks
    assert n_blocks > grid_size

    out = torch.full((batch, channels, output_length), torch.nan, dtype=torch.float32)
    fir_module.fir_resample1d_kernel[(grid_size,)](
        x,
        fir_filter,
        out,
        input_length,
        output_length,
        time_blocks,
        n_blocks,
        phase_taps=fir_module._PHASE_TAPS,
        left_offset=fir_module._LEFT_OFFSET,
        block_size=block_size,
    )
    assert filter_vector_loads == grid_size * fir_module._PHASE_TAPS
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


def test_fir_resample1d_kernel_tail_block_uses_int64_indices_near_max_length(monkeypatch):
    fir_module, language = _install_fir_kernel_cpu(monkeypatch)

    output_length = fir_module._MAX_OUTPUT_LENGTH
    input_length = output_length // 2
    block_size = fir_module._BLOCK_SIZE
    time_blocks = (output_length + block_size - 1) // block_size
    last_block = time_blocks - 1
    output_base = last_block * block_size
    valid_lanes = output_length - output_base
    assert 0 < valid_lanes < block_size

    fir_filter = torch.linspace(-0.35, 0.45, fir_module._FILTER_TAPS, dtype=torch.float32)
    src_start = (output_base - fir_module._LEFT_OFFSET) // 2
    x_tail = torch.linspace(-1.0, 1.0, input_length - src_start, dtype=torch.float32)
    out_tail = torch.full((block_size,), torch.nan, dtype=torch.float32)

    original_load = language.load
    original_minimum = language.minimum
    recorded_source_indices = []
    recorded_x_offsets = []
    recorded_store = []

    def tracking_minimum(left, right, **kwargs):
        left_tensor = torch.as_tensor(left)
        recorded_source_indices.append(left_tensor.clone())
        return original_minimum(left, right, **kwargs)

    def tail_load(pointer, mask=None, other=0, boundary_check=(), **kwargs):
        if getattr(pointer, "tensor", None) is x_tail:
            offset = torch.as_tensor(pointer.offset)
            recorded_x_offsets.append(offset.clone())
            mask_tensor = torch.broadcast_to(mask, offset.shape)
            result = torch.full(offset.shape, other, dtype=x_tail.dtype)
            rel_idx = offset[mask_tensor] - src_start
            assert torch.all((rel_idx >= 0) & (rel_idx < x_tail.numel()))
            result[mask_tensor] = x_tail[rel_idx]
            return result
        return original_load(pointer, mask=mask, other=other, boundary_check=boundary_check, **kwargs)

    def tail_store(pointer, value, mask=None, boundary_check=()):
        offset = torch.as_tensor(pointer.offset)
        mask_tensor = torch.broadcast_to(mask, offset.shape)
        recorded_store.append((offset.clone(), mask_tensor.clone()))
        rel_idx = offset[mask_tensor] - output_base
        assert torch.all((rel_idx >= 0) & (rel_idx < valid_lanes))
        out_tail[rel_idx] = value.to(out_tail.dtype)[mask_tensor]

    monkeypatch.setattr(language, "program_id", lambda axis=0: torch.tensor(last_block, dtype=torch.int32))
    monkeypatch.setattr(language, "minimum", tracking_minimum)
    monkeypatch.setattr(language, "load", tail_load)
    monkeypatch.setattr(language, "store", tail_store)

    fir_module.fir_resample1d_kernel[(1,)](
        x_tail,
        fir_filter,
        out_tail,
        input_length,
        output_length,
        time_blocks,
        time_blocks,
        phase_taps=fir_module._PHASE_TAPS,
        left_offset=fir_module._LEFT_OFFSET,
        block_size=block_size,
    )

    assert len(recorded_source_indices) == fir_module._PHASE_TAPS
    assert len(recorded_x_offsets) == fir_module._PHASE_TAPS
    assert len(recorded_store) == 1

    lanes_i64 = torch.arange(block_size, dtype=torch.int64)
    expected_output_index = output_base + lanes_i64
    tap_offset_i64 = (lanes_i64 + 1) % 2
    expected_tail = torch.zeros(valid_lanes, dtype=torch.float32)
    crossed_int32_max = False
    for phase_tap, (src_idx, x_offset) in enumerate(zip(recorded_source_indices, recorded_x_offsets)):
        expected_tap = 2 * phase_tap + tap_offset_i64
        expected_sum = expected_output_index + expected_tap
        if int(expected_sum.max()) > (1 << 31) - 1:
            crossed_int32_max = True
        expected_src_idx = (expected_sum - fir_module._LEFT_OFFSET) // 2
        expected_clamped = expected_src_idx.clamp(0, input_length - 1)
        assert src_idx.dtype == torch.int64
        assert torch.equal(src_idx, expected_src_idx)
        assert x_offset.dtype == torch.int64
        assert torch.equal(x_offset, expected_clamped)
        expected_tail += x_tail[expected_clamped[:valid_lanes] - src_start] * fir_filter[expected_tap[:valid_lanes]]

    assert crossed_int32_max
    store_offset, store_mask = recorded_store[0]
    assert store_offset.dtype == torch.int64
    assert torch.equal(store_offset, expected_output_index)
    assert torch.equal(store_mask, lanes_i64 < valid_lanes)
    torch.testing.assert_close(out_tail[:valid_lanes], expected_tail, rtol=1e-6, atol=1e-6)
    assert torch.isnan(out_tail[valid_lanes:]).all()

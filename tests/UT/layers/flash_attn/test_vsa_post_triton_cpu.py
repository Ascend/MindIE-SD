# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Mulan PSL v2. See LICENSE in the project root.

# pylint: disable=redefined-outer-name  # pytest fixtures are requested by parameter name.

"""CPU unit tests for VSA post-processing dispatch, validation and guards."""

import contextlib

import pytest
import torch

from mindiesd.layers.flash_attn import _vsa_post_triton as post


class _FakeDevice:
    def __init__(self, kind):
        self.type = kind

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and self.type == other.type

    def __hash__(self):
        return hash(self.type)


class _FakeTensor:
    def __init__(
        self,
        shape,
        dtype=torch.bfloat16,
        device="npu",
        *,
        contiguous=True,
        requires_grad=False,
        layout=None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = _FakeDevice(device)
        self.layout = torch.strided if layout is None else layout
        self.requires_grad = requires_grad
        self.ndim = len(self.shape)
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous


class _KernelRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _valid_post_inputs(rows=256):
    blocks = rows // 128
    fine = _FakeTensor((1, 1, rows, 128))
    denominator = _FakeTensor((1, 1, rows, 1), dtype=torch.float32)
    normalizable = _FakeTensor((1, 1, rows, 1), dtype=torch.bool)
    coarse = _FakeTensor((1, blocks, 1, 128))
    gate = _FakeTensor((1, rows, 1, 128))
    return fine, denominator, normalizable, coarse, gate


@pytest.fixture
def fuse_env(monkeypatch):
    monkeypatch.setattr(post.torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(post.torch, "Tensor", _FakeTensor)
    monkeypatch.setattr(post.torch, "is_grad_enabled", lambda: True)
    monkeypatch.setattr(post.torch.npu, "device", lambda *_: contextlib.nullcontext(), raising=False)
    monkeypatch.setattr(post.torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(post, "_TRITON_ON_ASCEND", True)
    monkeypatch.setattr(post, "is_a5_device", lambda: True)


@pytest.fixture
def launch_env(monkeypatch):
    monkeypatch.setattr(post, "_TRITON_ON_ASCEND", True)
    monkeypatch.setattr(post, "get_vectorcore_num", lambda: 4)
    monkeypatch.setattr(post.torch.npu, "device", lambda *_: contextlib.nullcontext(), raising=False)
    monkeypatch.setattr(post.torch_npu, "get_npu_format", lambda _tensor: 0, raising=False)
    recorder = _KernelRecorder()
    monkeypatch.setattr(post, "_fused_vsa_post", recorder, raising=False)
    output = object()
    empty_calls = []

    def fake_empty(*args, **kwargs):
        empty_calls.append((args, kwargs))
        return output

    monkeypatch.setattr(post.torch, "empty", fake_empty)
    return recorder, output, empty_calls


@pytest.mark.parametrize(
    "compiling, triton_on, device",
    [
        (True, True, "npu"),
        (False, False, "npu"),
        (False, True, "cpu"),
    ],
)
def test_can_fuse_vsa_post_disabled_paths(monkeypatch, compiling, triton_on, device):
    monkeypatch.setattr(post.torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(post, "_TRITON_ON_ASCEND", triton_on)
    tensor = _FakeTensor((1, 128, 1, 128), device=device)
    assert post.can_fuse_vsa_post(tensor, tensor, tensor, tensor) is False


def test_can_fuse_vsa_post_accepts_supported_metadata(fuse_env):
    x = _FakeTensor((1, 256, 1, 128))
    assert post.can_fuse_vsa_post(x, x, x, x) is True


@pytest.mark.parametrize(
    "case",
    [
        "type",
        "device",
        "shape",
        "layout",
        "dtype",
        "batch",
        "heads",
        "width",
        "rows",
        "grad",
        "a5",
        "capturing",
    ],
)
def test_can_fuse_vsa_post_rejects_unsupported_inputs(monkeypatch, fuse_env, case):
    x = _FakeTensor((1, 128, 1, 128))
    q = k = v = g = x
    if case == "type":
        g = object()
    elif case == "device":
        g = _FakeTensor((1, 128, 1, 128), device="other")
    elif case == "shape":
        g = _FakeTensor((1, 256, 1, 128))
    elif case == "layout":
        g = _FakeTensor((1, 128, 1, 128), layout=torch.sparse_coo)
    elif case == "dtype":
        g = _FakeTensor((1, 128, 1, 128), dtype=torch.float16)
    elif case == "batch":
        x = _FakeTensor((2, 128, 1, 128))
        q = k = v = g = x
    elif case == "heads":
        x = _FakeTensor((1, 128, 2, 128))
        q = k = v = g = x
    elif case == "width":
        x = _FakeTensor((1, 128, 1, 64))
        q = k = v = g = x
    elif case == "rows":
        x = _FakeTensor((1, 0, 1, 128))
        q = k = v = g = x
    elif case == "grad":
        g = _FakeTensor((1, 128, 1, 128), requires_grad=True)
    elif case == "a5":
        monkeypatch.setattr(post, "is_a5_device", lambda: False)
    else:
        monkeypatch.setattr(post.torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
    assert post.can_fuse_vsa_post(q, k, v, g) is False


def test_fused_vsa_post_launches_with_padding(launch_env):
    recorder, output, empty_calls = launch_env
    args = _valid_post_inputs(rows=256)
    result = post.fused_vsa_post(*args)
    assert result is output
    assert len(empty_calls) == 1
    assert len(recorder.calls) == 1
    grid, call_args, call_kwargs = recorder.calls[0]
    assert grid == (4,)
    assert call_args == (*args, output, 256)
    assert call_kwargs == {"APPLY_PADDING_CORRECTION": True}


def test_fused_vsa_mul_add_launches_without_padding(launch_env):
    recorder, output, _ = launch_env
    rows, blocks = 256, 2
    fine = _FakeTensor((1, rows, 1, 128))
    coarse = _FakeTensor((1, 1, blocks, 128))
    gate = _FakeTensor((1, rows, 1, 128))
    result = post.fused_vsa_mul_add(fine, coarse, gate)
    assert result is output
    assert len(recorder.calls) == 1
    grid, call_args, call_kwargs = recorder.calls[0]
    assert grid == (4,)
    assert call_args == (fine, None, None, coarse, gate, output, rows)
    assert call_kwargs == {"APPLY_PADDING_CORRECTION": False}


@pytest.mark.parametrize(
    "case",
    [
        "triton_off",
        "cpu_gate",
        "ndim",
        "rows_zero",
        "rows_odd",
        "gate_shape",
        "fine_shape",
        "coarse_shape",
        "dtype",
        "den_shape",
        "normalizable_shape",
        "den_dtype",
        "normalizable_dtype",
        "device_mismatch",
        "non_contiguous",
        "npu_format",
    ],
)
def test_fused_vsa_post_returns_none_for_unsupported_inputs(monkeypatch, launch_env, case):
    recorder, _, _ = launch_env
    fine, denominator, normalizable, coarse, gate = _valid_post_inputs(rows=256)
    if case == "triton_off":
        monkeypatch.setattr(post, "_TRITON_ON_ASCEND", False)
    elif case == "cpu_gate":
        gate = _FakeTensor((1, 256, 1, 128), device="cpu")
    elif case == "ndim":
        gate = _FakeTensor((1, 256, 1))
    elif case == "rows_zero":
        fine, denominator, normalizable, coarse, gate = _valid_post_inputs(rows=0)
    elif case == "rows_odd":
        fine, denominator, normalizable, coarse, gate = _valid_post_inputs(rows=192)
    elif case == "gate_shape":
        gate = _FakeTensor((1, 256, 1, 64))
    elif case == "fine_shape":
        fine = _FakeTensor((1, 256, 1, 128))
    elif case == "coarse_shape":
        coarse = _FakeTensor((1, 3, 1, 128))
    elif case == "dtype":
        fine = _FakeTensor((1, 1, 256, 128), dtype=torch.float32)
    elif case == "den_shape":
        denominator = _FakeTensor((1, 256, 1, 1), dtype=torch.float32)
    elif case == "normalizable_shape":
        normalizable = _FakeTensor((1, 1, 128, 1), dtype=torch.bool)
    elif case == "den_dtype":
        denominator = _FakeTensor((1, 1, 256, 1), dtype=torch.float16)
    elif case == "normalizable_dtype":
        normalizable = _FakeTensor((1, 1, 256, 1), dtype=torch.int8)
    elif case == "device_mismatch":
        coarse = _FakeTensor((1, 2, 1, 128), device="other")
    elif case == "non_contiguous":
        fine = _FakeTensor((1, 1, 256, 128), contiguous=False)
    else:
        monkeypatch.setattr(post.torch_npu, "get_npu_format", lambda _tensor: 99, raising=False)
    assert post.fused_vsa_post(fine, denominator, normalizable, coarse, gate) is None
    assert recorder.calls == []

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

"""Host-side validation and device dispatch for indexed RMSNorm."""

from contextlib import contextmanager, nullcontext
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch

from tests.ops.layers.index_modulation.index_modulation_accuracy_common import EPS, make_inputs


@pytest.mark.parametrize("rows", [0, 2], ids=["empty-rows", "nonempty-rows"])
@pytest.mark.parametrize("hidden_size", [0, 8193, 16384])
def test_invalid_hidden_size(rows, hidden_size, monkeypatch, contract_dut):
    dut = contract_dut

    # Invalid block widths must be rejected even when no rows need processing.
    x = torch.empty((rows, hidden_size), dtype=torch.bfloat16)
    weight = torch.empty(hidden_size, dtype=torch.bfloat16)
    shift = torch.empty((1, hidden_size), dtype=torch.bfloat16)
    scale = torch.empty((1, hidden_size), dtype=torch.bfloat16)
    indices = torch.zeros(rows, dtype=torch.int64)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Invalid hidden_size must be rejected before output allocation or device queries")

    monkeypatch.setattr(dut.torch, "empty", unexpected_call)
    monkeypatch.setattr(dut, "_get_num_vector_cores", unexpected_call)
    with pytest.raises(ValueError, match="hidden_size"):
        dut.rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, EPS)


@pytest.fixture(name="contract_dut")
def fixture_contract_dut(monkeypatch):
    """Load real host validation without initializing Triton or the NPU package."""
    utils_name = "_index_modulation_contract.triton_utils"
    utils = types.ModuleType(utils_name)
    utils._HAS_TRITON = True
    utils.get_vectorcore_num = lambda: 1
    utils.triton = types.SimpleNamespace(jit=lambda function: function)
    utils.tl = types.SimpleNamespace(constexpr=object)
    runtime = types.ModuleType("triton.runtime")
    runtime.driver = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, utils_name, utils)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
    path = Path(__file__).resolve().parents[5] / "mindiesd/layers/index_modulation.py"
    spec = importlib.util.spec_from_file_location("_index_modulation_contract.index_modulation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forbid_launch(monkeypatch, dut):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid inputs must be rejected before allocation, device query or launch")

    monkeypatch.setattr(dut.torch, "empty", unexpected)
    monkeypatch.setattr(dut, "_get_num_vector_cores", unexpected)
    monkeypatch.setattr(dut, "_rms_norm_indexed_scale_shift_kernel", unexpected, raising=False)


@pytest.mark.parametrize("launch_fails", [False, True])
@pytest.mark.parametrize("device_name", ["Ascend910B", "Ascend950"])
def test_launch_device_context(contract_dut, monkeypatch, launch_fails, device_name):
    """Check dispatch and restoration on CPU, including a kernel launch error."""
    active_device = 0
    target = types.SimpleNamespace(type="npu", index=1)
    tensor = types.SimpleNamespace(shape=(3, 16), dtype=torch.bfloat16, device=target, stride=lambda dim: 16)
    output = object()
    launches = []

    @contextmanager
    def device_context(device):
        nonlocal active_device
        previous = active_device
        active_device = getattr(device, "index", device)
        try:
            yield
        finally:
            active_device = previous

    def core_count(device):
        assert active_device == device.index == 1
        return 2

    class Kernel:
        def __getitem__(self, grid):
            assert grid == (2,)
            return self.launch

        @staticmethod
        def launch(**kwargs):
            assert active_device == 1
            assert kwargs["x_ptr"] is tensor and kwargs["output_ptr"] is output
            launches.append(kwargs)
            if launch_fails:
                raise RuntimeError("simulated launch failure")

    # The plugin can be installed on 910B, or absent on 950. Both use Triton.
    def unexpected_native(*args):
        pytest.fail("The Triton fallback must not launch the AscendC kernel")

    def get_device_name(device):
        assert device_name == "Ascend910B", "An absent native op needs no device query for Triton"
        assert active_device == getattr(device, "index", device)
        return device_name

    native = unexpected_native if device_name == "Ascend910B" else None
    monkeypatch.setattr(contract_dut.torch.ops.mindiesd, "eagle_rms_norm_indexed_scale_shift", native, raising=False)
    monkeypatch.setattr(contract_dut, "_check_inputs", lambda *args: None)
    monkeypatch.setattr(contract_dut.torch, "empty", lambda *args, **kwargs: output)
    monkeypatch.setattr(
        contract_dut.torch,
        "npu",
        types.SimpleNamespace(device=device_context, get_device_name=get_device_name),
        raising=False,
    )
    monkeypatch.setattr(contract_dut, "_get_num_vector_cores", core_count)
    monkeypatch.setattr(contract_dut, "_rms_norm_indexed_scale_shift_kernel", Kernel())
    if launch_fails:
        with pytest.raises(RuntimeError, match="simulated launch failure"):
            contract_dut.rms_norm_indexed_scale_shift(tensor, tensor, tensor, tensor, tensor, EPS)
    else:
        assert contract_dut.rms_norm_indexed_scale_shift(tensor, tensor, tensor, tensor, tensor, EPS) is output
    assert len(launches) == 1
    assert active_device == 0


@pytest.mark.parametrize(
    "invalid",
    [
        "x_rank",
        "weight_shape",
        "shift_rank",
        "scale_shape",
        "table_width",
        "empty_groups",
        "indices_rank",
        "indices_length",
        "indices_dtype",
        "x_dtype",
        "weight_dtype",
        "shift_dtype",
        "scale_dtype",
        "device",
        "zero_eps",
        "negative_eps",
        "nan_eps",
        "inf_eps",
        "overflow_eps",
        "underflow_eps",
    ],
)
def test_invalid_contract(contract_dut, monkeypatch, invalid):
    inputs = list(make_inputs(3, 16, 3, torch.bfloat16, "cpu", "uniform"))
    eps = EPS
    if invalid == "x_rank":
        inputs[0] = inputs[0].reshape(1, 3, 16)
    elif invalid == "weight_shape":
        inputs[1] = inputs[1][:-1]
    elif invalid == "shift_rank":
        inputs[2] = inputs[2].flatten()
    elif invalid == "scale_shape":
        inputs[3] = inputs[3][:-1]
    elif invalid == "table_width":
        inputs[2], inputs[3] = inputs[2][:, :-1], inputs[3][:, :-1]
    elif invalid == "empty_groups":
        inputs[2], inputs[3] = inputs[2][:0], inputs[3][:0]
    elif invalid == "indices_rank":
        inputs[4] = inputs[4].reshape(3, 1)
    elif invalid == "indices_length":
        inputs[4] = inputs[4][:-1]
    elif invalid == "indices_dtype":
        inputs[4] = inputs[4].float()
    elif invalid in ("x_dtype", "weight_dtype", "shift_dtype", "scale_dtype"):
        index = ("x_dtype", "weight_dtype", "shift_dtype", "scale_dtype").index(invalid)
        inputs[index] = inputs[index].half()
    elif invalid == "device":
        inputs[1] = inputs[1].to("meta")
    else:
        eps = {
            "zero_eps": 0.0,
            "negative_eps": -1.0,
            "nan_eps": float("nan"),
            "inf_eps": float("inf"),
            "overflow_eps": 1e40,
            "underflow_eps": 1e-50,
        }[invalid]
    forbid_launch(monkeypatch, contract_dut)
    with pytest.raises(ValueError):
        contract_dut.rms_norm_indexed_scale_shift(*inputs, eps)


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("index", range(4), ids=["x", "weight", "shift", "scale"])
def test_invalid_last_stride(contract_dut, monkeypatch, rows, index):
    inputs = list(make_inputs(rows, 16, 3, torch.bfloat16, "cpu", "uniform"))
    shape = (*inputs[index].shape[:-1], 32)
    inputs[index] = torch.empty(shape, dtype=torch.bfloat16)[..., ::2]
    forbid_launch(monkeypatch, contract_dut)
    with pytest.raises(ValueError, match="last dimension"):
        contract_dut.rms_norm_indexed_scale_shift(*inputs, EPS)


def test_reject_cpu_execution(contract_dut, monkeypatch):
    inputs = make_inputs(3, 16, 3, torch.bfloat16, "cpu", "uniform")
    forbid_launch(monkeypatch, contract_dut)
    with pytest.raises(ValueError, match="NPU"):
        contract_dut.rms_norm_indexed_scale_shift(*inputs, EPS)


@pytest.mark.parametrize("launch_fails", [False, True])
def test_a5_dispatch_without_triton(contract_dut, monkeypatch, launch_fails):
    """A5 dispatch uses the input device and restores the caller even on failure."""
    active = 0
    target = types.SimpleNamespace(type="npu", index=1)
    tensor = types.SimpleNamespace(shape=(2, 5376), device=target)
    tensor.contiguous = lambda: tensor
    output = object()
    calls = []

    @contextmanager
    def device_context(device):
        nonlocal active
        previous = active
        active = getattr(device, "index", device)
        try:
            yield
        finally:
            active = previous

    def native(*args):
        assert active == 1
        calls.append(args)
        if launch_fails:
            raise RuntimeError("simulated Eagle failure")
        return output

    monkeypatch.setattr(contract_dut, "_check_inputs", lambda *args: None)
    monkeypatch.setattr(contract_dut.torch.ops.mindiesd, "eagle_rms_norm_indexed_scale_shift", native, raising=False)
    monkeypatch.setattr(contract_dut, "_HAS_TRITON", False)

    def get_device_name(device):
        assert active == getattr(device, "index", device) == 1
        return "Ascend950"

    npu = types.SimpleNamespace(device=device_context, get_device_name=get_device_name)
    monkeypatch.setattr(contract_dut.torch, "npu", npu, raising=False)
    forbid_launch(monkeypatch, contract_dut)
    x = types.SimpleNamespace(shape=tensor.shape, device=target)
    args = (x, tensor, tensor, tensor, tensor, EPS)
    if launch_fails:
        with pytest.raises(RuntimeError, match="simulated Eagle failure"):
            contract_dut.rms_norm_indexed_scale_shift(*args)
    else:
        assert contract_dut.rms_norm_indexed_scale_shift(*args) is output
    assert calls == [args]
    assert active == 0


@pytest.mark.parametrize("device_name", ["Ascend950", "Ascend910B"])
def test_empty_rows_without_either_backend(contract_dut, monkeypatch, device_name):
    empty = torch.empty((0, 16), dtype=torch.bfloat16)
    tensor = types.SimpleNamespace(
        shape=empty.shape, device=types.SimpleNamespace(type="npu"), new_empty=empty.new_empty
    )
    npu = types.SimpleNamespace(device=lambda _: nullcontext(), get_device_name=lambda _: device_name)
    monkeypatch.setattr(contract_dut.torch, "npu", npu, raising=False)
    monkeypatch.setattr(contract_dut, "_check_inputs", lambda *args: None)
    monkeypatch.setattr(contract_dut, "_HAS_TRITON", False)
    monkeypatch.setattr(contract_dut.torch.ops.mindiesd, "eagle_rms_norm_indexed_scale_shift", None, raising=False)
    forbid_launch(monkeypatch, contract_dut)
    args = (tensor, tensor, tensor, tensor, tensor, EPS)
    if device_name == "Ascend950":
        result = contract_dut.rms_norm_indexed_scale_shift(*args)
        assert result.shape == empty.shape and result.dtype == empty.dtype and result.is_contiguous()
    else:
        with pytest.raises(RuntimeError, match="requires triton"):
            contract_dut.rms_norm_indexed_scale_shift(*args)


def _make_fake_npu(initial_device=0, get_device_name=None):
    state = {"active": initial_device, "switches": []}

    @contextmanager
    def device_context(device_index):
        state["switches"].append(device_index)
        previous = state["active"]
        state["active"] = device_index
        try:
            yield
        finally:
            state["active"] = previous

    npu = types.SimpleNamespace(device=device_context, current_device=lambda: state["active"])
    if get_device_name is not None:
        npu.get_device_name = get_device_name
    return npu, state


def test_device_name_cache_per_device_and_errors(contract_dut, monkeypatch):
    """Device-family checks are cached per device, independent of Triton, and never cache errors."""
    queries = []

    def get_device_name(device_index):
        assert state["active"] == device_index
        queries.append(device_index)
        return "Ascend950" if device_index == 1 else "Ascend910B"

    npu, state = _make_fake_npu(initial_device=0, get_device_name=get_device_name)
    monkeypatch.setattr(contract_dut.torch, "npu", npu, raising=False)
    monkeypatch.setattr(contract_dut, "_HAS_TRITON", False)

    dev0 = types.SimpleNamespace(type="npu", index=0)
    dev1 = types.SimpleNamespace(type="npu", index=1)
    dev_default = types.SimpleNamespace(type="npu", index=None)
    assert contract_dut._is_ascend950_device(contract_dut._resolve_device_index(dev0)) is False
    assert contract_dut._is_ascend950_device(contract_dut._resolve_device_index(dev_default)) is False
    assert contract_dut._is_ascend950_device(contract_dut._resolve_device_index(dev1)) is True
    assert contract_dut._is_ascend950_device(contract_dut._resolve_device_index(dev1)) is True
    assert queries == [0, 1]
    assert state["active"] == 0
    assert state["switches"] == [1]

    contract_dut._cached_is_ascend950_device.cache_clear()
    attempts = []

    def flaky_get_device_name(device_index):
        attempts.append(device_index)
        if len(attempts) == 1:
            raise RuntimeError("transient device name failure")
        return "Ascend910B"

    monkeypatch.setattr(contract_dut.torch.npu, "get_device_name", flaky_get_device_name)
    with pytest.raises(RuntimeError, match="transient device name failure"):
        contract_dut._is_ascend950_device(0)
    assert contract_dut._is_ascend950_device(0) is False
    assert contract_dut._is_ascend950_device(0) is False
    assert attempts == [0, 0]


def test_vector_core_count_cache_per_device_and_errors(contract_dut, monkeypatch):
    """Vector core queries are cached per device index, respect current device, and never cache errors."""
    current = 0
    queries = []

    def get_properties(device_index):
        queries.append(device_index)
        return {"num_vectorcore": 40 if device_index == 0 else 56}

    driver = types.SimpleNamespace(
        active=types.SimpleNamespace(
            get_current_device=lambda: current,
            utils=types.SimpleNamespace(get_device_properties=get_properties),
        )
    )
    monkeypatch.setattr(contract_dut, "driver", driver, raising=False)

    dev0 = types.SimpleNamespace(type="npu", index=0)
    dev1 = types.SimpleNamespace(type="npu", index=1)
    dev_default = types.SimpleNamespace(type="npu", index=None)

    assert contract_dut._get_num_vector_cores(dev0) == 40
    assert contract_dut._get_num_vector_cores(dev0) == 40
    assert contract_dut._get_num_vector_cores(dev_default) == 40
    assert contract_dut._get_num_vector_cores(dev1) == 56
    assert contract_dut._get_num_vector_cores(dev1) == 56
    current = 1
    assert contract_dut._get_num_vector_cores(dev_default) == 56
    assert queries == [0, 1]

    contract_dut._cached_num_vector_cores.cache_clear()
    attempts = []

    def flaky_properties(device_index):
        attempts.append(device_index)
        if len(attempts) == 1:
            return {"num_vectorcore": 0}
        if len(attempts) == 2:
            raise RuntimeError("transient property failure")
        return {"num_vectorcore": 40}

    monkeypatch.setattr(driver.active.utils, "get_device_properties", flaky_properties)
    with pytest.raises(RuntimeError, match="Invalid Vector core count"):
        contract_dut._get_num_vector_cores(dev0)
    with pytest.raises(RuntimeError, match="transient property failure"):
        contract_dut._get_num_vector_cores(dev0)
    assert contract_dut._get_num_vector_cores(dev0) == 40
    assert contract_dut._get_num_vector_cores(dev0) == 40
    assert attempts == [0, 0, 0]

    monkeypatch.setattr(contract_dut, "_HAS_TRITON", False)
    with pytest.raises(RuntimeError, match="triton is required"):
        contract_dut._get_num_vector_cores(dev0)


def test_npu_device_context_skips_switch_on_current_device(contract_dut, monkeypatch):
    """Avoid redundant torch.npu.device switches when already on the target device."""
    npu, state = _make_fake_npu(initial_device=0)
    monkeypatch.setattr(contract_dut.torch, "npu", npu, raising=False)

    with contract_dut._npu_device_context(None):
        assert state["active"] == 0
    with contract_dut._npu_device_context(0):
        assert state["active"] == 0
    assert not state["switches"]
    with contract_dut._npu_device_context(1):
        assert state["active"] == 1
    assert state["active"] == 0
    assert state["switches"] == [1]

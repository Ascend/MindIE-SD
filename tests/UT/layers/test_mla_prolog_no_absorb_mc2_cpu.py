# SPDX-License-Identifier: Apache-2.0
"""CPU tests for CP2 dispatch, without submitting a collective."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

op = importlib.import_module("mindiesd.layers.mla_prolog_no_absorb_mc2")


@pytest.fixture(name="case")
def dispatch_case(monkeypatch):
    device = Mock(type="npu")

    def tensor(shape, dtype=torch.bfloat16):
        value = Mock(shape=shape, dtype=dtype, device=device)
        value.contiguous.return_value = value
        return value

    group = Mock()
    group.size.return_value, group.rank.return_value = 2, 1
    group._get_backend.return_value.get_hccl_comm_name.return_value = "cp2"
    dispatch = Mock()
    monkeypatch.setattr(torch.ops, "mindiesd", SimpleNamespace(mla_prolog_no_absorb_mc2=dispatch))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 2, raising=False)
    shapes = ((576, 2048), (512,), (8960, 512), (768, 2048), (5120, 768), (768,))
    hidden = tensor((4, 2048))
    hidden.new_empty.return_value = tensor((3, 20, 256))
    args = (hidden, tensor((4, 32), torch.float32), tensor((4, 32), torch.float32), *map(tensor, shapes))
    return args, dict(group=group, prefix_len=3), dispatch, tensor


def test_weights(case):
    args, _, _, _ = case
    weights = args[3:]
    geometry = dict(num_heads=20, nope_dim=192, rope_dim=64, value_dim=256)
    assert op.supports_weights(*weights, **geometry)
    assert not op.supports_weights(*weights[:-1], **geometry)
    assert not op.supports_weights(*weights, **dict(geometry, num_heads=16))
    weights[-1].dtype = torch.float32
    assert not op.supports_weights(*weights, **geometry)


@pytest.mark.parametrize("reason", ["missing", "size", "rank", "grad", "dtype", "capture", "rows", "table", "cache"])
def test_fallback_before_dispatch(case, monkeypatch, reason):
    args, kwargs, dispatch, tensor = case
    if reason == "missing":
        monkeypatch.delattr(torch.ops.mindiesd, "mla_prolog_no_absorb_mc2")
    elif reason == "size":
        kwargs["group"].size.return_value = 3
    elif reason == "rank":
        kwargs["group"].rank.return_value = -1
    elif reason == "dtype":
        args[0].dtype = torch.float32
    elif reason == "capture":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    elif reason == "rows":
        args[0].shape = (3, 2048)
    elif reason == "table":
        args[2].dtype = torch.bfloat16
    elif reason == "cache":
        kwargs["prefix_v"] = tensor((3, 20, 256))
    with torch.set_grad_enabled(reason == "grad"):
        assert op.try_mla_prolog_no_absorb_mc2(*args, **kwargs, local_tokens=2) is None
    kwargs["group"]._get_backend.assert_not_called()
    dispatch.assert_not_called()


@pytest.mark.parametrize("error", ["two-rank", "prefix_len", "both prefix", "shape"])
@torch.inference_mode()
def test_invalid_inputs(case, error):
    args, kwargs, dispatch, tensor = case
    if error == "two-rank":
        kwargs["group"].size.return_value = 1
    elif error == "prefix_len":
        kwargs["prefix_len"] = 1025
    elif error == "both prefix":
        kwargs["prefix_k"] = tensor((3, 20, 256))
    else:
        kwargs.update(prefix_k=tensor((3, 20, 256)), prefix_v=tensor((2, 20, 256)))
    with pytest.raises(ValueError, match=error):
        op.mla_prolog_no_absorb_mc2(*args, **kwargs)
    assert op.try_mla_prolog_no_absorb_mc2(*args, **kwargs, local_tokens=4) is None
    dispatch.assert_not_called()


@pytest.mark.parametrize("joint", [True, False])
@torch.inference_mode()
def test_supported_dispatch_once(case, joint, monkeypatch):
    args, kwargs, dispatch, tensor = case
    hidden, cos, sin, wa, gamma, wb, *query = args
    cast = Mock(return_value=tensor(hidden.shape))
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda x: 29 if x is hidden else 2)
    monkeypatch.setattr(torch_npu, "npu_format_cast", cast, raising=False)
    if joint:
        key = value = hidden.new_empty.return_value
    else:
        key, value = tensor((3, 20, 256)), tensor((3, 20, 256))
        kwargs.update(prefix_k=key, prefix_v=value)
    result = op.try_mla_prolog_no_absorb_mc2(*args, **kwargs, local_tokens=2 if joint else 4)
    assert result is dispatch.return_value
    if joint:
        hidden.new_empty.assert_called_once_with((3, 20, 256))
    cast.assert_called_once_with(hidden, 2)
    dispatch.assert_called_once_with(cast.return_value, wa, cos, sin, gamma, wb, key, value, *query, "cp2", 1, joint)


@torch.inference_mode()
def test_collective_failure_is_not_retried(case):
    args, kwargs, dispatch, _ = case
    dispatch.side_effect = RuntimeError("collective failed")
    with pytest.raises(RuntimeError, match="collective failed"):
        op.try_mla_prolog_no_absorb_mc2(*args, **kwargs, local_tokens=2)
    dispatch.assert_called_once()

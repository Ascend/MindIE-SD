"""CPU FFN reference and A5 native dispatch contracts."""

import importlib
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional

from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice

ffn = importlib.import_module("mindiesd.layers.eagle_ffn_linear")
custom_ops = importlib.import_module("mindiesd.layers._custom_ops")


@pytest.mark.parametrize("activation", ["GELU", "silu", "swiglu"])
@pytest.mark.parametrize("platform,fused", [(NPUDevice.A2, True), (NPUDevice.A5, False), (NPUDevice.A5, True)])
@pytest.mark.parametrize("bias", [False, True])
def test_ffn_chain_and_platform_dispatch(activation, platform, fused, bias):
    torch.manual_seed(11)
    x = torch.randn(2, 3, 4)
    w1 = torch.randn(12 if activation == "swiglu" else 6, 4)
    w2 = torch.randn(8, 6)
    b1 = torch.randn(w1.shape[0]) if bias else None
    b2 = torch.randn(8) if bias else None
    up = functional.linear(x, w1, b1)
    if activation == "swiglu":
        gate, value = up.chunk(2, dim=-1)
        middle = functional.silu(gate) * value
    else:
        middle = functional.gelu(up) if activation == "GELU" else functional.silu(up)
    expected = functional.linear(middle, w2, b2)
    with (
        patch.object(ffn, "get_npu_device", return_value=platform),
        patch.object(torch.ops.mindiesd, "eagle_ffn_linear", return_value=expected, create=True) as native,
    ):
        actual = ffn.eagle_ffn_linear(x, w1, w2, b1, b2, activation, fused)
        torch.testing.assert_close(actual, expected)
        if platform == NPUDevice.A5 and fused:
            assert native.call_args.args[-2:] == (activation.lower(), 0)
            assert native.call_args.args[0] is x
        else:
            native.assert_not_called()


@pytest.mark.parametrize("activation", [None, 1, "relu"])
def test_invalid_activation_rejected_before_platform_query(activation):
    with patch.object(ffn, "get_npu_device") as platform:
        with pytest.raises(ParametersInvalid):
            ffn.eagle_ffn_linear(torch.ones(2, 4), torch.ones(8, 4), torch.ones(4, 8), activation=activation)
        platform.assert_not_called()


@pytest.mark.parametrize(
    "activation,w1_shape,w2_shape,expected_last",
    [
        ("gelu", (6, 4), (8, 6), 8),
        ("gelu", (4, 6), (6, 8), 8),
        ("swiglu", (12, 4), (8, 6), 8),
        ("gelu", (4, 4), (4, 8), 8),
    ],
)
def test_eagle_ffn_fake_infers_supported_layouts(activation, w1_shape, w2_shape, expected_last):
    x = torch.empty(2, 3, 4)
    out = custom_ops.eagle_ffn_linear_fake(
        x,
        torch.empty(w1_shape),
        torch.empty(w2_shape),
        activation=activation,
    )
    assert out.shape == (2, 3, expected_last)
    assert out.dtype == x.dtype
    assert out.device == x.device


def test_eagle_ffn_fake_rejects_incompatible_weight1_shape():
    x = torch.empty(2, 3, 4)
    with pytest.raises(RuntimeError, match="weight1 shape"):
        custom_ops.eagle_ffn_linear_fake(
            x,
            torch.empty(5, 3),
            torch.empty(8, 5),
            activation="gelu",
        )


def test_eagle_ffn_wrapper_forwards_native_contract():
    x = torch.empty(2, 3, 4)
    weight1 = torch.empty(6, 4)
    weight2 = torch.empty(8, 6)
    sentinel = torch.empty(2, 3, 8)
    with patch.object(torch.ops.mindiesd, "eagle_ffn_linear", return_value=sentinel, create=True) as native:
        assert custom_ops.eagle_ffn_linear(x, weight1, weight2, activation="swiglu", inner_precise=1) is sentinel
    native.assert_called_once_with(x, weight1, weight2, None, None, "swiglu", 1)

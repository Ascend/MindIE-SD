# SPDX-License-Identifier: Apache-2.0
"""Exercise the GLM decode wrappers and original Triton bodies on CPU."""

from contextlib import nullcontext

import pytest
import torch

from mindiesd.layers import glm_ar_decode
from tests.ops.glm_ar_decode.glm_ar_cases import CASES, make_case, reference
from UT.kernel_unit.triton_cpu import install


@pytest.fixture(name="cpu_launch")
def fixture_cpu_launch(monkeypatch):
    language = install(monkeypatch, glm_ar_decode)
    monkeypatch.setattr(language, "min", lambda x, axis: x.amin(dim=axis), raising=False)
    monkeypatch.setattr(language, "cumsum", torch.cumsum, raising=False)
    # The interpreter works with CPU storage. Replace just the device boundary.
    monkeypatch.setattr(glm_ar_decode, "_check_tensors", lambda *args: None)
    monkeypatch.setattr(torch.npu, "device", nullcontext)


@pytest.mark.parametrize("name", CASES)
def test_tail_tiles_match_torch(cpu_launch, name):
    args, kwargs = make_case(name, "tail", torch.float32)
    reference_args = tuple(t.clone() for t in args)
    expected = reference(name, reference_args, kwargs)
    actual = getattr(glm_ar_decode, name)(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-5)
    if name == "npu_triton_mla_m1_qkv_norm_krope_scatter":
        torch.testing.assert_close(args[-1], reference_args[-1])


def test_single_expert_tie(cpu_launch):
    logits = torch.zeros(1, 3)
    bias = torch.tensor([0.0, 2.0, 2.0])
    x = torch.tensor([[3.0, -4.0]])
    expanded, counts, weights = glm_ar_decode.npu_triton_moe_m1_route(
        logits, bias, x, top_k=1, scaling_factor=3.0, renorm_eps=0.25
    )
    torch.testing.assert_close(expanded, x)
    torch.testing.assert_close(counts, torch.tensor([0, 1, 0]))
    torch.testing.assert_close(weights, torch.tensor([2.0]))


@pytest.mark.parametrize("slot", [-1, 5])
def test_out_of_range_slot_preserves_cache(cpu_launch, slot):
    name = "npu_triton_mla_m1_qkv_norm_krope_scatter"
    args, kwargs = make_case(name, "tail", torch.float32)
    expected_query = reference(name, tuple(t.clone() for t in args), kwargs)
    cache_before = args[-1].clone()
    args[-2].fill_(slot)
    query = glm_ar_decode.npu_triton_mla_m1_qkv_norm_krope_scatter(*args, **kwargs)
    torch.testing.assert_close(query, expected_query)
    assert torch.equal(args[-1], cache_before)


def test_device_validation():
    with pytest.raises(TypeError, match="torch.Tensor"):
        glm_ar_decode.npu_triton_masked_softmax(torch.ones(1, 4), None)
    with pytest.raises(ValueError, match="same NPU"):
        glm_ar_decode.npu_triton_masked_softmax(torch.ones(1, 4), torch.zeros(4))


def test_route_rejects_invalid_arguments(cpu_launch):
    logits, bias, x = torch.zeros(1, 3), torch.zeros(3), torch.ones(1, 4)
    route = glm_ar_decode.npu_triton_moe_m1_route
    with pytest.raises(ValueError, match="top_k"):
        route(logits, bias, x, top_k=4, scaling_factor=1.0)
    with pytest.raises(ValueError, match="scaling_factor"):
        route(logits, bias, x, top_k=1, scaling_factor=float("nan"))
    with pytest.raises(ValueError, match="Floating tensors"):
        route(logits, bias, x.long(), top_k=1, scaling_factor=1.0)

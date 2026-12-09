# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Numerical, layout, cache-isolation and NPU graph tests for single-token decode."""

import pytest
import torch
from glm_ar_cases import CASES, make_case, reference, to_device
from ops.device_support import current_device_family, init_test_device

from mindiesd.layers import glm_ar_decode


@pytest.fixture(scope="module", name="select_device")
def _select_device():
    init_test_device()
    if current_device_family() != "A5":
        pytest.skip("This Triton decode implementation targets Ascend 950.")


def assert_result(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for value, target in zip(actual, expected):
            assert_result(value, target)
        return
    assert actual.device.type == "npu"
    if expected.dtype == torch.bfloat16:
        rtol, atol = 8e-3, 2e-3
    elif expected.dtype == torch.float16:
        rtol, atol = 1e-3, 2e-4
    elif expected.dtype == torch.float32:
        rtol, atol = 2e-5, 5e-5
    else:
        rtol, atol = 0, 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol, equal_nan=True)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("shape", ["model", "tail"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_decode(select_device, name, shape, dtype):
    host, kwargs = make_case(name, shape, dtype)
    device = to_device(host)
    expected = reference(name, host, kwargs)
    op = getattr(glm_ar_decode, name)
    actual = op(*device, **kwargs)
    assert_result(actual, expected)
    again = op(*device, **kwargs)
    outputs = actual if isinstance(actual, tuple) else (actual,)
    repeats = again if isinstance(again, tuple) else (again,)
    for a, b in zip(outputs, repeats):
        assert torch.equal(a.cpu(), b.cpu())
    if name.endswith("scatter"):
        assert_result(device[-1], host[-1])
    if name.endswith("qnope"):
        assert actual.is_contiguous()
        assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_route_ties_and_bias(select_device, top_k):
    # Bias makes experts 1 and 2 tie for first, even though 0 has the largest raw score.
    logits = torch.tensor([[3.0, -1.0, -1.0, 0.0]])
    bias = torch.tensor([0.0, 2.0, 2.0, 0.0])
    x = torch.tensor([[3.0, -4.0]], dtype=torch.bfloat16)
    kwargs = {"top_k": top_k, "scaling_factor": 2.5, "renorm_eps": 0.1}
    actual = glm_ar_decode.npu_triton_moe_m1_route(*to_device((logits, bias, x)), **kwargs)
    expected = reference("npu_triton_moe_m1_route", (logits, bias, x), kwargs)
    assert_result(actual, expected)


@pytest.mark.parametrize("slot", [-1, 0, 4, 5])
def test_cache_slot(select_device, slot):
    name = "npu_triton_mla_m1_qkv_norm_krope_scatter"
    host, kwargs = make_case(name, "tail", torch.bfloat16)
    cache = host[-1]
    assert cache.shape[0] == 5
    host[-2].fill_(slot)
    device = to_device(host)
    before = cache.clone()
    # Reference computes Q identically for valid and invalid cache slots.
    host[-2].fill_(max(0, min(slot, cache.shape[0] - 1)))
    expected_q = reference(name, host, kwargs)
    actual_q = getattr(glm_ar_decode, name)(*device, **kwargs)
    assert_result(actual_q, expected_q)
    after = device[-1].cpu()
    if 0 <= slot < cache.shape[0]:
        assert_result(device[-1], cache)
        before[slot] = after[slot]
    assert torch.equal(before, after)


@pytest.mark.parametrize("length", [1, 127, 128, 129, 1024])
def test_softmax_strides_and_mask(select_device, length):
    scores = torch.arange(length * 3).reshape(length, 3).float().mul_(0.1).T
    mask = torch.zeros(length, dtype=torch.float32)
    mask[1::3] = -torch.inf
    npu_scores = scores.T.contiguous().npu().T
    op = glm_ar_decode.npu_triton_masked_softmax
    actual = op(npu_scores, mask.npu())
    assert_result(actual, torch.softmax(scores + mask, dim=-1))
    assert torch.isnan(op(npu_scores, torch.full_like(mask, -torch.inf).npu())).all().item()


@pytest.mark.parametrize("name", CASES)
def test_graph_replay(select_device, name):
    host, kwargs = make_case(name, "model", torch.bfloat16)
    device = to_device(host)
    op = getattr(glm_ar_decode, name)
    op(*device, **kwargs)  # Compile before capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = op(*device, **kwargs)
    # Change values at stable addresses. For scatter, also change the destination slot.
    host[0].neg_()
    device[0].copy_(host[0])
    if name.endswith("scatter"):
        host[-2].fill_(0)
        device[-2].copy_(host[-2])
        device[-1].copy_(host[-1])
    graph.replay()
    torch.npu.synchronize()
    expected = reference(name, host, kwargs)
    assert_result(output, expected)
    if name.endswith("scatter"):
        assert_result(device[-1], host[-1])


def test_runtime_contract():
    init_test_device()
    if current_device_family() == "A5":
        assert glm_ar_decode.is_npu_triton_ar_available()
        return
    assert not glm_ar_decode.is_npu_triton_ar_available()
    x = torch.ones(1, 4, device="npu")
    with pytest.raises(RuntimeError, match="Ascend 950"):
        glm_ar_decode.npu_triton_router_m1_gemv(x, x)


@pytest.mark.parametrize("name", CASES)
def test_rejects_inconsistent_dimensions(select_device, name):
    host, kwargs = make_case(name, "tail", torch.bfloat16)
    # Each operator's first argument has a contract on its final dimension.
    device = list(to_device(host))
    device[0] = device[0][..., :-1]
    with pytest.raises(ValueError):
        getattr(glm_ar_decode, name)(*device, **kwargs)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("distribution", ["zeros", "large"])
def test_input_distributions(select_device, name, distribution):
    host, kwargs = make_case(name, "tail", torch.float32)
    if distribution == "zeros":
        host[0].zero_()
    else:
        host[0].mul_(256)
    device = to_device(host)
    expected = reference(name, host, kwargs)
    actual = getattr(glm_ar_decode, name)(*device, **kwargs)
    assert_result(actual, expected)
    if name.endswith("scatter"):
        assert_result(device[-1], host[-1])

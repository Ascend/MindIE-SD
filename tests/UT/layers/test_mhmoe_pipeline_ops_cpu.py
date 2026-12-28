# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU tests for the MHMoE expert kernels, fused ops, exchange and routing helpers.

The device kernels and ``torch.distributed`` collectives are replaced with
small CPU doubles so every validation branch and fallback path runs without
an NPU or a process group.
"""

from __future__ import annotations

import importlib
import sys
import types

from collections import OrderedDict

import pytest
import torch

OPS = importlib.import_module("mindiesd.layers.mhmoe.fused_ops")
PAR = importlib.import_module("mindiesd.layers.mhmoe.parallel")
EXP = importlib.import_module("mindiesd.layers.mhmoe.experts")
RT = importlib.import_module("mindiesd.layers.mhmoe.routing")
CFG = importlib.import_module("mindiesd.layers.mhmoe.config")
W = importlib.import_module("mindiesd.layers.mhmoe.weights")


def _cfg(**overrides):
    values = {"num_heads": 4, "head_dim": 32, "num_experts": 2, "top_k": 2, "intermediate_size": 64}
    values.update(overrides)
    return CFG.MHMoEConfig(**values)


def _routing_cfg(**overrides):
    values = {"num_heads": 2, "head_dim": 4, "num_experts": 2, "top_k": 2, "intermediate_size": 8}
    values.update(overrides)
    return CFG.MHMoEConfig(**values)


def _prepare_topology(config, rank=0, world_size=2, head_parallel_size=2):
    parallel = CFG.MHMoEParallelConfig(
        head_parallel_size=head_parallel_size,
        world_size=world_size,
        rank=rank,
        exchange_group=object(),
    )
    return PAR.resolve_topology(config, parallel)


def _dist_ready(monkeypatch, **overrides):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    for name, value in overrides.items():
        monkeypatch.setattr(torch.distributed, name, value)


def _fake_torch_npu(monkeypatch, **attrs):
    module = types.ModuleType("torch_npu")
    for name, value in attrs.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return module


def _fake_gating_module(monkeypatch, function):
    module = types.ModuleType("mindiesd.layers.mhmoe.moe_gating_top_k")
    module.moe_gating_top_k = function
    monkeypatch.setitem(sys.modules, "mindiesd.layers.mhmoe.moe_gating_top_k", module)
    return module


def _expert_tensors():
    config = _routing_cfg(num_heads=2, head_dim=4, num_experts=2, top_k=1, intermediate_size=8)
    x = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    probs = torch.ones(2, 2, 1)
    indices = torch.zeros(2, 2, 1, dtype=torch.int64)
    gate = torch.zeros(4, 4, 8, dtype=torch.bfloat16)
    up = gate.clone()
    down = torch.zeros(4, 8, 4, dtype=torch.bfloat16)
    return config, x, probs, indices, gate, up, down


# ---------------------------------------------------------------------------
# experts.py
# ---------------------------------------------------------------------------


def test_swiglu7_pair_and_inplace_edge_cases(monkeypatch):
    gate = torch.tensor([[1.0, 8.0]], dtype=torch.bfloat16)
    up = torch.tensor([[2.0, -9.0]], dtype=torch.bfloat16)
    expected = EXP.swiglu7_pair(gate, up)
    out = EXP._swiglu7_inplace_(gate.clone(), up.clone())
    assert out.dtype == torch.bfloat16 and out.shape == (1, 2)
    assert torch.allclose(out, expected)

    with pytest.raises(ValueError, match="share a shape"):
        EXP._swiglu7_inplace_(torch.zeros(1, 2), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="at least one dimension"):
        EXP._swiglu7_inplace_(torch.tensor(1.0), torch.tensor(1.0))
    empty = torch.zeros(0, 4, dtype=torch.bfloat16)
    assert EXP._swiglu7_inplace_(empty, empty) is empty

    monkeypatch.setattr(EXP, "_SWIGLU7_CHUNK_ELEMS", 2)
    rows_gate = torch.randn(3, 4, dtype=torch.bfloat16)
    rows_up = torch.randn(3, 4, dtype=torch.bfloat16)
    chunked = EXP._swiglu7_inplace_(rows_gate.clone(), rows_up.clone())
    assert torch.allclose(chunked, EXP.swiglu7_pair(rows_gate, rows_up))


def test_flatten_routes_and_init_routing():
    torch.manual_seed(7)
    heads, tokens, top_k, num_experts = 2, 3, 2, 4
    indices = torch.randint(0, num_experts, (heads, tokens, top_k))
    probs = torch.rand(heads, tokens, top_k)
    flat_ids, flat_probs = EXP.flatten_routes(probs, indices, num_experts)
    assert flat_ids.shape == (tokens * heads, top_k) and flat_ids.dtype == torch.int32
    assert flat_probs.shape == (tokens * heads, top_k)

    gather_ids, sorted_probs, offsets = EXP.init_routing(probs, indices, num_experts)
    total_routes = heads * tokens * top_k
    assert gather_ids.shape == (total_routes,) and sorted_probs.shape == (total_routes,)
    assert offsets.shape == (heads * num_experts + 1,)
    assert int(offsets[0]) == 0 and int(offsets[-1]) == total_routes

    with pytest.raises(ValueError, match="share an"):
        EXP.init_routing(probs, indices[:, :, :1], num_experts)
    with pytest.raises(ValueError, match="share an"):
        EXP.init_routing(probs[0], indices, num_experts)


def test_grouped_matmul_and_experts_forward_npu(monkeypatch):
    calls = []

    def fake_grouped(*, x, weight, **_kwargs):
        activation = x[0]
        calls.append((tuple(activation.shape), tuple(weight[0].shape)))
        return [torch.zeros(activation.shape[0], weight[0].shape[2], dtype=activation.dtype)]

    def fake_init_routing(flat_x, flat_ids, **kwargs):
        rows = flat_x.shape[0] * flat_ids.shape[1]
        sorted_hidden = torch.zeros(rows, flat_x.shape[1], dtype=flat_x.dtype)
        expanded = torch.zeros(rows, dtype=torch.int32)
        expert_tokens = torch.zeros(4, dtype=torch.int32)
        return sorted_hidden, expanded, expert_tokens, None

    _fake_torch_npu(
        monkeypatch,
        npu_grouped_matmul=fake_grouped,
        npu_moe_init_routing_v2=fake_init_routing,
        npu_moe_token_unpermute=lambda sorted_output, token_rows, probs=None: sorted_output,
    )
    config, x, probs, indices, gate, up, down = _expert_tensors()
    out = EXP.experts_forward_npu(x, probs, indices, config.num_experts, gate, up, down)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert len(calls) == 3

    with pytest.raises(ValueError, match="expected 4 flattened experts"):
        EXP.experts_forward_npu(x, probs, indices, 2, torch.zeros(3, 4, 8), up, down)
    with pytest.raises(ValueError, match="at most 1024"):
        EXP.experts_forward_npu(
            torch.zeros(1, 33, 4, dtype=torch.bfloat16),
            torch.zeros(33, 1, 1),
            torch.zeros(33, 1, 1, dtype=torch.int64),
            32,
            gate,
            up,
            down,
        )


def test_validate_expert_inputs_errors():
    config, x, probs, indices, gate, up, down = _expert_tensors()
    EXP._validate_expert_inputs(x, probs, indices, config, gate, up, down)

    with pytest.raises(ValueError, match=r"expert input must be \[T, 2, 4\]"):
        EXP._validate_expert_inputs(torch.zeros(2, 2, 5), probs, indices, config, gate, up, down)
    with pytest.raises(ValueError, match="routing tensors must be"):
        EXP._validate_expert_inputs(x, probs[:, :1], indices, config, gate, up, down)
    with pytest.raises(TypeError, match="gate_weight must be a torch.Tensor"):
        EXP._validate_expert_inputs(x, probs, indices, config, "bad", up, down)
    with pytest.raises(ValueError, match="gate_weight shape must be"):
        EXP._validate_expert_inputs(x, probs, indices, config, torch.zeros(4, 4, 7), up, down)
    with pytest.raises(ValueError, match="gate_weight must be torch.bfloat16"):
        EXP._validate_expert_inputs(x, probs, indices, config, gate.float(), up, down)
    with pytest.raises(ValueError, match="gate_weight is on meta"):
        EXP._validate_expert_inputs(
            x, probs, indices, config, torch.zeros(4, 4, 8, dtype=torch.bfloat16, device="meta"), up, down
        )
    with pytest.raises(ValueError, match="gate_weight must be contiguous"):
        EXP._validate_expert_inputs(x, probs, indices, config, down.transpose(1, 2), up, down)


def test_experts_forward_hook_dispatch(monkeypatch):
    config, x, probs, indices, gate, up, down = _expert_tensors()
    calls = []

    def fake_npu(*args, **kwargs):
        calls.append("npu")
        return torch.ones_like(args[0])

    monkeypatch.setattr(EXP, "experts_forward_npu", fake_npu)
    monkeypatch.setattr(EXP, "_FUSED_EXPERTS_HOOK", None)
    out = EXP.experts_forward(x, probs, indices, config, W.MHMoEWeight(tensor=gate), up, down)
    assert torch.equal(out, torch.ones_like(x))
    assert calls == ["npu"]

    def hook_none(*args, **kwargs):
        calls.append("hook-none")

    monkeypatch.setattr(EXP, "_FUSED_EXPERTS_HOOK", hook_none)
    out = EXP.experts_forward(x, probs, indices, config, gate, up, down)
    assert torch.equal(out, torch.ones_like(x))
    assert calls[-1] == "npu"

    marker = torch.zeros_like(x)

    def hook_value(*args, **kwargs):
        calls.append("hook-value")
        return marker

    monkeypatch.setattr(EXP, "_FUSED_EXPERTS_HOOK", hook_value)
    assert EXP.experts_forward(x, probs, indices, config, gate, up, down) is marker


# ---------------------------------------------------------------------------
# fused_ops.py: npu op lookup and experts dispatch
# ---------------------------------------------------------------------------


def test_get_npu_op_paths(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    assert OPS._get_npu_op("npu_matmul_all_to_all") is None

    module = _fake_torch_npu(monkeypatch, callable_op=lambda *args: 1, value_op=3)
    assert OPS._get_npu_op("callable_op") is module.__dict__["callable_op"]
    assert OPS._get_npu_op("missing") is None
    assert OPS._get_npu_op("value_op") is None


def test_experts_forward_full_validation_errors():
    config, x, probs, indices, gate, up, down = _expert_tensors()
    q_ref = W.MHMoEQuantWeight(
        weight=torch.zeros(4, 8, 16, dtype=torch.uint8),
        scale=torch.zeros(4, 8, 1, dtype=torch.uint8),
    )
    bf16_shared = W.SharedExpertWeights(
        w_fc1=torch.zeros(1, 64, 32, dtype=torch.bfloat16),
        w_fc2=torch.zeros(1, 32, 32, dtype=torch.bfloat16),
    )
    quant_shared = W.SharedExpertWeights(
        w_fc1=torch.zeros(1, 64, 32, dtype=torch.uint8),
        w_fc2=torch.zeros(1, 32, 32, dtype=torch.uint8),
        w_fc1_scale=torch.zeros(1, 64, 1, dtype=torch.uint8),
        w_fc2_scale=torch.zeros(1, 32, 1, dtype=torch.uint8),
    )
    good_x_shared = torch.zeros(2, 32, dtype=torch.bfloat16)
    bad_x_shared = torch.zeros(2, 16, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="require quantized=True"):
        OPS.experts_forward_full(x, probs, indices, config, q_ref, gate, gate, quantized=False)
    with pytest.raises(ValueError, match="quantized SharedExpertWeights requires quantized=True"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            gate,
            up,
            down,
            x_shared=good_x_shared,
            shared_spec=quant_shared,
            quantized=False,
        )
    with pytest.raises(ValueError, match="shared_spec requires x_shared"):
        OPS.experts_forward_full(x, probs, indices, config, gate, up, down, shared_spec=bf16_shared)
    with pytest.raises(ValueError, match="modality_group_sizes requires a shared_expert"):
        OPS.experts_forward_full(x, probs, indices, config, gate, up, down, modality_group_sizes=(2,))
    with pytest.raises(TypeError, match="shared_spec must be a SharedExpertWeights"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            gate,
            up,
            down,
            x_shared=good_x_shared,
            shared_spec="bad",
        )
    with pytest.raises(ValueError, match=r"x_shared must be \[M_sh, 32\]"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            gate,
            up,
            down,
            x_shared=bad_x_shared,
            shared_spec=bf16_shared,
        )

    with pytest.raises(TypeError, match="gate_weight must be an MHMoEQuantWeight"):
        OPS.experts_forward_full(x, probs, indices, config, gate, q_ref, q_ref, quantized=True)
    with pytest.raises(ValueError, match="shared_spec requires x_shared"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            q_ref,
            q_ref,
            q_ref,
            shared_spec=quant_shared,
            quantized=True,
        )
    with pytest.raises(ValueError, match="modality_group_sizes requires a shared_expert"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            q_ref,
            q_ref,
            q_ref,
            modality_group_sizes=(2,),
            quantized=True,
        )
    with pytest.raises(TypeError, match="must be a quantized SharedExpertWeights"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            q_ref,
            q_ref,
            q_ref,
            x_shared=good_x_shared,
            shared_spec=bf16_shared,
            quantized=True,
        )
    with pytest.raises(ValueError, match=r"x_shared must be \[M_sh, 32\]"):
        OPS.experts_forward_full(
            x,
            probs,
            indices,
            config,
            q_ref,
            q_ref,
            q_ref,
            x_shared=bad_x_shared,
            shared_spec=quant_shared,
            quantized=True,
        )


# ---------------------------------------------------------------------------
# fused_ops.py: communication helpers and split/merge exchange
# ---------------------------------------------------------------------------


def test_exchange_hcom_name_paths(monkeypatch):
    cache_owner = OPS._exchange_hcom_name
    cache_owner.cache.clear()
    with pytest.raises(ValueError, match="exchange_group is required"):
        cache_owner(None)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="initialized torch.distributed"):
        cache_owner(object())
    _dist_ready(monkeypatch, get_rank=lambda group=None: 0)
    monkeypatch.setattr(OPS, "torch", types.SimpleNamespace(device=lambda name: ("dev", name)))

    class Group:
        def __init__(self, name):
            self.name = name
            self.calls = 0

        def _get_backend(self, device):
            assert device == ("dev", "npu")

            def comm_name(rank, init_comm=False):
                self.calls += 1
                return self.name

            return types.SimpleNamespace(get_hccl_comm_name=comm_name)

    text_group = Group("77")
    assert cache_owner(text_group) == "77"
    assert cache_owner(text_group) == "77"
    assert text_group.calls == 1
    assert cache_owner(Group(123)) == "123"

    class Slotted:
        __slots__ = ("_get_backend",)

        def __init__(self, backend):
            self._get_backend = backend

    slotted = Slotted(Group("88")._get_backend)
    assert cache_owner(slotted) == "88"
    cache_owner.cache.clear()


def test_resolve_split_sizes_paths(monkeypatch):
    hidden = torch.zeros(2, 128, dtype=torch.bfloat16)
    topology = types.SimpleNamespace(self_index=0, exchange_group=object())
    _dist_ready(monkeypatch)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather",
        lambda counts, local, group=None: [count.fill_(2 + index) for index, count in enumerate(counts)],
    )
    assert OPS._resolve_split_sizes(hidden, topology, 2, None) == (2, 3)
    assert OPS._resolve_split_sizes(hidden, topology, 2, {"split_sizes": (2, 2)}) == (2, 2)

    with pytest.raises(TypeError, match="token_state must be a dict"):
        OPS._resolve_split_sizes(hidden, topology, 2, "bad")
    with pytest.raises(ValueError, match="must provide split_sizes"):
        OPS._resolve_split_sizes(hidden, topology, 2, {})
    with pytest.raises(ValueError, match="must contain 2 exchange members"):
        OPS._resolve_split_sizes(hidden, topology, 2, {"split_sizes": (2,)})
    with pytest.raises(ValueError, match="must be non-negative"):
        OPS._resolve_split_sizes(hidden, topology, 2, {"split_sizes": (-1, 2)})
    with pytest.raises(ValueError, match=r"split_sizes\[0\]=3 does not match"):
        OPS._resolve_split_sizes(hidden, topology, 2, {"split_sizes": (3, 2)})


def test_split_linear_exchange_validators(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    hidden = torch.zeros(2, 128, dtype=torch.bfloat16)
    weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    single = types.SimpleNamespace(head_parallel_size=1)
    with pytest.raises(ValueError, match=r"requires head_parallel_size > 1"):
        OPS.split_linear_exchange(hidden, weight, None, single, config)
    no_group = types.SimpleNamespace(head_parallel_size=2, exchange_group=None)
    with pytest.raises(ValueError, match="exchange_group is required"):
        OPS.split_linear_exchange(hidden, weight, None, no_group, config)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an initialized"):
        OPS.split_linear_exchange(hidden, weight, None, topology, config)


def test_split_linear_exchange_fallback(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    hidden = torch.randn(2, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)
    bias = torch.zeros(128, dtype=torch.bfloat16)
    _dist_ready(monkeypatch, get_rank=lambda group=None: 0)
    _fake_torch_npu(monkeypatch)
    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: None)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", lambda recv, send, **kwargs: recv.fill_(1))
    state_in = {"split_sizes": (2, 2)}
    out, state = OPS.split_linear_exchange(hidden, weight, bias, topology, config, token_state=state_in)
    assert out.shape == (4, 2, 32)
    assert state == {"split_sizes": (2, 2), "rank_order": (0, 1), "group_ids": (0, 1)}
    assert state_in == {"split_sizes": (2, 2)}


def test_split_linear_exchange_fused_paths(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    hidden = torch.randn(2, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, 128, dtype=torch.bfloat16)
    _dist_ready(monkeypatch)
    calls = []

    def fake_op(x, w, hcom, head_parallel_size):
        calls.append((tuple(x.shape), tuple(w.shape), hcom, head_parallel_size))
        return torch.zeros(
            x.shape[0] * head_parallel_size,
            w.shape[0] // head_parallel_size,
            dtype=torch.bfloat16,
        )

    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: fake_op)
    monkeypatch.setattr(OPS, "_exchange_hcom_name", lambda group: "hcom-0")
    out, state = OPS.split_linear_exchange(hidden, weight, None, topology, config, token_state={"split_sizes": (2, 2)})
    assert out.shape == (4, 2, 32)
    assert calls[-1] == ((2, 128), (128, 128), "hcom-0", 2)
    assert state["split_sizes"] == (2, 2)

    state_in = {"split_sizes": (2, 3)}
    out2, _ = OPS.split_linear_exchange(hidden, weight, None, topology, config, token_state=state_in)
    assert out2.shape == (5, 2, 32)
    assert calls[-1][0] == (3, 128)
    assert state_in == {"split_sizes": (2, 3)}

    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: lambda *args: torch.zeros(1))
    with pytest.raises(RuntimeError, match="npu_matmul_all_to_all returned shape"):
        OPS.split_linear_exchange(hidden, weight, None, topology, config, token_state={"split_sizes": (2, 2)})
    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: lambda *args: None)
    with pytest.raises(RuntimeError, match="npu_matmul_all_to_all returned shape"):
        OPS.split_linear_exchange(hidden, weight, None, topology, config, token_state={"split_sizes": (2, 2)})


def test_merge_linear_exchange_validators(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    output = torch.zeros(4, 2, 32, dtype=torch.bfloat16)
    weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    state = {"split_sizes": (2, 2), "group_ids": (0, 1), "rank_order": (0, 1)}
    single = types.SimpleNamespace(head_parallel_size=1)
    with pytest.raises(ValueError, match=r"requires head_parallel_size > 1"):
        OPS.merge_linear_exchange(output, weight, None, single, state, config)
    with pytest.raises(ValueError, match="token_state is required"):
        OPS.merge_linear_exchange(output, weight, None, topology, None, config)
    with pytest.raises(TypeError, match="token_state must be a dict"):
        OPS.merge_linear_exchange(output, weight, None, topology, "bad", config)
    no_group = types.SimpleNamespace(head_parallel_size=2, exchange_group=None)
    with pytest.raises(ValueError, match="exchange_group is required"):
        OPS.merge_linear_exchange(output, weight, None, no_group, state, config)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an initialized"):
        OPS.merge_linear_exchange(output, weight, None, topology, state, config)
    _dist_ready(monkeypatch)
    with pytest.raises(ValueError, match="must provide 'split_sizes'"):
        OPS.merge_linear_exchange(output, weight, None, topology, {"group_ids": (0, 1), "rank_order": (0, 1)}, config)
    with pytest.raises(ValueError, match="exchange token count mismatch"):
        OPS.merge_linear_exchange(output, weight, None, topology, {**state, "split_sizes": (2, 3)}, config)


def test_merge_linear_exchange_fused_paths(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    _dist_ready(monkeypatch)
    output = torch.ones(4, 2, 32, dtype=torch.bfloat16)
    weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    calls = []

    def fake_op(x1, w, hcom, head_parallel_size, all2all_out_flag=False):
        calls.append((tuple(x1.shape), tuple(w.shape), all2all_out_flag))
        return (
            torch.zeros(x1.shape[0] // head_parallel_size, w.shape[1], dtype=torch.bfloat16),
            None,
        )

    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: fake_op)
    monkeypatch.setattr(OPS, "_exchange_hcom_name", lambda group: "hcom-0")
    state = {"split_sizes": (2, 2), "group_ids": (0, 1), "rank_order": (0, 1)}
    out = OPS.merge_linear_exchange(output, weight, None, topology, state, config)
    assert out.shape == (2, 128)
    assert calls[-1] == ((4, 64), (128, 128), False)

    bias = torch.ones(128, dtype=torch.bfloat16)
    out_bias = OPS.merge_linear_exchange(output, weight, bias, topology, state, config)
    assert out_bias.shape == (2, 128)

    non_uniform = torch.ones(5, 2, 32, dtype=torch.bfloat16)
    state_non_uniform = {"split_sizes": (2, 3), "group_ids": (0, 1), "rank_order": (0, 1)}
    out2 = OPS.merge_linear_exchange(non_uniform, weight, None, topology, state_non_uniform, config)
    assert out2.shape == (2, 128)
    assert calls[-1][0] == (6, 64)

    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: lambda *args, **kwargs: (torch.zeros(1), None))
    with pytest.raises(RuntimeError, match="npu_all_to_all_matmul returned shape"):
        OPS.merge_linear_exchange(output, weight, None, topology, state, config)
    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: lambda *args, **kwargs: (None, None))
    with pytest.raises(RuntimeError, match="npu_all_to_all_matmul returned shape"):
        OPS.merge_linear_exchange(output, weight, None, topology, state, config)


def test_merge_linear_exchange_reverse_fallback(monkeypatch):
    config = _cfg()
    _dist_ready(monkeypatch, get_rank=lambda group=None: 0)
    monkeypatch.setattr(OPS, "_get_npu_op", lambda name: lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", lambda recv, send, **kwargs: recv.fill_(1))
    topology = types.SimpleNamespace(
        head_parallel_size=2,
        exchange_group=object(),
        exchange_rank_order=(1, 0),
        exchange_group_ids=(1, 0),
        self_index=0,
        local_heads=2,
    )
    output = torch.ones(4, 2, 32, dtype=torch.bfloat16)
    weight = torch.zeros(128, 128, dtype=torch.bfloat16)
    state = {"split_sizes": (2, 2), "group_ids": (1, 0), "rank_order": (1, 0)}
    out = OPS.merge_linear_exchange(output, weight, None, topology, state, config)
    assert out.shape == (2, 128)


# ---------------------------------------------------------------------------
# parallel.py
# ---------------------------------------------------------------------------


def test_resolve_parallel_config_distributed_and_cache(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires an initialized"):
        PAR.resolve_parallel_config(2)

    calls = []

    def new_group(ranks=None):
        calls.append(tuple(ranks))
        return ("group", tuple(ranks))

    _dist_ready(
        monkeypatch,
        get_world_size=lambda: 4,
        get_rank=lambda: 1,
        new_group=new_group,
    )
    monkeypatch.setattr(PAR, "_EXCHANGE_GROUP_CACHE", {})
    config = PAR.resolve_parallel_config(2)
    assert (config.head_parallel_size, config.world_size, config.rank) == (2, 4, 1)
    assert config.exchange_group == ("group", (0, 1))
    assert calls == [(0, 1), (2, 3)]
    cached = PAR.resolve_parallel_config(2)
    assert cached.exchange_group == config.exchange_group
    assert calls == [(0, 1), (2, 3)]


def test_resolve_topology_validation_errors():
    config = _cfg()
    parallel = CFG.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=0, exchange_group=object())
    with pytest.raises(TypeError, match="config must be an MHMoEConfig"):
        PAR.resolve_topology("bad", parallel)
    with pytest.raises(TypeError, match="parallel_config must be an MHMoEParallelConfig"):
        PAR.resolve_topology(config, "bad")

    class _ShortGroups(CFG.MHMoEParallelConfig):
        def exchange_groups(self):
            return ((0,),)

    class _SwappedGroups(CFG.MHMoEParallelConfig):
        def exchange_groups(self):
            return ((1, 0),)

    with pytest.raises(ValueError, match="must contain 2 ranks"):
        PAR.resolve_topology(config, _ShortGroups(world_size=2, head_parallel_size=2, rank=0))
    with pytest.raises(ValueError, match=r"rank \(0\) must sit"):
        PAR.resolve_topology(config, _SwappedGroups(world_size=2, head_parallel_size=2, rank=0))


def test_local_mh_config_paths():
    config = _cfg()
    with pytest.raises(TypeError, match="parallel_config must be an MHMoEParallelConfig"):
        PAR.local_mh_config(config, "bad")
    default = CFG.MHMoEParallelConfig()
    assert PAR.local_mh_config(config, default) is config
    local = PAR.local_mh_config(
        config,
        CFG.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=0, exchange_group=object()),
    )
    assert local.num_heads == 2 and local.hidden_size == config.hidden_size


def test_exchange_state_helpers_and_require_dist(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    with pytest.raises(ValueError, match="exchange_group is required"):
        PAR._require_dist_exchange(types.SimpleNamespace(exchange_group=None))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="initialized torch.distributed"):
        PAR._require_dist_exchange(topology)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    assert PAR._require_dist_exchange(topology) is None

    with pytest.raises(TypeError, match="must be a tuple of ints"):
        PAR._as_int_tuple("split_sizes", 3)
    with pytest.raises(TypeError, match="entries must be int"):
        PAR._as_int_tuple("split_sizes", (True,))
    with pytest.raises(ValueError, match="token_state must describe 2"):
        PAR._validate_exchange_state(topology, (1,), (0, 1), (0, 1))
    with pytest.raises(ValueError, match="must be non-negative"):
        PAR._validate_exchange_state(topology, (-1, 1), (0, 1), (0, 1))
    with pytest.raises(ValueError, match="must be a permutation"):
        PAR._validate_exchange_state(topology, (1, 1), (0, 1), (0, 0))
    with pytest.raises(ValueError, match="do not match the topology exchange group ids"):
        PAR._validate_exchange_state(topology, (1, 1), (0, 1), (1, 0))
    with pytest.raises(ValueError, match="does not match the topology exchange rank order"):
        PAR._validate_exchange_state(topology, (1, 1), (1, 0), (0, 1))
    assert PAR._validate_exchange_state(topology, (1, 1), (0, 1), (0, 1)) == (
        (1, 1),
        (0, 1),
        (0, 1),
    )


def test_exchange_forward_validation_and_paths(monkeypatch):
    config = _cfg()
    topology = _prepare_topology(config)
    hidden = torch.zeros(2, 4, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=r"must be \[T, H, D\]"):
        PAR.exchange_forward(torch.zeros(2, 128, dtype=torch.bfloat16), topology, config)
    with pytest.raises(ValueError, match=r"must be \[T, 4, 32\]"):
        PAR.exchange_forward(torch.zeros(2, 2, 32, dtype=torch.bfloat16), topology, config)
    single = _prepare_topology(config, rank=0, world_size=1, head_parallel_size=1)
    same, state = PAR.exchange_forward(hidden, single, config)
    assert same is hidden and state is None

    _dist_ready(
        monkeypatch,
        get_rank=lambda group=None: 0,
        all_gather=lambda counts, local, group=None: [count.fill_(2) for count in counts],
        all_to_all_single=lambda recv, send, **kwargs: recv.fill_(1),
    )
    output, state = PAR.exchange_forward(hidden, topology, config)
    assert output.shape == (4, 2, 32)
    assert state == {"split_sizes": (2, 2), "rank_order": (0, 1), "group_ids": (0, 1)}

    with pytest.raises(TypeError, match="split_sizes must be a tuple of ints"):
        PAR.exchange_forward(hidden, topology, config, split_sizes=2)
    with pytest.raises(ValueError, match="must contain 2 exchange members"):
        PAR.exchange_forward(hidden, topology, config, split_sizes=(2,))
    with pytest.raises(ValueError, match="must be non-negative"):
        PAR.exchange_forward(hidden, topology, config, split_sizes=(-1, 2))
    with pytest.raises(ValueError, match="does not match the local token count"):
        PAR.exchange_forward(hidden, topology, config, split_sizes=(3, 2))
    provided, state = PAR.exchange_forward(hidden, topology, config, split_sizes=[2, 2])
    assert provided.shape == (4, 2, 32) and state["split_sizes"] == (2, 2)


def test_reverse_exchange_paths(monkeypatch):
    config = _cfg()
    single = _prepare_topology(config, rank=0, world_size=1, head_parallel_size=1)
    tensor = torch.zeros(2, 4, 32, dtype=torch.bfloat16)
    assert PAR.reverse_exchange(tensor, single, None, config) is tensor
    with pytest.raises(ValueError, match="token_state must be None"):
        PAR.reverse_exchange(tensor, single, {}, config)

    topology = _prepare_topology(config)
    local = torch.zeros(4, 2, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="token_state is required"):
        PAR.reverse_exchange(local, topology, None, config)
    with pytest.raises(TypeError, match="must be a dict or None"):
        PAR.reverse_exchange(local, topology, "bad", config)
    state = {"split_sizes": (2, 2), "group_ids": (0, 1), "rank_order": (0, 1)}
    with pytest.raises(ValueError, match=r"local expert output must be \[T_exchange, 2, 32\]"):
        PAR.reverse_exchange(torch.zeros(4, 2, 16), topology, state, config)
    with pytest.raises(ValueError, match="must provide 'group_ids'"):
        PAR.reverse_exchange(local, topology, {"split_sizes": (2, 2)}, config)
    with pytest.raises(ValueError, match="exchange token count mismatch"):
        PAR.reverse_exchange(local, topology, {**state, "split_sizes": (2, 3)}, config)

    _dist_ready(
        monkeypatch,
        get_rank=lambda group=None: 0,
        all_to_all_single=lambda recv, send, **kwargs: recv.fill_(1),
    )
    output = PAR.reverse_exchange(local, topology, state, config)
    assert output.shape == (2, 4, 32)


# ---------------------------------------------------------------------------
# routing.py
# ---------------------------------------------------------------------------


def test_topk_probs_and_indices_paths():
    logits = torch.randn(2, 3, 4)
    with pytest.raises(ValueError, match=r"must be \[H, T, E\]"):
        RT.topk_probs_and_indices(torch.randn(3, 4), 2)
    with pytest.raises(ValueError, match="top_k must be in"):
        RT.topk_probs_and_indices(logits, 0)
    with pytest.raises(ValueError, match="top_k must be in"):
        RT.topk_probs_and_indices(logits, 5)
    with pytest.raises(ValueError, match="unsupported score_func"):
        RT.topk_probs_and_indices(logits, 2, score_func="relu")
    probs, ids = RT.topk_probs_and_indices(logits, 2, score_func="softmax", route_norm=False)
    assert probs.shape == (2, 3, 2) and ids.shape == (2, 3, 2)
    bias = torch.arange(8, dtype=torch.float32) * 0.1
    biased, _ = RT.topk_probs_and_indices(logits, 2, expert_bias=bias)
    assert biased.shape == (2, 3, 2)


def test_route_heads_scales_probs_and_applies_bias():
    config = _routing_cfg(num_experts=4, top_k=2, route_scale=2.0)
    hidden = torch.randn(3, 2, 4, dtype=torch.bfloat16)
    router = torch.randn(8, 4)
    bias = torch.zeros(8)
    probs, ids = RT.route_heads(hidden, router, config=config, expert_bias=bias)
    assert probs.shape == (2, 3, 2) and ids.shape == (2, 3, 2)
    assert probs.dtype == torch.float32


def test_validate_route_inputs_errors():
    config = _routing_cfg()
    hidden = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
    router = torch.zeros(4, 4)
    with pytest.raises(TypeError, match="hidden_states must be a torch.Tensor"):
        RT._validate_route_inputs("bad", router, config=config, expert_bias=None)
    with pytest.raises(ValueError, match=r"hidden_states must be \[T, H, D\]"):
        RT._validate_route_inputs(torch.zeros(3, 8), router, config=config, expert_bias=None)
    with pytest.raises(ValueError, match=r"hidden_states must be \[T, 2, 4\]"):
        RT._validate_route_inputs(torch.zeros(3, 2, 5), router, config=config, expert_bias=None)
    with pytest.raises(TypeError, match="expert_bias must be a torch.Tensor"):
        RT._validate_route_inputs(hidden, router, config=config, expert_bias="bad")
    with pytest.raises(ValueError, match="expert_bias shape must be"):
        RT._validate_route_inputs(hidden, router, config=config, expert_bias=torch.zeros(3))
    with pytest.raises(ValueError, match="expert_bias dtype must be one of"):
        RT._validate_route_inputs(hidden, router, config=config, expert_bias=torch.zeros(4, dtype=torch.int32))
    with pytest.raises(ValueError, match="expert_bias is on"):
        RT._validate_route_inputs(hidden, router, config=config, expert_bias=torch.zeros(4, device="meta"))
    with pytest.raises(ValueError, match="router_weight is required"):
        RT._validate_route_inputs(hidden, None, config=config, expert_bias=None)
    with pytest.raises(TypeError, match="router_weight must be a torch.Tensor"):
        RT._validate_route_inputs(hidden, "bad", config=config, expert_bias=None)
    with pytest.raises(ValueError, match="router_weight shape must be"):
        RT._validate_route_inputs(hidden, torch.zeros(3, 4), config=config, expert_bias=None)
    with pytest.raises(ValueError, match="router_weight dtype must be one of"):
        RT._validate_route_inputs(hidden, torch.zeros(4, 4, dtype=torch.int32), config=config, expert_bias=None)
    with pytest.raises(ValueError, match="router_weight is on"):
        RT._validate_route_inputs(hidden, torch.zeros(4, 4, device="meta"), config=config, expert_bias=None)
    assert RT._validate_route_inputs(hidden, router, config=config, expert_bias=torch.zeros(4)) is None


def test_fused_router_eligible_conditions():
    base = _routing_cfg()
    fake_npu = types.SimpleNamespace(device="npu:0", dtype=torch.bfloat16)
    router = torch.zeros(4, 4, dtype=torch.bfloat16)
    assert RT._fused_router_eligible(fake_npu, router, config=base) is True
    assert RT._fused_router_eligible(torch.zeros(2, 2, 4, dtype=torch.bfloat16), router, config=base) is False
    assert RT._fused_router_eligible(fake_npu, router, config=_routing_cfg(score_func="softmax")) is False
    assert (
        RT._fused_router_eligible(types.SimpleNamespace(device="npu:0", dtype=torch.float32), router, config=base)
        is False
    )
    assert RT._fused_router_eligible(fake_npu, None, config=base) is False
    assert RT._fused_router_eligible(fake_npu, router.float().half(), config=base) is False
    big = _routing_cfg(num_experts=65, top_k=65)
    assert RT._fused_router_eligible(fake_npu, torch.zeros(130, 4, dtype=torch.bfloat16), config=big) is False


def test_prepared_router_weights_cache_and_fallback(monkeypatch):
    config = _routing_cfg()
    monkeypatch.setattr(RT, "_ROUTER_PREPARE_CACHE", OrderedDict())
    monkeypatch.setattr(RT, "_ROUTER_PREPARE_CACHE_MAX", 1)
    router = torch.randn(4, 4)
    bias = torch.randn(4)
    first = RT._prepared_router_weights(router, bias, config)
    second = RT._prepared_router_weights(router, bias, config)
    assert first is second
    gate_hi, gate_lo, prepared_bias, dual = first
    assert dual is True and gate_lo is not None and gate_hi.dtype == torch.bfloat16
    assert prepared_bias.dtype == torch.float32
    RT._prepared_router_weights(torch.randn(4, 4), None, config)
    assert len(RT._ROUTER_PREPARE_CACHE) == 1
    bf16_prepared = RT._prepared_router_weights(torch.randn(4, 4, dtype=torch.bfloat16), None, config)
    assert bf16_prepared[1] is None and bf16_prepared[3] is False
    with torch.inference_mode():
        frozen = torch.randn(4, 4)
    assert RT._tensor_version(frozen) == -1
    uncached = RT._prepared_router_weights(frozen, None, config)
    assert uncached[3] is True


def test_route_heads_fused_kernel_paths(monkeypatch):
    config = _routing_cfg()
    hidden = torch.randn(3, 2, 4, dtype=torch.bfloat16)
    router = torch.randn(4, 4, dtype=torch.bfloat16)
    bias = torch.randn(4)

    def gate_fn(x, gate_hi, gate_lo, bias, experts, top_k, route_norm, route_scale, eps):
        return (
            torch.zeros(2, x.shape[0], top_k),
            torch.zeros(2, x.shape[0], top_k, dtype=torch.int64),
        )

    _fake_gating_module(monkeypatch, gate_fn)
    monkeypatch.setattr(RT, "_ROUTER_PREPARE_CACHE", OrderedDict())
    monkeypatch.setattr(RT, "_FUSED_ROUTER_KERNEL_LOGGED", False)
    probs, indices = RT._route_heads_fused_kernel(hidden, router, config=config, expert_bias=bias)
    assert probs.dtype == torch.float32 and indices.dtype == torch.int64
    RT._route_heads_fused_kernel(hidden, router, config=config, expert_bias=bias)

    _fake_gating_module(monkeypatch, lambda *args: (torch.zeros(1), torch.zeros(1)))
    with pytest.raises(RuntimeError, match="moe_gating_top_k returned shapes"):
        RT._route_heads_fused_kernel(hidden, router, config=config, expert_bias=bias)


def test_route_heads_fused_npu_op_and_fallbacks(monkeypatch):
    config = _routing_cfg()
    hidden = torch.randn(3, 2, 4, dtype=torch.bfloat16)
    router = torch.randn(4, 4, dtype=torch.bfloat16)
    bias = torch.randn(4)
    monkeypatch.setattr(RT, "_ROUTER_PREPARE_CACHE", OrderedDict())
    monkeypatch.setattr(RT, "_FUSED_ROUTER_KERNEL_LOGGED", False)

    def gate_fn(x, gate_hi, gate_lo, bias, experts, top_k, route_norm, route_scale, eps):
        return (
            torch.zeros(2, x.shape[0], top_k),
            torch.zeros(2, x.shape[0], top_k, dtype=torch.int64),
        )

    monkeypatch.setattr(RT, "_fused_router_eligible", lambda *args, **kwargs: True)
    _fake_gating_module(monkeypatch, gate_fn)
    probs, _ = RT.route_heads_fused(hidden, router, config=config, expert_bias=bias)
    assert probs.shape == (2, 3, 2)

    def broken_kernel(*args):
        raise RuntimeError("kernel boom")

    _fake_gating_module(monkeypatch, broken_kernel)

    def npu_op(x_head, top_k, bias=None, norm_type=0, renorm=1, routed_scaling_factor=1.0, eps=1e-12):
        return (
            torch.zeros(x_head.shape[0], top_k),
            torch.zeros(x_head.shape[0], top_k, dtype=torch.int64),
            None,
        )

    _fake_torch_npu(monkeypatch, npu_moe_gating_top_k=npu_op)
    probs, indices = RT.route_heads_fused(hidden, router, config=config, expert_bias=bias)
    assert probs.shape == (2, 3, 2) and indices.shape == (2, 3, 2)

    softmax_config = _routing_cfg(score_func="softmax", route_norm=False)
    probs, _ = RT.route_heads_fused(hidden, router, config=softmax_config, expert_bias=None)
    assert probs.shape == (2, 3, 2)

    def wrong_shape_op(*args, **kwargs):
        return torch.zeros(1), torch.zeros(1), None

    _fake_torch_npu(monkeypatch, npu_moe_gating_top_k=wrong_shape_op)
    probs, _ = RT.route_heads_fused(hidden, router, config=config, expert_bias=bias)
    assert probs.shape == (2, 3, 2)

    _fake_torch_npu(monkeypatch)
    probs, _ = RT.route_heads_fused(hidden, router, config=config, expert_bias=None)
    assert probs.shape == (2, 3, 2)

    monkeypatch.setitem(sys.modules, "torch_npu", None)
    probs, _ = RT.route_heads_fused(hidden, router, config=config, expert_bias=None)
    assert probs.shape == (2, 3, 2)

    big_config = CFG.MHMoEConfig(num_heads=1, head_dim=2, num_experts=2049, top_k=2, intermediate_size=4)
    big_hidden = torch.randn(1, 1, 2, dtype=torch.bfloat16)
    big_router = torch.randn(2049, 2, dtype=torch.bfloat16)
    _fake_torch_npu(monkeypatch, npu_moe_gating_top_k=npu_op)
    probs, _ = RT.route_heads_fused(big_hidden, big_router, config=big_config, expert_bias=None)
    assert probs.shape == (1, 1, 2)

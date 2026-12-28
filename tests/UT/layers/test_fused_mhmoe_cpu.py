#!/usr/bin/env python
# coding=utf-8
# pylint: disable=too-many-lines  # U1-U9 caller scenarios plus PR #1235 regression cases in one file.
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU unit tests for the public ``prepare_mhmoe_weights`` / ``fused_mhmoe`` entry.

Scenarios U1-U9 follow the external caller contract: only the public entry
points are imported, the real ``prepare_mhmoe_weights`` / ``full_forward``
pipeline runs end to end, and only the Ascend device kernels are stubbed.
Regression tests for PR #1235 review items (R2-2/R2-3 router cache,
R2-4 zero-row shared shard, R2-1/R2-5 fused-comm failure propagation,
R2-8/R2-9/R2-14 exchange, R2-11 hcom cache) are appended at the end.

Shapes are deliberately non-square (``head_dim != intermediate_size``) so a
transposed/permuted weight dimension is caught.
"""

from __future__ import annotations

import dataclasses
import gc
import importlib
import inspect
import os
import subprocess
import sys
import textwrap
import types
import weakref
from pathlib import Path
from unittest import mock

import pytest
import torch

import mindiesd
import mindiesd.layers as layers_pkg
import mindiesd.layers.mhmoe as mhmoe_pkg
from mindiesd import MHMoEWeights, fused_mhmoe, prepare_mhmoe_weights
from mindiesd.layers.mhmoe import resolve_topology
from mindiesd.layers.mhmoe.experts import set_fused_experts_hook

REPO_ROOT = Path(__file__).resolve().parents[3]
_FUSED_MHMOE_MODULE = importlib.import_module("mindiesd.layers.fused_mhmoe")
_ROUTING_MODULE = importlib.import_module("mindiesd.layers.mhmoe.routing")
_FUSED_OPS_MODULE = importlib.import_module("mindiesd.layers.mhmoe.fused_ops")
_PARALLEL_MODULE = importlib.import_module("mindiesd.layers.mhmoe.parallel")


@pytest.fixture(autouse=True)
def _cpu_routed_only_hook():
    """Pure-routed BF16 goes through ``experts_forward`` -> device hook.

    The hook stands in for the Ascend grouped-matmul implementation only;
    routing, validation and the manual merge linear stay real.
    """
    set_fused_experts_hook(lambda x, *args, **kwargs: torch.zeros_like(x))
    yield
    set_fused_experts_hook(None)


def _bf16_tensors(
    num_heads=4,
    head_dim=16,
    num_experts=5,
    inter=96,
    top_k=2,
    with_bias=True,
    with_shared=True,
    with_modality=True,
    seed=20261227,
):
    """BF16 layer weights: hidden=64, I=96 (non-square), rows=num_heads*num_experts."""
    hidden = num_heads * head_dim
    rows = num_heads * num_experts
    generator = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    tensors = dict(
        split_weight=rnd(hidden, hidden),
        merge_weight=rnd(hidden, hidden),
        router_weight=torch.randn(rows, head_dim, generator=generator),
        gate_weight=rnd(rows, head_dim, inter),
        up_weight=rnd(rows, head_dim, inter),
        down_weight=rnd(rows, inter, head_dim),
        top_k=top_k,
    )
    if with_bias:
        tensors["split_bias"] = rnd(hidden)
        tensors["merge_bias"] = rnd(hidden)
        tensors["expert_bias"] = torch.randn(rows, generator=generator)
    if with_shared:
        tensors["shared_expert"] = (rnd(2 * inter, hidden), rnd(hidden, inter))
    if with_modality:
        tensors["modality_expert"] = (rnd(3, 2 * inter, hidden), rnd(3, hidden, inter))
    return tensors


def _quant_tensors(
    num_heads=12,
    head_dim=256,
    num_experts=6,
    inter=1280,
    top_k=6,
    seed=20261227,
):
    """Quantized weights matching the d256 mixed-kernel profile (hidden=3072)."""
    hidden = num_heads * head_dim
    rows = num_heads * num_experts
    generator = torch.Generator().manual_seed(seed)

    def u8(*shape):
        return torch.randint(0, 255, shape, generator=generator, dtype=torch.uint8)

    routed = dict(
        gate_weight=(u8(rows, inter, head_dim // 2), u8(rows, inter, head_dim // 32)),
        up_weight=(u8(rows, inter, head_dim // 2), u8(rows, inter, head_dim // 32)),
        down_weight=(u8(rows, head_dim, inter // 2), u8(rows, head_dim, inter // 32)),
    )
    n = 4  # slot 0 = global shared, slots 1..3 = modality (matches omni quant buffers)
    q_fc1 = u8(n, 2 * inter, hidden)
    q_fc2 = u8(n, hidden, inter)
    s_fc1 = u8(n, 2 * inter, hidden // 32)
    s_fc2 = u8(n, hidden, inter // 32)
    return dict(
        head_dim=head_dim,
        hidden=hidden,
        rows=rows,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        split_weight=torch.zeros(hidden, hidden, dtype=torch.bfloat16),
        merge_weight=torch.zeros(hidden, hidden, dtype=torch.bfloat16),
        router_weight=torch.zeros(rows, head_dim),
        routed=routed,
        q_fc1=q_fc1,
        q_fc2=q_fc2,
        s_fc1=s_fc1,
        s_fc2=s_fc2,
    )


def _stub_device_kernels(monkeypatch):
    """Keep real prepare/full_forward; stub only the Ascend FFN kernels and record args."""
    calls = {"bf16": [], "quant": [], "w8a8": []}

    def bf16_stub(x, probs, indices, num_experts, gate, up, down, **kwargs):
        calls["bf16"].append(
            dict(x=x, probs=probs, indices=indices, num_experts=num_experts, gate=gate, up=up, down=down, **kwargs)
        )
        out = torch.zeros_like(x)
        shared = kwargs.get("x_shared")
        return out, (None if shared is None else shared)

    def make_quant_stub(bucket):
        def quant_stub(x, probs, indices, num_experts, wg, wg_s, wu, wu_s, wd, wd_s, **kwargs):
            calls[bucket].append(
                dict(
                    x=x,
                    probs=probs,
                    indices=indices,
                    num_experts=num_experts,
                    wg=wg,
                    wg_s=wg_s,
                    wu=wu,
                    wu_s=wu_s,
                    wd=wd,
                    wd_s=wd_s,
                    **kwargs,
                )
            )
            out = torch.zeros_like(x)
            shared = kwargs.get("x_shared")
            return out, (None if shared is None else shared)

        return quant_stub

    monkeypatch.setattr(_FUSED_OPS_MODULE, "local_moe_ffn_bf16", bf16_stub)
    monkeypatch.setattr(_FUSED_OPS_MODULE, "local_moe_ffn_mixed_w4a4_w8a8", make_quant_stub("quant"))
    monkeypatch.setattr(_FUSED_OPS_MODULE, "local_moe_ffn_w8a8", make_quant_stub("w8a8"))
    return calls


# ---------------------------------------------------------------------------
# U1: public exports and signature contract
# ---------------------------------------------------------------------------


def test_u1_public_exports_and_signatures():
    """U1: top level exports only prepare/fused/MHMoEWeights; internal types stay in mhmoe."""
    assert {"prepare_mhmoe_weights", "fused_mhmoe", "MHMoEWeights"} <= set(mindiesd.__all__)
    assert mindiesd.prepare_mhmoe_weights is prepare_mhmoe_weights
    assert mindiesd.fused_mhmoe is fused_mhmoe
    assert mindiesd.MHMoEWeights is MHMoEWeights
    assert {"prepare_mhmoe_weights", "fused_mhmoe", "MHMoEWeights"} <= set(layers_pkg.__all__)
    for internal in (
        "MHMoEConfig",
        "MHMoEParallelConfig",
        "MHMoEWeight",
        "MHMoEQuantWeight",
        "SharedExpertWeights",
        "resolve_parallel_config",
    ):
        assert not hasattr(mindiesd, internal)
        assert not hasattr(layers_pkg, internal)
    for internal in (
        "MHMoEConfig",
        "MHMoEParallelConfig",
        "MHMoEWeight",
        "MHMoEQuantWeight",
        "SharedExpertWeights",
    ):
        assert hasattr(mhmoe_pkg, internal)
    assert not hasattr(mhmoe_pkg, "resolve_parallel_config")

    prepare_sig = inspect.signature(prepare_mhmoe_weights)
    params = list(prepare_sig.parameters.values())
    assert [p.name for p in params] == [
        "split_weight",
        "merge_weight",
        "router_weight",
        "gate_weight",
        "up_weight",
        "down_weight",
        "top_k",
        "split_bias",
        "merge_bias",
        "expert_bias",
        "shared_expert",
        "modality_expert",
        "head_parallel_size",
        "num_experts",
        "score_func",
        "route_norm",
        "route_scale",
    ]
    assert len(params) == 17
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)
    required = (
        "split_weight",
        "merge_weight",
        "router_weight",
        "gate_weight",
        "up_weight",
        "down_weight",
        "top_k",
    )
    defaults = {
        "split_bias": None,
        "merge_bias": None,
        "expert_bias": None,
        "shared_expert": None,
        "modality_expert": None,
        "head_parallel_size": 1,
        "num_experts": None,
        "score_func": "sigmoid",
        "route_norm": True,
        "route_scale": 1.0,
    }
    for name in required:
        assert prepare_sig.parameters[name].default is inspect.Parameter.empty
    for name, expected in defaults.items():
        assert prepare_sig.parameters[name].default == expected

    fused_sig = inspect.signature(fused_mhmoe)
    fused_params = list(fused_sig.parameters.values())
    assert [p.name for p in fused_params] == [
        "hidden_states",
        "weights",
        "modality_group_sizes",
        "token_state",
    ]
    assert [p.kind for p in fused_params] == [
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.KEYWORD_ONLY,
    ]
    assert fused_params[2].default is None
    assert fused_params[3].default is None

    weights_fields = [field.name for field in dataclasses.fields(MHMoEWeights)]
    assert weights_fields == [
        "config",
        "parallel_config",
        "split_weight",
        "split_bias",
        "merge_weight",
        "merge_bias",
        "router_weight",
        "expert_bias",
        "gate_weight",
        "up_weight",
        "down_weight",
        "shared_expert",
        "modality_expert",
        "stacked_experts",
    ]
    shared_fields = [field.name for field in dataclasses.fields(mhmoe_pkg.SharedExpertWeights)]
    assert shared_fields == ["w_fc1", "w_fc2", "w_fc1_scale", "w_fc2_scale"]


# ---------------------------------------------------------------------------
# U2: BF16 minimal caller (only routed experts, only required args)
# ---------------------------------------------------------------------------


def test_u2_bf16_minimal_routed_only(monkeypatch):
    """U2: seven required prepare args only; forward with default optional args."""
    calls = _stub_device_kernels(monkeypatch)
    tensors = _bf16_tensors(with_bias=False, with_shared=False, with_modality=False)
    weights = prepare_mhmoe_weights(**tensors)
    assert isinstance(weights, MHMoEWeights)
    assert weights.quantized is False
    assert weights.shared_expert is None
    assert weights.modality_expert is None
    assert weights.stacked_experts is None
    assert weights.config.num_heads == 4
    assert weights.config.head_dim == 16
    assert weights.config.num_experts == 5
    assert weights.config.hidden_size == 64
    assert weights.config.split_merge_dim == 64
    assert weights.config.top_k == 2
    assert weights.config.score_func == "sigmoid"
    assert weights.config.route_norm is True
    assert weights.config.route_scale == 1.0
    assert weights.parallel_config.head_parallel_size == 1

    hidden_states = torch.randn(7, 64, dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights)
    assert output.shape == (7, 64)
    assert output.dtype == torch.bfloat16
    # Pure routed path goes through experts_forward (device hook), no shared kernel call.
    assert not calls["bf16"]
    assert not calls["quant"]


def test_u2b_rectangular_hidden_size(monkeypatch):
    """Rectangular model: split/merge width (num_heads*head_dim) differs from hidden_size."""
    calls = _stub_device_kernels(monkeypatch)
    num_heads, head_dim, num_experts, inter, hidden = 4, 16, 5, 96, 96
    split_dim = num_heads * head_dim
    rows = num_heads * num_experts
    generator = torch.Generator().manual_seed(11)

    def rnd(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    weights = prepare_mhmoe_weights(
        split_weight=rnd(split_dim, hidden),
        merge_weight=rnd(hidden, split_dim),
        split_bias=rnd(split_dim),
        merge_bias=rnd(hidden),
        router_weight=torch.randn(rows, head_dim, generator=generator),
        expert_bias=torch.randn(rows, generator=generator),
        gate_weight=rnd(rows, head_dim, inter),
        up_weight=rnd(rows, head_dim, inter),
        down_weight=rnd(rows, inter, head_dim),
        shared_expert=(rnd(2 * inter, hidden), rnd(hidden, inter)),
        modality_expert=(rnd(3, 2 * inter, hidden), rnd(3, hidden, inter)),
        top_k=2,
    )
    assert weights.config.hidden_size == hidden
    assert weights.config.split_merge_dim == split_dim
    assert weights.config.num_heads == num_heads
    assert weights.config.head_dim == head_dim
    assert weights.split_bias.shape == (split_dim,)
    assert weights.merge_bias.shape == (hidden,)

    hidden_states = torch.randn(6, hidden, dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(1, 2, 3))
    assert output.shape == (6, hidden)
    assert output.dtype == torch.bfloat16
    assert calls["bf16"][-1]["w_shared_fc1"].shape == (4, 2 * inter, hidden)


# ---------------------------------------------------------------------------
# U3: BF16 full MAGI-2 shape (1 global shared + 3 modality)
# ---------------------------------------------------------------------------


def test_u3_bf16_full_shared_and_modality(monkeypatch):
    """U3: bias trio + shared + 3 modality + 2-D promotion + zero-length modality."""
    calls = _stub_device_kernels(monkeypatch)
    tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=True)
    weights = prepare_mhmoe_weights(
        **tensors,
        num_experts=5,
        head_parallel_size=1,
        score_func="sigmoid",
        route_norm=True,
        route_scale=1.0,
    )
    assert weights.quantized is False
    assert weights.shared_expert.w_fc1.shape == (1, 192, 64)
    assert weights.shared_expert.w_fc2.shape == (1, 64, 96)
    assert weights.modality_expert.w_fc1.shape == (3, 192, 64)
    assert weights.stacked_experts.w_fc1.shape == (4, 192, 64)
    assert weights.stacked_experts.w_fc2.shape == (4, 64, 96)
    assert torch.equal(weights.stacked_experts.w_fc1[:1], weights.shared_expert.w_fc1)
    assert torch.equal(weights.stacked_experts.w_fc1[1:], weights.modality_expert.w_fc1)
    assert weights.split_bias is not None and weights.merge_bias is not None
    assert weights.expert_bias is not None and weights.expert_bias.shape == (20,)

    hidden_states = torch.randn(12, 64, dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(3, 4, 5), token_state=None)
    assert output.shape == (12, 64)
    assert output.dtype == torch.bfloat16
    call = calls["bf16"][-1]
    assert call["shared_group_sizes"] == (3, 4, 5)
    assert call["x_shared"] is hidden_states
    assert call["w_shared_fc1"].data_ptr() == weights.stacked_experts.w_fc1.data_ptr()
    assert call["w_shared_fc2"].data_ptr() == weights.stacked_experts.w_fc2.data_ptr()
    assert call["gate"] is weights.gate_weight.tensor
    assert call["up"] is weights.up_weight.tensor
    assert call["down"] is weights.down_weight.tensor

    # A modality with zero tokens is legal as long as length and sum still hold.
    fused_mhmoe(hidden_states, weights, modality_group_sizes=(0, 12, 0))
    assert calls["bf16"][-1]["shared_group_sizes"] == (0, 12, 0)


# ---------------------------------------------------------------------------
# U4: BF16 shared-only + non-default routing scalars + N_m variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modality_count", [0, 1, 2])
def test_u4_bf16_shared_only_and_non_default_scalars(monkeypatch, modality_count):
    """U4: shared-only (N_m=0) plus 2-D N_m=1 and 3-D N_m=2 modality variants."""
    calls = _stub_device_kernels(monkeypatch)
    tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=False)
    if modality_count == 1:
        # 2-D single modality expert: prepare promotes it to [1, ...] via a view.
        tensors["modality_expert"] = (
            tensors["shared_expert"][0].clone(),
            tensors["shared_expert"][1].clone(),
        )
    elif modality_count == 2:
        tensors["modality_expert"] = (
            torch.cat([tensors["shared_expert"][0].unsqueeze(0)] * 2, dim=0).clone(),
            torch.cat([tensors["shared_expert"][1].unsqueeze(0)] * 2, dim=0).clone(),
        )
    weights = prepare_mhmoe_weights(
        **tensors,
        num_experts=5,
        score_func="softmax",
        route_norm=False,
        route_scale=2.5,
    )
    assert weights.config.score_func == "softmax"
    assert weights.config.route_norm is False
    assert weights.config.route_scale == 2.5
    assert weights.shared_expert.w_fc1.shape == (1, 192, 64)
    assert weights.stacked_experts.w_fc1.shape == (1 + modality_count, 192, 64)

    hidden_states = torch.randn(12, 64, dtype=torch.bfloat16)
    if modality_count == 0:
        assert weights.modality_expert is None
        output = fused_mhmoe(hidden_states, weights)
        assert output.shape == (12, 64)
        assert calls["bf16"][-1]["shared_group_sizes"] is None
        assert calls["bf16"][-1]["x_shared"] is hidden_states
        with pytest.raises(ValueError, match="must be None when the layer has no modality_expert"):
            fused_mhmoe(hidden_states, weights, modality_group_sizes=(12,))
    elif modality_count == 1:
        assert weights.modality_expert.w_fc1.shape == (1, 192, 64)
        output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(12,))
        assert output.shape == (12, 64)
        assert calls["bf16"][-1]["shared_group_sizes"] == (12,)
    else:
        assert weights.modality_expert.w_fc1.shape == (2, 192, 64)
        output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(5, 7))
        assert output.shape == (12, 64)
        assert calls["bf16"][-1]["shared_group_sizes"] == (5, 7)


# ---------------------------------------------------------------------------
# U5: quantized full (MXFP4 routed + MXFP8 shared/modality, zero-copy)
# ---------------------------------------------------------------------------


def test_u5_quant_full_zero_copy(monkeypatch):
    """U5: quantized routed pairs + four-tuple shared/modality; zero-copy stack."""
    calls = _stub_device_kernels(monkeypatch)
    quant = _quant_tensors()
    weights = prepare_mhmoe_weights(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        shared_expert=(quant["q_fc1"][0:1], quant["q_fc2"][0:1], quant["s_fc1"][0:1], quant["s_fc2"][0:1]),
        modality_expert=(
            quant["q_fc1"][1:4],
            quant["q_fc2"][1:4],
            quant["s_fc1"][1:4],
            quant["s_fc2"][1:4],
        ),
        num_experts=quant["num_experts"],
    )
    assert weights.quantized is True
    stacked = weights.stacked_experts
    assert stacked.w_fc1.shape == (4, 2 * quant["inter"], quant["hidden"])
    assert stacked.w_fc2.shape == (4, quant["hidden"], quant["inter"])
    sources = {
        "w_fc1": quant["q_fc1"],
        "w_fc2": quant["q_fc2"],
        "w_fc1_scale": quant["s_fc1"],
        "w_fc2_scale": quant["s_fc2"],
    }
    for name, source in sources.items():
        merged = getattr(stacked, name)
        assert merged.untyped_storage().data_ptr() == source.untyped_storage().data_ptr(), name
        assert merged.data_ptr() == source.data_ptr(), name
        assert merged.storage_offset() == 0, name
        assert merged.shape == source.shape, name

    hidden_states = torch.zeros(12, quant["hidden"], dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(3, 4, 5))
    assert output.shape == (12, quant["hidden"])
    call = calls["quant"][-1]
    assert call["shared_group_sizes"] == (3, 4, 5)
    assert call["x_shared"] is hidden_states
    assert call["w_shared_fc1"].shape == (4, 2 * quant["inter"], quant["hidden"])
    assert call["w_shared_fc2"].shape == (4, quant["hidden"], quant["inter"])
    assert call["w_shared_fc1_scale"].shape == (4, 2 * quant["inter"], quant["hidden"] // 32)
    assert call["w_shared_fc2_scale"].shape == (4, quant["hidden"], quant["inter"] // 32)
    assert call["w_shared_fc1"].data_ptr() == stacked.w_fc1.data_ptr()


# ---------------------------------------------------------------------------
# U6: quantized boundaries (N_s, N_m) = (0, 0) and (1, 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_shared", [False, True])
def test_u6_quant_routed_only_and_shared_only(monkeypatch, with_shared):
    """U6: quantized routed without shared, and with a single global shared expert."""
    calls = _stub_device_kernels(monkeypatch)
    quant = _quant_tensors()
    kwargs = dict(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        num_experts=quant["num_experts"],
    )
    if with_shared:
        kwargs["shared_expert"] = (
            quant["q_fc1"][0:1],
            quant["q_fc2"][0:1],
            quant["s_fc1"][0:1],
            quant["s_fc2"][0:1],
        )
    weights = prepare_mhmoe_weights(**kwargs)
    hidden_states = torch.zeros(12, quant["hidden"], dtype=torch.bfloat16)
    if not with_shared:
        assert weights.shared_expert is None
        assert weights.modality_expert is None
        assert weights.stacked_experts is None
        output = fused_mhmoe(hidden_states, weights)
        assert output.shape == (12, quant["hidden"])
        call = calls["quant"][-1]
        assert "x_shared" not in call
        assert "w_shared_fc1" not in call
        with pytest.raises(ValueError, match="must be None when the layer has no modality_expert"):
            fused_mhmoe(hidden_states, weights, modality_group_sizes=(12,))
    else:
        assert weights.stacked_experts.w_fc1.shape == (1, 2 * quant["inter"], quant["hidden"])
        output = fused_mhmoe(hidden_states, weights)
        assert output.shape == (12, quant["hidden"])
        call = calls["quant"][-1]
        assert call["x_shared"] is hidden_states
        assert call["shared_group_sizes"] is None
        assert call["w_shared_fc1"].shape == (1, 2 * quant["inter"], quant["hidden"])


# ---------------------------------------------------------------------------
# U7: HEAD parallel layout, full weight slicing, token_state (2-process gloo)
# ---------------------------------------------------------------------------


def test_u7_fullmesh_layout_single_process():
    """U7 (layout): fullmesh contiguous blocks, group_id = rank % G, position = rank // G."""
    config = mhmoe_pkg.MHMoEParallelConfig(head_parallel_size=4, world_size=8, rank=5)
    assert config.group_id == 1
    assert config.position == 1
    assert config.position_size == 2
    assert config.exchange_groups() == ((0, 1, 2, 3), (4, 5, 6, 7))
    assert config.local_head_range(12) == (3, 6)
    assert mhmoe_pkg.MHMoEParallelConfig(head_parallel_size=4, world_size=8, rank=0).local_head_range(12) == (0, 3)
    assert mhmoe_pkg.MHMoEParallelConfig(head_parallel_size=4, world_size=8, rank=7).local_head_range(12) == (9, 12)


def test_u7_token_state_rejected_without_head_parallel():
    """U7: token_state is only accepted with head_parallel_size > 1."""
    tensors = _bf16_tensors(with_bias=False, with_shared=False, with_modality=False)
    weights = prepare_mhmoe_weights(**tensors)
    hidden_states = torch.randn(7, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="token_state is only supported with HEAD parallel"):
        fused_mhmoe(hidden_states, weights, token_state={"split_sizes": (7,)})
    with pytest.raises(TypeError, match="token_state must be a dict"):
        fused_mhmoe(hidden_states, weights, token_state="not-a-dict")


_WORKER_BOOTSTRAP = textwrap.dedent(
    """
    import os
    import sys

    os.environ["MINDIE_TEST_MODE"] = "CPU"
    root = sys.argv[1]
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.join(root, "tests"))
    from utils.utils.torch_npu_mock import mock_torch_npu

    mock_torch_npu()
    from tests.UT.layers.test_fused_mhmoe_cpu import _parallel_worker

    _parallel_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    """
)


def _parallel_worker(rank, world_size, init_file):
    """Two-process gloo worker for U7 + R2-1/R2-5/R2-8/R2-9/R2-14 regression checks."""
    import torch.distributed as dist

    from mindiesd.layers.mhmoe import fused_ops, parallel

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        config = mhmoe_pkg.MHMoEConfig(
            num_heads=4,
            head_dim=16,
            num_experts=3,
            top_k=2,
            intermediate_size=96,
        )

        # --- U7: full weights (rows = num_heads * E = 12) sliced to this rank's heads ---
        generator = torch.Generator().manual_seed(7)

        def rnd(*shape):
            return torch.randn(*shape, generator=generator).to(torch.bfloat16)

        num_heads, head_dim, num_experts, inter = 4, 16, 3, 96
        hidden = num_heads * head_dim
        full_rows = num_heads * num_experts
        split_weight = rnd(hidden, hidden)
        merge_weight = rnd(hidden, hidden)
        router_full = torch.randn(full_rows, head_dim, generator=generator)
        gate_full = rnd(full_rows, head_dim, inter)
        up_full = rnd(full_rows, head_dim, inter)
        down_full = rnd(full_rows, inter, head_dim)
        shared_expert = (rnd(2 * inter, hidden), rnd(hidden, inter))
        modality_expert = (rnd(3, 2 * inter, hidden), rnd(3, hidden, inter))

        weights = prepare_mhmoe_weights(
            split_weight=split_weight,
            merge_weight=merge_weight,
            router_weight=router_full,
            gate_weight=gate_full,
            up_weight=up_full,
            down_weight=down_full,
            top_k=2,
            shared_expert=shared_expert,
            modality_expert=modality_expert,
            num_experts=num_experts,
            head_parallel_size=2,
        )
        assert weights.config.num_heads == 4
        assert weights.config.num_experts == 3
        assert weights.parallel_config.head_parallel_size == 2
        assert weights.parallel_config.exchange_groups() == ((0, 1),)
        assert weights.router_weight.shape == (6, 16)
        assert weights.gate_weight.tensor.shape == (6, 16, 96)
        assert weights.up_weight.tensor.shape == (6, 16, 96)
        assert weights.down_weight.tensor.shape == (6, 96, 16)
        row_offset = rank * 6
        assert weights.gate_weight.tensor.untyped_storage().data_ptr() == gate_full.untyped_storage().data_ptr()
        assert weights.gate_weight.tensor.storage_offset() == row_offset * head_dim * inter
        assert weights.down_weight.tensor.storage_offset() == row_offset * inter * head_dim
        assert weights.router_weight.untyped_storage().data_ptr() == router_full.untyped_storage().data_ptr()
        assert weights.router_weight.storage_offset() == row_offset * head_dim

        topology = resolve_topology(config, weights.parallel_config)

        # --- R2-9: merge_linear_exchange rejects malformed token_state before any collective ---
        bad_output = torch.zeros(4, 2, 16, dtype=torch.bfloat16)
        try:
            fused_ops.merge_linear_exchange(
                bad_output,
                merge_weight,
                None,
                topology,
                {"split_sizes": (2, 2), "group_ids": (0, 0), "rank_order": (0, 1)},
                config,
            )
        except ValueError as exc:
            assert "permutation" in str(exc), str(exc)
        else:
            raise AssertionError("merge_linear_exchange accepted duplicate group_ids")

        # --- U7: forward with token_state (no all_gather) and without (exactly one) ---
        kernel_calls = []

        def bf16_stub(x, probs, indices, kernel_experts, gate, up, down, **kwargs):
            kernel_calls.append((x.shape, kwargs))
            out = torch.zeros_like(x)
            shared = kwargs.get("x_shared")
            return out, (None if shared is None else shared)

        orig_all_gather = dist.all_gather
        gather_counter = {"count": 0}

        def counting_all_gather(*args, **kwargs):
            gather_counter["count"] += 1
            return orig_all_gather(*args, **kwargs)

        with (
            mock.patch.object(fused_ops, "local_moe_ffn_bf16", bf16_stub),
            mock.patch.object(fused_ops, "_get_npu_op", lambda name: None),
            mock.patch.object(dist, "all_gather", counting_all_gather),
        ):
            hidden_states = torch.randn(6, 64, dtype=torch.bfloat16)
            gather_counter["count"] = 0
            output = fused_mhmoe(
                hidden_states,
                weights,
                modality_group_sizes=(2, 2, 2),
                token_state={"split_sizes": (6, 6)},
            )
            assert output.shape == (6, 64), output.shape
            assert gather_counter["count"] == 0, gather_counter["count"]
            assert kernel_calls[-1][0] == (12, 2, 16)
            assert kernel_calls[-1][1]["shared_group_sizes"] == (2, 2, 2)

            gather_counter["count"] = 0
            output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(2, 2, 2))
            assert output.shape == (6, 64), output.shape
            # R2-8: split_linear_exchange resolves the sizes once and passes them to
            # exchange_forward, so the fallback path gathers only once (not twice).
            assert gather_counter["count"] == 1, gather_counter["count"]

            # --- R2-14: non-contiguous, unequal-length exchange roundtrip ---
            local_tokens = 5 + rank * 2
            big = torch.randn(local_tokens, 4, 32, dtype=torch.bfloat16)
            non_contiguous = big[..., ::2]
            assert not non_contiguous.is_contiguous()
            exchanged, state = parallel.exchange_forward(non_contiguous, topology, config)
            reconstructed = parallel.reverse_exchange(exchanged, topology, state, config)
            assert reconstructed.shape == non_contiguous.shape
            assert torch.equal(reconstructed, non_contiguous)

            # --- R2-1/R2-5: fused F1 failure on one rank propagates (no fallback) ---
            def fake_f1_op(padded_input, weight, hcom, group_size):
                if rank == 0:
                    raise RuntimeError("injected fused F1 failure")
                rows = padded_input.shape[0] * group_size
                cols = padded_input.shape[1] // group_size
                return torch.zeros(rows, cols, dtype=padded_input.dtype)

            def forbidden_fallback(*args, **kwargs):
                raise AssertionError("split_linear_exchange fell back after fused comm failure")

            x_f1 = torch.randn(6, 64, dtype=torch.bfloat16)
            with (
                mock.patch.object(
                    fused_ops, "_get_npu_op", lambda name: fake_f1_op if name == "npu_matmul_all_to_all" else None
                ),
                mock.patch.object(fused_ops, "_exchange_hcom_name", lambda group: "fake-comm"),
                mock.patch.object(fused_ops, "exchange_forward", forbidden_fallback),
            ):
                if rank == 0:
                    try:
                        fused_ops.split_linear_exchange(
                            x_f1, split_weight, None, topology, config, token_state={"split_sizes": (6, 6)}
                        )
                    except RuntimeError as exc:
                        assert "injected fused F1 failure" in str(exc)
                    else:
                        raise AssertionError("rank0 did not propagate the fused F1 failure")
                else:
                    x_local, _ = fused_ops.split_linear_exchange(
                        x_f1, split_weight, None, topology, config, token_state={"split_sizes": (6, 6)}
                    )
                    assert x_local.shape == (12, 2, 16)

            # --- R2-1/R2-5: fused F4 failure on one rank propagates (no fallback) ---
            def fake_f4_op(x1, weight, hcom, group_size, all2all_out_flag=False):
                if rank == 0:
                    raise RuntimeError("injected fused F4 failure")
                return torch.zeros(x1.shape[0] // group_size, weight.shape[0], dtype=x1.dtype), None

            def forbidden_reverse(*args, **kwargs):
                raise AssertionError("merge_linear_exchange fell back after fused comm failure")

            output_local = torch.randn(12, 2, 16, dtype=torch.bfloat16)
            exchange_state = {"split_sizes": (6, 6), "group_ids": (0, 1), "rank_order": (0, 1)}
            with (
                mock.patch.object(
                    fused_ops, "_get_npu_op", lambda name: fake_f4_op if name == "npu_all_to_all_matmul" else None
                ),
                mock.patch.object(fused_ops, "_exchange_hcom_name", lambda group: "fake-comm"),
                mock.patch.object(fused_ops, "reverse_exchange", forbidden_reverse),
            ):
                if rank == 0:
                    try:
                        fused_ops.merge_linear_exchange(
                            output_local, merge_weight, None, topology, exchange_state, config
                        )
                    except RuntimeError as exc:
                        assert "injected fused F4 failure" in str(exc)
                    else:
                        raise AssertionError("rank0 did not propagate the fused F4 failure")
                else:
                    merged = fused_ops.merge_linear_exchange(
                        output_local, merge_weight, None, topology, exchange_state, config
                    )
                    assert merged.shape == (6, 64)

        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_u7_head_parallel_two_process_gloo(tmp_path):
    """U7: 2-process gloo (W=2, G=2) full weight slicing, token_state, exchange + failure injection."""
    init_file = str(tmp_path / "gloo_u7.init")
    env = dict(os.environ, MINDIE_TEST_MODE="CPU", PYTHONDONTWRITEBYTECODE="1")
    # Both ranks must be launched before either communicates, so Popen is used
    # instead of a with-block; the finally clause kills any surviving child.
    processes = [
        subprocess.Popen(  # pylint: disable=consider-using-with
            [sys.executable, "-c", _WORKER_BOOTSTRAP, str(REPO_ROOT), str(rank), "2", init_file],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank in range(2)
    ]
    results = []
    try:
        for process in processes:
            output, _ = process.communicate(timeout=240)
            results.append((process.returncode, output))
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
    for rank, (returncode, output) in enumerate(results):
        assert returncode == 0, f"rank {rank} failed:\n{output}"


# ---------------------------------------------------------------------------
# U8: prepare once, forward many times (different T / groups per request)
# ---------------------------------------------------------------------------


def test_u8_prepare_once_forward_many(monkeypatch):
    """U8: one prepared bundle reused across forwards with varying T and modality groups."""
    calls = _stub_device_kernels(monkeypatch)
    tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=True)
    weights = prepare_mhmoe_weights(**tensors, num_experts=5)
    addresses = {name: getattr(weights, name).data_ptr() for name in ("split_weight", "merge_weight", "router_weight")}
    tensor_ids = {
        name: id(getattr(weights, name))
        for name in ("split_weight", "merge_weight", "router_weight", "gate_weight", "up_weight", "down_weight")
    }

    for tokens, groups in ((12, (3, 4, 5)), (20, (0, 10, 10)), (8, (8, 0, 0))):
        hidden_states = torch.randn(tokens, 64, dtype=torch.bfloat16)
        output = fused_mhmoe(hidden_states, weights, modality_group_sizes=groups)
        assert output.shape == (tokens, 64)
        call = calls["bf16"][-1]
        assert call["shared_group_sizes"] == groups
        assert call["x_shared"] is hidden_states

    assert len(calls["bf16"]) == 3
    assert all(getattr(weights, name).data_ptr() == addr for name, addr in addresses.items())
    assert all(id(getattr(weights, name)) == tensor_id for name, tensor_id in tensor_ids.items())

    # Forward never re-runs prepare.
    with mock.patch.object(
        _FUSED_MHMOE_MODULE, "prepare_mhmoe_weights", side_effect=AssertionError("forward must not call prepare")
    ):
        output = fused_mhmoe(torch.randn(4, 64, dtype=torch.bfloat16), weights, modality_group_sizes=(2, 1, 1))
    assert output.shape == (4, 64)


# ---------------------------------------------------------------------------
# U9: unsupported combinations and parameter validation matrices
# ---------------------------------------------------------------------------


def _quant_pair(rows, head_dim, inter):
    return (
        torch.zeros(rows, inter, head_dim // 2, dtype=torch.uint8),
        torch.zeros(rows, inter, head_dim // 32, dtype=torch.uint8),
    )


def _quant_down(rows, head_dim, inter):
    return (
        torch.zeros(rows, head_dim, inter // 2, dtype=torch.uint8),
        torch.zeros(rows, head_dim, inter // 32, dtype=torch.uint8),
    )


def _quant_shared(inter, hidden, count=1, scale=True):
    parts = [
        torch.zeros(count, 2 * inter, hidden, dtype=torch.uint8),
        torch.zeros(count, hidden, inter, dtype=torch.uint8),
    ]
    if scale:
        parts.extend(
            [
                torch.zeros(count, 2 * inter, hidden // 32, dtype=torch.uint8),
                torch.zeros(count, hidden, inter // 32, dtype=torch.uint8),
            ]
        )
    return tuple(parts)


@pytest.mark.parametrize(
    "mutate, exc, message",
    [
        # shared/modality combination limits
        (
            lambda t: {
                **t,
                "shared_expert": (
                    torch.zeros(2, 192, 64, dtype=torch.bfloat16),
                    torch.zeros(2, 64, 96, dtype=torch.bfloat16),
                ),
            },
            ValueError,
            "shared_expert: 2 shared experts are not supported",
        ),
        (
            lambda t: {
                **t,
                "shared_expert": (
                    torch.zeros(192, 64, dtype=torch.bfloat16),
                    torch.zeros(64, 96, dtype=torch.bfloat16),
                ),
                "modality_expert": (
                    torch.zeros(4, 192, 64, dtype=torch.bfloat16),
                    torch.zeros(4, 64, 96, dtype=torch.bfloat16),
                ),
            },
            ValueError,
            "modality_expert: 4 modality experts are not supported",
        ),
        (
            lambda t: {**t, "shared_expert": None},
            ValueError,
            "modality_expert is not supported without shared_expert",
        ),
        (
            lambda t: {
                **t,
                "modality_expert": (
                    torch.zeros(3, 128, 64, dtype=torch.bfloat16),
                    torch.zeros(3, 64, 64, dtype=torch.bfloat16),
                ),
            },
            ValueError,
            "must share intermediate_size/hidden with shared_expert",
        ),
        # shapes / layout
        (
            lambda t: {**t, "split_weight": torch.zeros(64, 32, dtype=torch.bfloat16)},
            ValueError,
            "merge_weight shape must be",
        ),
        (
            lambda t: {**t, "split_weight": torch.zeros(64, 64, dtype=torch.bfloat16).t()},
            ValueError,
            "split_weight must be contiguous",
        ),
        (
            lambda t: {**t, "up_weight": torch.zeros(20, 16, 48, dtype=torch.bfloat16)},
            ValueError,
            "up_weight shape must be",
        ),
        (
            lambda t: {**t, "down_weight": torch.zeros(20, 16, 96, dtype=torch.bfloat16)},
            ValueError,
            "down_weight shape must be",
        ),
        (
            lambda t: {**t, "gate_weight": torch.zeros(20, 96, 16, dtype=torch.bfloat16).transpose(1, 2)},
            ValueError,
            "gate_weight must be contiguous",
        ),
        (
            lambda t: {**t, "router_weight": torch.zeros(20, 16, dtype=torch.float32)[:, ::2]},
            ValueError,
            "router_weight shape must be",
        ),
        (
            lambda t: {**t, "expert_bias": torch.zeros(19, dtype=torch.float32)},
            ValueError,
            "expert_bias shape must be",
        ),
        (
            lambda t: {**t, "split_bias": torch.zeros(32, dtype=torch.bfloat16)},
            ValueError,
            "split_bias shape must be",
        ),
        # routing scalars
        (
            lambda t: {**t, "top_k": 0},
            ValueError,
            "top_k must be >= 1",
        ),
        (
            lambda t: {**t, "top_k": True},
            TypeError,
            "top_k must be an int",
        ),
        (
            lambda t: {**t, "top_k": 6},
            ValueError,
            r"top_k \(6\) must be <= num_experts \(5\)",
        ),
        (
            lambda t: {**t, "score_func": "gelu"},
            ValueError,
            "score_func must be one of",
        ),
        (
            lambda t: {**t, "route_norm": 1},
            TypeError,
            "route_norm must be a bool",
        ),
        (
            lambda t: {**t, "route_scale": float("nan")},
            ValueError,
            "route_scale must be finite and > 0",
        ),
        (
            lambda t: {**t, "route_scale": 0.0},
            ValueError,
            "route_scale must be finite and > 0",
        ),
        (
            lambda t: {**t, "route_scale": "1.0"},
            TypeError,
            "route_scale must be a number",
        ),
        # num_experts tri-state mismatch
        (
            lambda t: {**t, "num_experts": 4},
            ValueError,
            r"routed weight rows \(20\) must equal",
        ),
        # head parallel validation
        (
            lambda t: {**t, "head_parallel_size": 3},
            ValueError,
            "must be divisible by head_parallel_size",
        ),
        (
            lambda t: {**t, "head_parallel_size": 2},
            RuntimeError,
            "requires an initialized torch.distributed process group",
        ),
    ],
)
def test_u9_prepare_rejects_unsupported(mutate, exc, message):
    """U9: every unsupported combination / invalid prepare argument raises explicitly."""
    tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=True)
    kwargs = mutate(tensors)
    with pytest.raises(exc, match=message):
        prepare_mhmoe_weights(**{"num_experts": 5, **kwargs})


def test_u9_prepare_rejects_bad_quant_shapes():
    """U9: MXFP4/MXFP8 shape, dtype and group-size constraints."""
    quant = _quant_tensors()
    base = dict(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        shared_expert=(
            quant["q_fc1"][0:1],
            quant["q_fc2"][0:1],
            quant["s_fc1"][0:1],
            quant["s_fc2"][0:1],
        ),
        modality_expert=(
            quant["q_fc1"][1:4],
            quant["q_fc2"][1:4],
            quant["s_fc1"][1:4],
            quant["s_fc2"][1:4],
        ),
        num_experts=quant["num_experts"],
    )
    rows, head_dim, inter = quant["rows"], quant["head_dim"], quant["inter"]
    with pytest.raises(ValueError, match="must be torch.uint8"):
        prepare_mhmoe_weights(
            **{
                **base,
                "gate_weight": (
                    torch.zeros(rows, inter, head_dim // 2),
                    torch.zeros(rows, inter, head_dim // 32, dtype=torch.uint8),
                ),
            }
        )
    with pytest.raises(ValueError, match="must be 3-D"):
        prepare_mhmoe_weights(
            **{
                **base,
                "up_weight": (
                    torch.zeros(rows, inter, dtype=torch.uint8),
                    torch.zeros(rows, inter, dtype=torch.uint8),
                ),
            }
        )
    with pytest.raises(ValueError, match="inconsistent with MXFP4 group size"):
        prepare_mhmoe_weights(
            **{
                **base,
                "gate_weight": (
                    torch.zeros(rows, inter, head_dim // 4, dtype=torch.uint8),
                    torch.zeros(rows, inter, head_dim // 32, dtype=torch.uint8),
                ),
                "up_weight": (
                    torch.zeros(rows, inter, head_dim // 4, dtype=torch.uint8),
                    torch.zeros(rows, inter, head_dim // 32, dtype=torch.uint8),
                ),
            }
        )
    with pytest.raises(ValueError, match="must be a multiple of 32"):
        prepare_mhmoe_weights(
            **{
                **base,
                "gate_weight": (
                    torch.zeros(rows, inter - 16, head_dim // 2, dtype=torch.uint8),
                    torch.zeros(rows, inter - 16, head_dim // 32, dtype=torch.uint8),
                ),
                "up_weight": (
                    torch.zeros(rows, inter - 16, head_dim // 2, dtype=torch.uint8),
                    torch.zeros(rows, inter - 16, head_dim // 32, dtype=torch.uint8),
                ),
                "down_weight": (
                    torch.zeros(rows, head_dim, (inter - 16) // 2, dtype=torch.uint8),
                    torch.zeros(rows, head_dim, (inter - 16) // 32, dtype=torch.uint8),
                ),
            }
        )
    with pytest.raises(ValueError, match="MXFP8 dims must be multiples of 32"):
        prepare_mhmoe_weights(
            **{
                **base,
                "shared_expert": _quant_shared(inter + 1, quant["hidden"]),
                "modality_expert": None,
            }
        )


def test_u9_prepare_rejects_mixed_precision():
    """U9: quantized/BF16 combinations must match across routed, shared and modality."""
    quant = _quant_tensors()
    quant_base = dict(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        num_experts=quant["num_experts"],
    )
    hidden, inter = quant["hidden"], quant["inter"]
    bf16_shared = (
        torch.zeros(2 * inter, hidden, dtype=torch.bfloat16),
        torch.zeros(hidden, inter, dtype=torch.bfloat16),
    )
    bf16_routed = dict(
        gate_weight=torch.zeros(quant["rows"], quant["head_dim"], inter, dtype=torch.bfloat16),
        up_weight=torch.zeros(quant["rows"], quant["head_dim"], inter, dtype=torch.bfloat16),
        down_weight=torch.zeros(quant["rows"], inter, quant["head_dim"], dtype=torch.bfloat16),
    )
    quant_shared = (
        quant["q_fc1"][0:1],
        quant["q_fc2"][0:1],
        quant["s_fc1"][0:1],
        quant["s_fc2"][0:1],
    )
    quant_modality = (
        quant["q_fc1"][1:4],
        quant["q_fc2"][1:4],
        quant["s_fc1"][1:4],
        quant["s_fc2"][1:4],
    )
    with pytest.raises(ValueError, match="quantized routed weights require a quantized shared_expert"):
        prepare_mhmoe_weights(**quant_base, shared_expert=bf16_shared)
    with pytest.raises(ValueError, match="quantized routed weights require a quantized modality_expert"):
        prepare_mhmoe_weights(**quant_base, shared_expert=quant_shared, modality_expert=bf16_shared)
    with pytest.raises(ValueError, match="BF16 routed weights require a BF16 shared_expert"):
        prepare_mhmoe_weights(
            **{**quant_base, **bf16_routed},
            shared_expert=quant_shared,
        )
    with pytest.raises(ValueError, match="BF16 routed weights require a BF16 modality_expert"):
        prepare_mhmoe_weights(
            **{**quant_base, **bf16_routed},
            shared_expert=bf16_shared,
            modality_expert=quant_modality,
        )
    with pytest.raises(ValueError, match="must not mix BF16 tensors"):
        prepare_mhmoe_weights(
            **{**quant_base, "gate_weight": bf16_routed["gate_weight"]},
            shared_expert=quant_shared,
        )


def _prepared_bf16_with_modality():
    tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=True)
    return prepare_mhmoe_weights(**tensors, num_experts=5)


def test_u9_forward_rejects_bad_arguments(monkeypatch):
    """U9: forward-time weights/hidden/modality_group_sizes/token_state validation."""
    _stub_device_kernels(monkeypatch)
    weights = _prepared_bf16_with_modality()
    hidden_states = torch.randn(12, 64, dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="weights must be an MHMoEWeights from prepare_mhmoe_weights"):
        fused_mhmoe(hidden_states, {"not": "weights"}, modality_group_sizes=(4, 4, 4))
    with pytest.raises(TypeError, match="weights must be an MHMoEWeights from prepare_mhmoe_weights"):
        fused_mhmoe(hidden_states, None, modality_group_sizes=(4, 4, 4))
    with pytest.raises(ValueError, match=r"hidden_states must be \[T, 64\]"):
        fused_mhmoe(torch.randn(1, 12, 64, dtype=torch.bfloat16), weights, modality_group_sizes=(4, 4, 4))
    with pytest.raises(ValueError, match=r"hidden_states must be \[T, 64\]"):
        fused_mhmoe(torch.randn(12, 32, dtype=torch.bfloat16), weights, modality_group_sizes=(4, 4, 4))
    with pytest.raises(ValueError, match="hidden_states must be torch.bfloat16"):
        fused_mhmoe(torch.randn(12, 64, dtype=torch.float32), weights, modality_group_sizes=(4, 4, 4))

    # modality_group_sizes validation (N_m = 3, T = 12)
    with pytest.raises(ValueError, match="is required when modality_expert has 3 experts"):
        fused_mhmoe(hidden_states, weights)
    with pytest.raises(TypeError, match="must be a tuple of 3 ints"):
        fused_mhmoe(hidden_states, weights, modality_group_sizes=torch.tensor([4, 4, 4]))
    with pytest.raises(ValueError, match="must have 3 entries"):
        fused_mhmoe(hidden_states, weights, modality_group_sizes=(4, 8))
    with pytest.raises(TypeError, match="entries must be int"):
        fused_mhmoe(hidden_states, weights, modality_group_sizes=(True, 4, 7))
    with pytest.raises(ValueError, match="non-negative"):
        fused_mhmoe(hidden_states, weights, modality_group_sizes=(4, -1, 9))
    with pytest.raises(ValueError, match=r"must sum to M_sh=12"):
        fused_mhmoe(hidden_states, weights, modality_group_sizes=(4, 4, 3))


# ---------------------------------------------------------------------------
# PR #1235 review regressions (R2-2/R2-3, R2-4, R2-9, R2-11)
# ---------------------------------------------------------------------------


def test_r2_3_router_cache_distinguishes_same_storage_different_stride():
    """R2-3: same address/shape/version but different stride must not reuse cache."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=8, num_experts=4, top_k=2, intermediate_size=32)
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE.clear()
    base = torch.arange(16 * 8, dtype=torch.float32).to(torch.bfloat16)
    w_row = base.view(16, 8)
    w_col = base.view(8, 16).t()
    assert w_row.data_ptr() == w_col.data_ptr()
    assert w_row.shape == w_col.shape == (16, 8)
    assert w_row.stride() != w_col.stride()
    assert w_row._version == w_col._version

    prepared_row = _ROUTING_MODULE._prepared_router_weights(w_row, None, config)
    prepared_col = _ROUTING_MODULE._prepared_router_weights(w_col, None, config)
    assert torch.equal(prepared_row[0], w_row.reshape(16, 8))
    assert torch.equal(prepared_col[0], w_col.reshape(16, 8))
    assert not torch.equal(prepared_row[0], prepared_col[0])
    assert len(_ROUTING_MODULE._ROUTER_PREPARE_CACHE) == 2


def test_r2_2_router_cache_invalidates_on_version_change():
    """R2-2: in-place update bumps the version and misses the cache."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=8, num_experts=4, top_k=2, intermediate_size=32)
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE.clear()
    router = torch.randn(16, 8, dtype=torch.float32, generator=torch.Generator().manual_seed(3))
    before = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    router.add_(100.0)
    after = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    assert torch.equal(after[0], router.to(torch.bfloat16))
    assert not torch.equal(before[0], after[0])
    assert after[0].data_ptr() != before[0].data_ptr()


def test_r2_3_router_cache_requires_source_tensor_identity():
    """R2-3: a stale entry whose source tensor died must miss and rebuild."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=8, num_experts=4, top_k=2, intermediate_size=32)
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE.clear()
    router = torch.randn(16, 8, dtype=torch.float32, generator=torch.Generator().manual_seed(4))
    prepared = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    key = next(reversed(_ROUTING_MODULE._ROUTER_PREPARE_CACHE))
    cached_prepared, _, bias_ref = _ROUTING_MODULE._ROUTER_PREPARE_CACHE[key]
    dead = torch.zeros(1)
    dead_ref = weakref.ref(dead)
    del dead
    assert dead_ref() is None
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE[key] = (cached_prepared, dead_ref, bias_ref)

    rebuilt = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    assert rebuilt[0].data_ptr() != prepared[0].data_ptr()
    assert torch.equal(rebuilt[0], prepared[0])
    stored = _ROUTING_MODULE._ROUTER_PREPARE_CACHE[key]
    assert stored[1]() is router


def test_r2_2_router_cache_bypasses_tensors_without_version_counter():
    """R2-2: inference tensors (_version == -1) never read or write the cache."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=8, num_experts=4, top_k=2, intermediate_size=32)
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE.clear()
    with torch.inference_mode():
        router = torch.randn(16, 8, dtype=torch.float32, generator=torch.Generator().manual_seed(5))
    assert _ROUTING_MODULE._tensor_version(router) == -1
    before = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    assert len(_ROUTING_MODULE._ROUTER_PREPARE_CACHE) == 0
    with torch.inference_mode():
        router.add_(50.0)
    after = _ROUTING_MODULE._prepared_router_weights(router, None, config)
    assert len(_ROUTING_MODULE._ROUTER_PREPARE_CACHE) == 0
    assert torch.equal(after[0], router.to(torch.bfloat16))
    assert not torch.equal(before[0], after[0])


def test_r2_3_router_cache_expert_bias_stride():
    """R2-3: expert_bias shares the stride-aware key and weakref identity check."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=8, num_experts=4, top_k=2, intermediate_size=32)
    _ROUTING_MODULE._ROUTER_PREPARE_CACHE.clear()
    router = torch.randn(16, 8, dtype=torch.bfloat16)
    base_bias = torch.arange(32, dtype=torch.float32)
    bias_stride1 = base_bias[:16]
    bias_stride2 = base_bias[0::2]
    assert bias_stride1.data_ptr() == bias_stride2.data_ptr()
    assert bias_stride1.shape == bias_stride2.shape == (16,)
    assert bias_stride1.stride() != bias_stride2.stride()

    first = _ROUTING_MODULE._prepared_router_weights(router, bias_stride1, config)
    second = _ROUTING_MODULE._prepared_router_weights(router, bias_stride2, config)
    assert torch.equal(first[2], bias_stride1.to(torch.float32))
    assert torch.equal(second[2], bias_stride2.to(torch.float32))
    assert not torch.equal(first[2], second[2])
    assert len(_ROUTING_MODULE._ROUTER_PREPARE_CACHE) == 2


@pytest.mark.parametrize("quantized", [False, True])
def test_r2_4_zero_shared_rows_skips_shared(monkeypatch, quantized):
    """R2-4: an empty shared shard skips shared compute and returns out_shared=None."""
    calls = _stub_device_kernels(monkeypatch)
    if quantized:
        quant = _quant_tensors()
        weights = prepare_mhmoe_weights(
            split_weight=quant["split_weight"],
            merge_weight=quant["merge_weight"],
            router_weight=quant["router_weight"],
            gate_weight=quant["routed"]["gate_weight"],
            up_weight=quant["routed"]["up_weight"],
            down_weight=quant["routed"]["down_weight"],
            top_k=quant["top_k"],
            num_experts=quant["num_experts"],
            shared_expert=(quant["q_fc1"][0:1], quant["q_fc2"][0:1], quant["s_fc1"][0:1], quant["s_fc2"][0:1]),
            modality_expert=(
                quant["q_fc1"][1:4],
                quant["q_fc2"][1:4],
                quant["s_fc1"][1:4],
                quant["s_fc2"][1:4],
            ),
        )
        bucket = calls["quant"]
        hidden = quant["hidden"]
    else:
        tensors = _bf16_tensors(with_bias=True, with_shared=True, with_modality=True)
        weights = prepare_mhmoe_weights(**tensors, num_experts=5)
        bucket = calls["bf16"]
        hidden = 64

    hidden_states = torch.zeros(0, hidden, dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights, modality_group_sizes=(0, 0, 0))
    assert output.shape == (0, hidden)
    assert len(bucket) == 1
    assert "x_shared" not in bucket[-1]
    assert "shared_group_sizes" not in bucket[-1]


def test_r2_9_reverse_exchange_validates_token_state():
    """R2-9: duplicate / mismatched group_ids and rank_order are rejected before any comm."""
    config = mhmoe_pkg.MHMoEConfig(num_heads=4, head_dim=16, num_experts=3, top_k=2, intermediate_size=96)
    parallel = mhmoe_pkg.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=0)
    topology = resolve_topology(config, parallel)
    output_local = torch.zeros(4, 2, 16, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="permutation"):
        mhmoe_pkg.reverse_exchange(
            output_local,
            topology,
            {"split_sizes": (2, 2), "group_ids": (0, 0), "rank_order": (0, 1)},
            config,
        )
    with pytest.raises(ValueError, match="do not match the topology exchange group ids"):
        mhmoe_pkg.reverse_exchange(
            output_local,
            topology,
            {"split_sizes": (2, 2), "group_ids": (1, 0), "rank_order": (0, 1)},
            config,
        )
    with pytest.raises(ValueError, match="rank order"):
        mhmoe_pkg.reverse_exchange(
            output_local,
            topology,
            {"split_sizes": (2, 2), "group_ids": (0, 1), "rank_order": (1, 0)},
            config,
        )
    with pytest.raises(ValueError, match="split_sizes must be non-negative"):
        mhmoe_pkg.reverse_exchange(
            output_local,
            topology,
            {"split_sizes": (2, -1), "group_ids": (0, 1), "rank_order": (0, 1)},
            config,
        )
    with pytest.raises(ValueError, match="must provide"):
        mhmoe_pkg.reverse_exchange(
            output_local,
            topology,
            {"split_sizes": (2, 2), "group_ids": (0, 1)},
            config,
        )


def test_r2_11_exchange_hcom_cache_uses_weakref(monkeypatch):
    """R2-11: the hcom-name cache keeps only a weak reference to the ProcessGroup."""

    class _FakeBackend:
        def __init__(self, name):
            self.name = name

        def get_hccl_comm_name(self, local_rank, init_comm=True):
            return self.name

    class _FakeGroup:
        def __init__(self, name):
            self.backend = _FakeBackend(name)

        def _get_backend(self, device):
            return self.backend

    original_device = torch.device

    def _cpu_device(spec):
        return original_device("cpu") if spec == "npu" else original_device(spec)

    monkeypatch.setattr(_FUSED_OPS_MODULE.dist, "is_available", lambda: True)
    monkeypatch.setattr(_FUSED_OPS_MODULE.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_FUSED_OPS_MODULE.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(_FUSED_OPS_MODULE.torch, "device", _cpu_device)
    _FUSED_OPS_MODULE._exchange_hcom_name.cache.clear()
    try:
        group = _FakeGroup("hccl-comm-a")
        assert _FUSED_OPS_MODULE._exchange_hcom_name(group) == "hccl-comm-a"
        assert len(_FUSED_OPS_MODULE._exchange_hcom_name.cache) == 1
        # Cache hit returns the same name without querying the backend again.
        assert _FUSED_OPS_MODULE._exchange_hcom_name(group) == "hccl-comm-a"
        group_ref = weakref.ref(group)
        del group
        gc.collect()
        assert group_ref() is None
        assert _FUSED_OPS_MODULE._exchange_hcom_name.cache == {}
        # A new group gets its own entry even if the old id is reused.
        replacement = _FakeGroup("hccl-comm-b")
        assert _FUSED_OPS_MODULE._exchange_hcom_name(replacement) == "hccl-comm-b"
        del replacement
        gc.collect()
        assert _FUSED_OPS_MODULE._exchange_hcom_name.cache == {}
    finally:
        _FUSED_OPS_MODULE._exchange_hcom_name.cache.clear()


def test_r2_10_experts_forward_npu_does_not_hold_routing_tuple(monkeypatch):
    """R2-10: npu_moe_init_routing_v2 result is unpacked via [:3] (no retained tuple)."""
    source = Path(mhmoe_pkg.__file__).resolve().parent.joinpath("experts.py").read_text(encoding="utf-8")
    assert "routed = torch_npu.npu_moe_init_routing_v2(" not in source
    assert "torch_npu.npu_moe_init_routing_v2(" in source
    assert ")[:3]" in source


def test_f3_experts_kernel_logged_once_and_on_path_change(monkeypatch):
    """F3 logs the selected experts kernel on first use and on every path switch."""
    _stub_device_kernels(monkeypatch)
    spy = mock.Mock()
    monkeypatch.setattr(_FUSED_OPS_MODULE, "logger", spy)
    monkeypatch.setattr(_FUSED_OPS_MODULE, "_LAST_EXPERTS_KERNEL", None)

    bf16_shared = prepare_mhmoe_weights(**_bf16_tensors(with_bias=False, with_shared=True, with_modality=False))
    bf16_routed = prepare_mhmoe_weights(**_bf16_tensors(with_bias=False, with_shared=False, with_modality=False))
    quant = _quant_tensors()
    quant_shared = prepare_mhmoe_weights(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        num_experts=quant["num_experts"],
        shared_expert=(
            quant["q_fc1"][0:1],
            quant["q_fc2"][0:1],
            quant["s_fc1"][0:1],
            quant["s_fc2"][0:1],
        ),
    )

    hidden_states = torch.zeros(6, 64, dtype=torch.bfloat16)
    quant_hidden_states = torch.zeros(6, quant["hidden"], dtype=torch.bfloat16)
    fused_mhmoe(hidden_states, bf16_shared)
    fused_mhmoe(hidden_states, bf16_shared)
    fused_mhmoe(hidden_states, bf16_routed)
    fused_mhmoe(quant_hidden_states, quant_shared)
    fused_mhmoe(hidden_states, bf16_shared)

    messages = [call.args[0] % call.args[1:] for call in spy.info.call_args_list]
    assert messages == [
        "fused MHMoE F3 experts selected kernel: local_moe_ffn_bf16 (shared=on)",
        "fused MHMoE F3 experts selected kernel: experts_forward (shared=off)",
        "fused MHMoE F3 experts selected kernel: local_moe_ffn_mixed_w4a4_w8a8 (shared=on)",
        "fused MHMoE F3 experts selected kernel: local_moe_ffn_bf16 (shared=on)",
    ]


def _profile_quant_kwargs(quant, **overrides):
    kwargs = dict(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        num_experts=quant["num_experts"],
    )
    kwargs.update(overrides)
    return kwargs


def test_r4_1_quant_profile_rejects_unsupported_specs():
    """R4-1: quantized prepare enforces the fixed d256/d512 mixed-kernel profile."""
    quant = _quant_tensors()
    rows, head_dim, hidden = quant["rows"], quant["head_dim"], quant["hidden"]

    # Unsupported head_dim (the small d32 layout that used to pass packing checks).
    small_heads, small_head_dim, small_experts, small_inter = 2, 32, 4, 96
    small_rows = small_heads * small_experts
    small_hidden = small_heads * small_head_dim
    with pytest.raises(ValueError, match=r"requires head_dim in \(256, 512\), got 32"):
        prepare_mhmoe_weights(
            split_weight=torch.zeros(small_hidden, small_hidden, dtype=torch.bfloat16),
            merge_weight=torch.zeros(small_hidden, small_hidden, dtype=torch.bfloat16),
            router_weight=torch.zeros(small_rows, small_head_dim),
            gate_weight=_quant_pair(small_rows, small_head_dim, small_inter),
            up_weight=_quant_pair(small_rows, small_head_dim, small_inter),
            down_weight=_quant_down(small_rows, small_head_dim, small_inter),
            top_k=2,
            num_experts=small_experts,
        )

    # d256 requires intermediate_size=1280.
    bad_inter = 1024
    with pytest.raises(ValueError, match="requires intermediate_size=1280, got 1024"):
        prepare_mhmoe_weights(
            **_profile_quant_kwargs(
                quant,
                gate_weight=_quant_pair(rows, head_dim, bad_inter),
                up_weight=_quant_pair(rows, head_dim, bad_inter),
                down_weight=_quant_down(rows, head_dim, bad_inter),
            )
        )

    # d256 requires top_k=6.
    with pytest.raises(ValueError, match="requires top_k=6, got 2"):
        prepare_mhmoe_weights(**_profile_quant_kwargs(quant, top_k=2))

    # d256 requires hidden_size=3072.
    other_hidden = hidden // 2
    with pytest.raises(ValueError, match="requires hidden_size=3072, got 1536"):
        prepare_mhmoe_weights(
            **_profile_quant_kwargs(
                quant,
                split_weight=torch.zeros(12 * head_dim, other_hidden, dtype=torch.bfloat16),
                merge_weight=torch.zeros(other_hidden, 12 * head_dim, dtype=torch.bfloat16),
            )
        )

    # d256 requires the shared/modality stack intermediate_size=1280.
    with pytest.raises(ValueError, match="requires shared/modality intermediate_size=1280, got 1536"):
        prepare_mhmoe_weights(
            **_profile_quant_kwargs(
                quant,
                shared_expert=_quant_shared(1536, hidden),
            )
        )


def test_r4_3_exchange_group_cache_tracks_world_lifecycle(monkeypatch):
    """R4-3: cached exchange groups are dropped when WORLD changes or is collected."""
    created = []

    def fake_new_group(ranks):
        created.append(tuple(ranks))
        return object()

    world_holder = types.SimpleNamespace(WORLD=None)
    fake_dist = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        get_world_size=lambda: 2,
        get_rank=lambda: 0,
        new_group=fake_new_group,
        group=world_holder,
    )
    monkeypatch.setattr(_PARALLEL_MODULE, "dist", fake_dist)
    monkeypatch.setattr(_PARALLEL_MODULE, "_EXCHANGE_GROUP_CACHE", {})
    monkeypatch.setattr(_PARALLEL_MODULE, "_CACHE_WORLD_REF", None)
    monkeypatch.setattr(_PARALLEL_MODULE, "_CACHE_WORLD_STRONG", None)

    class _FakeWorld:
        pass

    class _NoWeakrefWorld:
        __slots__ = ()

    world_a = _FakeWorld()
    world_holder.WORLD = world_a
    first = _PARALLEL_MODULE.resolve_parallel_config(2)
    assert created == [(0, 1)]
    again = _PARALLEL_MODULE.resolve_parallel_config(2)
    assert len(created) == 1
    assert again.exchange_group is first.exchange_group
    assert len(_PARALLEL_MODULE._EXCHANGE_GROUP_CACHE) == 1
    ref_a = _PARALLEL_MODULE._CACHE_WORLD_REF
    assert ref_a is not None and ref_a() is world_a

    # Replacing WORLD drops the old groups and rebuilds for the new environment.
    world_b = _FakeWorld()
    world_holder.WORLD = world_b
    second = _PARALLEL_MODULE.resolve_parallel_config(2)
    assert len(created) == 2
    assert second.exchange_group is not first.exchange_group
    assert _PARALLEL_MODULE._CACHE_WORLD_REF() is world_b

    # A late callback from the previous WORLD must not clear the new cache.
    _PARALLEL_MODULE._on_world_dead(ref_a)
    assert len(_PARALLEL_MODULE._EXCHANGE_GROUP_CACHE) == 1
    assert _PARALLEL_MODULE.resolve_parallel_config(2).exchange_group is second.exchange_group
    assert len(created) == 2

    # Collecting the bound WORLD clears the cache through the weakref callback.
    ref_b = weakref.ref(world_b)
    world_holder.WORLD = None
    del world_b
    gc.collect()
    assert ref_b() is None
    assert _PARALLEL_MODULE._EXCHANGE_GROUP_CACHE == {}

    # Non-weakref-able WORLD objects fall back to identity checking.
    strong_a = _NoWeakrefWorld()
    world_holder.WORLD = strong_a
    third = _PARALLEL_MODULE.resolve_parallel_config(2)
    assert len(created) == 3
    assert _PARALLEL_MODULE.resolve_parallel_config(2).exchange_group is third.exchange_group
    assert len(created) == 3
    strong_b = _NoWeakrefWorld()
    world_holder.WORLD = strong_b
    fourth = _PARALLEL_MODULE.resolve_parallel_config(2)
    assert len(created) == 4
    assert fourth.exchange_group is not third.exchange_group


def test_r4_4_zero_width_weights_raise_value_error():
    """R4-4: zero-width weights are rejected with ValueError before the first modulo."""
    base = _bf16_tensors(with_bias=False, with_shared=False, with_modality=False)
    with pytest.raises(ValueError, match="head_dim must be >= 1"):
        prepare_mhmoe_weights(
            **{
                **base,
                "gate_weight": torch.zeros(20, 0, 96, dtype=torch.bfloat16),
                "up_weight": torch.zeros(20, 0, 96, dtype=torch.bfloat16),
                "down_weight": torch.zeros(20, 96, 0, dtype=torch.bfloat16),
            }
        )
    with pytest.raises(ValueError, match="intermediate_size must be >= 1"):
        prepare_mhmoe_weights(
            **{
                **base,
                "gate_weight": torch.zeros(20, 16, 0, dtype=torch.bfloat16),
                "up_weight": torch.zeros(20, 16, 0, dtype=torch.bfloat16),
                "down_weight": torch.zeros(20, 0, 16, dtype=torch.bfloat16),
            }
        )
    with pytest.raises(ValueError, match="routed rows must be >= 1"):
        prepare_mhmoe_weights(
            **{
                **base,
                "router_weight": torch.zeros(0, 16),
                "gate_weight": torch.zeros(0, 16, 96, dtype=torch.bfloat16),
                "up_weight": torch.zeros(0, 16, 96, dtype=torch.bfloat16),
                "down_weight": torch.zeros(0, 96, 16, dtype=torch.bfloat16),
            }
        )
    with pytest.raises(ValueError, match="split_dim must be >= 1"):
        prepare_mhmoe_weights(**{**base, "split_weight": torch.zeros(0, 64, dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match="hidden must be >= 1"):
        prepare_mhmoe_weights(**{**base, "split_weight": torch.zeros(64, 0, dtype=torch.bfloat16)})

    quant = _quant_tensors()
    with pytest.raises(ValueError, match="head_dim must be >= 1"):
        prepare_mhmoe_weights(
            **_profile_quant_kwargs(
                quant,
                gate_weight=(
                    torch.zeros(quant["rows"], quant["inter"], 0, dtype=torch.uint8),
                    torch.zeros(quant["rows"], quant["inter"], 0, dtype=torch.uint8),
                ),
                up_weight=(
                    torch.zeros(quant["rows"], quant["inter"], 0, dtype=torch.uint8),
                    torch.zeros(quant["rows"], quant["inter"], 0, dtype=torch.uint8),
                ),
                down_weight=(
                    torch.zeros(quant["rows"], 0, quant["inter"] // 2, dtype=torch.uint8),
                    torch.zeros(quant["rows"], 0, quant["inter"] // 32, dtype=torch.uint8),
                ),
            )
        )


# ---------------------------------------------------------------------------
# R5: routed W8A8 (MXFP8) support on the two-stage interface
# ---------------------------------------------------------------------------


def _w8a8_tensors(
    num_heads=2,
    head_dim=512,
    num_experts=8,
    inter=2048,
    top_k=8,
    hidden=6144,
):
    """Quantized weights matching the d512 ``local_moe_ffn_w8a8`` profile."""
    split_dim = num_heads * head_dim
    rows = num_heads * num_experts

    def u8(*shape):
        return torch.zeros(*shape, dtype=torch.uint8)

    routed = dict(
        gate_weight=(u8(rows, inter, head_dim), u8(rows, inter, head_dim // 32)),
        up_weight=(u8(rows, inter, head_dim), u8(rows, inter, head_dim // 32)),
        down_weight=(u8(rows, head_dim, inter), u8(rows, head_dim, inter // 32)),
    )
    q_fc1 = u8(1, 2 * inter, hidden)
    q_fc2 = u8(1, hidden, inter)
    s_fc1 = u8(1, 2 * inter, hidden // 32)
    s_fc2 = u8(1, hidden, inter // 32)
    return dict(
        head_dim=head_dim,
        hidden=hidden,
        inter=inter,
        rows=rows,
        top_k=top_k,
        num_experts=num_experts,
        split_weight=torch.zeros(split_dim, hidden, dtype=torch.bfloat16),
        merge_weight=torch.zeros(hidden, split_dim, dtype=torch.bfloat16),
        router_weight=torch.zeros(rows, head_dim),
        routed=routed,
        shared_expert=(q_fc1, q_fc2, s_fc1, s_fc2),
    )


def _w8a8_kwargs(quant, **overrides):
    kwargs = dict(
        split_weight=quant["split_weight"],
        merge_weight=quant["merge_weight"],
        router_weight=quant["router_weight"],
        gate_weight=quant["routed"]["gate_weight"],
        up_weight=quant["routed"]["up_weight"],
        down_weight=quant["routed"]["down_weight"],
        top_k=quant["top_k"],
        num_experts=quant["num_experts"],
    )
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize("with_shared", [False, True])
def test_r5_routed_w8a8_prepare_and_dispatch(monkeypatch, with_shared):
    """R5: MXFP8 routed weights prepare and dispatch to local_moe_ffn_w8a8."""
    calls = _stub_device_kernels(monkeypatch)
    spy = mock.Mock()
    monkeypatch.setattr(_FUSED_OPS_MODULE, "logger", spy)
    monkeypatch.setattr(_FUSED_OPS_MODULE, "_LAST_EXPERTS_KERNEL", None)
    quant = _w8a8_tensors()
    kwargs = _w8a8_kwargs(quant)
    if with_shared:
        kwargs["shared_expert"] = quant["shared_expert"]
    weights = prepare_mhmoe_weights(**kwargs)

    assert weights.quantized is True
    assert weights.routed_packing == "mxfp8_e4m3fn"
    rows, head_dim, inter = quant["rows"], quant["head_dim"], quant["inter"]
    for name in ("gate_weight", "up_weight", "down_weight"):
        ref = getattr(weights, name)
        assert ref.packing == "mxfp8_e4m3fn"
        expected = (rows, inter, head_dim) if name != "down_weight" else (rows, head_dim, inter)
        assert tuple(ref.weight.shape) == expected
    assert tuple(weights.gate_weight.scale.shape) == (rows, inter, head_dim // 32)
    assert tuple(weights.down_weight.scale.shape) == (rows, head_dim, inter // 32)

    hidden_states = torch.zeros(6, quant["hidden"], dtype=torch.bfloat16)
    output = fused_mhmoe(hidden_states, weights)
    assert output.shape == (6, quant["hidden"])
    assert not calls["quant"]
    assert len(calls["w8a8"]) == 1
    call = calls["w8a8"][-1]
    if with_shared:
        assert call["x_shared"] is hidden_states
        assert tuple(call["w_shared_fc1"].shape) == (1, 2 * inter, quant["hidden"])
        assert tuple(call["w_shared_fc1_scale"].shape) == (1, 2 * inter, quant["hidden"] // 32)
        expected_log = "fused MHMoE F3 experts selected kernel: local_moe_ffn_w8a8 (shared=on)"
    else:
        assert "x_shared" not in call
        expected_log = "fused MHMoE F3 experts selected kernel: local_moe_ffn_w8a8 (shared=off)"
    messages = [entry.args[0] % entry.args[1:] for entry in spy.info.call_args_list]
    assert messages == [expected_log]


def test_r5_w8a8_profile_rejects_unsupported_specs():
    """R5: MXFP8 routed weights must match the fixed d512 W8A8 profile."""
    quant = _w8a8_tensors()

    # Non-d512 MXFP8 layout (d256 mixed profile shape) is rejected by the W8A8 profile.
    bad = _w8a8_tensors(num_heads=2, head_dim=256, inter=1280, top_k=6, hidden=3072)
    with pytest.raises(ValueError, match=r"requires head_dim in \(512\), got 256"):
        prepare_mhmoe_weights(**_w8a8_kwargs(bad))

    with pytest.raises(ValueError, match="requires top_k=8, got 6"):
        prepare_mhmoe_weights(**_w8a8_kwargs(quant, top_k=6))

    with pytest.raises(ValueError, match="requires hidden_size=6144, got 4096"):
        prepare_mhmoe_weights(
            **_w8a8_kwargs(
                quant,
                split_weight=torch.zeros(2 * quant["head_dim"], 4096, dtype=torch.bfloat16),
                merge_weight=torch.zeros(4096, 2 * quant["head_dim"], dtype=torch.bfloat16),
            )
        )

    wrong_shared = (
        torch.zeros(1, 2 * 1536, quant["hidden"], dtype=torch.uint8),
        torch.zeros(1, quant["hidden"], 1536, dtype=torch.uint8),
        torch.zeros(1, 2 * 1536, quant["hidden"] // 32, dtype=torch.uint8),
        torch.zeros(1, quant["hidden"], 1536 // 32, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="requires shared/modality intermediate_size=2048, got 1536"):
        prepare_mhmoe_weights(**_w8a8_kwargs(quant, shared_expert=wrong_shared))

    # MXFP8 shape mismatch still reports the down weight shape error.
    with pytest.raises(ValueError, match="down_weight weight/scale shapes must be"):
        prepare_mhmoe_weights(
            **_w8a8_kwargs(
                quant,
                down_weight=(
                    torch.zeros(quant["rows"], quant["head_dim"], quant["inter"] // 2, dtype=torch.uint8),
                    torch.zeros(quant["rows"], quant["head_dim"], quant["inter"] // 32, dtype=torch.uint8),
                ),
            )
        )

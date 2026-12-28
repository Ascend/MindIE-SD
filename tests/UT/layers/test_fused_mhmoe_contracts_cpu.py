# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# pylint: disable=too-many-lines  # CPU contract coverage for the fused_mhmoe entry in one file.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU contract tests for MHMoE preparation, weight descriptors and the stage timer.

These tests exercise the validation branches and lightweight helpers that the
core pipeline tests do not reach, keeping the whole layer testable on CPU.
"""

from __future__ import annotations

import copy
import importlib

from unittest import mock

import pytest
import torch

FM = importlib.import_module("mindiesd.layers.fused_mhmoe")
CFG = importlib.import_module("mindiesd.layers.mhmoe.config")
WEIGHTS = importlib.import_module("mindiesd.layers.mhmoe.weights")
TIMER = importlib.import_module("mindiesd.layers.mhmoe.stage_timer")
LAYER = importlib.import_module("mindiesd.layers.mhmoe.layer")


def _base_kwargs(**overrides):
    heads, head_dim, experts, inter = 4, 32, 2, 64
    hidden = heads * head_dim
    rows = heads * experts
    generator = torch.Generator().manual_seed(20261228)

    def rnd(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    kwargs = {
        "split_weight": rnd(hidden, hidden),
        "merge_weight": rnd(hidden, hidden),
        "router_weight": torch.randn(rows, head_dim, generator=generator),
        "gate_weight": rnd(rows, head_dim, inter),
        "up_weight": rnd(rows, head_dim, inter),
        "down_weight": rnd(rows, inter, head_dim),
        "top_k": 2,
    }
    kwargs.update(overrides)
    return kwargs


def _quant_kwargs(**overrides):
    # d256 fixed profile of local_moe_ffn_mixed_w4a4_w8a8:
    # head_dim=256, routed inter=1280, top_k=6, hidden=3072, shared inter=1280.
    heads, head_dim, experts, inter, top_k = 12, 256, 6, 1280, 6
    hidden = heads * head_dim
    rows = heads * experts
    routed_gate = (
        torch.zeros(rows, inter, head_dim // 2, dtype=torch.uint8),
        torch.zeros(rows, inter, head_dim // 32, dtype=torch.uint8),
    )
    routed_down = (
        torch.zeros(rows, head_dim, inter // 2, dtype=torch.uint8),
        torch.zeros(rows, head_dim, inter // 32, dtype=torch.uint8),
    )
    shared = (
        torch.zeros(1, 2 * inter, hidden, dtype=torch.uint8),
        torch.zeros(1, hidden, inter, dtype=torch.uint8),
        torch.zeros(1, 2 * inter, hidden // 32, dtype=torch.uint8),
        torch.zeros(1, hidden, inter // 32, dtype=torch.uint8),
    )
    kwargs = {
        "split_weight": torch.zeros(hidden, hidden, dtype=torch.bfloat16),
        "merge_weight": torch.zeros(hidden, hidden, dtype=torch.bfloat16),
        "router_weight": torch.zeros(rows, head_dim),
        "gate_weight": routed_gate,
        "up_weight": routed_gate,
        "down_weight": routed_down,
        "top_k": top_k,
        "shared_expert": shared,
    }
    kwargs.update(overrides)
    return kwargs


def _prepared_bf16():
    return FM.prepare_mhmoe_weights(**_base_kwargs())


def _clone_weights(weights, **changes):
    clone = copy.copy(weights)
    for name, value in changes.items():
        object.__setattr__(clone, name, value)
    return clone


# ---------------------------------------------------------------------------
# stage_timer
# ---------------------------------------------------------------------------


class _FakeEvent:
    def __init__(self, elapsed=1.5, error=None, **_kwargs):
        self.elapsed = elapsed
        self.error = error
        self.records = 0

    def record(self):
        self.records += 1

    def elapsed_time(self, end):
        if self.error is not None:
            raise self.error
        return self.elapsed


def test_stage_timer_rank_detection_paths(monkeypatch):
    monkeypatch.setattr(TIMER, "_rank0", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert TIMER._is_rank0() is True

    monkeypatch.setattr(TIMER, "_rank0", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    assert TIMER._is_rank0() is True

    monkeypatch.setattr(TIMER, "_rank0", None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    assert TIMER._is_rank0() is False

    def broken():
        raise RuntimeError("dist unavailable")

    monkeypatch.setattr(TIMER, "_rank0", None)
    monkeypatch.setattr(torch.distributed, "is_initialized", broken)
    assert TIMER._is_rank0() is True


def test_stage_timer_disabled_and_enabled_contexts(monkeypatch):
    monkeypatch.setattr(TIMER, "ENABLED", False)
    with TIMER.moe_stage("split_alltoall"):
        pass

    monkeypatch.setattr(TIMER, "ENABLED", True)
    monkeypatch.setattr(TIMER, "_rank0", True)
    monkeypatch.setattr(TIMER, "_events", [])
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "Event", _FakeEvent, raising=False)
    with TIMER.moe_stage("split_alltoall"):
        pass
    assert len(TIMER._events) == 1
    assert TIMER._events[0][0] == "split_alltoall"

    with pytest.raises(RuntimeError, match="boom"), TIMER.moe_stage("router_topk"):
        raise RuntimeError("boom")
    assert len(TIMER._events) == 2


def test_stage_timer_flush_empty_and_error_paths(monkeypatch):
    monkeypatch.setattr(TIMER, "_events", [])
    TIMER.flush_moe_stages(step_idx=1)

    bad = _FakeEvent(error=RuntimeError("elapsed failed"))
    good = _FakeEvent(elapsed=2.0)
    monkeypatch.setattr(TIMER, "_events", [("router_topk", good, good), ("local_ffn", bad, bad)])
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None, raising=False)
    TIMER.flush_moe_stages(step_idx=2)
    assert TIMER._events == []

    # Missing stages stop before logging.
    monkeypatch.setattr(TIMER, "_events", [("split_alltoall", good, good)])
    logger_mock = mock.Mock()
    monkeypatch.setattr(TIMER, "logger", logger_mock)
    TIMER.flush_moe_stages(step_idx=3)
    logger_mock.info.assert_not_called()


def test_stage_timer_flush_logs_all_stages_and_swallows_sync_error(monkeypatch):
    events = []
    for index, stage in enumerate(TIMER._STAGES):
        start = _FakeEvent(elapsed=float(index + 1))
        end = _FakeEvent(elapsed=float(index + 1))
        events.append((stage, start, end))
    events.append(("router_topk", _FakeEvent(elapsed=2.0), _FakeEvent(elapsed=2.0)))
    monkeypatch.setattr(TIMER, "_events", events)

    def broken_sync():
        raise RuntimeError("sync failed")

    monkeypatch.setattr(torch.npu, "synchronize", broken_sync, raising=False)
    logger_mock = mock.Mock()
    monkeypatch.setattr(TIMER, "logger", logger_mock)
    TIMER.flush_moe_stages(step_idx=7)
    assert TIMER._events == []
    logger_mock.info.assert_called_once()
    args = logger_mock.info.call_args.args
    assert args[0].startswith("[MoeStageTimer] Rank 0 - step=%s layers=%s")
    assert args[1] == 7
    assert args[2] == 2


# ---------------------------------------------------------------------------
# config helpers
# ---------------------------------------------------------------------------


def test_config_require_int_and_range_validation():
    assert CFG._require_int("value", 3) == 3
    with pytest.raises(TypeError, match="must be an int"):
        CFG._require_int("value", True)
    with pytest.raises(TypeError, match="must be an int"):
        CFG._require_int("value", "3")
    with pytest.raises(ValueError, match="must be >="):
        CFG._require_int("value", 0)

    assert CFG._validate_range("range", None) is None
    assert CFG._validate_range("range", (0, 2)) == (0, 2)
    with pytest.raises(TypeError, match="must be a"):
        CFG._validate_range("range", [0, 2])
    with pytest.raises(TypeError, match="must be a"):
        CFG._validate_range("range", (0,))
    with pytest.raises(TypeError, match="bounds must be ints"):
        CFG._validate_range("range", (True, 2))
    with pytest.raises(TypeError, match="bounds must be ints"):
        CFG._validate_range("range", (0, "2"))
    with pytest.raises(ValueError, match=r"0 <= start < end"):
        CFG._validate_range("range", (-1, 2))
    with pytest.raises(ValueError, match=r"0 <= start < end"):
        CFG._validate_range("range", (2, 2))


def test_config_parallel_sizes_and_parallel_config_errors():
    assert CFG.valid_head_parallel_sizes(4, 8) == [1, 2, 4]
    assert CFG.valid_head_parallel_sizes(3, 8) == [1]

    with pytest.raises(ValueError, match=r"must divide world_size \(8\)"):
        CFG.MHMoEParallelConfig(world_size=8, head_parallel_size=3)
    with pytest.raises(ValueError, match=r"rank \(8\) must be in"):
        CFG.MHMoEParallelConfig(world_size=8, head_parallel_size=1, rank=8)

    parallel = CFG.MHMoEParallelConfig(world_size=4, head_parallel_size=2, rank=1)
    assert parallel.exchange_groups() == ((0, 1), (2, 3))
    assert parallel.position == 0
    assert parallel.local_head_range(4) == (2, 4)
    with pytest.raises(ValueError, match="must be divisible by head_parallel_size"):
        parallel.local_head_range(3)

    config = CFG.MHMoEConfig(num_heads=4, head_dim=8, num_experts=2, top_k=2, intermediate_size=16)
    with pytest.raises(ValueError, match=r"is invalid for num_heads=4"):
        CFG.MHMoEParallelConfig(world_size=8, head_parallel_size=8, rank=0).validate_for(config)


# ---------------------------------------------------------------------------
# fused_mhmoe: argument validators and prepare paths
# ---------------------------------------------------------------------------


def test_fused_mhmoe_tensor_and_matrix_validators():
    with pytest.raises(ValueError, match="is required for prepare_mhmoe_weights"):
        FM._require_tensor("value", None)
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        FM._require_tensor("value", 3)
    good = torch.zeros(2, 2, dtype=torch.bfloat16)
    assert FM._require_tensor("value", good) is good

    device = torch.device("cpu")
    with pytest.raises(ValueError, match="must be a 2-D tensor"):
        FM._require_bf16_matrix("matrix", torch.zeros(2, dtype=torch.bfloat16), (2, 1), device)
    with pytest.raises(ValueError, match="must be torch.bfloat16"):
        FM._require_bf16_matrix("matrix", torch.zeros(2, 2, dtype=torch.float32), (2, 2), device)
    with pytest.raises(ValueError, match="is on"):
        FM._require_bf16_matrix("matrix", torch.zeros(2, 2, dtype=torch.bfloat16, device="meta"), (2, 2), device)
    assert FM._require_bf16_matrix("matrix", good, (2, 2), device).shape == (2, 2)

    with pytest.raises(ValueError, match="shape must be"):
        FM._require_bias("bias", torch.zeros(2, dtype=torch.bfloat16), 3, device)
    with pytest.raises(ValueError, match="must be torch.bfloat16"):
        FM._require_bias("bias", torch.zeros(3, dtype=torch.float32), 3, device)
    with pytest.raises(ValueError, match="must be contiguous"):
        FM._require_bias("bias", torch.zeros(6, dtype=torch.bfloat16)[::2], 3, device)
    with pytest.raises(ValueError, match="is on"):
        FM._require_bias("bias", torch.zeros(3, dtype=torch.bfloat16, device="meta"), 3, device)


def test_fused_mhmoe_normalize_routed_weight_errors():
    with pytest.raises(ValueError, match="is required for prepare_mhmoe_weights"):
        FM._normalize_routed_weight("gate_weight", None)
    with pytest.raises(ValueError, match="tuple of length 3"):
        FM._normalize_routed_weight("gate_weight", (object(), object(), object()))
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        FM._normalize_routed_weight("gate_weight", (object(), object()))
    with pytest.raises(ValueError, match="must be torch.uint8"):
        FM._normalize_routed_weight(
            "gate_weight", (torch.zeros(1, 2, 4, dtype=torch.float32), torch.zeros(1, 2, 1, dtype=torch.uint8))
        )
    with pytest.raises(ValueError, match="must be 3-D"):
        FM._normalize_routed_weight(
            "gate_weight", (torch.zeros(1, 2, dtype=torch.uint8), torch.zeros(1, 2, dtype=torch.uint8))
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        FM._normalize_routed_weight(
            "gate_weight",
            (torch.zeros(2, 4, 4, dtype=torch.uint8).transpose(1, 2), torch.zeros(2, 4, 1, dtype=torch.uint8)),
        )
    with pytest.raises(ValueError, match="must share leading dims"):
        FM._normalize_routed_weight(
            "gate_weight", (torch.zeros(2, 4, 4, dtype=torch.uint8), torch.zeros(3, 4, 1, dtype=torch.uint8))
        )
    with pytest.raises(ValueError, match="must share a device"):
        FM._normalize_routed_weight(
            "gate_weight",
            (
                torch.zeros(2, 4, 4, dtype=torch.uint8, device="meta"),
                torch.zeros(2, 4, 1, dtype=torch.uint8),
            ),
        )
    with pytest.raises(ValueError, match="must be torch.bfloat16"):
        FM._normalize_routed_weight("gate_weight", torch.zeros(2, 4, 4, dtype=torch.float32))
    with pytest.raises(ValueError, match="must be 3-D"):
        FM._normalize_routed_weight("gate_weight", torch.zeros(4, 4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="must be contiguous"):
        FM._normalize_routed_weight("gate_weight", torch.zeros(4, 4, 2, dtype=torch.bfloat16).transpose(0, 1))
    with pytest.raises(TypeError, match="must be a BF16 torch.Tensor or a"):
        FM._normalize_routed_weight("gate_weight", "not-a-weight")

    mode, pair = FM._normalize_routed_weight(
        "gate_weight", (torch.zeros(2, 32, 16, dtype=torch.uint8), torch.zeros(2, 32, 1, dtype=torch.uint8))
    )
    assert mode == "quantized" and len(pair) == 2
    mode, tensor = FM._normalize_routed_weight("gate_weight", torch.zeros(2, 32, 16, dtype=torch.bfloat16))
    assert mode == "bf16" and tensor.shape == (2, 32, 16)


def test_fused_mhmoe_infer_routed_layout_errors():
    gate = (
        torch.zeros(2, 32, 16, dtype=torch.uint8),
        torch.zeros(2, 32, 1, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="up_weight weight/scale shapes must match"):
        FM._infer_routed_layout(
            gate,
            (torch.zeros(2, 32, 8, dtype=torch.uint8), torch.zeros(2, 32, 1, dtype=torch.uint8)),
            gate,
            True,
        )
    with pytest.raises(ValueError, match="down_weight weight/scale shapes must be"):
        FM._infer_routed_layout(
            gate,
            gate,
            (torch.zeros(2, 32, 8, dtype=torch.uint8), torch.zeros(2, 32, 2, dtype=torch.uint8)),
            True,
        )
    with pytest.raises(ValueError, match="up_weight shape must be"):
        FM._infer_routed_layout(
            torch.zeros(2, 32, 64, dtype=torch.bfloat16),
            torch.zeros(2, 32, 32, dtype=torch.bfloat16),
            torch.zeros(2, 64, 32, dtype=torch.bfloat16),
            False,
        )
    with pytest.raises(ValueError, match="down_weight shape must be"):
        FM._infer_routed_layout(
            torch.zeros(2, 32, 64, dtype=torch.bfloat16),
            torch.zeros(2, 32, 64, dtype=torch.bfloat16),
            torch.zeros(2, 32, 32, dtype=torch.bfloat16),
            False,
        )


def test_fused_mhmoe_normalize_expert_stack_errors():
    hidden = 128
    device = torch.device("cpu")
    with pytest.raises(TypeError, match="must be"):
        FM._normalize_expert_stack("shared_expert", [], hidden=hidden, device=device, quantized=False)
    with pytest.raises(ValueError, match="got tuple of length 3"):
        FM._normalize_expert_stack(
            "shared_expert", (object(), object(), object()), hidden=hidden, device=device, quantized=False
        )
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        FM._normalize_expert_stack("shared_expert", (object(), object()), hidden=hidden, device=device, quantized=False)
    with pytest.raises(ValueError, match="must be contiguous"):
        FM._normalize_expert_stack(
            "shared_expert",
            (
                torch.zeros(8, 4, dtype=torch.bfloat16).t(),
                torch.zeros(4, 4, dtype=torch.bfloat16),
            ),
            hidden=4,
            device=device,
            quantized=False,
        )
    with pytest.raises(ValueError, match="weights are on"):
        FM._normalize_expert_stack(
            "shared_expert",
            (
                torch.zeros(1, 2 * hidden, hidden, dtype=torch.bfloat16, device="meta"),
                torch.zeros(1, hidden, hidden, dtype=torch.bfloat16, device="meta"),
            ),
            hidden=hidden,
            device=device,
            quantized=False,
        )
    with pytest.raises(ValueError, match="hidden dim must be"):
        FM._normalize_expert_stack(
            "shared_expert",
            (
                torch.zeros(1, 128, 64, dtype=torch.bfloat16),
                torch.zeros(1, 64, 64, dtype=torch.bfloat16),
            ),
            hidden=hidden,
            device=device,
            quantized=False,
        )
    assert FM._normalize_expert_stack("shared_expert", None, hidden=hidden, device=device, quantized=False) is None
    shared = FM._normalize_expert_stack(
        "shared_expert",
        (
            torch.zeros(1, 2 * hidden, hidden, dtype=torch.bfloat16),
            torch.zeros(1, hidden, hidden, dtype=torch.bfloat16),
        ),
        hidden=hidden,
        device=device,
        quantized=False,
    )
    assert shared.num_experts == 1

    quant_shared = (
        torch.zeros(1, 2 * hidden, hidden, dtype=torch.uint8),
        torch.zeros(1, hidden, hidden, dtype=torch.uint8),
        torch.zeros(1, 2 * hidden, hidden // 32, dtype=torch.uint8),
        torch.zeros(1, hidden, hidden // 32, dtype=torch.uint8),
    )
    quantized = FM._normalize_expert_stack("shared_expert", quant_shared, hidden=hidden, device=device, quantized=True)
    assert quantized.is_quantized
    with pytest.raises(ValueError, match="require a quantized shared_expert"):
        FM._normalize_expert_stack(
            "shared_expert",
            (
                torch.zeros(1, 2 * hidden, hidden, dtype=torch.bfloat16),
                torch.zeros(1, hidden, hidden, dtype=torch.bfloat16),
            ),
            hidden=hidden,
            device=device,
            quantized=True,
        )
    with pytest.raises(ValueError, match="require a quantized shared_expert"):
        FM._normalize_expert_stack(
            "shared_expert",
            (
                torch.zeros(1, 2 * hidden, hidden, dtype=torch.bfloat16),
                torch.zeros(1, hidden, hidden, dtype=torch.bfloat16),
            ),
            hidden=hidden,
            device=device,
            quantized=True,
        )
    with pytest.raises(ValueError, match="require a BF16 shared_expert"):
        FM._normalize_expert_stack("shared_expert", quant_shared, hidden=hidden, device=device, quantized=False)


def test_fused_mhmoe_prepare_rejects_bad_split_and_routed_inputs():
    kwargs = _base_kwargs()
    with pytest.raises(ValueError, match=r"split_weight must be a 2-D"):
        FM.prepare_mhmoe_weights(**{**kwargs, "split_weight": torch.zeros(128, dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match=r"merge_weight must be a 2-D"):
        FM.prepare_mhmoe_weights(**{**kwargs, "merge_weight": torch.zeros(128, dtype=torch.bfloat16)})

    meta_gate = torch.zeros(8, 32, 64, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="is on"):
        FM.prepare_mhmoe_weights(**{**kwargs, "gate_weight": meta_gate})

    with pytest.raises(ValueError, match="must be divisible by head_dim"):
        FM.prepare_mhmoe_weights(
            **_base_kwargs(
                split_weight=torch.zeros(100, 100, dtype=torch.bfloat16),
                merge_weight=torch.zeros(100, 100, dtype=torch.bfloat16),
                router_weight=torch.zeros(6, 32),
                gate_weight=torch.zeros(6, 32, 64, dtype=torch.bfloat16),
                up_weight=torch.zeros(6, 32, 64, dtype=torch.bfloat16),
                down_weight=torch.zeros(6, 64, 32, dtype=torch.bfloat16),
            )
        )
    with pytest.raises(ValueError, match="must be divisible by local_heads"):
        FM.prepare_mhmoe_weights(
            **_base_kwargs(
                router_weight=torch.zeros(6, 32),
                gate_weight=torch.zeros(6, 32, 64, dtype=torch.bfloat16),
                up_weight=torch.zeros(6, 32, 64, dtype=torch.bfloat16),
                down_weight=torch.zeros(6, 64, 32, dtype=torch.bfloat16),
            )
        )


def test_fused_mhmoe_prepare_full_weights_slices_by_head_group(monkeypatch):
    parallel = CFG.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=1, exchange_group=object())
    monkeypatch.setattr(FM, "resolve_parallel_config", lambda _size: parallel)
    kwargs = _base_kwargs(
        num_experts=2,
        head_parallel_size=2,
        router_weight=torch.arange(8 * 32, dtype=torch.float32).reshape(8, 32),
        expert_bias=torch.arange(8, dtype=torch.float32),
    )
    weights = FM.prepare_mhmoe_weights(**kwargs)
    assert weights.gate_weight.tensor.shape[0] == 4
    assert weights.router_weight.shape[0] == 4
    assert weights.expert_bias.shape == (4,)
    assert weights.gate_weight.head_range == (2, 4)
    assert weights.parallel_config.head_parallel_size == 2


def test_fused_mhmoe_prepare_rejects_bad_router_and_bias(monkeypatch):
    parallel = CFG.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=1, exchange_group=object())
    monkeypatch.setattr(FM, "resolve_parallel_config", lambda _size: parallel)
    full = _base_kwargs(
        num_experts=2,
        head_parallel_size=2,
        router_weight=torch.zeros(8, 32),
        expert_bias=torch.zeros(8),
    )

    with pytest.raises(ValueError, match=r"router_weight must be \[experts, head_dim\]"):
        FM.prepare_mhmoe_weights(**{**full, "router_weight": torch.zeros(8)})
    with pytest.raises(ValueError, match="router_weight dtype must be one of"):
        FM.prepare_mhmoe_weights(**{**full, "router_weight": torch.zeros(8, 32, dtype=torch.int32)})
    with pytest.raises(ValueError, match="router_weight is on"):
        FM.prepare_mhmoe_weights(**{**full, "router_weight": torch.zeros(8, 32, device="meta")})
    with pytest.raises(ValueError, match="router_weight rows must be 8"):
        FM.prepare_mhmoe_weights(**{**full, "router_weight": torch.zeros(7, 32)})
    with pytest.raises(ValueError, match=r"expert_bias must be \[experts\]"):
        FM.prepare_mhmoe_weights(**{**full, "expert_bias": torch.zeros(4, 2)})
    with pytest.raises(ValueError, match="expert_bias dtype must be one of"):
        FM.prepare_mhmoe_weights(**{**full, "expert_bias": torch.zeros(8, dtype=torch.int32)})
    with pytest.raises(ValueError, match="expert_bias is on"):
        FM.prepare_mhmoe_weights(**{**full, "expert_bias": torch.zeros(8, device="meta")})
    with pytest.raises(ValueError, match="expert_bias rows must be 8"):
        FM.prepare_mhmoe_weights(**{**full, "expert_bias": torch.zeros(7)})


def test_fused_mhmoe_prepare_rejects_unsupported_expert_combinations():
    with pytest.raises(ValueError, match="must be divisible by head_dim"):
        FM.prepare_mhmoe_weights(
            **_base_kwargs(
                split_weight=torch.zeros(100, 100, dtype=torch.bfloat16),
                merge_weight=torch.zeros(100, 100, dtype=torch.bfloat16),
                router_weight=torch.zeros(8, 32),
                gate_weight=torch.zeros(8, 32, 64, dtype=torch.bfloat16),
                up_weight=torch.zeros(8, 32, 64, dtype=torch.bfloat16),
                down_weight=torch.zeros(8, 64, 32, dtype=torch.bfloat16),
            )
        )


# ---------------------------------------------------------------------------
# weights module
# ---------------------------------------------------------------------------


def test_weight_descriptor_validation():
    with pytest.raises(TypeError, match="tensor must be a torch.Tensor"):
        WEIGHTS.MHMoEWeight(tensor=object())
    with pytest.raises(ValueError, match="must be a 2-D split/merge or 3-D"):
        WEIGHTS.MHMoEWeight(tensor=torch.zeros(2, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="tensor must be torch.bfloat16"):
        WEIGHTS.MHMoEWeight(tensor=torch.zeros(2, 2, dtype=torch.float32))
    with pytest.raises(ValueError, match="tensor must be contiguous"):
        WEIGHTS.MHMoEWeight(tensor=torch.zeros(4, 4, dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match="expert_range and head_range must be None"):
        WEIGHTS.MHMoEWeight(tensor=torch.zeros(2, 2, dtype=torch.bfloat16), expert_range=(0, 1))
    with pytest.raises(ValueError, match="layer_id must be >= 0"):
        WEIGHTS.MHMoEWeight(tensor=torch.zeros(2, 2, dtype=torch.bfloat16), layer_id=-1)
    valid = WEIGHTS.MHMoEWeight(
        tensor=torch.zeros(2, 3, 4, dtype=torch.bfloat16), expert_range=(0, 1), head_range=(0, 1), layer_id=0
    )
    assert valid.layer_id == 0


def test_require_weight_ref_helpers():
    config = CFG.MHMoEConfig(num_heads=4, head_dim=32, num_experts=2, top_k=2, intermediate_size=64)
    expected = (8, 32, 64)
    tensor = torch.zeros(8, 32, 64, dtype=torch.bfloat16)
    good = WEIGHTS.MHMoEWeight(tensor=tensor, expert_range=(0, 8), head_range=(0, 4))

    with pytest.raises(ValueError, match="is required for BF16 fused_mhmoe"):
        WEIGHTS.require_bf16_weight_ref("gate_weight", None, expected, config)
    with pytest.raises(TypeError, match="must be an MHMoEWeight"):
        WEIGHTS.require_bf16_weight_ref("gate_weight", tensor, expected, config)
    with pytest.raises(ValueError, match="shape must be"):
        WEIGHTS.require_bf16_weight_ref(
            "gate_weight", WEIGHTS.MHMoEWeight(torch.zeros(2, 2, dtype=torch.bfloat16)), expected, config
        )
    with pytest.raises(ValueError, match="expert_range must be"):
        WEIGHTS.require_bf16_weight_ref(
            "gate_weight",
            WEIGHTS.MHMoEWeight(tensor=tensor, expert_range=(0, 4)),
            expected,
            config,
        )
    with pytest.raises(ValueError, match="head_range must be"):
        WEIGHTS.require_bf16_weight_ref(
            "gate_weight",
            WEIGHTS.MHMoEWeight(tensor=tensor, head_range=(1, 3)),
            expected,
            config,
        )
    assert WEIGHTS.require_bf16_weight_ref("gate_weight", good, expected, config) is good
    assert WEIGHTS.require_bf16_weight_ref("gate_weight", WEIGHTS.MHMoEWeight(tensor=tensor), expected, config)

    parallel = CFG.MHMoEParallelConfig(world_size=2, head_parallel_size=2, rank=1, exchange_group=object())
    local_shape = (4, 32, 64)
    local_tensor = torch.zeros(4, 32, 64, dtype=torch.bfloat16)
    local = WEIGHTS.MHMoEWeight(tensor=local_tensor, expert_range=(0, 4), head_range=(2, 4))
    with pytest.raises(ValueError, match="is required for BF16 fused_mhmoe"):
        WEIGHTS.require_head_parallel_weight_ref("gate_weight", None, local_shape, config, parallel, local_heads=2)
    with pytest.raises(TypeError, match="must be an MHMoEWeight"):
        WEIGHTS.require_head_parallel_weight_ref(
            "gate_weight", local_tensor, local_shape, config, parallel, local_heads=2
        )
    with pytest.raises(ValueError, match="shape must be"):
        WEIGHTS.require_head_parallel_weight_ref(
            "gate_weight",
            WEIGHTS.MHMoEWeight(torch.zeros(2, 2, dtype=torch.bfloat16)),
            local_shape,
            config,
            parallel,
            local_heads=2,
        )
    with pytest.raises(ValueError, match="expert_range must be"):
        WEIGHTS.require_head_parallel_weight_ref(
            "gate_weight",
            WEIGHTS.MHMoEWeight(tensor=local_tensor, expert_range=(0, 2)),
            local_shape,
            config,
            parallel,
            local_heads=2,
        )
    with pytest.raises(ValueError, match="head_range must be"):
        WEIGHTS.require_head_parallel_weight_ref(
            "gate_weight",
            WEIGHTS.MHMoEWeight(tensor=local_tensor, head_range=(0, 2)),
            local_shape,
            config,
            parallel,
            local_heads=2,
        )
    assert (
        WEIGHTS.require_head_parallel_weight_ref("gate_weight", local, local_shape, config, parallel, local_heads=2)
        is local
    )
    assert WEIGHTS.require_head_parallel_weight_ref(
        "gate_weight", WEIGHTS.MHMoEWeight(tensor=local_tensor), local_shape, config, parallel, local_heads=2
    )


def test_shared_expert_weights_validation():
    bf16_fc1 = torch.zeros(1, 128, 128, dtype=torch.bfloat16)
    bf16_fc2 = torch.zeros(1, 128, 64, dtype=torch.bfloat16)
    valid = WEIGHTS.SharedExpertWeights(w_fc1=bf16_fc1, w_fc2=bf16_fc2)
    assert not valid.is_quantized and valid.num_experts == 1

    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        WEIGHTS.SharedExpertWeights(w_fc1=object(), w_fc2=bf16_fc2)
    with pytest.raises(ValueError, match="must be 3-D"):
        WEIGHTS.SharedExpertWeights(w_fc1=torch.zeros(128, 128, dtype=torch.bfloat16), w_fc2=bf16_fc2)
    with pytest.raises(ValueError, match="must be contiguous"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(2, 128, 128, dtype=torch.bfloat16).transpose(0, 1), w_fc2=bf16_fc2
        )

    q_fc1 = torch.zeros(1, 128, 128, dtype=torch.uint8)
    q_fc2 = torch.zeros(1, 128, 64, dtype=torch.uint8)
    q_s1 = torch.zeros(1, 128, 4, dtype=torch.uint8)
    q_s2 = torch.zeros(1, 128, 2, dtype=torch.uint8)
    quant = WEIGHTS.SharedExpertWeights(w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=q_s1, w_fc2_scale=q_s2)
    assert quant.is_quantized

    with pytest.raises(ValueError, match="must both be set"):
        WEIGHTS.SharedExpertWeights(w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=q_s1)
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        WEIGHTS.SharedExpertWeights(w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=object(), w_fc2_scale=q_s2)
    with pytest.raises(ValueError, match="must be 3-D"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=torch.zeros(4, dtype=torch.uint8), w_fc2_scale=q_s2
        )
    with pytest.raises(ValueError, match="must be torch.uint8"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=torch.zeros(1, 128, 4, dtype=torch.float32), w_fc2_scale=q_s2
        )
    with pytest.raises(ValueError, match="must be contiguous"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1,
            w_fc2=q_fc2,
            w_fc1_scale=torch.zeros(1, 4, 128, dtype=torch.uint8).transpose(1, 2),
            w_fc2_scale=q_s2,
        )
    with pytest.raises(ValueError, match="must be torch.uint8 for MXFP8"):
        WEIGHTS.SharedExpertWeights(w_fc1=bf16_fc1, w_fc2=bf16_fc2, w_fc1_scale=q_s1, w_fc2_scale=q_s2)
    with pytest.raises(ValueError, match="must share a device"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1,
            w_fc2=q_fc2,
            w_fc1_scale=q_s1,
            w_fc2_scale=torch.zeros(1, 128, 2, dtype=torch.uint8, device="meta"),
        )
    with pytest.raises(ValueError, match="must be torch.bfloat16"):
        WEIGHTS.SharedExpertWeights(w_fc1=torch.zeros(1, 128, 128), w_fc2=bf16_fc2)
    with pytest.raises(ValueError, match="must share a device"):
        WEIGHTS.SharedExpertWeights(w_fc1=bf16_fc1, w_fc2=torch.zeros(1, 128, 64, dtype=torch.bfloat16, device="meta"))
    with pytest.raises(ValueError, match="N must be >= 1"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(0, 128, 128, dtype=torch.bfloat16),
            w_fc2=torch.zeros(0, 128, 64, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="must share N"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(1, 128, 128, dtype=torch.bfloat16),
            w_fc2=torch.zeros(2, 128, 64, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="w_fc2 hidden dim must be"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(1, 128, 128, dtype=torch.bfloat16),
            w_fc2=torch.zeros(1, 96, 64, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match=r"w_fc1 rows must be 2 \* shared intermediate"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(1, 64, 128, dtype=torch.bfloat16),
            w_fc2=torch.zeros(1, 128, 64, dtype=torch.bfloat16),
        )
    with pytest.raises(ValueError, match="MXFP8 dims must be multiples of 32"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=torch.zeros(1, 128, 48, dtype=torch.uint8),
            w_fc2=torch.zeros(1, 48, 64, dtype=torch.uint8),
            w_fc1_scale=torch.zeros(1, 128, 1, dtype=torch.uint8),
            w_fc2_scale=torch.zeros(1, 48, 2, dtype=torch.uint8),
        )
    with pytest.raises(ValueError, match="w_fc1_scale shape must be"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=torch.zeros(1, 128, 2, dtype=torch.uint8), w_fc2_scale=q_s2
        )
    with pytest.raises(ValueError, match="w_fc2_scale shape must be"):
        WEIGHTS.SharedExpertWeights(
            w_fc1=q_fc1, w_fc2=q_fc2, w_fc1_scale=q_s1, w_fc2_scale=torch.zeros(1, 128, 4, dtype=torch.uint8)
        )


def test_combine_stack_pair_and_merge_expert_stacks():
    a = torch.zeros(1, 4, dtype=torch.bfloat16)
    b = torch.zeros(2, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="must share trailing dims/dtype"):
        WEIGHTS._combine_stack_pair(a, b)
    with pytest.raises(ValueError, match="must share a device"):
        WEIGHTS._combine_stack_pair(a, torch.zeros(2, 4, dtype=torch.bfloat16, device="meta"))

    stacked = torch.arange(3 * 4, dtype=torch.bfloat16).view(3, 4)
    zero_copy = WEIGHTS._combine_stack_pair(stacked[0:1], stacked[1:3])
    assert zero_copy.shape == (3, 4)
    assert zero_copy.data_ptr() == stacked.data_ptr()
    copied = WEIGHTS._combine_stack_pair(
        torch.zeros(1, 4, dtype=torch.bfloat16), torch.zeros(1, 4, dtype=torch.bfloat16)
    )
    assert copied.shape == (2, 4)

    shared_bf16 = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(1, 128, 128, dtype=torch.bfloat16),
        w_fc2=torch.zeros(1, 128, 64, dtype=torch.bfloat16),
    )
    modality_bf16 = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(2, 128, 128, dtype=torch.bfloat16),
        w_fc2=torch.zeros(2, 128, 64, dtype=torch.bfloat16),
    )
    assert WEIGHTS.merge_expert_stacks(shared_bf16, None) is shared_bf16
    with pytest.raises(ValueError, match="modality_expert requires shared_expert"):
        WEIGHTS.merge_expert_stacks(None, modality_bf16)
    shared_two = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(2, 128, 128, dtype=torch.bfloat16),
        w_fc2=torch.zeros(2, 128, 64, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="must contain exactly 1 expert"):
        WEIGHTS.merge_expert_stacks(shared_two, modality_bf16)

    q_shared = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(1, 128, 128, dtype=torch.uint8),
        w_fc2=torch.zeros(1, 128, 64, dtype=torch.uint8),
        w_fc1_scale=torch.zeros(1, 128, 4, dtype=torch.uint8),
        w_fc2_scale=torch.zeros(1, 128, 2, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="must both be BF16 or both MXFP8"):
        WEIGHTS.merge_expert_stacks(shared_bf16, q_shared)
    with pytest.raises(ValueError, match="must share intermediate_size/hidden"):
        WEIGHTS.merge_expert_stacks(
            shared_bf16,
            WEIGHTS.SharedExpertWeights(
                w_fc1=torch.zeros(1, 64, 128, dtype=torch.bfloat16),
                w_fc2=torch.zeros(1, 128, 32, dtype=torch.bfloat16),
            ),
        )
    merged = WEIGHTS.merge_expert_stacks(shared_bf16, modality_bf16)
    assert merged.num_experts == 3

    q_modality = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(2, 128, 128, dtype=torch.uint8),
        w_fc2=torch.zeros(2, 128, 64, dtype=torch.uint8),
        w_fc1_scale=torch.zeros(2, 128, 4, dtype=torch.uint8),
        w_fc2_scale=torch.zeros(2, 128, 2, dtype=torch.uint8),
    )
    merged_q = WEIGHTS.merge_expert_stacks(q_shared, q_modality)
    assert merged_q.is_quantized and merged_q.num_experts == 3


def test_r4_2_combine_stack_pair_rejects_nonstandard_first_stride():
    """R4-2: zero-copy merge requires contiguous views with stride(0) == per-expert elements."""
    base = torch.arange(128, dtype=torch.bfloat16)

    # Adjacent offset-4 views whose first-dim stride is twice the element count.
    wide_stride_lead = base.as_strided((1, 2, 2), (8, 2, 1), storage_offset=0)
    wide_stride_tail = base.as_strided((1, 2, 2), (8, 2, 1), storage_offset=4)
    assert wide_stride_lead.numel() == 4
    assert wide_stride_tail.storage_offset() == wide_stride_lead.storage_offset() + wide_stride_lead.numel()
    merged = WEIGHTS._combine_stack_pair(wide_stride_lead, wide_stride_tail)
    expected = torch.cat((wide_stride_lead, wide_stride_tail), dim=0)
    assert merged.shape == (2, 2, 2)
    assert torch.equal(merged, expected)
    assert merged.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()

    # Adjacent views with a non-contiguous trailing layout must also copy.
    strided_lead = base.as_strided((1, 2, 2), (4, 4, 1), storage_offset=0)
    strided_tail = base.as_strided((1, 2, 2), (4, 4, 1), storage_offset=4)
    assert not strided_lead.is_contiguous()
    assert strided_tail.storage_offset() == strided_lead.storage_offset() + strided_lead.numel()
    merged_strided = WEIGHTS._combine_stack_pair(strided_lead, strided_tail)
    expected_strided = torch.cat((strided_lead, strided_tail), dim=0)
    assert torch.equal(merged_strided, expected_strided)
    assert merged_strided.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()

    # The standard adjacent contiguous slices remain zero-copy.
    stacked = torch.arange(3 * 4, dtype=torch.bfloat16).view(3, 4)
    view = WEIGHTS._combine_stack_pair(stacked[0:1], stacked[1:3])
    assert view.untyped_storage().data_ptr() == stacked.untyped_storage().data_ptr()


def test_quant_weight_descriptor_validation():
    w = torch.zeros(2, 4, 16, dtype=torch.uint8)
    s = torch.zeros(2, 4, 1, dtype=torch.uint8)
    good = WEIGHTS.MHMoEQuantWeight(weight=w, scale=s)
    assert good.nbytes == 2 * 4 * 16 + 2 * 4 * 1
    w8 = torch.zeros(2, 4, 32, dtype=torch.uint8)
    assert WEIGHTS.MHMoEQuantWeight(weight=w8, scale=s, packing="mxfp8_e4m3fn", layout="stacked_gate_up")

    with pytest.raises(TypeError, match="weight must be a torch.Tensor"):
        WEIGHTS.MHMoEQuantWeight(weight=object(), scale=s)
    with pytest.raises(ValueError, match="scale is required"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=None)
    with pytest.raises(TypeError, match="scale must be a torch.Tensor"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=object())
    with pytest.raises(ValueError, match="must be torch.uint8"):
        WEIGHTS.MHMoEQuantWeight(weight=torch.zeros(2, 4, 16, dtype=torch.float32), scale=s)
    with pytest.raises(ValueError, match="must be contiguous"):
        WEIGHTS.MHMoEQuantWeight(weight=torch.zeros(2, 16, 4, dtype=torch.uint8).transpose(1, 2), scale=s)
    with pytest.raises(ValueError, match="must be a 3-D tensor"):
        WEIGHTS.MHMoEQuantWeight(weight=torch.zeros(2, 4, dtype=torch.uint8), scale=s)
    with pytest.raises(ValueError, match="must share a device"):
        WEIGHTS.MHMoEQuantWeight(weight=torch.zeros(2, 4, 16, dtype=torch.uint8, device="meta"), scale=s)
    with pytest.raises(ValueError, match="packing must be one of"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=s, packing="bad")
    with pytest.raises(ValueError, match="layout must be one of"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=s, layout="bad")
    with pytest.raises(ValueError, match="must share leading dimensions"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=torch.zeros(3, 4, 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match="MXFP4 weight/scale last dims"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=torch.zeros(2, 4, 2, dtype=torch.uint8))
    with pytest.raises(ValueError, match="MXFP8 weight/scale last dims"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=s, packing="mxfp8_e4m3fn")
    with pytest.raises(ValueError, match="layer_id must be >= 0"):
        WEIGHTS.MHMoEQuantWeight(weight=w, scale=s, layer_id=-1)


def test_quant_shape_helpers_and_validate_quant_weight():
    with pytest.raises(ValueError, match="MXFP4 dims must be multiples of 32"):
        WEIGHTS._quant_routed_shapes(8, 64, rows=2)
    shapes = WEIGHTS._quant_routed_shapes(32, 64, rows=2)
    assert shapes["gate"] == (2, 64, 16) and shapes["down_scale"] == (2, 32, 2)

    bf16 = WEIGHTS.MHMoEWeight(tensor=torch.zeros(2, 4, 4, dtype=torch.bfloat16))
    quant = WEIGHTS.MHMoEQuantWeight(
        weight=torch.zeros(2, 4, 16, dtype=torch.uint8), scale=torch.zeros(2, 4, 1, dtype=torch.uint8)
    )
    assert WEIGHTS._routed_weight_mode(bf16, bf16, bf16) == "bf16"
    assert WEIGHTS._routed_weight_mode(quant, quant, quant) == "quantized"
    with pytest.raises(ValueError, match="must not mix"):
        WEIGHTS._routed_weight_mode(quant, bf16, bf16)
    with pytest.raises(TypeError, match="must be an MHMoEWeight"):
        WEIGHTS._routed_weight_mode("bad", bf16, bf16)

    qw = quant.weight
    qs = quant.scale
    kwargs = {
        "weight_shape": (2, 4, 16),
        "scale_shape": (2, 4, 1),
        "rows": 2,
        "expected_head_range": (0, 2),
        "expected_expert_range": (0, 2),
    }
    assert WEIGHTS._validate_quant_weight("gate", quant, **kwargs) is quant
    assert WEIGHTS._validate_quant_weight("gate", quant, weight_shape=(2, 4, 16), scale_shape=(2, 4, 1)) is quant
    with pytest.raises(ValueError, match="is required for quantized fused_mhmoe"):
        WEIGHTS._validate_quant_weight("gate", None, **kwargs)
    with pytest.raises(TypeError, match="must be an MHMoEQuantWeight"):
        WEIGHTS._validate_quant_weight("gate", qw, **kwargs)
    with pytest.raises(ValueError, match="packing must be"):
        WEIGHTS._validate_quant_weight(
            "gate",
            WEIGHTS.MHMoEQuantWeight(
                weight=torch.zeros(2, 4, 32, dtype=torch.uint8),
                scale=qs,
                packing="mxfp8_e4m3fn",
            ),
            **kwargs,
        )
    with pytest.raises(ValueError, match="layout must be"):
        WEIGHTS._validate_quant_weight(
            "gate", WEIGHTS.MHMoEQuantWeight(weight=qw, scale=qs, layout="stacked_gate_up"), **kwargs
        )
    with pytest.raises(ValueError, match=r"gate\.weight shape must be"):
        WEIGHTS._validate_quant_weight("gate", quant, **{**kwargs, "weight_shape": (2, 4, 8)})
    with pytest.raises(ValueError, match=r"gate\.scale shape must be"):
        WEIGHTS._validate_quant_weight("gate", quant, **{**kwargs, "scale_shape": (2, 4, 2)})
    with pytest.raises(ValueError, match="weight rows must be"):
        WEIGHTS._validate_quant_weight("gate", quant, **{**kwargs, "rows": 3})
    bad_head = WEIGHTS.MHMoEQuantWeight(weight=qw, scale=qs, head_range=(1, 2))
    with pytest.raises(ValueError, match="head_range must be"):
        WEIGHTS._validate_quant_weight("gate", bad_head, **kwargs)
    bad_expert = WEIGHTS.MHMoEQuantWeight(weight=qw, scale=qs, expert_range=(1, 2))
    with pytest.raises(ValueError, match="expert_range must be"):
        WEIGHTS._validate_quant_weight("gate", bad_expert, **kwargs)
    ranged = WEIGHTS.MHMoEQuantWeight(weight=qw, scale=qs, head_range=(0, 2), expert_range=(0, 2))
    assert WEIGHTS._validate_quant_weight("gate", ranged, **kwargs) is ranged


def test_r5_w8a8_quant_packing_validation():
    """R5: MXFP8 routed packing inference, shape helper and consistency checks."""
    shapes = WEIGHTS._quant_routed_shapes(512, 2048, rows=2, packing="mxfp8_e4m3fn")
    assert shapes == {
        "gate": (2, 2048, 512),
        "gate_scale": (2, 2048, 16),
        "down": (2, 512, 2048),
        "down_scale": (2, 512, 64),
    }
    with pytest.raises(ValueError, match="unsupported routed packing"):
        WEIGHTS._quant_routed_shapes(512, 2048, rows=2, packing="bad")

    mxfp4_w = torch.zeros(2, 32, 16, dtype=torch.uint8)
    mxfp8_w = torch.zeros(2, 32, 32, dtype=torch.uint8)
    s = torch.zeros(2, 32, 1, dtype=torch.uint8)
    assert FM._infer_routed_layout(
        (mxfp8_w, s),
        (mxfp8_w, s),
        (torch.zeros(2, 32, 32, dtype=torch.uint8), s),
        True,
    ) == (32, 32, 2, "mxfp8_e4m3fn")
    assert FM._infer_routed_layout(
        (mxfp4_w, s),
        (mxfp4_w, s),
        (torch.zeros(2, 32, 16, dtype=torch.uint8), s),
        True,
    ) == (32, 32, 2, "mxfp4_e2m1")
    bf16_w = torch.zeros(2, 32, 32, dtype=torch.bfloat16)
    assert FM._infer_routed_layout(bf16_w, bf16_w, torch.zeros(2, 32, 32, dtype=torch.bfloat16), False) == (
        32,
        32,
        2,
        None,
    )

    mxfp4_ref = WEIGHTS.MHMoEQuantWeight(weight=mxfp4_w, scale=s)
    mxfp8_ref = WEIGHTS.MHMoEQuantWeight(weight=mxfp8_w, scale=s, packing="mxfp8_e4m3fn")
    assert WEIGHTS._routed_quant_packing(mxfp4_ref, mxfp4_ref, mxfp4_ref) == "mxfp4_e2m1"
    assert WEIGHTS._routed_quant_packing(mxfp8_ref, mxfp8_ref, mxfp8_ref) == "mxfp8_e4m3fn"
    with pytest.raises(ValueError, match="must share one packing"):
        WEIGHTS._routed_quant_packing(mxfp4_ref, mxfp4_ref, mxfp8_ref)
    with pytest.raises(ValueError, match="must share one packing"):
        WEIGHTS._routed_weight_mode(mxfp4_ref, mxfp4_ref, mxfp8_ref)
    with pytest.raises(ValueError, match="must all be MHMoEQuantWeight"):
        WEIGHTS._routed_quant_packing(mxfp4_ref, None, mxfp4_ref)

    quant_kwargs = _quant_kwargs()
    q_weights = FM.prepare_mhmoe_weights(**quant_kwargs)
    assert q_weights.routed_packing == "mxfp4_e2m1"
    rows, head_dim, inter = 72, 256, 1280
    mxfp8_down = WEIGHTS.MHMoEQuantWeight(
        weight=torch.zeros(rows, head_dim, inter, dtype=torch.uint8),
        scale=torch.zeros(rows, head_dim, inter // 32, dtype=torch.uint8),
        packing="mxfp8_e4m3fn",
    )
    mixed = _clone_weights(q_weights, down_weight=mxfp8_down)
    with pytest.raises(ValueError, match="must share one packing"):
        WEIGHTS.MHMoEWeights(**mixed.__dict__)
    assert q_weights.quantized is True
    bf16 = _prepared_bf16()
    assert bf16.routed_packing is None


def test_mhmoe_weights_post_init_validation():
    weights = _prepared_bf16()
    with pytest.raises(TypeError, match="config must be an MHMoEConfig"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "config": "bad"})
    with pytest.raises(TypeError, match="parallel_config must be an MHMoEParallelConfig"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "parallel_config": "bad"})

    q_ref = WEIGHTS.MHMoEQuantWeight(
        weight=torch.zeros(8, 4, 16, dtype=torch.uint8), scale=torch.zeros(8, 4, 1, dtype=torch.uint8)
    )
    mixed = _clone_weights(weights, up_weight=q_ref)
    with pytest.raises(ValueError, match="must all be MHMoEWeight"):
        WEIGHTS.MHMoEWeights(**mixed.__dict__)
    with pytest.raises(TypeError, match="shared_expert must be a SharedExpertWeights"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "shared_expert": "bad"})
    shared = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(1, 128, 128, dtype=torch.bfloat16),
        w_fc2=torch.zeros(1, 128, 64, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="must both be set or both be None"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "shared_expert": shared})
    with pytest.raises(ValueError, match="modality_expert requires shared_expert"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "modality_expert": shared})

    q_shared = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(1, 128, 128, dtype=torch.uint8),
        w_fc2=torch.zeros(1, 128, 64, dtype=torch.uint8),
        w_fc1_scale=torch.zeros(1, 128, 4, dtype=torch.uint8),
        w_fc2_scale=torch.zeros(1, 128, 2, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="must use BF16 weights"):
        WEIGHTS.MHMoEWeights(**{**weights.__dict__, "shared_expert": q_shared, "stacked_experts": q_shared})
    quant_kwargs = _quant_kwargs()
    q_weights = FM.prepare_mhmoe_weights(**quant_kwargs)
    bf16_shared = WEIGHTS.SharedExpertWeights(
        w_fc1=torch.zeros(1, 128, 128, dtype=torch.bfloat16),
        w_fc2=torch.zeros(1, 128, 64, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="must use MXFP8 quantized weights"):
        WEIGHTS.MHMoEWeights(**{**q_weights.__dict__, "shared_expert": bf16_shared, "stacked_experts": bf16_shared})
    assert weights.quantized is False and q_weights.quantized is True


# ---------------------------------------------------------------------------
# layer.full_forward validation and HEAD-parallel orchestration
# ---------------------------------------------------------------------------


def test_full_forward_rejects_bad_weights_and_hidden_states(monkeypatch):
    weights = _prepared_bf16()
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="weights must be an MHMoEWeights"):
        LAYER.full_forward(hidden, object())
    with pytest.raises(TypeError, match="hidden_states must be a torch.Tensor"):
        LAYER.full_forward(123, weights)
    with pytest.raises(ValueError, match="hidden_states is on"):
        LAYER.full_forward(torch.zeros(4, 128, dtype=torch.bfloat16, device="meta"), weights)

    # modality_expert without shared_expert and stacked device mismatch
    with_modality = FM.prepare_mhmoe_weights(
        **_base_kwargs(
            shared_expert=(
                torch.zeros(1, 128, 128, dtype=torch.bfloat16),
                torch.zeros(1, 128, 64, dtype=torch.bfloat16),
            ),
            modality_expert=(
                torch.zeros(1, 128, 128, dtype=torch.bfloat16),
                torch.zeros(1, 128, 64, dtype=torch.bfloat16),
            ),
        )
    )
    broken = _clone_weights(with_modality, shared_expert=None)
    with pytest.raises(ValueError, match="modality_expert requires shared_expert"):
        LAYER.full_forward(hidden, broken)
    broken_device = _clone_weights(
        with_modality,
        stacked_experts=type("Broken", (), {"w_fc1": torch.zeros(1, 128, 128, dtype=torch.bfloat16, device="meta")})(),
    )
    with pytest.raises(ValueError, match="shared_expert weights are on"):
        LAYER.full_forward(hidden, broken_device, modality_group_sizes=(4,))


def test_full_forward_head_parallel_dispatch_paths(monkeypatch):
    weights = _prepared_bf16()
    parallel = CFG.MHMoEParallelConfig(head_parallel_size=2, world_size=2, rank=0, exchange_group=object())
    weights = _clone_weights(weights, parallel_config=parallel)
    local_cfg = CFG.MHMoEConfig(num_heads=2, head_dim=32, num_experts=2, top_k=2, intermediate_size=64, hidden_size=128)
    topology = object()
    calls = {}

    def fake_split(hidden_states, split_weight, split_bias, topo, config, token_state=None):
        calls["split"] = token_state
        return torch.zeros(3, 2, 32, dtype=torch.bfloat16), {"token_state": True}

    def fake_route(x_local, router_weight, *, config, expert_bias=None):
        return torch.zeros(2, 3, 2), torch.zeros(2, 3, 2, dtype=torch.int64)

    def fake_experts(*args, **kwargs):
        calls["experts"] = kwargs
        return torch.zeros(3, 2, 32, dtype=torch.bfloat16), None

    def fake_merge(output_local, merge_weight, merge_bias, topo, state, config):
        calls["merge"] = state
        return torch.zeros(4, 128, dtype=torch.bfloat16)

    monkeypatch.setattr(LAYER, "resolve_topology", lambda config, parallel_config: topology)
    monkeypatch.setattr(LAYER, "local_mh_config", lambda config, parallel_config: local_cfg)
    monkeypatch.setattr(LAYER, "split_linear_exchange", fake_split)
    monkeypatch.setattr(LAYER, "route_heads_fused", fake_route)
    monkeypatch.setattr(LAYER, "experts_forward_full", fake_experts)
    monkeypatch.setattr(LAYER, "merge_linear_exchange", fake_merge)

    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    output = LAYER.full_forward(hidden, weights, token_state={"split_sizes": (2, 2)})
    assert output.shape == (4, 128)
    assert calls["split"] == {"split_sizes": (2, 2)}
    assert calls["merge"] == {"token_state": True}

    def bad_split(hidden_states, split_weight, split_bias, topo, config, token_state=None):
        return torch.zeros(3, 1, 32, dtype=torch.bfloat16), {"token_state": True}

    monkeypatch.setattr(LAYER, "split_linear_exchange", bad_split)
    with pytest.raises(ValueError, match="split exchange output must be"):
        LAYER.full_forward(hidden, weights, token_state={"split_sizes": (2, 2)})

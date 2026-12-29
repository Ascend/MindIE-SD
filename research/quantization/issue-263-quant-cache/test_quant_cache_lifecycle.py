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

import inspect
import os
import time

import pytest
import torch

from mindiesd.cache_agent import CacheAgent, CacheConfig

_PR613_HINT = (
    "Requires the PR !613 prototype (commit 914f20aa4e27b8a960a2f50256fe7f4f437329c4) "
    "adding CacheAgent.apply(..., cache_key=...) and CacheConfig(copy_on_hit=...) to mindiesd/cache_agent/."
)


def _supports_param(callable_obj, param_name):
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    return param_name in params


_HAS_CACHE_KEY = _supports_param(CacheAgent.apply, "cache_key")
_HAS_COPY_ON_HIT = _supports_param(CacheConfig, "copy_on_hit")

_REQUIRES_CACHE_KEY = pytest.mark.skipif(
    not _HAS_CACHE_KEY,
    reason=f"CacheAgent.apply does not support cache_key on this branch. {_PR613_HINT}",
)
_REQUIRES_COPY_ON_HIT = pytest.mark.skipif(
    not _HAS_COPY_ON_HIT,
    reason=f"CacheConfig does not support copy_on_hit on this branch. {_PR613_HINT}",
)


def test_attention_cache_reuses_then_releases_quantized_tensor():
    """A cached dequantized value is reused for one interval and reset per cycle."""
    config = CacheConfig(
        method="attention_cache",
        blocks_count=2,
        steps_count=2,
        step_start=0,
        step_end=2,
        step_interval=2,
    )
    agent = CacheAgent(config)
    calls = []
    quantize_calls = []

    def quantized_attention(step, block):
        calls.append((step, block))
        value = torch.tensor([float(step * 10 + block)], dtype=torch.float16)
        quantize_calls.append(value)
        quantized = torch.clamp(torch.round(value), -128, 127).to(torch.int8)
        dequantized = quantized.to(torch.float16)
        return dequantized

    first = [agent.apply(quantized_attention, 0, block) for block in range(2)]
    reused = [agent.apply(quantized_attention, 1, block) for block in range(2)]
    refreshed = [agent.apply(quantized_attention, 2, block) for block in range(2)]

    assert [value.item() for value in first] == [0.0, 1.0]
    assert [value.item() for value in reused] == [0.0, 1.0]
    assert [value.item() for value in refreshed] == [20.0, 21.0]
    assert calls == [(0, 0), (0, 1), (2, 0), (2, 1)]
    assert len(quantize_calls) == 4


@_REQUIRES_CACHE_KEY
def test_attention_cache_does_not_expose_internal_tensor_storage():
    agent = CacheAgent(CacheConfig(method="attention_cache", blocks_count=1, steps_count=4,
                                   step_interval=2))

    first = agent.apply(lambda: torch.tensor([3.0]), cache_key="stable")
    first.add_(10)
    reused = agent.apply(lambda: torch.tensor([99.0]), cache_key="stable")

    assert first.item() == 13.0
    assert reused.item() == 3.0


def test_attention_cache_npu_reuse_reduces_expensive_quant_calls():
    """Cache floating outputs of real dynamic INT8 quantization and matmul."""
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    config = CacheConfig(method="attention_cache", blocks_count=2, steps_count=4, step_interval=2)
    agent = CacheAgent(config)
    generator = torch.Generator().manual_seed(263)
    left = torch.randn((512, 512), generator=generator, dtype=torch.bfloat16).to("npu")
    right = torch.randint(-8, 9, (512, 512), generator=generator, dtype=torch.int8).to("npu")
    weight_scale = torch.linspace(0.002, 0.02, 512, device="npu")
    calls = []

    def expensive_quantized_attention(step, block):
        calls.append((step, block))
        codes, scale = torch_npu.npu_dynamic_quant(left)
        return torch_npu.npu_quant_matmul(
            codes, right, weight_scale, pertoken_scale=scale, output_dtype=torch.bfloat16
        )

    expected = expensive_quantized_attention(0, 0)
    calls.clear()
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    uncached_outputs = [expensive_quantized_attention(0, block) for _ in range(4) for block in range(2)]
    torch.npu.synchronize()
    uncached_us = (time.perf_counter_ns() - start) / 1000
    assert len(uncached_outputs) == 8
    assert all(torch.equal(output, expected) for output in uncached_outputs)
    calls.clear()
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    outputs = []
    for _ in range(4):
        for block in range(2):
            outputs.append(agent.apply(expensive_quantized_attention, 0, block))
    torch.npu.synchronize()
    elapsed_us = (time.perf_counter_ns() - start) / 1000
    assert len(calls) == 4
    for output in outputs:
        assert output.dtype == torch.bfloat16
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert elapsed_us > 0
    # Timing is reported for the benchmark record, but a single synchronized
    # NPU window is too noisy to serve as a correctness gate. The functional
    # call-count assertion above is the deterministic cache-benefit signal.
    assert uncached_us > 0
    print({
        "npu_uncached_us": uncached_us,
        "npu_cached_window_us": elapsed_us,
        "speedup": uncached_us / elapsed_us,
        "expensive_calls": len(calls),
        "logical_calls": 8,
    })


@_REQUIRES_CACHE_KEY
def test_attention_cache_key_invalidates_changed_quantization_context():
    config = CacheConfig(method="attention_cache", blocks_count=1, steps_count=4, step_interval=4)
    agent = CacheAgent(config)
    calls = []

    def producer(value):
        calls.append(value)
        return torch.tensor([value], dtype=torch.float16)

    first = agent.apply(producer, 1, cache_key=("bf16", "scale-a"))
    reused = agent.apply(producer, 2, cache_key=("bf16", "scale-a"))
    changed = agent.apply(producer, 3, cache_key=("bf16", "scale-b"))

    assert first.item() == reused.item() == 1
    assert changed.item() == 3
    assert calls == [1, 3]


@_REQUIRES_CACHE_KEY
@pytest.mark.parametrize("method", ["attention_cache", "dit_block_cache"])
@pytest.mark.parametrize(
    "disabled",
    [{"step_interval": 1}, {"step_start": 4}, {"step_end": 0},
     {"block_start": 2}, {"block_end": 0}],
)
def test_cache_key_is_not_forwarded_when_cache_is_disabled(method, disabled):
    options = {
        "method": method,
        "blocks_count": 2,
        "block_end": 2,
        "steps_count": 4,
        "step_interval": 2,
    }
    options.update(disabled)
    agent = CacheAgent(CacheConfig(**options))
    assert agent.apply(lambda value: value + 1, value=2, cache_key="request") == 3


@_REQUIRES_CACHE_KEY
@pytest.mark.parametrize("two_outputs", [False, True])
@pytest.mark.parametrize("window", [(0, 1, 1), (1, 3, 4)])
def test_dit_refreshes_complete_window_and_releases_for_next_cycle(two_outputs, window):
    start, end, blocks = window
    agent = CacheAgent(CacheConfig(
        method="dit_block_cache", blocks_count=blocks, block_start=start, block_end=end,
        steps_count=4, step_start=0, step_interval=4,
    ))
    calls = []

    def producer(hidden_states, encoder_hidden_states=None, *, block, increment):
        calls.append(block)
        if two_outputs:
            return hidden_states + increment, encoder_hidden_states + 2 * increment
        return hidden_states + increment

    for _ in range(2):
        for key, increment in [("a", 1), ("a", 2), ("b", 3), ("b", 4)]:
            hidden, encoder = torch.zeros(1), torch.zeros(1)
            before = len(calls)
            for block in range(blocks):
                kwargs = {"hidden_states": hidden, "block": block, "increment": increment}
                if two_outputs:
                    kwargs["encoder_hidden_states"] = encoder
                result = agent.apply(producer, cache_key=key, **kwargs)
                if two_outputs:
                    hidden, encoder = result
                else:
                    hidden = result
            refreshed = increment in (1, 3)
            expected = blocks * increment - (0 if refreshed else end - start)
            assert hidden.item() == expected
            if two_outputs:
                assert encoder.item() == 2 * expected
            assert len(calls) - before == (blocks if refreshed else blocks - end + start)


@_REQUIRES_CACHE_KEY
def test_dit_rejects_key_change_mid_step_before_producer():
    from mindiesd.utils.exception import ParametersInvalid

    agent = CacheAgent(CacheConfig(
        method="dit_block_cache", blocks_count=2, block_end=2, steps_count=4, step_interval=4,
    ))
    calls = []

    def producer(hidden_states):
        calls.append(1)
        return hidden_states + 1

    agent.apply(producer, hidden_states=torch.zeros(1), cache_key="a")
    with pytest.raises(ParametersInvalid, match="cache_key"):
        agent.apply(producer, hidden_states=torch.ones(1), cache_key="b")
    assert len(calls) == 1
    assert agent.apply(producer, hidden_states=torch.ones(1), cache_key="a").item() == 2


@_REQUIRES_CACHE_KEY
def test_dit_cache_owns_initial_hidden_state_storage():
    agent = CacheAgent(CacheConfig(
        method="dit_block_cache", blocks_count=1, block_end=1, steps_count=4, step_interval=2,
    ))
    hidden = torch.tensor([2.0])

    agent.apply(lambda hidden_states: hidden_states + 1, hidden_states=hidden, cache_key="stable")
    hidden.add_(10)
    # The next interval reuses the cached delta against the new caller state;
    # mutating the prior input must not alter the cached delta.
    reused = agent.apply(lambda hidden_states: hidden_states + 99, hidden_states=hidden,
                         cache_key="stable")
    assert reused.item() == 13.0


def _clone_with_counter(monkeypatch):
    from mindiesd.cache_agent import attention_cache as attention_cache_module
    calls = []
    original = attention_cache_module._clone_cache_value

    def counted(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(attention_cache_module, "_clone_cache_value", counted)
    return calls


@_REQUIRES_COPY_ON_HIT
def test_attention_cache_copy_on_hit_false_skips_the_per_hit_copy(monkeypatch):
    """Dropping the read-path copy halves the copies in a 4-miss/4-hit window."""
    def run(copy_on_hit):
        clones = _clone_with_counter(monkeypatch)
        agent = CacheAgent(CacheConfig(method="attention_cache", blocks_count=2, steps_count=4,
                                       step_interval=2, copy_on_hit=copy_on_hit))
        produced = []
        for _ in range(8):
            agent.apply(lambda: produced.append(1) or torch.tensor([1.0]))
        return len(clones), len(produced)

    copied, copied_producers = run(True)
    shared, shared_producers = run(False)

    assert (copied, copied_producers) == (8, 4)
    assert (shared, shared_producers) == (4, 4)


@_REQUIRES_COPY_ON_HIT
def test_attention_cache_copy_on_hit_false_matches_copied_values():
    """Opting out of the copy changes ownership, not the values a read-only caller sees."""
    def read_all(copy_on_hit):
        agent = CacheAgent(CacheConfig(method="attention_cache", blocks_count=1, steps_count=6,
                                       step_interval=3, copy_on_hit=copy_on_hit))
        produced = []
        values = []
        for _ in range(6):
            tensor = agent.apply(lambda: produced.append(1) or torch.tensor([float(len(produced))]))
            values.append(tensor.item())
        return values, len(produced)

    copied_values, copied_producers = read_all(True)
    shared_values, shared_producers = read_all(False)

    assert copied_values == shared_values
    assert copied_producers == shared_producers == 2


@_REQUIRES_CACHE_KEY
@_REQUIRES_COPY_ON_HIT
def test_attention_cache_copy_on_hit_false_hands_over_the_cached_storage():
    """Without the copy, mutating a hit result is visible to the next read of that block."""
    def hit_then_hit(copy_on_hit):
        agent = CacheAgent(CacheConfig(method="attention_cache", blocks_count=1, steps_count=6,
                                       step_interval=3, copy_on_hit=copy_on_hit))
        first_hit = agent.apply(lambda: torch.tensor([3.0]), cache_key="stable")    # step 0: miss
        second_hit = agent.apply(lambda: torch.tensor([99.0]), cache_key="stable")  # step 1: hit
        second_hit.add_(10)
        third_hit = agent.apply(lambda: torch.tensor([99.0]), cache_key="stable")   # step 2: hit
        assert first_hit.item() == 3.0
        return third_hit.item()

    assert hit_then_hit(True) == 3.0, "the default copy keeps the cached block pristine"
    assert hit_then_hit(False) == 13.0, "opting out shares storage, so the caller must not mutate"

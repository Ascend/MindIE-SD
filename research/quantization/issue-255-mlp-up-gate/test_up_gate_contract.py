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

import os
import statistics
import time

import pytest
import torch
from torch.nn import functional


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_concatenated_up_gate_preserves_channel_scales(dtype, with_bias):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    from mindiesd.quantization.layer import W8A8QuantLinear

    class Weights(dict):
        def get_tensor(self, key):
            return self[key]

    generator = torch.Generator().manual_seed(255)
    weights = Weights()
    scales = {
        "up": torch.linspace(0.001, 0.013, 64),
        "gate": torch.linspace(0.017, 0.035, 64).flip(0),
    }
    for name in ("up", "gate"):
        weights[f"{name}.weight"] = torch.randint(
            -16, 17, (64, 128), generator=generator, dtype=torch.int8
        )
        weights[f"{name}.weight_scale"] = scales[name]
        weights[f"{name}.bias"] = torch.randn(64, generator=generator).to(dtype)
    for suffix in ("weight", "weight_scale", "bias"):
        weights[f"both.{suffix}"] = torch.cat([weights[f"up.{suffix}"], weights[f"gate.{suffix}"]])
    layers = {
        name: W8A8QuantLinear(
            128, width, bias=with_bias, weights=weights, prefix=name, dtype=dtype, is_dynamic=True
        ).to("npu")
        for name, width in (("up", 64), ("gate", 64), ("both", 128))
    }
    x = torch.randn((2, 17, 128), generator=generator).to(device="npu", dtype=dtype)
    expected = layers["up"](x) * functional.silu(layers["gate"](x))
    up, gate = layers["both"](x).chunk(2, dim=-1)
    actual = up * functional.silu(gate)
    torch.npu.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_concatenated_up_gate_synchronized_benchmark():
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    from mindiesd.quantization.layer import W8A8QuantLinear

    class Weights(dict):
        def get_tensor(self, key):
            return self[key]

    generator = torch.Generator().manual_seed(255)
    weights = Weights()
    scales = {
        "up": torch.linspace(0.001, 0.013, 2048),
        "gate": torch.linspace(0.017, 0.035, 2048).flip(0),
    }
    for name in ("up", "gate"):
        weights[f"{name}.weight"] = torch.randint(
            -16, 17, (2048, 4096), generator=generator, dtype=torch.int8
        )
        weights[f"{name}.weight_scale"] = scales[name]
        weights[f"{name}.bias"] = torch.zeros(2048, dtype=torch.bfloat16)
    for suffix in ("weight", "weight_scale", "bias"):
        weights[f"both.{suffix}"] = torch.cat([weights[f"up.{suffix}"], weights[f"gate.{suffix}"]])
    up = W8A8QuantLinear(
        4096, 2048, weights=weights, prefix="up", dtype=torch.bfloat16, is_dynamic=True
    ).to("npu")
    gate = W8A8QuantLinear(
        4096, 2048, weights=weights, prefix="gate", dtype=torch.bfloat16, is_dynamic=True
    ).to("npu")
    both = W8A8QuantLinear(
        4096, 4096, weights=weights, prefix="both", dtype=torch.bfloat16, is_dynamic=True
    ).to("npu")
    x = torch.randn((1, 256, 4096), generator=generator, dtype=torch.bfloat16).to("npu")
    for _ in range(10):
        up_out, gate_out = up(x), gate(x)
        _ = up_out * functional.silu(gate_out)
        combined = both(x)
        up_out, gate_out = combined.chunk(2, dim=-1)
        _ = up_out * functional.silu(gate_out)
    torch.npu.synchronize()
    split_samples, combined_samples = [], []
    for _ in range(20):
        start = time.perf_counter_ns()
        _ = up(x) * functional.silu(gate(x))
        torch.npu.synchronize()
        split_samples.append((time.perf_counter_ns() - start) / 1000)
        start = time.perf_counter_ns()
        combined = both(x)
        up_out, gate_out = combined.chunk(2, dim=-1)
        _ = up_out * functional.silu(gate_out)
        torch.npu.synchronize()
        combined_samples.append((time.perf_counter_ns() - start) / 1000)
    report = {
        "split_median_us": statistics.median(split_samples),
        "combined_median_us": statistics.median(combined_samples),
        "samples": len(split_samples),
    }
    print(report)
    assert min(split_samples) > 0 and min(combined_samples) > 0

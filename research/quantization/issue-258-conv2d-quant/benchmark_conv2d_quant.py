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

"""Measure the research Conv2D QuantConvolution adapter on an NPU."""

import argparse
import statistics
import time

import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conv2d_quant_probe import ConvSpec, quant_conv2d
import torch.nn.functional as F
import torch_npu


def _positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {parsed}")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=_positive_int, default=10)
    parser.add_argument("--height", type=_positive_int, default=64)
    parser.add_argument("--width", type=_positive_int, default=64)
    parser.add_argument("--channels", type=_positive_int, default=16)
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("NPU is required")
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(258)
    x = torch.randint(
        -8, 9, (1, args.channels, args.height, args.width), dtype=torch.int8, generator=generator
    ).npu()
    weight = torch.randint(-8, 9, (args.channels, args.channels, 3, 3), dtype=torch.int8, generator=generator).npu()
    # QuantConv2D's 910B kernel requires integer scale metadata.
    scale = torch.linspace(0.0005, 0.003, args.channels).npu()
    native_scale = torch_npu.npu_trans_quant_param(scale.float())
    spec = ConvSpec()
    def baseline():
        xf = x.float()
        wf = weight.float()
        raw = F.conv2d(xf, wf, bias=None, stride=spec.stride, padding=spec.padding)
        return (raw * scale.view(1, -1, 1, 1)).half()
    def adapter():
        return quant_conv2d([x, weight, None, scale], spec, torch.float16)
    def native():
        return torch_npu.npu_quant_conv2d(x, weight, native_scale, [1, 1], [1, 1], [1, 1], 1, 0, "rint", torch.float16)
    for _ in range(3):
        baseline(); adapter(); native()
    torch.npu.synchronize()
    base_samples, fused_samples, native_samples = [], [], []
    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        base = baseline()
        torch.npu.synchronize()
        base_samples.append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        fused = adapter()
        torch.npu.synchronize()
        fused_samples.append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        direct = native()
        torch.npu.synchronize()
        native_samples.append((time.perf_counter_ns() - start) / 1e6)
    adapter_error = (base.float() - fused.float()).abs().max().item()
    native_error = (base.float() - direct.float()).abs().max().item()
    base_median_ms = statistics.median(base_samples)
    adapter_median_ms = statistics.median(fused_samples)
    native_median_ms = statistics.median(native_samples)
    print({
        "shape": list(x.shape),
        "repeats": args.repeats,
        "baseline_median_ms": base_median_ms,
        "adapter_median_ms": adapter_median_ms,
        "native_median_ms": native_median_ms,
        "native_speedup_percent": (1 - native_median_ms / base_median_ms) * 100,
        "speedup_percent": (1 - adapter_median_ms / base_median_ms) * 100,
        "adapter_max_abs_error": adapter_error,
        "native_max_abs_error": native_error,
        "baseline_samples_ms": base_samples,
        "adapter_samples_ms": fused_samples,
        "native_samples_ms": native_samples,
    })


if __name__ == "__main__":
    main()

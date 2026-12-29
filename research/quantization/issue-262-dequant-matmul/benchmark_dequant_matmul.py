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

"""Matched W8A16 eager latency; run from the repository root in a TorchNPU environment."""

import json
import statistics
import time

import torch
import torch_npu


def measure(function):
    torch.npu.synchronize()
    start = time.perf_counter()
    output = function()
    torch.npu.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    del output
    return elapsed


@torch.inference_mode()
def benchmark(shape, dtype):
    rows, inner, columns = shape
    generator = torch.Generator().manual_seed(262)
    x = (torch.randn(rows, inner, generator=generator) / 8).to(device="npu", dtype=dtype)
    weight = torch.randint(-64, 64, (columns, inner), generator=generator, dtype=torch.int8)
    weight = weight.npu().T
    scale = torch.linspace(0.002, 0.02, columns).to(device="npu", dtype=dtype)
    dequantized = weight.to(dtype) * scale
    functions = {
        "explicit": lambda: x @ (weight.to(dtype) * scale),
        "predequantized": lambda: x @ dequantized,
        "fused": lambda: torch_npu.npu_weight_quant_batchmatmul(x, weight, scale),
    }
    reference = functions["explicit"]()
    actual = functions["fused"]()
    tolerance = 0.004 if dtype == torch.float16 else 0.03
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)
    max_error = (actual.float() - reference.float()).abs().max().item()
    for _ in range(5):
        for function in functions.values():
            measure(function)
    samples = {name: [] for name in functions}
    for iteration in range(20):
        order = list(functions) if iteration % 2 == 0 else list(reversed(functions))
        for name in order:
            samples[name].append(measure(functions[name]))
    return {
        "shape_mkn": shape,
        "dtype": str(dtype),
        "max_abs_error": max_error,
        "predequantized_weight_bytes": dequantized.numel() * dequantized.element_size(),
        "quantized_weight_bytes": weight.numel() * weight.element_size(),
        "latency_ms": {
            name: {
                "median": statistics.median(values),
                "last_five_mean": statistics.mean(values[-5:]),
                "samples": values,
            }
            for name, values in samples.items()
        },
    }


if __name__ == "__main__":
    if not torch.npu.is_available():
        raise RuntimeError("A real Ascend NPU is required")
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "device": torch.npu.get_device_name(0),
                "seed": 262,
            }
        )
    )
    for case_shape in [(16, 512, 512), (128, 2048, 2048), (1024, 2048, 2048)]:
        for case_dtype in [torch.float16, torch.bfloat16]:
            print(json.dumps(benchmark(case_shape, case_dtype)), flush=True)

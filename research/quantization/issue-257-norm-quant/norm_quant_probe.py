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

"""Issue 257: RMSNorm+Quant fusion correctness and warm-cache timing."""

import argparse
import json
import math
import statistics
import time

import torch
from torch.nn import functional


def _sanitize_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    return value


def make_inputs(shape, dtype, case):
    generator = torch.Generator().manual_seed(257)
    x = torch.randn(shape, generator=generator)
    if case == "zero":
        x.zero_()
    elif case == "small":
        x *= 1e-4
    elif case == "large":
        x *= 1000
    elif case == "low_variance":
        x = 1 + x * 0.01
    elif case == "outlier":
        x[..., 0] = 100
    gamma = torch.linspace(0.5, 1.5, shape[-1])
    beta = torch.linspace(-0.1, 0.1, shape[-1])
    return x.to(dtype), gamma.to(dtype), beta.to(dtype)


def norm_reference(inputs, kind, epsilon):
    x, gamma, beta = (value.double() for value in inputs)
    if kind == "layer":
        x = x - x.mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + epsilon) * gamma + beta


def unfused_norm(inputs, kind, epsilon):
    import torch_npu

    x, gamma, beta = inputs
    if kind == "rms":
        return torch_npu.npu_rms_norm(x, gamma, epsilon=epsilon)[0] + beta
    return functional.layer_norm(x, (x.shape[-1],), gamma, beta, epsilon)


def measure_case(shape, dtype, case, kind, epsilon):
    import torch_npu

    cpu_inputs = make_inputs(shape, dtype, case)
    inputs = tuple(value.to("npu") for value in cpu_inputs)
    gold = norm_reference(cpu_inputs, kind, epsilon)
    norm = unfused_norm(inputs, kind, epsilon)
    quantized, token_scale = torch_npu.npu_dynamic_quant(norm)
    torch.npu.synchronize()
    norm_cpu = norm.cpu().double()
    dequant = quantized.cpu().double() * token_scale.cpu().double().unsqueeze(-1)
    result = {
        "kind": kind,
        "dtype": str(dtype),
        "shape": list(shape),
        "case": case,
        "epsilon": epsilon,
        "norm_max_abs": (norm_cpu - gold).abs().max().item(),
        "dynamic_dequant_max_abs": (dequant - gold).abs().max().item(),
        "finite": bool(torch.isfinite(norm_cpu).all() and torch.isfinite(dequant).all()),
    }
    # Static RMS fusion has a scalar divisor, unlike dynamic per-token quantization.
    if kind == "rms":
        scale = torch.tensor([0.0625], dtype=dtype, device="npu")
        offset = torch.tensor([3], dtype=torch.int8, device="npu")
        fused = torch_npu.npu_rms_norm_quant(*inputs, scale, offset, epsilon)
        torch.npu.synchronize()
        fused_cpu = fused.cpu().double()
        golden_codes = (gold / scale.item() + offset.item()).round().clamp(-128, 127)
        sequential_codes = (norm_cpu / scale.item() + offset.item()).round().clamp(-128, 127)
        unbounded_codes = (gold / scale.item() + offset.item()).round()
        result.update(
            fused_shape_ok=list(fused.shape) == list(shape),
            fused_dtype_ok=fused.dtype == torch.int8,
            fused_gold_max_codes=(fused_cpu - golden_codes).abs().max().item(),
            fused_sequential_max_codes=(fused_cpu - sequential_codes).abs().max().item(),
            fused_sequential_mismatch=(fused_cpu != sequential_codes).double().mean().item(),
            clipped_fraction=((unbounded_codes < -128) | (unbounded_codes > 127)).double().mean().item(),
        )
    return result


def measure_latency(function, repeats):
    samples = []
    for _ in range(10):
        function()
    torch.npu.synchronize()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
    return {
        "median_us": statistics.median(samples),
        "min_us": min(samples),
        "samples": len(samples),
    }


def benchmark(shape, dtype, repeats):
    import torch_npu

    inputs = tuple(value.to("npu") for value in make_inputs(shape, dtype, "normal"))
    scale = torch.tensor([0.0625], dtype=dtype, device="npu")
    offset = torch.tensor([3], dtype=torch.int8, device="npu")
    # Match the dtype choices in W8A8QuantLinear's static quantization path.
    quant_scale = scale.expand(shape[-1]).contiguous()
    quant_offset = offset.expand(shape[-1]).contiguous()
    if dtype == torch.float16:
        quant_scale = quant_scale.float()
    else:
        quant_offset = quant_offset.to(dtype)

    def unfused():
        norm = unfused_norm(inputs, "rms", 1e-6)
        return torch_npu.npu_quantize(norm, quant_scale, quant_offset, torch.qint8, axis=-1)

    def fused():
        return torch_npu.npu_rms_norm_quant(*inputs, scale, offset, 1e-6)

    before, after = unfused(), fused()
    torch.npu.synchronize()
    difference = (before.cpu().int() - after.cpu().int()).abs().max().item()
    return {
        "benchmark": "warm-cache synchronized host latency (includes dispatch)",
        "shape": list(shape),
        "dtype": str(dtype),
        "max_code_difference": difference,
        "unfused": measure_latency(unfused, repeats),
        "fused": measure_latency(fused, repeats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    import torch_npu

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        raise RuntimeError("A real NPU is required")
    print(json.dumps({"torch": torch.__version__, "torch_npu": torch_npu.__version__}, allow_nan=False))
    for dtype in (torch.float16, torch.bfloat16):
        if args.benchmark:
            for shape in ((128, 128), (1024, 3072), (1024, 5120)):
                print(json.dumps(_sanitize_json(benchmark(shape, dtype, args.repeats)), allow_nan=False), flush=True)
        else:
            for kind in ("rms", "layer"):
                for case in ("normal", "zero", "small", "large", "low_variance", "outlier"):
                    for epsilon in (1e-6, 1e-5):
                        print(
                            json.dumps(_sanitize_json(measure_case((2, 17, 128), dtype, case, kind, epsilon)), allow_nan=False),
                            flush=True,
                        )


if __name__ == "__main__":
    main()

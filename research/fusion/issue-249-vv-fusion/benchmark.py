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

"""Reproducible residual-gate accuracy and same-window NPU microbenchmark."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from residual_gate import fused_residual_gate as same_dtype_fused
from residual_gate import reference_residual_gate as same_dtype_reference

SHAPES = ((1, 31, 64), (1, 1024, 1536), (1, 4096, 5120), (2, 257, 1024))
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _fingerprint(tensor: torch.Tensor) -> dict:
    data = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _accuracy(inputs: tuple, functions: tuple) -> dict:
    reference_residual_gate, fused_residual_gate = functions
    baseline = reference_residual_gate(*inputs)
    repeat = reference_residual_gate(*inputs)
    fused = fused_residual_gate(*inputs)
    fused_repeat = fused_residual_gate(*inputs)
    delta = fused.float() - baseline.float()
    reference_norm = baseline.float().norm().clamp_min(1e-30)
    return {
        "baseline_repeat_bitwise": torch.equal(baseline, repeat),
        "fused_repeat_bitwise": torch.equal(fused, fused_repeat),
        "baseline_fused_bitwise": torch.equal(baseline, fused),
        "changed_elements": int((baseline != fused).sum().item()),
        "max_abs_error": float(delta.abs().max().item()),
        "relative_l2_error": float((delta.norm() / reference_norm).item()),
        "baseline": _fingerprint(baseline),
        "fused": _fingerprint(fused),
        "precision_level": "L1" if torch.equal(baseline, fused) else "L2-candidate-not-model-approved",
    }


def _measure(function, inputs: tuple, iterations: int) -> dict:
    device_times, wall_times = [], []
    for _ in range(iterations):
        torch.npu.synchronize()
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        function(*inputs)
        end.record()
        torch.npu.synchronize()
        wall_times.append((time.perf_counter() - start) * 1e6)
        device_times.append(begin.elapsed_time(end) * 1000)
    return {"device_us": statistics.median(device_times), "wall_us": statistics.median(wall_times)}


def _benchmark(inputs: tuple, warmup: int, iterations: int, rounds: int, functions: tuple) -> list:
    reference_residual_gate, fused_residual_gate = functions
    for _ in range(warmup):
        reference_residual_gate(*inputs)
        fused_residual_gate(*inputs)
    torch.npu.synchronize()
    measurements = []
    for round_index in range(rounds):
        order = ("baseline", "fused", "fused", "baseline")
        if round_index % 2:
            order = ("fused", "baseline", "baseline", "fused")
        row = {"round": round_index, "order": list(order), "arms": []}
        for arm in order:
            function = reference_residual_gate if arm == "baseline" else fused_residual_gate
            row["arms"].append({"arm": arm, **_measure(function, inputs, iterations)})
        measurements.append(row)
    return measurements


def _profile(inputs: tuple, output: Path, arm: str, functions: tuple) -> None:
    reference_residual_gate, fused_residual_gate = functions
    import torch_npu

    function = reference_residual_gate if arm == "baseline" else fused_residual_gate
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=True,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(output / arm)),
    ):
        for _ in range(5):
            function(*inputs)
        torch.npu.synchronize()


def _case(shape: tuple, dtype: torch.dtype, options, functions: tuple) -> dict:
    residual = torch.randn(shape, dtype=dtype, device="npu")
    branch = torch.randn_like(residual)
    gate_dtype = torch.float32 if options.contract == "wan-fp32" else dtype
    gate = torch.randn(shape[0], 1, shape[-1], dtype=gate_dtype, device="npu")
    inputs = (residual, branch, gate)
    row = {"shape": list(shape), "dtype": str(dtype), "accuracy": _accuracy(inputs, functions)}
    row["measurements"] = _benchmark(inputs, options.warmup, options.iterations, options.rounds, functions)
    if options.profile and shape == SHAPES[2] and dtype in (torch.bfloat16, torch.float32):
        _profile(inputs, options.output / "profiles" / str(dtype), "baseline", functions)
        _profile(inputs, options.output / "profiles" / str(dtype), "fused", functions)
    return row


def prepare_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--contract", choices=("same-dtype", "wan-fp32"), default="same-dtype")
    options = parser.parse_args()
    if options.warmup < 5 or options.iterations < 10 or options.rounds < 3:
        parser.error("minimum warmup=5, iterations=10, rounds=3")
    import torch_npu

    if not torch.npu.is_available():
        raise RuntimeError("NPU is required; CPU timing is not an NPU measurement")
    functions = (same_dtype_reference, same_dtype_fused)
    if options.contract == "wan-fp32":
        from residual_gate import reference_wan_residual_gate, wan_residual_gate

        functions = (reference_wan_residual_gate, wan_residual_gate)
    torch.manual_seed(249)
    torch.npu.manual_seed_all(249)
    prepare_output(options.output)
    report = {
        "state": "prototype-microbenchmark",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "device": torch.npu.get_device_name(0),
        },
        "cache_mode": "warm; cold-cache not measured",
        "measurement": "same-window ABBA; median per arm; device events and synchronized wall time",
        "model_validation": "not performed; no full-model quality or end-to-end performance claim",
        "options": {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()},
        "cases": [],
    }
    for shape in SHAPES:
        for dtype in DTYPES:
            case = _case(shape, dtype, options, functions)
            report["cases"].append(case)
            print(json.dumps(case), flush=True)
    with (options.output / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()

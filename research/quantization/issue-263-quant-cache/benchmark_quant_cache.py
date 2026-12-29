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

"""Cached-vs-uncached latency, peak memory and value fidelity for the quant cache.

Run from the repository root in a TorchNPU environment; see issue-263-quant-cache.md.

The unit of measurement is one inference *window* -- BLOCKS x STEPS logical block calls --
because that is what a diffusion loop actually executes. Every arm runs the same producer the
same number of logical times, and the arm order is rotated per sample so that no arm is
systematically measured first.

Protocol, following .agents/skills/compilation-dev/references/benchmark-guide.md:
  * WARMUPS windows are excluded from the report;
  * SAMPLES windows are measured, each synchronized on the NPU;
  * p50, median, min/max and the mean of the last five samples are reported. No p95 is
    reported: at SAMPLES=20 the p95 degenerates to the maximum, and an unreliable
    percentile is worse than none.
  * a difference below NOISE_THRESHOLD is noise and is not promoted as a speedup.

The first window in a fresh process is not comparable to the rest. Measured on 910B4 it costs
~100 ms against ~0.75 ms steady state. Attribution puts ~99 ms of that on the *producer* first
call -- CANN kernel initialisation, which the benchmark guide already covers with its warmup
rule -- and ~2 ms on the cache first touching its clone path at the working tensor shape.
Warmup is mandatory for that reason, not optional.
"""

import argparse
import inspect
import json
import math
import statistics
import time

import torch

BLOCKS = 2
STEPS = 4
INTERVAL = 2
WARMUPS = 5
SAMPLES = 20
SEED = 263
NOISE_THRESHOLD = 0.03
DEFAULT_SHAPES = [(512, 512), (1024, 1024), (2048, 2048)]
ARM_ORDER = (
    ("uncached", None),
    ("cached_copy", True),
    ("cached_share", False),
)
PR613_PROTOTYPE_HINT = (
    "This benchmark requires the PR !613 prototype "
    "(commit 914f20aa4e27b8a960a2f50256fe7f4f437329c4) that adds "
    "CacheConfig(copy_on_hit=...) and CacheAgent.apply(..., cache_key=...) "
    "to mindiesd/cache_agent/."
)


def _import_torch_npu():
    try:
        import torch_npu
    except ImportError as exc:
        raise RuntimeError(
            "torch_npu is required for NPU benchmarking; source CANN set_env.sh in a TorchNPU environment."
        ) from exc
    return torch_npu


def _validate_cache_agent_interface(cache_agent_cls, cache_config_cls):
    missing = []
    try:
        config_params = inspect.signature(cache_config_cls).parameters
    except (TypeError, ValueError):
        config_params = {}
    if "copy_on_hit" not in config_params:
        missing.append("CacheConfig(copy_on_hit=...)")

    try:
        apply_params = inspect.signature(cache_agent_cls.apply).parameters
    except (TypeError, ValueError):
        apply_params = {}
    if "cache_key" not in apply_params:
        missing.append("CacheAgent.apply(..., cache_key=...)")

    if missing:
        raise RuntimeError(
            f"Unsupported mindiesd.cache_agent interface: missing {', '.join(missing)}. "
            f"{PR613_PROTOTYPE_HINT}"
        )


def _import_cache_agent():
    try:
        from mindiesd.cache_agent import CacheAgent, CacheConfig
    except ImportError as exc:
        raise RuntimeError(
            f"mindiesd.cache_agent is required to run this benchmark. {PR613_PROTOTYPE_HINT}"
        ) from exc
    _validate_cache_agent_interface(CacheAgent, CacheConfig)
    return CacheAgent, CacheConfig


def validate_shape(shape):
    """Validate that shape is a positive 2D square matrix (N, N)."""
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"Expected positive 2D shape (rows, cols), got {shape}")
    if shape[0] != shape[1]:
        raise ValueError(
            f"Square shape (N, N) is required because left and right matrices share shape; got {shape}"
        )
    return shape


def build_producer(shape, device="npu"):
    """Dynamic INT8 quantization followed by a quantized matmul, as issue 262 measures it."""
    validate_shape(shape)
    torch_npu = _import_torch_npu()
    generator = torch.Generator().manual_seed(SEED)
    left = torch.randn(shape, generator=generator, dtype=torch.bfloat16).to(device)
    right = torch.randint(-8, 9, shape, generator=generator, dtype=torch.int8).to(device)
    weight_scale = torch.linspace(0.002, 0.02, shape[-1], device=device)
    calls = []

    def producer():
        calls.append(1)
        codes, scale = torch_npu.npu_dynamic_quant(left)
        return torch_npu.npu_quant_matmul(
            codes, right, weight_scale, pertoken_scale=scale, output_dtype=torch.bfloat16
        )

    return producer, calls


def uncached_window(producer):
    return [producer() for _ in range(BLOCKS * STEPS)]


def make_agent(copy_on_hit):
    cache_agent_cls, cache_config_cls = _import_cache_agent()
    return cache_agent_cls(
        cache_config_cls(
            method="attention_cache",
            blocks_count=BLOCKS,
            steps_count=STEPS,
            step_interval=INTERVAL,
            copy_on_hit=copy_on_hit,
        )
    )


def window(agent, producer, key="window"):
    return [agent.apply(producer, cache_key=key) for _ in range(BLOCKS * STEPS)]


def percentile(values, quantile):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(quantile * (len(ordered) - 1)))))
    return ordered[index]


def summarize(values):
    return {
        "p50_ms": percentile(values, 0.50),
        "median_ms": statistics.median(values),
        "mean_ms": statistics.mean(values),
        "last_five_mean_ms": statistics.mean(values[-5:]),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "samples_ms": values,
    }


def build_arm(producer, copy_on_hit):
    """Return a reusable runner; the warmup also keeps the first measured window honest."""
    if copy_on_hit is None:
        run = lambda: uncached_window(producer)
    else:
        agent = make_agent(copy_on_hit)
        run = lambda: window(agent, producer)
    for _ in range(WARMUPS):
        run()
    return run


def sample(runs, samples):
    """Rotate which arm runs first so no arm is always measured on a cold stream."""
    _import_torch_npu()
    values = {name: [] for name in runs}
    for index in range(samples):
        for offset in range(len(runs)):
            name = list(runs)[(index + offset) % len(runs)]
            torch.npu.synchronize()
            start = time.perf_counter()
            runs[name]()
            torch.npu.synchronize()
            values[name].append((time.perf_counter() - start) * 1000)
    return values


def peak_memory_mb(run):
    """Peak NPU allocation across one window."""
    _import_torch_npu()
    torch.npu.reset_peak_memory_stats()
    torch.npu.synchronize()
    outputs = run()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() / (1024 * 1024)
    del outputs
    return peak


def fidelity(reference, candidate):
    """Value fidelity of a cached window against the uncached window."""
    if not reference or len(reference) != len(candidate):
        raise ValueError("Expected nonempty windows of equal length")
    for expected, actual in zip(reference, candidate):
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            raise ValueError("Window output shape or dtype mismatch")
        if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
            raise ValueError("Window output contains non-finite values")
    reference_flat = torch.cat([value.float().reshape(-1) for value in reference])
    candidate_flat = torch.cat([value.float().reshape(-1) for value in candidate])
    error = (reference_flat - candidate_flat).abs().max().item()
    mse = (reference_flat - candidate_flat).pow(2).mean().item()
    if mse == 0.0:
        psnr = None
    else:
        ratio = 1.0 / mse
        psnr = None if not math.isfinite(ratio) else 10.0 * math.log10(ratio)
    return {"max_abs_error": error, "psnr_db": psnr, "psnr_infinite": psnr is None}


def measure_shape(shape):
    validate_shape(shape)
    producer, calls = build_producer(shape)
    runs = {name: build_arm(producer, copy_on_hit) for name, copy_on_hit in ARM_ORDER}

    raw = sample(runs, SAMPLES)

    results = {}
    for name, run in runs.items():
        calls.clear()
        run()
        record = summarize(raw[name])
        record["producer_calls_per_window"] = len(calls)
        record["peak_memory_mb"] = peak_memory_mb(run)
        results[name] = record

    # Build the full reference window only after peak NPU memory measurements finish.
    baseline = uncached_window(producer)
    for name, copy_on_hit in ARM_ORDER:
        if copy_on_hit is None:
            continue
        cached = window(make_agent(copy_on_hit), producer)
        results[name].update(fidelity(baseline, cached))
        del cached
    del baseline

    uncached_p50 = results["uncached"]["p50_ms"]
    for name, copy_on_hit in ARM_ORDER:
        if copy_on_hit is None:
            continue
        ratio = uncached_p50 / results[name]["p50_ms"]
        results[name]["speedup_vs_uncached"] = ratio
        results[name]["below_noise_threshold"] = abs(ratio - 1.0) < NOISE_THRESHOLD
    return results


def report(shape, results):
    print(f"\n=== shape {shape}  ({BLOCKS * STEPS} logical calls per window) ===")
    for name, _ in ARM_ORDER:
        arm = results[name]
        line = (
            f"  {name:13s} p50={arm['p50_ms']:8.1f} max={arm['maximum_ms']:8.1f} "
            f"last5={arm['last_five_mean_ms']:8.1f} ms  "
            f"producer_calls={arm['producer_calls_per_window']:2d}  "
            f"peak={arm['peak_memory_mb']:7.1f} MiB"
        )
        if "speedup_vs_uncached" in arm:
            verdict = "noise" if arm["below_noise_threshold"] else "signal"
            line += f"  speedup={arm['speedup_vs_uncached']:.2f}x ({verdict})"
        print(line)
    for name, copy_on_hit in ARM_ORDER:
        if copy_on_hit is None:
            continue
        arm = results[name]
        psnr_text = "inf" if arm["psnr_db"] is None else f"{arm['psnr_db']:.1f}"
        print(f"  {name:13s} vs uncached: max_abs_error={arm['max_abs_error']:.3e} psnr={psnr_text} dB")


def parse_shapes(value):
    chunks = [chunk.strip() for chunk in value.split(";") if chunk.strip()]
    if not chunks:
        raise ValueError("Expected at least one square shape, e.g. '512,512;2048,2048'")
    shapes = []
    for chunk in chunks:
        shape = tuple(int(part.strip()) for part in chunk.split(","))
        shapes.append(validate_shape(shape))
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        default=None,
        help="override the square shape list, e.g. '512,512;2048,2048'",
    )
    parser.add_argument("--json", default=None, help="write the raw results to this path")
    args = parser.parse_args()

    shapes = parse_shapes(args.shapes) if args.shapes else DEFAULT_SHAPES
    _import_torch_npu()
    if not torch.npu.is_available():
        raise RuntimeError("A real Ascend NPU is required")
    _import_cache_agent()

    print(
        f"device={torch.npu.get_device_name(0)}  warmups={WARMUPS} samples={SAMPLES} "
        f"noise_threshold={NOISE_THRESHOLD:.0%}"
    )

    collected = {}
    for shape in shapes:
        collected[str(shape)] = measure_shape(shape)
        report(shape, collected[str(shape)])

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(collected, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()

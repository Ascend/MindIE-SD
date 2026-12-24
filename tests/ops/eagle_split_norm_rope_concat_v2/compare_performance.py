# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare full QKV calls on the same NPU stream with identical, preloaded inputs."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median

from tests.ops.eagle_split_norm_rope_concat_v2.batch import bind_device
from tests.ops.eagle_split_norm_rope_concat_v2.cases import PERF


def comparison_cases():
    packed = [case for case in PERF if not case.interleaved and not case.index_groups]
    # Adjacent pairs never cross an even-width boundary, so V1 is valid for grouped Interleave.
    grouped = next(case for case in packed if case.grouped_half)
    return [*packed, replace(grouped, mode=0)]


def paired_timings(baseline, rounds, sample):
    paths = (baseline, "v2")
    results = {path: {"rounds_us": []} for path in paths}
    for index in range(rounds):
        for path in paths if index % 2 == 0 else reversed(paths):
            values = sample(path)
            if not values or any(not math.isfinite(x) or x <= 0 for x in values):
                raise ValueError(f"Invalid NPU Event duration for {path}: {values}")
            results[path]["rounds_us"].append(values)
    for result in results.values():
        result["median_us"] = median(median(values) for values in result["rounds_us"])
    return results


def benchmark(case, device, args):
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
        call,
        check_outputs,
        compare,
        exact,
        make_inputs,
        move,
        snapshot,
        unchanged,
    )

    print(case.label(), flush=True)
    inputs = move(make_inputs(case), device)
    original = snapshot(inputs)
    baseline = case.baseline
    expected = call(inputs, case, baseline)
    check_outputs(expected, case, inputs)
    unchanged(inputs, original)
    actual = call(inputs, case, "v2")
    check_outputs(actual, case, inputs)
    if baseline == "v1":
        exact(actual, expected, "V1 compatibility")
    else:
        compare(actual, expected, large=True, case=case)
    del actual, expected

    events = [
        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(args.iterations)
    ]
    for start, end in events:
        start.record()
        end.record()
    for path in (baseline, "v2"):
        for _ in range(args.warmup):
            call(inputs, case, path)
    torch.npu.synchronize()

    def sample(path):
        for start, end in events:
            start.record()
            outputs = call(inputs, case, path)
            end.record()
            del outputs
        torch.npu.synchronize()
        return [start.elapsed_time(end) * 1000 for start, end in events]

    results = paired_timings(baseline, args.rounds, sample)
    # Measure live allocation separately, including the three contiguous outputs.
    for path, result in results.items():
        torch.npu.reset_peak_memory_stats()
        before = torch.npu.memory_allocated()
        outputs = call(inputs, case, path)
        torch.npu.synchronize()
        result["peak_extra_bytes"] = torch.npu.max_memory_allocated() - before
        del outputs
        print(path, result["median_us"], "us", result["peak_extra_bytes"], "bytes", flush=True)
    unchanged(inputs, original)
    return {"case": case.spec(), "baseline": baseline, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device_id < 0 or min(args.warmup, args.iterations) < 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("Use a nonnegative device ID, positive warmup and iterations, and a positive even round count")
    if args.output.exists():
        parser.error("Choose a new output path")
    binding = bind_device(args.device_id)
    import mindiesd
    import torch

    device = f"npu:{binding['runtime_ordinal']}"
    with torch.inference_mode():
        cases = [benchmark(case, device, args) for case in comparison_cases()]
    report = dict(device=binding, warmup=args.warmup, rounds=args.rounds, iterations=args.iterations, cases=cases)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()

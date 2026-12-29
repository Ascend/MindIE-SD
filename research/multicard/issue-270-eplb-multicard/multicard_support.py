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

"""Pure-Python evidence checks for the real multi-card EPLB harness."""

import argparse
import json
import math
import statistics
import traceback
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def tensors_bitwise_equal(actual, expected):
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    actual_bytes = actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    expected_bytes = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(actual_bytes, expected_bytes))


def validate_layout(layouts, expert_num):
    require(len(layouts) > 1, "multi-rank layout required")
    owners = {}
    for rank, layout in enumerate(layouts):
        require(len(layout) == len(set(layout)), f"duplicate expert on rank {rank}")
        for slot, expert in enumerate(layout):
            require(0 <= expert < expert_num, f"expert ID out of range: {expert}")
            require(expert not in owners, f"replicated expert {expert} with redundant=0")
            owners[expert] = (rank, slot)
    require(set(owners) == set(range(expert_num)), "missing global experts")
    return owners


def timing_summary(before, enabled, after):
    for values in (before, enabled, after):
        require(len(values) >= 3, "at least three warm samples required")
        require(all(math.isfinite(value) and value > 0 for value in values), "invalid latency")
    control = (statistics.mean(before) + statistics.mean(after)) / 2
    noise = max(
        statistics.pstdev(before + after), abs(statistics.mean(before) - statistics.mean(after)) / 2
    )
    delta = statistics.mean(enabled) - control
    return {
        "off_before_mean_ms": statistics.mean(before),
        "on_mean_ms": statistics.mean(enabled),
        "off_after_mean_ms": statistics.mean(after),
        "control_mean_ms": control,
        "noise_floor_ms": noise,
        "on_minus_control_ms": delta,
        "speedup": control / statistics.mean(enabled),
        "verdict": "resolved" if abs(delta) > 3 * noise else "indistinguishable",
        "on_p95_ms": sorted(enabled)[min(len(enabled) - 1, math.ceil(len(enabled) * 0.95) - 1)],
    }


def validate_reports(reports, world_size, layer_count):
    require(len(reports) == world_size, "rank report count mismatch")
    require(
        sorted(report["rank"] for report in reports) == list(range(world_size)),
        "rank coverage mismatch",
    )
    require(all(report["status"] == "passed" for report in reports), "rank failure")
    for report in reports:
        config = report["configuration"]
        require(config.get("world_size") == world_size, "configuration world_size mismatch")
        require(config.get("rank") == report["rank"], "configuration rank mismatch")
        require(config.get("layers") == layer_count, "configuration layers mismatch")
    config_hashes = {report["configuration"]["configuration_hash"] for report in reports}
    require(len(config_hashes) == 1, "configuration hash differs across ranks")
    model_ids = {
        json.dumps(report["configuration"]["model_identity"], sort_keys=True) for report in reports
    }
    require(len(model_ids) == 1, "model identity differs across ranks")
    config = reports[0]["configuration"]
    expected_dispatch = 2 * layer_count * (config["warmup"] + config["repeats"])
    expected_layers = set(range(layer_count))
    for report in reports:
        require(len(report["phases"]) == 2, "two drift phases required")
        phase_ids = [phase.get("phase") for phase in report["phases"]]
        require(
            all(isinstance(pid, int) and not isinstance(pid, bool) for pid in phase_ids)
            and set(phase_ids) == {0, 1},
            "phase ID coverage mismatch",
        )
        for phase in report["phases"]:
            require(len(phase["layers"]) == layer_count, "layer coverage mismatch")
            layer_ids = [layer.get("layer") for layer in phase["layers"]]
            require(
                all(isinstance(lid, int) and not isinstance(lid, bool) for lid in layer_ids)
                and set(layer_ids) == expected_layers,
                "layer ID coverage mismatch",
            )
            for layer in phase["layers"]:
                require(layer["weight_identity"], "weight identity failed")
                require(layer["migration_changed"], "layout did not change")
                require(
                    isinstance(layer.get("on_off"), dict) and bool(layer["on_off"].get("passed")),
                    "ON/OFF equivalence failed",
                )
                require(
                    isinstance(layer.get("on_reference"), dict)
                    and bool(layer["on_reference"].get("passed")),
                    "reference equivalence failed",
                )
                require(
                    isinstance(layer.get("off_reference"), dict)
                    and bool(layer["off_reference"].get("passed")),
                    "OFF/reference equivalence failed",
                )
                require(
                    layer["dispatch_call_count"] == config["warmup"] + config["repeats"],
                    "real dispatcher call count mismatch",
                )
        require(report["counters"]["profile_received"] == 2 * layer_count, "profile count mismatch")
        require(report["counters"]["update_consumed"] == 2 * layer_count, "update count mismatch")
        require(
            report["counters"]["dispatch_calls"] == expected_dispatch, "dispatch counter mismatch"
        )
    return {"status": "passed", "world_size": world_size, "layer_count": layer_count}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def finalize_and_write_reports(
    report,
    gathered_reports,
    rank,
    world_size,
    layer_count,
    output_dir,
    write_fn=write_json,
    performance_scope="steady layout MoE forward; scheduler wait measured separately",
):
    output_dir = Path(output_dir)
    try:
        if rank == 0:
            summary = validate_reports(gathered_reports, world_size, layer_count)
            summary["rank_reports"] = gathered_reports
            summary["performance_scope"] = performance_scope
            write_fn(output_dir / "summary.json", summary)
        write_fn(output_dir / f"rank-{rank}.json", report)
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        write_json(output_dir / f"rank-{rank}.json", report)
        raise


def summarize_directory(input_dir, world_size, output, layers=None):
    input_dir = Path(input_dir)
    reports = []
    for rank in range(world_size):
        path = input_dir / f"rank-{rank}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        require(report.get("rank") == rank, f"rank file rank-{rank}.json rank mismatch")
        reports.append(report)
    layer_count = (
        layers if layers is not None else reports[0].get("configuration", {}).get("layers", 1)
    )
    summary = validate_reports(reports, world_size, layer_count)
    summary["rank_reports"] = reports
    write_json(output, summary)
    return summary


def selftest():
    owners = validate_layout([[0, 2], [1, 3]], 4)
    require(owners[2] == (0, 1), "owner oracle failed")
    for bad in ([[0, 0], [1, 2]], [[0], [1]], [[0, 1], [2, 4]]):
        try:
            validate_layout(bad, 4)
        except AssertionError:
            continue
        raise AssertionError("corrupt layout escaped the gate")
    result = timing_summary([10, 10, 10], [8, 8, 8], [10, 10, 10])
    require(result["speedup"] == 1.25, "timing formula failed")
    try:
        timing_summary([10, -1, 10], [8, 8, 8], [10, 10, 10])
    except AssertionError:
        return {"status": "passed", "negative_controls": 4}
    raise AssertionError("corrupt latency escaped the gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps(selftest()))
        return
    if args.input_dir is None or args.world_size is None or args.output is None:
        parser.error("--input-dir, --world-size and --output are required")
    summary = summarize_directory(args.input_dir, args.world_size, args.output, layers=args.layers)
    print(json.dumps({"status": summary["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()

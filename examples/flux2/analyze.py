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

"""Summarize exported Transformer kernels without treating profiling as e2e latency."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No data rows: {path}")
    return rows


def merged_duration(intervals):
    intervals = sorted(intervals)
    start, end = intervals[0]
    total = 0.0
    for left, right in intervals[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def aggregate(rows, field):
    groups = defaultdict(lambda: {"calls": 0, "duration_ms": 0.0})
    for row in rows:
        group = groups[row[field]]
        group["calls"] += 1
        group["duration_ms"] += float(row["Duration(us)"]) / 1000
    total = sum(item["duration_ms"] for item in groups.values())
    for item in groups.values():
        item["share_percent"] = (100 * item["duration_ms"] / total) if total > 0 else 0.0
    return dict(sorted(groups.items(), key=lambda item: item[1]["duration_ms"], reverse=True))


def summarize(directory):
    kernels = list(directory.glob("**/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
    if len(kernels) != 1:
        raise ValueError(f"Expected exactly one exported kernel table under {directory}")
    rows = load_rows(kernels[0])
    required = {"Type", "Name", "Accelerator Core", "Start Time(us)", "Duration(us)", "Stream ID"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing columns: {required - rows[0].keys()}")
    intervals = [
        (float(row["Start Time(us)"]), float(row["Start Time(us)"]) + float(row["Duration(us)"])) for row in rows
    ]
    total = sum(float(row["Duration(us)"]) for row in rows) / 1000
    span = (max(end for _, end in intervals) - min(start for start, _ in intervals)) / 1000
    union = merged_duration(intervals) / 1000
    steps = load_rows(kernels[0].with_name("step_trace_time.csv"))
    type_groups = aggregate(rows, "Type")
    pmu = {}
    for field in ("aic_mac_ratio", "aiv_vec_ratio", "aic_mte2_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio"):
        values = [
            (float(row[field]), float(row["Duration(us)"])) for row in rows if row.get(field) not in (None, "", "N/A")
        ]
        total_duration = sum(duration for _, duration in values)
        if not values or total_duration <= 0:
            pmu[field] = {"numeric_rows": len(values), "duration_weighted_ratio": None}
        else:
            pmu[field] = {
                "numeric_rows": len(values),
                "duration_weighted_ratio": sum(value * duration for value, duration in values) / total_duration,
            }
    op_summaries = list(kernels[0].parent.parent.glob("PROF_*/mindstudio_profiler_output/op_summary*.csv"))
    return {
        "csv": str(kernels[0]),
        "kernels": len(rows),
        "kernel_sum_ms": total,
        "busy_union_ms": union,
        "first_to_last_kernel_ms": span,
        "internal_gap_ms": span - union,
        "operator_types": type_groups,
        "kernel_names": aggregate(rows, "Name"),
        "accelerator_core_values": sorted({row["Accelerator Core"] for row in rows}),
        "type_values": sorted(type_groups),
        "stream_counts": dict(Counter(row["Stream ID"] for row in rows)),
        "step_trace": steps,
        "pmu": pmu,
        "op_summary_files": [str(path) for path in op_summaries],
        "caution": "kernel_sum is per-task duration; busy_union removes overlap; span excludes host boundaries; PMU means use numeric rows only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(
        args.output,
        {
            "scope": "one full Transformer forward per arm after warmup, not e2e",
            "eager": summarize(args.profile_dir / "eager"),
            "fusion": summarize(args.profile_dir / "fusion"),
        },
    )


if __name__ == "__main__":
    main()

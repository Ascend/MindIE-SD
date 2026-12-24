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

"""Validate evidence and summarize launch latency separately from kernel time."""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

EXPECTED_PROFILE_KEYS = (
    "torch.bfloat16/baseline",
    "torch.bfloat16/fused",
    "torch.float32/baseline",
    "torch.float32/fused",
)


def summarize_case(case: dict) -> dict:
    accuracy = case["accuracy"]
    if not accuracy["baseline_repeat_bitwise"] or not accuracy["fused_repeat_bitwise"]:
        raise AssertionError("nondeterministic output; evidence rejected")
    row = {
        "shape": case["shape"],
        "dtype": case["dtype"],
        "bitwise": accuracy["baseline_fused_bitwise"],
        "max_abs_error": accuracy["max_abs_error"],
        "relative_l2_error": accuracy["relative_l2_error"],
    }
    for arm in ("baseline", "fused"):
        samples = [item for run in case["measurements"] for item in run["arms"] if item["arm"] == arm]
        for metric in ("device_us", "wall_us"):
            row[arm + "_" + metric] = statistics.median(item[metric] for item in samples)
    row["launch_speedup"] = row["baseline_device_us"] / row["fused_device_us"]
    return row


def summarize_profiles(root: Path, required_keys: tuple[str, ...] | None = None) -> dict:
    profiles = {}
    for path in sorted((root / "profiles").rglob("kernel_details.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or not {"Name", "Duration(us)"}.issubset(rows[0]):
            raise AssertionError(f"invalid profiler CSV: {path}")
        key = "/".join(path.relative_to(root / "profiles").parts[:-3])
        if key in profiles:
            raise AssertionError(f"duplicate profiler arm: {key}")
        counts = Counter(row["Name"] for row in rows)
        kernel_us = sum(float(row["Duration(us)"]) for row in rows) / 5
        expected = "aclnnAddcmul" if "fused" in key else "aclnnMul"
        if sum(count for name, count in counts.items() if expected in name) != 5:
            raise AssertionError(f"expected five calls of {expected}: {counts}")
        if "fused" not in key and sum(count for name, count in counts.items() if "aclnnAdd_" in name) != 5:
            raise AssertionError(f"expected five Add calls: {counts}")
        profiles[key] = {"kernel_us_per_call": kernel_us, "counts": dict(counts), "csv": str(path)}
    if not profiles:
        if required_keys:
            raise AssertionError(
                f"no profiler evidence found; missing required profiler configs: {', '.join(required_keys)}"
            )
        raise AssertionError("no profiler evidence found")
    if required_keys is not None:
        missing = [key for key in required_keys if key not in profiles]
        if missing:
            raise AssertionError(f"missing required profiler configs: {', '.join(missing)}")
    return profiles


def write_report(summary: dict, output: Path) -> None:
    lines = [
        "# VV 残差门控原型评估",
        "",
        "[探索] 以下均为同机算子微基准，未完成全模型集成或质量验收。",
        "Event 时间包含主机下发造成的设备等待。Profiler 时间只累计设备 kernel。",
        "两种时间分别报告。输出字节数和 SHA256 在原始 results.json 中。",
        "",
        "## 逐形状精度与 Event",
        "",
        "| 形状 | dtype | 逐位一致 | max abs | 原链 Event us | 原型 Event us | Event 加速比 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary["cases"]:
        lines.append(
            f"| {row['shape']} | {row['dtype']} | {row['bitwise']} | {row['max_abs_error']:.6g} | "
            f"{row['baseline_device_us']:.3f} | {row['fused_device_us']:.3f} | {row['launch_speedup']:.3f} |"
        )
    lines.extend(
        ["", "## 独立 Profiler", "", "| 配置 | kernel 总时间 us/次 | kernel 计数（5 次调用） |", "| --- | --- | --- |"]
    )
    for key, row in summary["profiles"].items():
        counts = "; ".join(f"{name}: {count}" for name, count in row["counts"].items())
        lines.append(f"| {key} | {row['kernel_us_per_call']:.3f} | {counts} |")
    lines.extend(
        [
            "",
            "## 范围与限制",
            "",
            "- 精度结论只覆盖原始 results.json 的输入与本机版本。",
            "- 低精度同 dtype 的原型存在中间舍入变化，应查看 precision_level。",
            "- Wan 契约保持 FP32 计算和输出 cast，和同 dtype 探针分别评估。",
            "- warm-cache；cold-cache、完整模型、训练和编译图融合均未验证。",
            "- kernel 变少和 Event 变快分别代表不同现象。设备 kernel 总时间较慢时记录退化。",
            "- 新算子未接入默认产品路径。运行显式示例启用原型。",
        ]
    )
    with (output / "report.md").open("w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def summarize_results(results_dir: Path) -> dict:
    with (results_dir / "results.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    profile_enabled = bool(report.get("options", {}).get("profile", True))
    profiles = (
        summarize_profiles(results_dir, required_keys=EXPECTED_PROFILE_KEYS)
        if profile_enabled
        else {}
    )
    summary = {
        "state": "exploration",
        "options": report["options"],
        "environment": report["environment"],
        "cases": [summarize_case(case) for case in report["cases"]],
        "profiles": profiles,
    }
    with (results_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    write_report(summary, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    options = parser.parse_args()
    summary = summarize_results(options.results)
    print(json.dumps(summary["profiles"], indent=2))


if __name__ == "__main__":
    main()

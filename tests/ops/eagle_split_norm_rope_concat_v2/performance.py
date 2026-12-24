# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Collect V2 Task Duration with one independent msprof op process per preset and round."""

import csv
import json
import math
from pathlib import Path
import re
import sys
from uuid import uuid4

from tests.ops.eagle_split_norm_rope_concat_v2.batch import atomic, encode, table
from tests.ops.eagle_split_norm_rope_concat_v2.cases import flags, OP
from tests.ops.eagle_split_norm_rope_concat_v2.runtime import entry, execute, paths, protocol

KERNEL = "EagleSplitNormRopeConcatV2"
TRITON_KERNEL = "_indexed_split_qkv_norm_rope_kernel"
PROFILE = Path(__file__).resolve().with_name(f"profile_{OP}_prod.py")


def duration(info, log):
    values = re.findall(r"Task\s+Duration\s*\(us\)\s*:\s*([^\r\n]*)", info)
    if len(values) != 1 or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", values[0].strip()):
        raise ValueError(f"Ambiguous Task Duration(us) in {log}: {values}")
    value = float(values[0])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid Task Duration(us) in {log}")
    return value


def parse_key(raw, expected, source):
    text = (raw or "").strip().lower()
    if text in ("", "-", "--", "n/a", "na", "none", "null", "unknown"):
        return None
    if not re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", text):
        raise ValueError(f"Malformed kernel metadata in {source}")
    value = int(text, 16 if text.startswith("0x") else 10)
    if value != expected:
        raise ValueError(f"Captured kernel does not match the selected configuration in {source}")
    return value


def kernel_info(log, expected, kernel=KERNEL):
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8"))
    if text.count("Operator Basic Information") != 1:
        raise ValueError(f"Expected one Operator Basic Information section in {log}")
    basic = text.split("Operator Basic Information", 1)[1]
    task = duration(basic, log)
    names = re.findall(r"(?im)^[ \t]*Op Name[ \t]*:[ \t]*([^\r\n]+)", basic)
    keys = re.findall(r"(?im)^[ \t]*Tiling[ _]*Key[ \t]*:[ \t]*([^\r\n]*)", basic)
    csvs = list(log.parent.rglob("OpBasicInfo.csv"))
    if len(csvs) > 1:
        raise ValueError(f"Multiple OpBasicInfo.csv files for a single launch in {log.parent}")
    if csvs:
        with csvs[0].open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        if len(rows) != 1 or not (rows[0].get("Op Name") or "").strip():
            raise ValueError(f"Expected a single named kernel in {csvs[0]}")
        names.append(rows[0]["Op Name"])
        keys.append(rows[0].get("Tiling Key"))

    # CANN 9.2.1 reports <kernel>_<binary hash>_<tiling key> without a separate key column.
    names = {name.strip() for name in names}
    if len(names) > 1:
        raise ValueError(f"Conflicting kernel names in {log.parent}")
    name = next(iter(names), "")
    if name != kernel and not name.startswith(kernel + "_"):
        raise ValueError(f"Expected {kernel} in {log.parent}, found a different kernel")
    if kernel == TRITON_KERNEL:
        return dict(status="PASS", files=[log, *csvs], op_name=kernel, task_us=task, duration_us=task)
    match = re.fullmatch(rf"{KERNEL}_[0-9a-fA-F]{{32}}_([^_]+)", name)
    if match:
        keys.append(match[1])
    observed = {parse_key(raw, expected, log.parent) for raw in keys} - {None}
    markers = r"EAGLE950_(?:TILE|HOST_ROUTE) [^\r\n]+"
    return dict(
        status="PASS" if observed else "UNVERIFIED",
        files=[log, *csvs],
        op_name=kernel,
        task_us=task,
        duration_us=task,
        host_route=sorted(set(re.findall(markers, text))),
    )


def capture(batch, case, device, plan, key, path):
    kernel = TRITON_KERNEL if path == "triton" else KERNEL
    folder = batch.path / key / uuid4().hex[:10]
    folder.mkdir(parents=True, exist_ok=False)
    log = folder / "msprof.log"
    command = [
        "msprof",
        "op",
        "--kernel-name=" + kernel,
        f"--warm-up={plan['warmup']}",
        "--launch-count=1",
        "--kill=off",
        "--output=" + str(folder),
        sys.executable,
        "-u",
        str(PROFILE),
        "--device-id",
        str(device["device"]),
        *flags(case, profile=True).split(),
        "--msprof-mode",
    ]
    if path == "triton":
        command.extend(("--path", path, "--triton-file", plan["triton_file"]))
    execute(batch, [(command, log, device)])
    info = kernel_info(log, case.expected_key, kernel)
    if info["status"] == "UNVERIFIED":
        raise ValueError(f"Cannot verify the selected kernel for {case.label()} in {log}")
    batch.commit(key, device, data=str(folder), **info)


def run(batch, cases, plan, assignment):
    device = assignment[0][0]
    for i, case in cases.items():
        for r in range(1, plan["runs"] + 1):
            for path in paths(i, plan):
                key = f"{i}-{path}-{r}"
                if key not in batch.records:
                    batch.log(f"capture {path} {r}/{plan['runs']} device={device['device']} {case.label()}")
                    capture(batch, case, device, plan, key, path)


def measurement(case, minimum, path):
    """One row per input configuration. Keep per-round diagnostics in the text and JSON reports."""

    def shape(dims):
        return json.dumps(dims, separators=(",", ":")) if dims else ""

    layout = ("BHS3D" if case.batch else "SH3D") if case.interleaved else ("BSND" if case.batch else "SND")
    packed = path == "triton"
    selectors = case.selectors()
    outputs = case.outputs
    output_layout = selectors["output_layout"].upper()
    return {
        "input_layout": "SD" if packed else layout,
        "QKV shape": shape((case.seq, 9216) if packed else case.shape),
        "QKV dtype": case.dtype.upper(),
        "split_sizes": "" if case.interleaved else shape(case.heads),
        "Q/K weight shape": shape((case.dim * case.index_groups,) if packed else case.weight_shape),
        "Q/K weight dtype": "FP32" if case.index_groups else case.dtype.upper(),
        "cos/sin shape": shape((case.seq, 96) if packed else case.cache),
        "cos/sin dtype": selectors["cache_dtype"].upper(),
        "norm_type": case.norm,
        "epsilon": case.eps,
        "rope_mode": case.mode,
        "rotary_dim": shape(case.sections),
        "norm_out_fp32": case.fp32,
        "rope_fused": case.rope_fused,
        "norm_bf16_gain": case.norm_bf16_gain,
        "k_cache_mode": case.k_cache_mode,
        "token_indices": f"INT{case.token_bits} [{case.seq}]" if case.index_groups else "",
        "weight_indices": f"INT{case.weight_bits} [{case.seq}]" if case.index_groups else "",
        "index_counts": shape(case.index_counts),
        "validate_indices": False if case.index_groups else "",
        "output_bnsd": case.bnsd,
        "output_layout": output_layout,
        "Q shape": shape(outputs[0]),
        "K shape": shape(outputs[1]),
        "V shape": shape(outputs[2]),
        "k_cache layout": output_layout if case.k_cache_mode else "",
        "k_cache shape": shape(outputs[3]) if case.k_cache_mode else "",
        "Task Duration(us)": minimum,
    }


def summary(batch, cases, plan, complete):
    rows = [("Scenario", "Test", "Metric", "Duration(us)", "DataDir")]
    best = [("Scenario", "Completed", "Min(us)", "Round", "Max(us)", "Spread(%)")]
    results = []
    csv_rows = []
    notes = [f"{protocol(plan)} rounds per scenario={plan['runs']}"]
    for i, case in cases.items():
        for path in paths(i, plan):
            label = f"{path} {case.label()}"
            samples = []
            for r in range(1, plan["runs"] + 1):
                record = batch.records.get(f"{i}-{path}-{r}")
                if record:
                    value = record["task_us"]
                    rows.append((label, r, "Task Duration", value, record["data"]))
                    samples.append((value, r, record["data"]))
            count = f"{len(samples)}/{plan['runs']}"
            low, index, data = min(samples) if samples else (None, None, None)
            high = max(samples)[0] if samples else None
            spread = (high - low) / low * 100 if len(samples) > 1 else None
            best.append(
                (
                    label,
                    count,
                    low or "PARTIAL",
                    index or "-",
                    high or "-",
                    f"{spread:.2f}" if spread is not None else "n/a",
                )
            )
            results.append(
                dict(
                    scenario=label,
                    case=i,
                    path=path,
                    completed=count,
                    min_us=low,
                    round=index,
                    data_dir=data,
                    max_us=high,
                    spread_percent=spread,
                )
            )
            row = measurement(case, low, path)
            if not complete:
                row.update(Status="PASS" if len(samples) == plan["runs"] else "PARTIAL", Completed=count)
            csv_rows.append(row)
            if spread is not None and spread > 10:
                notes.append(
                    f"WARNING {label} spread >10%. Consider increasing --warmup and repeating all rounds "
                    "on this device with a fresh batch. Check Current Freq if available."
                )
    notes.append(
        "Minimum Task Duration is the best time observed under these conditions. Spread needs at least two samples."
    )
    packet = dict(complete=complete, runs=plan["runs"], warmup=plan["warmup"], results=results)
    atomic(batch.path / "final_summary.json", lambda stream: stream.write(encode(packet)))
    batch.csv_report(csv_rows)
    batch.report(rows, complete, after="\n" + table(best) + "\n" + "\n".join(notes))


if __name__ == "__main__":
    entry("perf", run, summary)

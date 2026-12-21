# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Collect one msprof op process per sample and summarize only verified samples."""

import re
import shutil
import sys

from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import duration, table
from tests.ops.la_preprocess.cases import case_id, flags
from tests.ops.la_preprocess.runner import device_identity, launch, run


def artifacts(folder):
    info = list(folder.rglob("OpBasicInfo*.csv"))
    if len(info) != 1:
        raise ValueError(f"expected exactly one OpBasicInfo CSV in {folder}")
    text = info[0].read_text(encoding="utf-8-sig")
    if not re.search(r"la_?preprocess", text, re.IGNORECASE):
        raise ValueError(f"missing LaPreprocess kernel in {info[0]}")
    raw = [p for p in folder.rglob("*") if p.is_file() and "dump" in p.relative_to(folder).parts and p.stat().st_size]
    if not raw:
        raise ValueError(f"missing profiler dump in {folder}")
    return [folder / "msprof.log", *info, *raw]


def execute(batch, cases, execution):
    cfg = batch.plan["options"]
    device = execution["devices"][0]
    profiler = shutil.which("msprof")
    if not profiler:
        raise RuntimeError("msprof not found; load the CANN environment")
    print(
        f"LaPreprocess path={cfg['path']} warm-up={cfg['warm_up']} runs={cfg['runs']} device={device} "
        f"scenarios={len(cases)} captures={len(batch.units)}",
        flush=True,
    )
    for case in cases:
        for i in range(1, cfg["runs"] + 1):
            unit = f"{case_id(case)}:run_{i:02d}"
            if unit in batch.records:
                continue
            if device_identity(device) != execution["identities"][str(device)]:
                raise RuntimeError("device identity changed during profiling")
            folder = batch.root / case_id(case) / f"run_{i:02d}"
            if folder.exists():
                folder = folder.with_name(f"run_{i:02d}_{batch.segment}")
            folder.mkdir(parents=True)
            command = [
                profiler,
                "op",
                f"--kernel-name={cfg['kernel_name']}",
                f"--warm-up={cfg['warm_up']}",
                "--launch-count=1",
                "--kill=off",
                f"--output={folder}",
                sys.executable,
                "-u",
                "-m",
                "tests.ops.la_preprocess.profile_la_preprocess_prod",
                "--device-id",
                str(device),
                *flags(case).split(),
            ]
            print(f"{case.name} round={i}/{cfg['runs']}", flush=True)
            launch(batch, {device: (command, folder / "msprof.log")})
            us = duration(folder / "msprof.log")
            batch.commit(unit, device, artifacts=artifacts(folder), duration=us, directory=str(folder), round=i)


def summary(batch, cases, reason):
    options = batch.plan["options"]
    rows = [("Scenario", "Test", "Metric", "Duration(us)", "DataDir")]
    minima = [("Scenario", "Samples", "Metric", "Min(us)", "Round", "Max(us)", "Spread")]
    warnings = []
    for case in cases:
        samples = []
        for i in range(1, options["runs"] + 1):
            row = batch.records.get(f"{case_id(case)}:run_{i:02d}")
            if row:
                samples.append((row["duration"], i))
                rows.append((case.name, i, "Task Duration", row["duration"], row["directory"]))
        count = f"{len(samples)}/{options['runs']}"
        if not samples:
            minima.append((case.name, count, "Task Duration", "-", "-", "-", "-"))
            continue
        best, index = min(samples)
        high = max(samples)[0]
        spread = (high - best) / best
        minima.append((case.name, count, "Task Duration", best, index, high, f"{spread:.2%}"))
        if spread > 0.1:
            warnings.append(f"{case.name}: spread exceeds 10%; consider more warm-ups and a full new run.")
    ok = reason == "finished" and len(batch.records) == len(batch.units)
    lines = [f"{'COMPLETE' if ok else 'PARTIAL'} path={options['path']} {reason}", *table(rows)]
    if not batch.records:
        lines.append("No completed results")
    lines.extend(table(minima))
    lines.append(f"Warm-up={options['warm_up']} per round. Minimum is the best observed time under these conditions.")
    text = "\n".join(lines + warnings) + "\n"
    for name in ("task_duration_summary.txt", "final_summary.txt"):
        (batch.root / name).write_text(text, encoding="utf-8")
    print(text, end="", flush=True)


if __name__ == "__main__":
    run("perf", execute, summary)

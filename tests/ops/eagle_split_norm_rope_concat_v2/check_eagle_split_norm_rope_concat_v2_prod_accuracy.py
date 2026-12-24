# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Parallel NPU accuracy and bitwise replay. The coordinator never imports torch."""

from contextlib import contextmanager
from functools import partial
import sys
import time

from tests.ops.eagle_split_norm_rope_concat_v2.batch import Recorder, atomic, bind_device, read
from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP, PACKAGE, PROD
from tests.ops.eagle_split_norm_rope_concat_v2.runtime import entry, execute, phases


@contextmanager
def stage(title):
    print(f"start {title}", flush=True)
    start = time.perf_counter()
    yield
    print(f"done {title} host_seconds={time.perf_counter() - start:.4f}", flush=True)


def accuracy(case, inputs, original):
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
        checked_repeat,
        compare,
        reference,
        unchanged,
    )

    with stage("DUT and repeat"):
        actual = checked_repeat(inputs, case, original)
        torch.npu.synchronize()
        unchanged(inputs, original)
    with stage("independent NPU golden"):
        expected = reference(inputs, case)
        torch.npu.synchronize()
    with stage("check " + "/".join(case.output_names)):
        metrics = compare(actual, expected, large=True, case=case)
        unchanged(inputs, original)
    return metrics


def baseline(batch, device, i, case, inputs, original, hashes):
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import call, check_outputs, move, snapshot, unchanged

    key = f"{i}-baseline"
    path = batch.path / f"baseline-{i}.pt"
    record = batch.path / "records" / (key + ".json")
    if record.exists():
        with stage("reload baseline"):
            previous = read(record)
            if previous["inputs"] != hashes:
                raise ValueError(f"Input fingerprints differ for {key}")
            outputs = move(torch.load(path, map_location="cpu", weights_only=True), inputs[0].device)
            check_outputs(outputs, case, inputs)
            return outputs
    with stage("create baseline"):
        outputs = call(inputs, case)
        torch.npu.synchronize()
        check_outputs(outputs, case, inputs)
        unchanged(inputs, original)
        for name, x in zip(case.output_names, outputs):
            if x is not None:
                assert torch.isfinite(x).all().item(), f"nonfinite {name} baseline"
        frozen = snapshot(outputs)
        saved = move(frozen, "cpu")
        atomic(path, lambda stream: torch.save(saved, stream))
        batch.commit(key, device, files=[path], inputs=hashes)
        return frozen


def stress(batch, device, i, case, inputs, original, hashes, goal):
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import call, check_outputs, exact, move, unchanged

    expected = baseline(batch, device, i, case, inputs, original, hashes)
    done = [r for r in range(1, goal + 1) if (batch.path / "records" / f"{i}-stress-{r}.json").exists()]
    if done != list(range(1, len(done) + 1)):
        raise ValueError(f"Noncontiguous stress history for {case.label()}")
    start = last = time.perf_counter()
    times = {"dut_sync": 0.0, "validation": 0.0, "commit": 0.0}
    print(f"device={device['device']} {case.label()} progress={len(done)}/{goal} history={len(done)}")
    for r in range(len(done) + 1, goal + 1):
        key = f"{i}-stress-{r}"
        begin = time.perf_counter()
        current = call(inputs, case)
        torch.npu.synchronize()
        synced = time.perf_counter()
        try:
            check_outputs(current, case, inputs)
            exact(current, expected, f"{key} fixed input")
            unchanged(inputs, original)
        except AssertionError as exc:
            dump = batch.path / (key + "-mismatch.pt")
            failed = move(current, "cpu")
            atomic(dump, partial(torch.save, failed))
            batch.commit(key, device, "FAIL", files=[dump], baseline=f"{i}-baseline", error=str(exc))
            print(f"FAIL {case.label()} round={r} {exc}", flush=True)
            raise
        del current
        checked = time.perf_counter()
        batch.commit(
            key,
            device,
            baseline=f"{i}-baseline",
            bitwise=True,
            inputs_unchanged=True,
            dut_sync_s=synced - begin,
            validation_s=checked - synced,
        )
        now = time.perf_counter()
        times["dut_sync"] += synced - begin
        times["validation"] += checked - synced
        times["commit"] += now - checked
        if r in (len(done) + 1, goal) or r % 10 == 0 or now - last >= 30:
            print(
                f"device={device['device']} {case.label()} progress={r}/{goal} current={r - len(done)} "
                f"elapsed={now - start:.3f}s cumulative_host_seconds={times}",
                flush=True,
            )
            last = now


def worker(folder, segment, phase, slot):
    if not __debug__:
        raise RuntimeError("Run the suite with Python assertions enabled")
    batch = Recorder(folder, segment)
    device, indices = read(batch.path / f"segment-{segment}.json")["assignment"][int(slot)]
    plan = read(batch.path / "plan.json")["settings"]
    chosen = bind_device(device["device"])
    import mindiesd
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
        describe,
        fingerprints,
        make_inputs,
        move,
        snapshot,
        unchanged,
    )

    for i in indices:
        case = PROD[i]
        key = f"{i}-accuracy" if phase == "accuracy" else f"{i}-stress-{plan['stress_runs']}"
        if (batch.path / "records" / (key + ".json")).exists():
            continue
        print(f"device={device['device']} phase={phase} {case.label()}", flush=True)
        with stage("prepare fixed inputs"):
            cpu = make_inputs(case)
            inputs = move(cpu, f"npu:{chosen['runtime_ordinal']}")
            describe(inputs, case)
            hashes = fingerprints(cpu)
            assert hashes == fingerprints(inputs), "Device copy changed input bits"
            original = snapshot(inputs)
            del cpu
            torch.npu.synchronize()
        try:
            if phase == "accuracy":
                metrics = accuracy(case, inputs, original)
                batch.commit(key, device, metrics=metrics, inputs=hashes, compatibility=case.baseline == "v1")
            else:
                stress(batch, device, i, case, inputs, original, hashes, plan["stress_runs"])
            unchanged(inputs, original)
        except AssertionError as exc:
            if phase == "accuracy" and key not in batch.records:
                batch.commit(key, device, "FAIL", inputs=hashes, error=str(exc))
            elif phase == "stress" and not (batch.path / "records" / f"{i}-baseline.json").exists():
                batch.commit(f"{i}-baseline", device, "FAIL", inputs=hashes, error=str(exc))
            unchanged(inputs, original)
            raise
        print(f"completed {phase} device={device['device']} {case.label()}", flush=True)
        del original, inputs


def run(batch, cases, plan, assignment):
    for phase in phases(plan):
        commands = []
        for slot, (device, indices) in enumerate(assignment):
            suffix = "accuracy" if phase == "accuracy" else f"stress-{plan['stress_runs']}"
            if all(f"{i}-{suffix}" in batch.records for i in indices):
                continue
            cmd = [
                sys.executable,
                "-u",
                "-m",
                PACKAGE + ".check_" + OP + "_prod_accuracy",
                "_worker",
                str(batch.path),
                batch.segment,
                phase,
                str(slot),
            ]
            commands.append((cmd, batch.path / f"device-{device['device']}.log", device))
        execute(batch, commands)
        batch.reload()
        if phase == "accuracy" and any(batch.records.get(f"{i}-accuracy", {}).get("status") != "PASS" for i in cases):
            raise RuntimeError("Accuracy incomplete. Stress did not start.")


def summary(batch, cases, plan, complete):
    rows = [("Phase", "Scenario", "Devices", "Segments", "Status", "Progress", "Details")]
    records = []
    for phase in phases(plan):
        for i, case in cases.items():
            goal = 1 if phase == "accuracy" else plan["stress_runs"]
            prefix = f"{i}-{phase}"
            results = [
                batch.records[k]
                for k in (
                    [prefix] if goal == 1 and phase == "accuracy" else [f"{prefix}-{r}" for r in range(1, goal + 1)]
                )
                if k in batch.records
            ]
            segments = {r["segment"] for r in results}
            devices = sorted({r["device"]["device"] for r in results})
            details = results[0].get("metrics", "bitwise") if results else "-"
            passed = sum(r["status"] == "PASS" for r in results)
            status = "PASS" if passed == goal else "PARTIAL"
            for r in results:
                if r["status"] == "FAIL":
                    status, details = "FAIL", r["error"]
            if phase == "stress":
                baseline_record = batch.records.get(f"{i}-baseline", {})
                if baseline_record.get("status") == "FAIL":
                    status, details = "FAIL", baseline_record["error"]
            rows.append((phase, case.label(), devices, len(segments), status, f"{passed}/{goal}", details))
            metrics = details if isinstance(details, dict) else {}
            records.append(
                {
                    "Phase": phase,
                    "Scenario": case.label(),
                    "Devices": devices,
                    "Segments": len(segments),
                    "Status": status,
                    "Progress": f"{passed}/{goal}",
                    "Error": details if status == "FAIL" else "",
                    **{
                        f"{name} {metric}": metrics.get(name, {}).get(metric, "")
                        for name in ("Q", "K", "V", "K_cache")
                        for metric in ("cosine", "norm_ratio", "matched", "max_abs", "mixed_ok", "exact", "absent")
                    },
                }
            )
    batch.csv_report(records)
    batch.report(rows, complete)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(*sys.argv[2:])
    else:
        entry("accuracy", run, summary)

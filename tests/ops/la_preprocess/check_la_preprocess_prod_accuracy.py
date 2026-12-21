# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""NPU reference and repeatability checks. Workers keep one set of inputs per case."""

import hashlib
import os
from pathlib import Path
import sys
import time

from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import read, table
from tests.ops.la_preprocess.batch import Records
from tests.ops.la_preprocess.cases import Case, case_id
from tests.ops.la_preprocess.runner import install_signal_handlers, launch, run, select_device
from tests.ops.la_preprocess.workload import check_accuracy, check_outputs, log_inputs, make_inputs, run_operator


def hashes(inputs):
    import torch

    return [hashlib.sha256(x.cpu().view(torch.int16).numpy()).hexdigest() for x in inputs]


def timed_call(case, inputs):
    import torch

    torch.npu.synchronize()
    start = time.monotonic()
    outputs = run_operator(case, inputs)
    torch.npu.synchronize()
    return outputs, time.monotonic() - start


def compare_bits(baseline, actual, label):
    import torch

    for name, ref, got in zip("QKV", baseline, actual):
        got = got.cpu()
        if torch.equal(ref.view(torch.int16), got.view(torch.int16)):
            continue
        diff = ref.view(torch.int16) != got.view(torch.int16)
        count = int(diff.sum())
        error = (got.float() - ref.float()).abs()
        relative = error / ref.float().abs().clamp_min(1e-30)
        raise AssertionError(
            f"{label} {name} bit differences={count}/{ref.numel()} first_flat={diff.flatten().int().argmax().item()} "
            f"max_abs={error.max().item()} at={error.argmax().item()} "
            f"max_rel={relative.max().item()} at={relative.argmax().item()}"
        )


def fail(batch, unit, device_id, reason, inputs, outputs, **details):
    import torch

    path = batch.root / f"{unit.replace(':', '_')}_{batch.segment}_failure.pt"
    torch.save({"inputs": [x.cpu() for x in inputs], "outputs": [x.cpu() for x in outputs]}, path)
    batch.commit(unit, device_id, status="FAIL", artifacts=[path], reason=str(reason), **details)
    print(f"{unit} FAIL {reason} snapshot={path}", flush=True)


def baseline_for(batch, case, inputs, fingerprints, device_id):
    import torch

    key = case_id(case) + ":baseline"
    if key in batch.records:
        row = batch.records[key]
        if row["inputs"] != fingerprints:
            raise ValueError(f"{case.name} input hashes changed")
        tensors = torch.load(batch.root / row["file"], map_location="cpu", weights_only=True)
        check_outputs(case, tensors, torch.device("cpu"))
        return tensors
    outputs, elapsed = timed_call(case, inputs)
    tensors = tuple(x.cpu() for x in outputs)
    try:
        check_outputs(case, outputs, inputs[0].device)
        if hashes(inputs) != fingerprints or not all(torch.isfinite(t).all() for t in tensors):
            raise AssertionError("invalid baseline: inputs modified or non-finite output")
    except AssertionError as exc:
        fail(batch, key, device_id, exc, inputs, outputs, dut_s=elapsed)
        raise
    path = batch.root / f"{case_id(case)}_{batch.segment}_baseline.pt"
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        torch.save(tensors, stream)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)
    batch.commit(key, device_id, artifacts=[path], file=path.name, inputs=fingerprints, seconds=elapsed)
    return tensors


def check_case(batch, case, phase, device_id, device):
    start = time.monotonic()
    key = case_id(case)
    label = f"device={device_id} {phase} {case.name}"
    print(f"{label} stage=prepare", flush=True)
    cpu = make_inputs(case)
    fingerprints = hashes(cpu)
    inputs = tuple(x.to(device) for x in cpu)
    del cpu
    log_inputs(case, inputs)
    if hashes(inputs) != fingerprints:
        raise AssertionError("input transfer changed values")
    print(f"{label} prepared_s={time.monotonic() - start:.3f}", flush=True)
    if phase == "accuracy":
        print(f"{label} stage=DUT", flush=True)
        outputs, elapsed = timed_call(case, inputs)
        print(f"{label} dut_s={elapsed:.3f} stage=NPU_reference_and_check", flush=True)
        begin = time.monotonic()
        metrics = {}
        try:
            check_accuracy(case, inputs, outputs, small=False, device=device, results=metrics)
            if hashes(inputs) != fingerprints:
                raise AssertionError("input changed during accuracy check")
        except (AssertionError, ValueError) as exc:
            fail(batch, key + ":accuracy", device_id, exc, inputs, outputs, metrics=metrics, dut_s=elapsed)
            raise
        check_time = time.monotonic() - begin
        batch.commit(
            key + ":accuracy", device_id, inputs=fingerprints, metrics=metrics, check_s=check_time, dut_s=elapsed
        )
        print(f"{label} reference_and_check_s={check_time:.3f} total_s={time.monotonic() - start:.3f}", flush=True)
        return

    runs = batch.plan["options"]["stress_runs"]
    print(f"{label} stage=baseline", flush=True)
    baseline = baseline_for(batch, case, inputs, fingerprints, device_id)
    last = time.monotonic()
    print(f"{label} baseline_ready_s={last - start:.3f} stage=stress", flush=True)
    first = True
    dut_time = verify_time = 0.0
    for i in range(1, runs + 1):
        unit = f"{key}:stress:{i}"
        if unit in batch.records:
            continue
        outputs, elapsed = timed_call(case, inputs)
        try:
            begin = time.monotonic()
            check_outputs(case, outputs, device)
            compare_bits(baseline, outputs, "output")
            if hashes(inputs) != fingerprints:
                raise AssertionError("inputs modified")
            verify = time.monotonic() - begin
            batch.commit(unit, device_id, dut_s=elapsed, check_s=verify)
        except AssertionError as exc:
            fail(
                batch,
                unit,
                device_id,
                exc,
                inputs,
                outputs,
                dut_s=elapsed,
                input_unchanged=hashes(inputs) == fingerprints,
            )
            raise
        del outputs
        dut_time += elapsed
        verify_time += verify
        now = time.monotonic()
        if first or i % 10 == 0 or i == runs or now - last >= 30:
            print(
                f"{label} progress={i}/{runs} elapsed_s={now - start:.3f} dut_s={dut_time:.3f} check_s={verify_time:.3f}",
                flush=True,
            )
            first, last = False, now


def worker(root, device_id, phase, lock_fd):
    install_signal_handlers()
    if not os.path.samestat(os.fstat(lock_fd), (root / "batch.lock").stat()):
        raise RuntimeError("missing coordinator lock")
    execution = read(root / "devices.json")[-1]
    batch = Records(root, read(root / "plan.json")["plan"], execution["segment"])
    device = select_device(device_id)
    for entry in batch.plan["cases"]:
        case = Case(**entry)
        key = case_id(case)
        if execution["assignments"].get(key) != device_id:
            continue
        if not any(u.startswith(f"{key}:{phase}") for u in batch.units - batch.records.keys()):
            continue
        check_case(batch, case, phase, device_id, device)


def execute(batch, cases, execution):
    mode = batch.plan["options"]["mode"]
    for phase in ("accuracy", "stress") if mode == "all" else (mode,):
        pending = {u.split(":")[0] for u in batch.units - batch.records.keys() if u.split(":")[1] == phase}
        devices = {execution["assignments"][key] for key in pending}
        commands = {}
        for device in sorted(devices):
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "tests.ops.la_preprocess.check_la_preprocess_prod_accuracy",
                "--worker",
                str(batch.root),
                str(device),
                phase,
                str(batch.lock.fileno()),
            ]
            commands[device] = (cmd, batch.root / f"worker_{device}.log")
        launch(batch, commands)
        batch.reload()
        if any(u.split(":")[1] == phase for u in batch.units - batch.records.keys()):
            raise RuntimeError(f"incomplete {phase}; stopping before next phase")


def summary(batch, cases, reason):
    rows = [("Status", "Phase", "Scenario", "Devices", "Progress", "Segments")]
    for phase in ("accuracy", "stress"):
        for case in cases:
            prefix = f"{case_id(case)}:{phase}"
            planned = [u for u in batch.units if u.startswith(prefix)]
            if not planned:
                continue
            done = [batch.records[u] for u in planned if u in batch.records]
            status = "PASS" if len(done) == len(planned) else "PARTIAL"
            baseline = batch.records.get(f"{case_id(case)}:baseline") if phase == "stress" else None
            history = [*done, baseline] if baseline else done
            if any(r["status"] == "FAIL" for r in history):
                status = "FAIL"
            devices = sorted({r["device"] for r in history})
            rows.append(
                (status, phase, case.name, devices, f"{len(done)}/{len(planned)}", len({r["segment"] for r in history}))
            )
    ok = reason == "finished" and len(batch.records) == len(batch.units)
    lines = [f"{'COMPLETE' if ok else 'PARTIAL'} {reason}", *table(rows)]
    if not batch.records:
        lines.append("No completed results")
    for unit in batch.plan["units"]:
        row = batch.records.get(unit, {})
        if row.get("status") == "FAIL":
            lines.append(f"{unit} FAIL {row['reason']} {list(row['artifacts'])}")
        if "metrics" in row:
            lines.append(f"{unit} {row['metrics']}")
    text = "\n".join(lines) + "\n"
    (batch.root / "final_summary.txt").write_text(text, encoding="utf-8")
    print(text, end="", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    else:
        run("accuracy", execute, summary)

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Process-per-card accuracy scheduling; no Torch imports in the coordinator."""

import contextlib
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import sys
import time

from tests.ops.laser_attention.laser_attention_cases import case_key, describe, production_cases
from tests.ops.laser_attention.laser_attention_test_runtime import (
    BatchRecords,
    REPO_ROOT,
    Tee,
    atomic_json,
    device_identity,
    install_signal_handlers,
    process_group_alive,
    read_json,
)


def phase_units(batch, case, phase):
    key = case_key(case)
    if phase == "accuracy":
        return [key + ":accuracy"]
    return [key + ":baseline"] + [f"{key}:stress:{i:04d}" for i in range(1, batch.options["stress_runs"] + 1)]


def start_worker(command, gate_read, lock_fd):
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.ops.laser_attention.laser_attention_capture",
            str(gate_read),
            str(lock_fd),
            *command,
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        pass_fds=(gate_read, lock_fd),
    )


def run_parallel_phase(batch, cases, phase):
    """Workers own disjoint scenario records; only the coordinator writes summaries."""
    workers = []
    selector = selectors.DefaultSelector()
    try:
        for device in batch.options["device_id"]:
            pending = [
                case
                for case in cases
                if batch.plan["assignments"][case_key(case)] == device
                and any(unit not in batch.records for unit in phase_units(batch, case, phase))
            ]
            if not pending:
                continue
            gate_read, gate_write = os.pipe()
            try:
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "tests.ops.laser_attention.laser_attention_parallel",
                    str(batch.root),
                    str(device),
                    phase,
                    str(batch.lock.fileno()),
                ]
                process = start_worker(command, gate_read, batch.lock.fileno())
                worker = dict(
                    process=process, device=device, buffer=b"", active=batch.root / f"active_worker_{device}.json"
                )
                workers.append(worker)
                selector.register(process.stdout, selectors.EVENT_READ, worker)
                atomic_json(
                    worker["active"], dict(host=socket.gethostname(), pgid=process.pid, device=device, phase=phase)
                )
                os.write(gate_write, b"1")
            finally:
                os.close(gate_read)
                os.close(gate_write)
        while selector.get_map() or any(w["process"].poll() is None for w in workers):
            for key, _ in selector.select(timeout=0.2):
                worker = key.data
                data = os.read(key.fileobj.fileno(), 65536)
                worker["buffer"] += data
                lines = worker["buffer"].split(b"\n")
                worker["buffer"] = lines.pop()
                if not data:
                    selector.unregister(key.fileobj)
                    if worker["buffer"]:
                        lines.append(worker["buffer"])
                        worker["buffer"] = b""
                for line in lines:
                    print(f"[NPU {worker['device']} {phase}] {line.decode('utf-8', errors='replace')}", flush=True)
            for worker in workers:
                code = worker["process"].poll()
                if code not in (None, 0):
                    raise RuntimeError(
                        f"NPU {worker['device']} {phase} worker exited {code}; "
                        f"see {batch.root / ('worker_' + str(worker['device']) + '.log')}"
                    )
    finally:
        # Stop all peers before reading final records or releasing the inherited batch lock.
        previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            for worker in workers:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(-worker["process"].pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            for worker in workers:
                process = worker["process"]
                try:
                    process.wait(timeout=max(0.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
            for worker in workers:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(-worker["process"].pid, signal.Signals["SIGKILL"])
            deadline = time.monotonic() + 10
            for worker in workers:
                process = worker["process"]
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
                while process_group_alive(process.pid):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("accuracy worker descendants have not stopped; retain active markers")
                    time.sleep(0.05)
                worker["active"].unlink(missing_ok=True)
                process.stdout.close()
        finally:
            selector.close()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    batch.reload_records()
    expected = [unit for case in cases for unit in phase_units(batch, case, phase)]
    if any(unit not in batch.records or batch.records[unit]["status"] != "PASS" for unit in expected):
        raise RuntimeError(f"{phase} workers did not commit all required PASS records")


class WorkerBatch(BatchRecords):
    def __init__(self, root, device, lock_fd):
        super().__init__()
        self.root = Path(root).resolve()
        self.lock = os.fdopen(lock_fd, "a+")
        if os.fstat(lock_fd).st_ino != (self.root / "batch.lock").stat().st_ino:
            raise ValueError("worker did not inherit this batch lock")
        self.plan = read_json(self.root / "plan.json")
        self.kind = self.plan["kind"]
        if self.kind != "accuracy" or str(device) not in self.plan["device"]["devices"]:
            raise ValueError("worker device is not part of this accuracy batch")
        self.options = dict(self.plan["options"], device_id=device)
        self.units = self.plan["units"]
        self.reload_records()

    def verify_device(self):
        if device_identity(self.options["device_id"]) != self.plan["device"]["devices"][str(self.options["device_id"])]:
            raise ValueError("worker physical NPU identity changed")


def worker_main(root, device, phase, lock_fd):
    from tests.ops.laser_attention.check_laser_attention_prod_accuracy import accuracy_unit, stress_case

    if phase not in ("accuracy", "stress"):
        raise ValueError("invalid accuracy worker phase")
    install_signal_handlers()
    batch = WorkerBatch(root, device, lock_fd)
    try:
        with (batch.root / f"worker_{device}.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                try:
                    batch.verify_device()
                    import torch
                    import torch_npu  # noqa: F401

                    torch.npu.set_device(device)
                    from mindiesd.utils.get_platform import NPUDevice, get_npu_device

                    if get_npu_device() == NPUDevice.A5:
                        raise RuntimeError("LaserAttention is not supported on A5")
                    for case in production_cases(batch.options):
                        if batch.plan["assignments"][case_key(case)] != device:
                            continue
                        units = phase_units(batch, case, phase)
                        if all(unit in batch.records for unit in units):
                            continue
                        print(f"SCENARIO device={device} phase={phase} {describe(batch.options, case)}", flush=True)
                        (accuracy_unit if phase == "accuracy" else stress_case)(batch, case)
                        if any(unit not in batch.records or batch.records[unit]["status"] != "PASS" for unit in units):
                            raise RuntimeError(f"{phase} failed: {case_key(case)}")
                    return 0
                except BaseException as exc:
                    print(f"ERROR device={device} phase={phase}: {exc}", file=sys.stderr, flush=True)
                    code = getattr(exc, "code", None)
                    return code if isinstance(exc, SystemExit) and isinstance(code, int) else 1
    finally:
        batch.close()


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])))

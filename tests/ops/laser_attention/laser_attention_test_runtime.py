# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Persistent, exclusive test batches. This module does not import Torch or initialize NPU."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_DIR = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.pending")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def environment_identity():
    versions = {}
    for name in ("torch", "torch-npu", "mindiesd", "pytest"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    files = list(TEST_DIR.glob("*.py")) + list(TEST_DIR.glob("*.sh"))
    # Hash the installed extension and operator artifacts, not merely a source commit.
    spec = importlib.util.find_spec("mindiesd")
    artifacts = []
    if spec and spec.submodule_search_locations:
        package = Path(next(iter(spec.submodule_search_locations)))
        artifacts = (
            list(package.glob("*.so")) + list((package / "plugin").glob("*.so")) + list((package / "ops").rglob("*.so"))
        )
        artifacts += [
            p
            for p in (package / "ops").rglob("*.o")
            if "laser_attention" in str(p).lower() or "laserattention" in str(p).lower()
        ]
    toolkit = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if toolkit:
        artifacts += list(Path(toolkit).glob("*version*"))
    return dict(
        host=socket.gethostname(),
        python=platform.python_version(),
        versions=versions,
        source={str(p.relative_to(REPO_ROOT)): digest(p) for p in sorted(files)},
        artifacts={str(p.resolve()): digest(p) for p in sorted(set(artifacts)) if p.is_file()},
        custom_opp_path=os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""),
        toolkit=toolkit,
    )


def chip_mapping():
    raw = subprocess.check_output(["npu-smi", "info", "-m"], text=True)
    if "Chip Logic ID" not in raw:
        raise ValueError("npu-smi info -m did not report Chip Logic ID")
    mapping = {}
    for line in raw.splitlines():
        fields = line.replace("|", " ").split()
        if len(fields) < 3 or not all(x.isdecimal() for x in fields[:3]):
            continue
        card, chip, logical = map(int, fields[:3])
        if logical in mapping or (card, chip) in mapping.values():
            raise ValueError(f"duplicate NPU mapping: {line}")
        mapping[logical] = (card, chip)
    return mapping


def device_identity(device_id):
    if isinstance(device_id, list):
        return {"devices": {str(item): device_identity(item) for item in device_id}}
    # Inventory confirms that the saved physical card still exists; volatile counters are excluded.
    from tests.tools.select_npu_device import _parse_npu_smi_info, _run_npu_smi

    cards = _parse_npu_smi_info(_run_npu_smi(["info"]))
    mapping = chip_mapping()
    if device_id not in mapping:
        raise ValueError(f"logical device {device_id} is missing from npu-smi info -m")
    card, chip = mapping[device_id]
    if card not in cards:
        raise RuntimeError(f"physical NPU {device_id} is unavailable")
    if cards[card].get("health", "OK").upper() not in ("OK", "HEALTHY"):
        raise RuntimeError(f"physical NPU {device_id} is not healthy")
    board = subprocess.run(
        ["npu-smi", "info", "-t", "board", "-i", str(card), "-c", str(chip)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    stable = [
        line.strip()
        for line in board.stdout.splitlines()
        if any(key in line.lower() for key in ("serial", "board id", "chip id", "product name"))
    ]
    return dict(host=socket.gethostname(), logical_id=device_id, physical_id=card, chip_id=chip, board=stable)


def choose_device(requested):
    if requested is not None:
        return requested
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tests/tools/select_npu_device.py"), "--format=id"],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    card = int(result.stdout.strip())
    candidates = [logical for logical, pair in chip_mapping().items() if pair[0] == card]
    if len(candidates) != 1:
        raise ValueError(f"card {card} maps to logical devices {candidates}; specify --device-id")
    return candidates[0]


def execution_snapshot(plan):
    return {key: plan[key] for key in ("options", "device", "environment", "assignments") if key in plan}


def process_group_alive(pgid):
    """Linux NPU hosts: zombies cannot issue work and need not block recovery."""
    proc = Path("/proc")
    if proc.is_dir():
        for path in proc.glob("[0-9]*/stat"):
            try:
                fields = path.read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == pgid and fields[0] != "Z":
                    return True
            except (FileNotFoundError, ProcessLookupError):
                continue
        return False
    try:
        os.kill(-pgid, 0)
        return True
    except ProcessLookupError:
        return False


class BatchRecords:
    root: Path
    options: dict
    plan: dict
    units: list
    kind: str
    lock: object

    def __init__(self):
        self.records = {}

    @property
    def complete(self):
        return all(unit in self.records for unit in self.units)

    @property
    def successful(self):
        return self.complete and all(r["status"] == "PASS" for r in self.records.values())

    def verify_device(self):
        if device_identity(self.options["device_id"]) != self.plan["device"]:
            raise ValueError("saved physical NPU identity changed; refusing resume")

    def unit_device(self, unit, execution=None):
        plan = self.plan
        if execution is not None and "executions" in plan:
            if (
                isinstance(execution, bool)
                or not isinstance(execution, int)
                or not 0 <= execution < len(plan["executions"])
            ):
                raise ValueError("invalid record execution index")
            plan = plan["executions"][execution]
        elif execution not in (None, 0):
            raise ValueError("record references an unknown execution")
        if "assignments" in plan:
            card = plan["assignments"][unit.split(":", 1)[0]]
            return plan["device"]["devices"][str(card)]
        return plan["device"]

    def reload_records(self):
        records, checked = {}, {}
        for path in sorted((self.root / "records").glob("*.json")):
            record = read_json(path)
            unit = record["unit"]
            if (
                unit not in self.units
                or unit in records
                or record["status"] not in ("PASS", "FAIL", "SKIP")
                or path.stem != hashlib.sha256(unit.encode()).hexdigest()
            ):
                raise ValueError(f"invalid committed record: {path}")
            if record["device"] != self.unit_device(unit, record.get("execution", 0)):
                raise ValueError(f"record device mismatch: {path}")
            for name, checksum in record.get("artifacts", {}).items():
                artifact = (self.root / name).resolve()
                artifact.relative_to(self.root)
                if name not in checked:
                    checked[name] = digest(artifact)
                if checked[name] != checksum:
                    raise ValueError(f"corrupt committed artifact: {name}")
            records[unit] = record
        self.records = records

    def commit(self, unit, status, details=None, artifacts=()):
        if unit not in self.units or unit in self.records:
            raise ValueError(f"unexpected or duplicate unit: {unit}")
        if self.unit_device(unit)["logical_id"] != self.options["device_id"]:
            raise ValueError(f"unit assigned to another device: {unit}")
        files = {str(Path(p).resolve().relative_to(self.root)): digest(p) for p in artifacts}
        record = dict(
            unit=unit,
            status=status,
            details=details or {},
            artifacts=files,
            device=self.unit_device(unit),
            pid=os.getpid(),
            completed=time.time(),
        )
        if "executions" in self.plan:
            record["execution"] = len(self.plan["executions"]) - 1
        atomic_json(self.root / "records" / (hashlib.sha256(unit.encode()).hexdigest() + ".json"), record)
        self.records[unit] = record

    def attempt_dir(self, unit):
        base = self.root / unit.replace(":", "/")
        base.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 100000):
            path = base / f"attempt_{attempt:04d}"
            try:
                path.mkdir()
                return path
            except FileExistsError:
                continue
        raise RuntimeError("too many incomplete attempts")

    def summary(self, reason="finished"):
        self.reload_records()  # A signal may arrive after atomic commit but before the in-memory update.
        lines = [
            f"{'COMPLETE' if self.complete else 'PARTIAL'} {self.kind}: "
            f"{len(self.records)}/{len(self.units)} units; {reason}"
        ]
        for unit in self.units:
            record = self.records.get(unit)
            if record and ":stress:" not in unit:
                lines.append(
                    f"{record['status']} {unit} device={record['device']['logical_id']} "
                    f"{json.dumps(record['details'], ensure_ascii=False)}"
                )
        groups = sorted({unit.split(":stress:")[0] for unit in self.units if ":stress:" in unit})
        for group in groups:
            planned = [u for u in self.units if u.startswith(group + ":stress:")]
            done = [self.records[u] for u in planned if u in self.records]
            status = (
                "FAIL"
                if any(r["status"] == "FAIL" for r in done)
                else ("PASS" if len(done) == len(planned) else "PARTIAL")
            )
            devices = sorted({r['device']['logical_id'] for r in done})
            lines.append(
                f"{status} {group} devices={devices} "
                f"stress {len(done)}/{len(planned)}; "
                f"process segments={len({(r.get('execution', 0), r['pid']) for r in done})}"
            )
        if not self.records:
            lines.append("No completed results.")
        if self.successful:
            lines.append("All selected units PASS.")
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        (self.root / "final_summary.txt").write_text(text, encoding="utf-8")

    def close(self):
        if not self.lock.closed:
            self.lock.close()


class Batch(BatchRecords):
    def __init__(self, kind, options, units, output_dir=None, resume=None, assignments=None):
        import fcntl

        super().__init__()
        self.kind, self.options, self.units = kind, options, units
        self.root = Path(
            resume
            or output_dir
            or (
                REPO_ROOT
                / "logs/laser_attention"
                / f"{'perf' if kind == 'perf' else 'accuracy'}_{time.strftime('%Y%m%d_%H%M%S')}"
            )
        ).resolve()
        if not resume:
            self.root.mkdir(parents=True, exist_ok=False)
        self.lock = (self.root / "batch.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            raise RuntimeError("batch is still owned by a test or profiling process") from exc
        active_files = list(self.root.glob("active_worker_*.json"))
        if (self.root / "active_capture.json").exists():
            active_files.append(self.root / "active_capture.json")
        for active in active_files:
            owner = read_json(active)
            if owner["host"] != socket.gethostname():
                raise RuntimeError("cannot verify profiling process ownership on another host")
            if process_group_alive(owner["pgid"]):
                raise RuntimeError("previous profiling process group is still alive; stop it before resuming")
        self.environment = environment_identity()
        if resume:
            self.plan = read_json(self.root / "plan.json")
            expected_options = dict(options)
            if kind == "accuracy":
                expected_options["device_id"] = self.plan["options"]["device_id"]
            for key, actual in (("kind", kind), ("options", expected_options), ("units", units)):
                if self.plan[key] != actual:
                    self.close()
                    raise ValueError(f"resume incompatible {key}; start a new batch")
            if self.plan['environment'] != self.environment:
                self.close()
                raise ValueError("resume incompatible environment; start a new batch")
            if kind == "accuracy":
                self.reload_records()  # Validate against each record's original execution before migration.
                if not self.complete and not any(r["status"] == "FAIL" for r in self.records.values()):
                    if options["device_id"] == self.plan["options"]["device_id"]:
                        assignments = self.plan.get("assignments")
                    elif assignments is not None:
                        from tests.ops.laser_attention.laser_attention_cases import assign_devices, production_cases

                        pending = {u.split(":", 1)[0] for u in units if u not in self.records}
                        assignments = assign_devices(production_cases(options), options["device_id"], pending)
                    history = list(self.plan.get("executions", [execution_snapshot(self.plan)]))
                    updated = dict(
                        self.plan,
                        options=options,
                        environment=self.environment,
                        device=device_identity(options["device_id"]),
                    )
                    if (
                        options["device_id"] == self.plan["options"]["device_id"]
                        and updated["device"] != self.plan["device"]
                    ):
                        raise ValueError("saved logical NPU maps to a different device")
                    updated.pop("assignments", None)
                    if assignments is not None:
                        updated["assignments"] = assignments
                    history.append(dict(execution_snapshot(updated), started=time.time()))
                    updated["executions"] = history
                    atomic_json(self.root / "plan.json", updated)
                    self.plan = updated
            elif self.plan.get("assignments") != assignments:
                self.close()
                raise ValueError("resume incompatible scenario/card assignments")
            self.summary("resuming saved progress")
        else:
            (self.root / "records").mkdir()
            self.plan = dict(
                kind=kind,
                options=options,
                units=units,
                environment=self.environment,
                device=device_identity(options["device_id"]),
                created=time.time(),
                gates=dict(cosine=0.99, norm_ratio=[0.9, 1.1], mixed_small="hard", mixed_large="soft"),
            )
            if assignments is not None:
                self.plan["assignments"] = assignments
            if kind == "accuracy":
                self.plan["executions"] = [execution_snapshot(self.plan)]
            atomic_json(self.root / "plan.json", self.plan)


def install_signal_handlers():
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, text):
        self.original.write(text)
        self.log.write(text)
        self.flush()

    def flush(self):
        self.original.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.original, name)

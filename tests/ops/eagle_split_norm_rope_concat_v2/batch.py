# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Durable per-unit commits shared by pytest, accuracy workers and profiler captures."""

import csv
import hashlib
import io
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from uuid import uuid4

from tests.ops.a3_device import bind_production_device, find_die, query_smi, visible_ids
from tests.ops.device_support import identify_device, supports
from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP, ROOT, V1


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def fingerprint():
    here = Path(__file__).parent
    files = [
        *here.glob("*.py"),
        *here.glob("*.sh"),
        ROOT / "tests/ops/a3_device.py",
        ROOT / "tests/ops/device_support.py",
    ]
    for operator in (V1, OP):
        files.extend((ROOT / "csrc/ops" / operator).rglob("*"))
        files.append(ROOT / "csrc/plugin" / f"{operator}.cpp")
    files.extend(ROOT / "csrc/plugin" / name for name in (V1 + ".h", "register_ops.cpp", "pytorch_npu_helper.h"))
    package = util.find_spec("mindiesd")
    if package and package.origin:
        root = Path(package.origin).parent
        files.extend([root / "layers/_custom_ops.py", root / "fused_ops.py"])
        files.extend(root.rglob("*.so"))
        files.extend(p for p in (root / "ops").rglob("*") if V1 in str(p).lower())
    for folder in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if folder:
            files.extend(Path(folder).rglob("*.so"))
            files.extend(p for p in Path(folder).rglob("*") if V1 in str(p).lower())
    cann = Path(os.environ.get("ASCEND_OPP_PATH", "/nonexistent"))
    files.extend([cann / "version.info", cann.parent / "version.cfg"])
    versions = {"python": sys.version, "machine": platform.machine()}
    for pkg in ("torch", "torch-npu", "mindiesd", "numpy", "pytest"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"versions": versions, "files": {str(p.resolve()): digest(p) for p in set(files) if p.is_file()}}


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=True).encode()


def atomic(path, writer):
    temp = path.with_name("." + path.name + "." + uuid4().hex)
    with temp.open("xb") as out:
        writer(out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def save(path, value):
    packet = encode({"data": value, "sha256": hashlib.sha256(encode(value)).hexdigest()})
    atomic(path, lambda stream: stream.write(packet))


def read(path):
    packet = json.loads(path.read_bytes())
    if hashlib.sha256(encode(packet["data"])).hexdigest() != packet["sha256"]:
        raise ValueError(f"Corrupt state: {path}")
    return packet["data"]


def automatic(batch=None):
    selector = [sys.executable, str(ROOT / "tests/tools/select_npu_device.py")]
    if batch is None:
        card = int(subprocess.check_output([*selector, "--format=id"], text=True))
    else:
        report = subprocess.check_output([*selector, "--format=report"], text=True)
        batch.log(report.rstrip())
        ids = re.findall(r"^Selected NPU: (\d+)$", report, re.M)
        if len(ids) != 1:
            raise ValueError("Expected exactly one selected NPU in the device report")
        card = int(ids[0])
    return card


def validate_device(record):
    if not supports(OP, identify_device(record["soc_version"])):
        raise ValueError(f"{OP} requires Ascend 950, got SoC {record['soc_version']}")


def bind_device(device):
    # CANN discovers host tiling libraries at the first NPU initialization. Resolve the same
    # package as the plugin before binding, without importing mindiesd on the default device.
    package = util.find_spec("mindiesd")
    if package and package.origin:
        vendor = Path(package.origin).parent / "ops/vendors/aie_ascendc"
        paths = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
        if vendor.is_dir() and str(vendor) not in paths:
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([str(vendor), *filter(None, paths)])
    record = bind_production_device(device)
    validate_device(record)
    return record


def identity(device):
    # Probe in a fresh child. The scheduling parent never acquires an NPU context.
    result = subprocess.check_output(
        [sys.executable, "-m", "tests.ops.a3_device", "--device-id", str(device)], text=True
    )
    record = json.loads(result.splitlines()[-1])
    validate_device(record)
    board = query_smi("-t", "board", "-i", str(device))
    fields = {
        k.strip(): v.strip()
        for k, _, v in (line.partition(":") for line in board.splitlines())
        if re.search(r"\b(SN|serial|UUID|board id|bus id|chip name)\b", k, re.I) and v.strip()
    }
    if not fields:
        raise RuntimeError(f"No board identity for device {device}")
    # Pass exactly the binding returned by bind_production_device to each child.
    return dict(host=platform.node(), device=device, binding=record, npu_id=device, board=fields)


def small_identity(ordinal):
    ids = visible_ids()
    logic = ids[ordinal] if ids is not None else ordinal
    mapping = query_smi("-m").replace("|", " ")
    if re.search(r"Chip\s+Logic\s+ID", mapping):
        card, chip = find_die(mapping, logic)
    elif re.search(r"NPU\s+ID\s+Slot\s+ID\s+Chip\s+ID", mapping):
        rows = re.findall(rf"^\s*{logic}[ \t]+\S+[ \t]+(\d+)\b", mapping, re.M)
        if len(rows) != 1:
            raise ValueError(f"Cannot match NPU {logic} to a unique chip")
        card, chip = logic, int(rows[0])
    else:
        raise ValueError("Unrecognized npu-smi mapping")
    # Ascend 950 accepts board queries by card only. Keep the mapped chip in the resume identity.
    info = query_smi("-t", "board", "-i", str(card))
    fields = [
        line.strip() for line in info.splitlines() if re.search(r"\b(SN|serial|UUID|bus id|chip name)\b", line, re.I)
    ]
    return dict(
        host=platform.node(), runtime_ordinal=ordinal, chip_logic_id=logic, npu_id=card, chip_id=chip, board=fields
    )


def table(rows):
    widths = [(max(map(lambda s: len(str(s)), col)) // 8 + 1) * 8 for col in zip(*rows)]
    return "\n".join(
        "".join(str(s).ljust(w - 1) + "\t" for s, w in zip(row[:-1], widths)) + str(row[-1]) for row in rows
    )


class Recorder:
    def __init__(self, path, segment):
        self.path = Path(path)
        self.segment = segment
        self.records = {}

    def commit(self, key, device, status="PASS", files=(), **metrics):
        record = dict(
            key=key,
            device=device,
            status=status,
            segment=self.segment,
            artifacts={str(p.relative_to(self.path)): digest(p) for p in files},
            **metrics,
        )
        path = self.path / "records" / (key + ".json")
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite {key}")
        save(path, record)
        self.records[key] = record


class Batch(Recorder):
    def __init__(self, kind, output=None, resume=None):
        self.kind = kind
        self.resuming = resume is not None
        self.lock = None
        path = resume or output or ROOT / "logs" / OP / time.strftime(kind + "_%Y%m%d_%H%M%S")
        super().__init__(Path(path).resolve(), uuid4().hex)
        if not resume:
            if output is None and self.path.exists():
                self.path = self.path.with_name(self.path.name + "_" + uuid4().hex[:8])
            self.path.mkdir(parents=True, exist_ok=False)
            (self.path / "records").mkdir()
        if not (self.path / "records").is_dir():
            raise ValueError("Expected a batch directory containing records")
        self.plan = None
        self.lock = (self.path / "executor.lock").open("a+b")
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt

                self.lock.seek(0)
                msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
            if resume:
                self.plan = read(self.path / "plan.json")
                if self.plan["kind"] != kind or self.plan["environment"] != fingerprint():
                    raise ValueError("Resume requires matching test kind, code, libraries and software")
                for active in self.path.glob("active-*.json"):
                    if hasattr(os, "killpg"):
                        try:
                            os.killpg(read(active)["pid"], 0)
                        except ProcessLookupError:
                            continue
                    else:
                        raise RuntimeError(f"Cannot verify previous worker group on this platform: {active}")
                    raise RuntimeError(f"Previous worker or profiler still active: {active}")
                self.reload()
                if any(r["status"] == "FAIL" for r in self.records.values()):
                    raise RuntimeError(
                        "Saved hard failure. Inspect the original batch and use a new directory to retest."
                    )
        except BaseException:
            self.close()
            raise

    def start(self, settings):
        self.plan = dict(
            kind=self.kind,
            environment=fingerprint(),
            settings=settings,
            gates=dict(
                cosine_min=0.99,
                norm_ratio=[0.9, 1.1],
                match_min=0.99,
                fp16=2**-10,
                bf16=2**-7,
                limit="max(0.1,32 ULP)",
                mixed="hard for small, diagnostic for all large cases",
                exact="V, raw K, repeat, V1-compatible, Pro vs V2 QKV, audio tail and stress",
            ),
        )
        save(self.path / "plan.json", self.plan)

    def history(self, devices, assignment):
        save(
            self.path / f"segment-{self.segment}.json",
            dict(devices=devices, assignment=assignment, start=time.time(), segment=self.segment, host=platform.node()),
        )

    def reload(self):
        valid = ("PASS", "FAIL", "UNVERIFIED") if self.kind == "perf" else ("PASS", "FAIL", "SKIP")
        history = {p.stem.removeprefix("segment-"): read(p) for p in self.path.glob("segment-*.json")}
        for path in (self.path / "records").glob("*.json"):
            key = path.stem
            if key in self.records:
                continue
            record = read(path)
            if record["key"] != key or record["status"] not in valid:
                raise ValueError(f"Invalid result {path}")
            if record["device"] not in history[record["segment"]]["devices"]:
                raise ValueError(f"Device does not match segment for {key}")
            for rel, sha in record["artifacts"].items():
                file = self.path / rel
                if not file.is_file() or digest(file) != sha:
                    raise ValueError(f"Missing or changed artifact {file}")
            self.records[key] = record
        for record in self.records.values():
            if record.get("baseline") and self.records.get(record["baseline"], {}).get("status") != "PASS":
                raise ValueError(f"Missing baseline for {record['key']}")

    def log(self, text):
        print(text, flush=True)
        with (self.path / (self.kind + ".log")).open("a", encoding="utf-8") as stream:
            print(text, file=stream, flush=True)

    def csv_report(self, rows):
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic(self.path / "final_summary.csv", lambda stream: stream.write(buffer.getvalue().encode("utf-8-sig")))

    def report(self, rows, complete, after=""):
        heading = "COMPLETE" if complete else "PARTIAL"
        if self.kind == "perf" and any(r["status"] == "UNVERIFIED" for r in self.records.values()):
            heading = f"TIMINGS {heading} / KERNEL UNVERIFIED"
        if not self.records:
            heading += " | no completed units"
        if not complete:
            heading += " | " + (getattr(self, "reason", None) or "unfinished or failed units")
        text = heading + "\n" + table(rows) + after
        self.log(text)

        def write_summary(stream):
            stream.write((text + "\n").encode())

        atomic(self.path / "final_summary.txt", write_summary)
        if self.kind == "perf":
            atomic(self.path / "task_duration_summary.txt", write_summary)

    def close(self):
        if self.lock:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

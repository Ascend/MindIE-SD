# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exclusive, resumable batches shared by pytest, the accuracy workers and msprof."""

import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import sys
import time
import uuid

from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import digest, read, save
from tests.ops.laser_attention.laser_attention_test_runtime import process_group_alive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def fingerprint():
    files = [*HERE.glob("*.py"), *HERE.glob("*.sh"), *(ROOT / "csrc/ops/la_preprocess").rglob("*")]
    files += [
        ROOT / "csrc/plugin/la_preprocess.cpp",
        ROOT / "csrc/plugin/la_preprocess.h",
        ROOT / "csrc/plugin/register_ops.cpp",
        ROOT / "mindiesd/layers/_custom_ops.py",
        ROOT / "mindiesd/layers/flash_attn/ascend_laser_preprocess.py",
        HERE.parent / "laser_attention/laser_attention_accuracy_common.py",
        HERE.parent / "laser_attention/laser_attention_test_runtime.py",
        HERE.parent / "laser_attention/laser_attention_parallel.py",
        HERE.parent / "laser_attention/laser_attention_capture.py",
        HERE.parent / "device_support.py",
        HERE.parent / "eagle_quant_block_sparse_attention/eqbsa_state.py",
        HERE.parent / "a3_device.py",
    ]
    files.extend((ROOT / "mindiesd").rglob("*.so"))
    files.extend(p for p in (ROOT / "mindiesd/ops").rglob("*") if "lapreprocess" in str(p).lower().replace("_", ""))
    versions = {"python": sys.version, "host": platform.node()}
    for package in ("torch", "torch-npu", "mindiesd", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH"):
        versions[key] = os.getenv(key)
        for base in filter(None, (os.getenv(key) or "").split(os.pathsep)):
            files.extend(Path(base) / name for name in ("version.info", "version.cfg"))
    return {"versions": versions, "files": {str(p): digest(p) for p in files if p.is_file()}}


def acquire(lock):
    if os.name == "posix":
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)


class Records:
    def __init__(self, root, plan, segment):
        self.root = root
        self.plan = plan
        self.units = set(plan["units"])
        self.segment = segment
        self.reload()

    def reload(self):
        if not (self.root / "records").is_dir():
            raise ValueError("missing batch records directory")
        self.records = {}
        for path in (self.root / "records").glob("*.json"):
            row = read(path)
            unit = row["unit"]
            if unit not in self.units or self.path(unit) != path or row["status"] not in ("PASS", "FAIL", "SKIP"):
                raise ValueError(f"invalid record: {path}")
            for name, expected in row["artifacts"].items():
                file = (self.root / name).resolve()
                file.relative_to(self.root)
                if not file.is_file() or digest(file) != expected:
                    raise ValueError(f"missing or corrupt artifact: {file}")
            self.records[unit] = row
        for unit in self.records:
            if ":stress:" in unit and unit.split(":")[0] + ":baseline" not in self.records:
                raise ValueError(f"missing original baseline: {unit}")

    def path(self, unit):
        return self.root / "records" / (hashlib.sha256(unit.encode()).hexdigest()[:24] + ".json")

    def commit(self, unit, device, status="PASS", artifacts=(), **details):
        if unit not in self.units or self.path(unit).exists():
            raise ValueError(f"unknown or duplicate unit: {unit}")
        hashes = {str(p.relative_to(self.root)): digest(p) for p in artifacts}
        if "options" in self.plan and "mode" in self.plan["options"]:
            details["log"] = f"worker_{device}.log"
        row = dict(unit=unit, device=device, status=status, artifacts=hashes, segment=self.segment, **details)
        save(self.path(unit), row)
        self.records[unit] = row


class Batch(Records):
    def __init__(self, kind, plan, output=None, resume=None):
        if resume and output:
            raise ValueError("--resume and --output cannot be combined")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.root = Path(resume or output or ROOT / "logs/la_preprocess" / f"{kind}_{stamp}").resolve()
        if not resume:
            try:
                self.root.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                raise FileExistsError(f"{self.root} exists; use --resume or choose a new directory") from exc
            (self.root / "records").mkdir()
        self.lock = (self.root / "batch.lock").open("a+b")
        try:
            try:
                acquire(self.lock)
            except OSError as exc:
                raise RuntimeError(f"batch locked: {self.root}") from exc
            for marker in self.root.glob("active_*.json"):
                if process_group_alive(read(marker)["pgid"]):
                    raise RuntimeError(f"previous worker still running: {marker}")
            expected = dict(kind=kind, plan=plan, environment=fingerprint())
            path = self.root / "plan.json"
            if resume:
                if read(path) != expected:
                    raise ValueError("resume plan, source, build or environment changed")
            else:
                save(path, expected)
            super().__init__(self.root, plan, uuid.uuid4().hex)
        except BaseException:
            self.lock.close()
            raise
        print(f"batch={self.root} saved={len(self.records)}/{len(self.units)}", flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lock.close()

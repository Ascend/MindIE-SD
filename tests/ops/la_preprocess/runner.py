# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Launch isolated workers with an inherited batch lock. The coordinator never imports torch."""

import os
import selectors
import signal
import subprocess
import time

from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import read, save, tee_log
from tests.ops.la_preprocess.batch import Batch
from tests.ops.la_preprocess.cases import case_id, parse, plan_for
from tests.ops.laser_attention.laser_attention_parallel import start_worker
from tests.ops.laser_attention.laser_attention_test_runtime import (
    choose_device,
    device_identity,
    install_signal_handlers,
    process_group_alive,
)


def select_device(requested):
    from tests.ops.a3_device import bind_production_device

    info = bind_production_device(requested)
    import torch
    import mindiesd  # noqa: F401

    from tests.ops.device_support import require_support

    require_support("la_preprocess")
    print(f"requested={requested} device={info}", flush=True)
    return torch.device("npu", info["runtime_ordinal"])


def launch(batch, commands):
    processes = {}
    with selectors.DefaultSelector() as selector:
        try:
            for device, (cmd, log) in commands.items():
                print(f"device={device} log={log} command={cmd}", flush=True)
                gate, release = os.pipe()
                try:
                    process = start_worker(cmd, gate, batch.lock.fileno())
                    marker = batch.root / f"active_{device}.json"
                    processes[device] = (process, marker, log.open("ab"))
                    save(marker, {"pgid": process.pid})
                    selector.register(process.stdout, selectors.EVENT_READ, device)
                    os.write(release, b"1")
                finally:
                    os.close(gate)
                    os.close(release)
            while processes:
                for event, _ in selector.select(timeout=0.2):
                    data = os.read(event.fd, 65536)
                    if not data:
                        selector.unregister(event.fileobj)
                        continue
                    stream = processes[event.data][2]
                    stream.write(data)
                    stream.flush()
                    print(data.decode("utf-8", errors="replace"), end="", flush=True)
                for device, (process, _, _) in processes.items():
                    if process.poll() not in (None, 0) and process.stdout not in selector.get_map():
                        raise subprocess.CalledProcessError(process.returncode, commands[device][0])
                if not selector.get_map() and all(p.returncode == 0 for p, _, _ in processes.values()):
                    break
        finally:
            for process, marker, log in processes.values():
                if process.poll() is None or process_group_alive(process.pid):
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait()
                log.close()
                process.stdout.close()
                if not process_group_alive(process.pid):
                    marker.unlink(missing_ok=True)


def prepare_devices(batch, devices, cases):
    path = batch.root / "devices.json"
    history = read(path) if path.exists() else []
    identities = {str(i): device_identity(i) for i in devices}
    if history and devices == history[-1]["devices"] and identities != history[-1]["identities"]:
        raise ValueError("device mapping or identity changed")
    pending = {u.split(":")[0] for u in batch.units - batch.records.keys()}
    keys = [case_id(c) for c in cases if case_id(c) in pending]
    assignments = {key: devices[i % len(devices)] for i, key in enumerate(keys)}
    current = dict(
        devices=devices, identities=identities, assignments=assignments, started=time.time(), segment=batch.segment
    )
    save(path, history + [current])
    print(f"execution={current}", flush=True)
    return current


def run(kind, execute, summary):
    args, cfg, cases, devices = parse(kind)
    install_signal_handlers()
    if devices is None:
        devices = [choose_device(None)]
    with Batch(kind, plan_for(cfg, cases), args.output, args.resume) as batch:
        with tee_log(batch.root / f"{kind}.log", stderr=True):
            reason = "finished"
            try:
                if any(row["status"] != "PASS" for row in batch.records.values()):
                    raise RuntimeError("previous hard failure; use a new batch after fixing the issue")
                if len(batch.records) == len(batch.units):
                    return
                execution = prepare_devices(batch, devices, cases)
                execute(batch, cases, execution)
                batch.reload()
                if len(batch.records) != len(batch.units) or any(r["status"] != "PASS" for r in batch.records.values()):
                    raise RuntimeError("missing or unsuccessful units")
            except subprocess.CalledProcessError as exc:
                reason = str(exc)
                raise SystemExit(exc.returncode if exc.returncode > 0 else 128 - exc.returncode) from exc
            except BaseException as exc:
                reason = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                batch.reload()
                summary(batch, cases, reason)

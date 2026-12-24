# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Batch planning and subprocess control. Only preflight and worker children open NPUs."""

from contextlib import ExitStack, contextmanager
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

from tests.ops.eagle_split_norm_rope_concat_v2.batch import Batch, automatic, identity, read, save
from tests.ops.eagle_split_norm_rope_concat_v2.cases import (
    FUSED_WARMUP,
    ROOT,
    parse,
    selected,
    suite_name,
    triton_source,
)


def options(args, perf, old=None):
    def resolve(name, default):
        value = getattr(args, name, None)
        if old:
            if value is not None and old[name] != value:
                raise ValueError(f"{name} conflicts with saved plan")
            return old[name]
        return value if value is not None else default

    cases = selected(args, perf, old)
    plan = dict(suite=suite_name(args, old), indices=list(cases), cases=[c.spec() for c in cases.values()])
    if perf:
        source = resolve("triton_file", None) if not args.triton_file else str(args.triton_file.resolve())
        if old and source != old["triton_file"]:
            raise ValueError("--triton-file conflicts with saved plan")
        path = resolve("path", None)
        if source and (path == "v2" or not any(c.index_groups for c in cases.values())):
            raise ValueError("--triton-file requires an indexed measurement")
        if path == "triton" and not source:
            raise ValueError("--path triton requires --triton-file")
        if source:
            triton_source(source)
        plan.update(triton_file=source, path=path)
        plan.update(warmup=resolve("warmup", FUSED_WARMUP), runs=resolve("runs", 3))
    else:
        plan.update(mode=resolve("mode", "all"), stress_runs=resolve("stress_runs", 1000))
    return cases, plan


def phases(plan):
    return ("accuracy", "stress") if plan["mode"] == "all" else (plan["mode"],)


def paths(i, plan):
    if plan.get("path"):
        return (plan["path"],)
    if plan.get("triton_file") and plan["cases"][plan["indices"].index(i)]["index_groups"]:
        return ("v2", "triton")
    return ("v2",)


def units(i, plan):
    if "runs" in plan:
        for path in paths(i, plan):
            for run in range(1, plan["runs"] + 1):
                yield f"{i}-{path}-{run}"
    else:
        if "accuracy" in phases(plan):
            yield f"{i}-accuracy"
        if "stress" in phases(plan):
            yield f"{i}-baseline"
            for run in range(1, plan["stress_runs"] + 1):
                yield f"{i}-stress-{run}"


def schedule(indices, devices):
    return [(device, indices[j :: len(devices)]) for j, device in enumerate(devices) if j < len(indices)]


def protocol(plan):
    return f"msprof op: warmup={plan['warmup']} launch-count=1, Task Duration(us)"


def preview(cases, plan, devices, log):
    perf = "runs" in plan
    log(f"Scenarios={len(cases)} Ascend 950 devices={devices or 'automatic (one)'}")
    if perf:
        runs = plan["runs"]
        log(f"rounds per scenario={runs} total={sum(len(paths(i, plan)) for i in cases) * runs}")
        log(protocol(plan))
    else:
        log(
            f"mode={plan['mode']} stress_runs={plan['stress_runs']} per scene, excluding baseline. "
            "Progress at round end: first, every 10, last or after 30 s."
        )
    for j, (i, c) in enumerate(cases.items()):
        card = devices[j % len(devices)] if devices else "auto"
        log(
            f"device={card} {c.label()} weights={c.weight_shape} eps={c.eps} "
            f"{','.join(c.output_names)}={c.outputs}"
            + (f" paths={paths(i, plan)}" if perf else f" phases={phases(plan)}")
        )


def forward(proc, path, batch):
    with proc.stdout, path.open("a", encoding="utf-8") as stream:
        for line in proc.stdout:
            stream.write(line)
            stream.flush()
            # Keep profiler output intact in msprof.log. Show the public name in the batch log.
            if batch.kind == "perf":
                if re.match(r"\s*tiling[ _]*key\s*[:=]", line, re.I):
                    continue
                line = re.sub(r"(EagleSplitNormRopeConcatV2)_[0-9a-fA-F]{32}_\d+\b", r"\1", line)
            batch.log(line.rstrip())


def execute(batch, commands):
    """Each worker inherits the batch lock. Keep the process group ID if the coordinator is killed."""
    errors = []

    def pump(*args):
        try:
            forward(*args)
        except BaseException as exc:
            errors.append(exc)

    # Stop unfinished process groups before Popen.__exit__ waits for their leaders.
    with ExitStack() as workers, active_workers() as active:
        for cmd, log, device in commands:
            env = dict(os.environ, EAGLE_TEST_DEVICE_RECORD=json.dumps(device["binding"]), PYTHONUNBUFFERED="1")
            kwargs = {"pass_fds": (batch.lock.fileno(),)} if os.name == "posix" else {}
            proc = workers.enter_context(
                subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,
                    **kwargs,
                )
            )
            marker = batch.path / f"active-{proc.pid}.json"
            thread = threading.Thread(target=pump, args=(proc, log, batch))
            active.append((proc, thread, marker))
            save(marker, dict(pid=proc.pid))
            thread.start()
        while active:
            if errors:
                raise errors[0]
            for proc, thread, marker in active.copy():
                status = proc.poll()
                if status is None:
                    continue
                if status:
                    raise subprocess.CalledProcessError(status, proc.args)
                thread.join()
                marker.unlink()
                active.remove((proc, thread, marker))
            if active:
                time.sleep(0.1)
        if errors:
            raise errors[0]


@contextmanager
def active_workers():
    active = []
    try:
        yield active
    finally:
        for proc, thread, marker in active:
            if hasattr(os, "killpg"):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                proc.terminate()
        for proc, thread, marker in active:
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.wait()
            if thread.ident is not None:
                thread.join(timeout=5)
            if hasattr(os, "killpg") and hasattr(signal, "SIGKILL"):
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    marker.unlink(missing_ok=True)
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            elif not thread.is_alive():
                marker.unlink(missing_ok=True)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


def dispatch(kind, run, summary, argv=None):
    if not __debug__:
        raise RuntimeError("Run the suite with Python assertions enabled")
    args = parse(kind, argv)
    perf = kind == "perf"
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("Unset ASCEND_RT_VISIBLE_DEVICES and select a physical card with --device-id")
    if not args.resume:
        cases, plan = options(args, perf)
        if args.dry_run:
            preview(cases, plan, args.devices, print)
            return
    signal.signal(signal.SIGTERM, terminate)
    with Batch(kind, args.output, args.resume) as batch:
        devices = args.devices
        if args.resume:
            old = batch.plan["settings"]
            cases, plan = options(args, perf, old)
            if perf and devices and devices != [d["device"] for d in old["devices"]]:
                raise ValueError("Performance resume must use the original device")
            history = sorted(batch.path.glob("segment-*.json"), key=lambda p: read(p)["start"])
            previous = read(history[-1])["devices"] if history else old["devices"]
            devices = devices or [d["device"] for d in previous]
            if args.dry_run:
                preview(cases, plan, devices, print)
                return
            batch.log(f"Restoring {batch.path} saved units={len(batch.records)}")
        batch.log(f"Batch {batch.path}")
        if not args.resume:
            devices = devices or [automatic(batch if perf else None)]
            cards = [identity(d) for d in devices]
            plan["devices"] = cards
            batch.start(plan)
        expected = {unit for i in cases for unit in units(i, plan)}
        if not batch.records.keys() <= expected:
            raise ValueError("Found a result outside the saved plan")
        pending = [i for i in cases if any(k not in batch.records for k in units(i, plan))]
        preview(cases, plan, devices, batch.log)
        successful = False
        try:
            if pending:
                if args.resume:
                    cards = [identity(d) for d in devices]
                    if (perf or not args.devices) and cards != previous:
                        raise ValueError("Selected device identity changed")
                assignment = schedule(pending, cards)
                batch.history(cards, assignment)
                batch.log(f"Current devices={cards} pending assignment={assignment}")
                run(batch, cases, plan, assignment)
            batch.reload()
            finished = ("PASS", "UNVERIFIED") if perf else ("PASS",)
            if set(batch.records) != expected or any(r["status"] not in finished for r in batch.records.values()):
                raise RuntimeError("Missing or failed units")
            successful = True
        except BaseException as exc:
            batch.reason = f"{type(exc).__name__} {exc}"
            raise
        finally:
            batch.reload()
            summary(batch, cases, plan, successful)


def entry(kind, run, summary):
    try:
        dispatch(kind, run, summary)
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as exc:
        print(exc, file=sys.stderr)
        sys.exit(exc.returncode if exc.returncode > 0 else 128 - exc.returncode)
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

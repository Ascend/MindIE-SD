# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Keep small-shape checkpoints local to the LaPreprocess pytest module."""

from dataclasses import asdict
import os
from pathlib import Path
import signal

import pytest

from tests.ops.a3_device import verify_selected_die, visible_ids
from tests.ops.device_support import current_device_family, selected_device_index, supports
from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import read, table
from tests.ops.la_preprocess.cases import DEFAULT_SEED
from tests.ops.la_preprocess.batch import Batch, HERE
from tests.ops.laser_attention.laser_attention_test_runtime import device_identity


def pytest_configure(config):
    resume = config.getoption("--resume", default=None)
    if not resume or config.option.collectonly:
        return
    saved = read(Path(resume) / "plan.json")
    if saved["kind"] != "small" or saved["plan"].get("operator") != "la_preprocess":
        raise pytest.UsageError("expected a LaPreprocess small-shape batch")
    plan = config._la_saved = saved["plan"]
    if "MINDIE_TEST_DEVICE_ID" not in os.environ:
        os.environ["MINDIE_TEST_DEVICE_ID"] = str(plan["device"])
        config.add_cleanup(lambda: os.environ.pop("MINDIE_TEST_DEVICE_ID", None))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    local = [item for item in items if item.path.parent.resolve() == HERE]
    if not local or config.option.collectonly:
        return
    family = current_device_family()
    if not supports("la_preprocess", family):
        if hasattr(config, "_la_saved"):
            raise pytest.UsageError("cannot resume on an unsupported device")
        return
    device = selected_device_index()
    ids = visible_ids()
    identity = (
        verify_selected_die(device) if family == "A3" else device_identity(device if ids is None else ids[device])
    )
    units = [item.nodeid for item in local]
    saved = getattr(config, "_la_saved", None)
    if saved and not (config.option.keyword or config.option.markexpr) and set(saved["units"]).issubset(units):
        units = saved["units"]
    plan = dict(
        operator="la_preprocess",
        device=device,
        identity=identity,
        units=units,
        cases={
            item.nodeid: asdict(item.callspec.params["case"])
            for item in local
            if item.nodeid in units and hasattr(item, "callspec")
        },
        seed=DEFAULT_SEED,
        metric="exact bits + zero padding + FP16 mixed tolerance",
    )
    try:
        batch = Batch("small", plan, resume=config.getoption("--resume"))
    except (OSError, RuntimeError, ValueError) as exc:
        raise pytest.UsageError(str(exc)) from exc
    config.add_cleanup(batch.lock.close)
    config._la_batch = batch
    config._la_signal = None
    config._la_reports = {}
    failed = any(row["status"] != "PASS" for row in batch.records.values())
    done = [item for item in local if failed or item.nodeid not in batch.units or item.nodeid in batch.records]
    items[:] = [item for item in items if item not in done]
    config.hook.pytest_deselected(items=done)

    def interrupt(signum, frame):
        config._la_signal = signum
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(sig, interrupt)
        config.add_cleanup(lambda s=sig, handler=previous: signal.signal(s, handler))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    config = item.config
    batch = getattr(config, "_la_batch", None)
    if batch is None or item.nodeid not in batch.units or config._la_signal:
        return
    reports = config._la_reports.setdefault(item.nodeid, [])
    reports.append(report)
    if report.when != "teardown":
        return
    failed = [r.longreprtext for r in reports if r.failed]
    status = "FAIL" if failed else "SKIP" if any(r.skipped for r in reports) else "PASS"
    batch.commit(
        item.nodeid,
        batch.plan["device"],
        status=status,
        seconds=sum(r.duration for r in reports),
        metrics=dict(item.user_properties),
        failures=failed,
        log=report.sections,
    )


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    batch = getattr(config, "_la_batch", None)
    if batch is None:
        return
    batch.reload()
    rows = [("Status", "Seconds", "Case")]
    details = []
    for unit in batch.plan["units"]:
        row = batch.records.get(unit)
        if row is None:
            rows.append(("PARTIAL", "-", unit))
            continue
        rows.append((row["status"], f"{row['seconds']:.4f}", unit))
        details.append(f"{unit} {row['metrics']} {row['failures']}")
    passed = len(batch.records) == len(batch.units) and all(r["status"] == "PASS" for r in batch.records.values())
    if config._la_signal:
        session.exitstatus = 128 + config._la_signal
    elif exitstatus in (0, pytest.ExitCode.NO_TESTS_COLLECTED):
        session.exitstatus = 0 if passed else 1
    state = "COMPLETE" if passed and not session.exitstatus else "PARTIAL"
    lines = [
        f"{state} exit={int(session.exitstatus)} saved={len(batch.records)}/{len(batch.units)} batch={batch.root}",
        *table(rows),
        *details,
    ]
    if not batch.records:
        lines.append("No completed results")
    text = "\n".join(lines) + "\n"
    (batch.root / "final_summary.txt").write_text(text, encoding="utf-8")
    with (batch.root / "accuracy.log").open("a", encoding="utf-8") as stream:
        stream.write(text)
    print(text, end="", flush=True)

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Record only this directory's selected tests, after pytest has applied -k and -m."""

import hashlib
import os
from pathlib import Path
import signal

import pytest

from tests.ops.device_support import current_device_family, init_test_device, require_support, supports
from tests.ops.eagle_split_norm_rope_concat_v2.batch import Batch, small_identity
from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP, Case


@pytest.fixture(scope="module", name="device")
def device_fixture():
    selected = init_test_device()
    require_support(OP)
    import mindiesd
    import torch

    assert callable(getattr(torch.ops.mindiesd, OP).default), f"Missing default overload for mindiesd::{OP}"
    return selected


def key(node):
    return hashlib.sha256(node.encode()).hexdigest()


def interrupt(signum, frame):
    pytest.exit(f"V2 test batch interrupted by signal {signum}", returncode=128 + signum)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    local = [i for i in items if i.path.parent == Path(__file__).parent]
    if not local or config.option.collectonly:
        return
    resume = config.getoption("--resume")
    if not resume:
        ordinal = init_test_device().index
        if not supports(OP, current_device_family()):
            for item in local:
                item.add_marker(pytest.mark.skip(reason="EagleSplitNormRopeConcatV2 requires Ascend 950"))
            return
    batch = Batch("small", resume=resume)
    config._snrc_v2_batch = batch
    config.add_cleanup(batch.close)
    nodes = [i.nodeid for i in local]
    route = os.environ.get("EAGLE_CHECK_HOST_ROUTE")
    if route not in (None, "0", "1"):
        raise pytest.UsageError("EAGLE_CHECK_HOST_ROUTE must be 0 or 1")
    if batch.resuming:
        saved = batch.plan["settings"]
        if route is not None and (route == "1") != saved["check_host_route"]:
            raise pytest.UsageError("Changing EAGLE_CHECK_HOST_ROUTE requires a new small batch")
        if nodes != saved["nodes"] and not set(saved["nodes"]).issubset(nodes):
            raise pytest.UsageError("Resume the same test selection or the entire V2 test file")
        nodes = saved["nodes"]
        if any(key(node) not in batch.records for node in nodes):
            ordinal = saved["device"]["runtime_ordinal"]
            if "MINDIE_TEST_DEVICE_ID" not in os.environ:
                os.environ["MINDIE_TEST_DEVICE_ID"] = str(ordinal)
                config.add_cleanup(lambda: os.environ.pop("MINDIE_TEST_DEVICE_ID", None))
            if small_identity(init_test_device().index) != saved["device"]:
                raise pytest.UsageError("Small-shape resume requires the original device and die")
        batch.log(f"Saved progress {len(batch.records)}/{len(nodes)}")
    else:
        device = small_identity(ordinal)
        params = {}
        for item in local:
            args = getattr(getattr(item, "callspec", None), "params", {})
            params[item.nodeid] = {k: v.spec() if isinstance(v, Case) else v for k, v in args.items()}
        batch.start(dict(nodes=nodes, device=device, parameters=params, check_host_route=route == "1"))
    if len(batch.records) != len(nodes):
        batch.history([batch.plan["settings"]["device"]], nodes)
    if len(local) == len(items):
        # Leave other operators' signal and exit handling untouched during a combined run.
        previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}

        def restore_signals():
            for sig, handler in previous.items():
                signal.signal(sig, handler)

        config.add_cleanup(restore_signals)
    skip = [i for i in local if i.nodeid not in nodes or key(i.nodeid) in batch.records]
    items[:] = [i for i in items if i not in skip]
    config.hook.pytest_deselected(items=skip)
    batch.log(f"V2 small batch {batch.path} device={batch.plan['settings']['device']} selected={len(nodes)}")
    config._snrc_v2_finished = not items and len(batch.records) == len(nodes)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    result = yield
    batch = getattr(item.config, "_snrc_v2_batch", None)
    if batch is None or item.path.parent != Path(__file__).parent:
        return
    report = result.get_result()
    if report.when == "call" and report.passed:
        item._snrc_status = ("PASS", "")
    if report.failed or report.skipped:
        item._snrc_status = ("FAIL" if report.failed else "SKIP", str(report.longrepr))
    if report.when == "teardown" and hasattr(item, "_snrc_status"):
        status, detail = item._snrc_status
        batch.commit(
            key(item.nodeid),
            batch.plan["settings"]["device"],
            status,
            node=item.nodeid,
            details=detail,
            properties=list(item.user_properties),
        )


def pytest_sessionfinish(session, exitstatus):
    batch = getattr(session.config, "_snrc_v2_batch", None)
    if batch is None or not batch.plan:
        return
    nodes = batch.plan["settings"]["nodes"]
    rows = [("Test", "Status", "Metrics")]
    for node in nodes:
        record = batch.records.get(key(node), {})
        properties = dict(record.get("properties", []))
        metrics = properties.get("metrics", {})
        scores = [
            f"{name} match={m['matched']:.6g} max={m['max_abs']:.6g} cos={m['cosine']:.6g} ratio={m['norm_ratio']:.6g}"
            for name, m in metrics.items()
            if "matched" in m
        ]
        if metrics.get("V", {}).get("exact"):
            scores.append("V exact")
        if metrics.get("K_cache", {}).get("exact"):
            scores.append("K_cache exact")
        if metrics.get("K_cache", {}).get("absent"):
            scores.append("K_cache None")
        if "graph_count" in properties:
            scores.append(f"captures={properties['graph_count']}")
        if "host_route" in properties:
            scores.append(f"Host={properties['host_route']}")
        rows.append((node, record.get("status", "PARTIAL"), " ".join(scores) or "-"))
    passed = all(row[1] in ("PASS", "SKIP") for row in rows[1:])
    batch.report(rows, passed)
    if exitstatus == 5 and getattr(session.config, "_snrc_v2_finished", False) and passed:
        session.exitstatus = 0

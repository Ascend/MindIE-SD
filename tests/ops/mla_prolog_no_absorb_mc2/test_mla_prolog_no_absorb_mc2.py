# SPDX-License-Identifier: Apache-2.0
import importlib
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch
from torch.distributed.elastic.utils.distributed import get_free_port

op = importlib.import_module("mindiesd.layers.mla_prolog_no_absorb_mc2")


def test_sequence_shape(tmp_path):
    cann = os.getenv("ASCEND_HOME_PATH")
    if not cann:
        if os.getenv("MINDIESD_TEST_REQUIRE_MC2") == "1":
            pytest.fail("set ASCEND_HOME_PATH for the MC2 host tests")
        pytest.skip("requires CANN headers")
    source = Path(__file__).resolve()
    root = source.parents[3] / "csrc" / "ops" / "mla_prolog_no_absorb_mc2"
    binary = tmp_path / "test_sequence_shape"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            f"-I{cann}/include",
            f"-I{root}/op_kernel",
            f"-I{root}/op_host",
            str(source.with_name("test_sequence_shape.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def _run_cp2(driver, timeout=240, grace=5):
    # Own both ranks directly: killing torchrun alone can leave HCCL workers alive.
    cmd = [sys.executable, str(driver), "--small"]
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(get_free_port()), WORLD_SIZE="2")
    workers = []
    deadline = time.monotonic() + timeout
    with ExitStack() as stack:
        try:
            for rank in ("0", "1"):
                rank_env = dict(env, RANK=rank, LOCAL_RANK=rank)
                workers.append(stack.enter_context(subprocess.Popen(cmd, env=rank_env)))
            while True:
                codes = [worker.poll() for worker in workers]
                for code in codes:
                    if code:
                        raise subprocess.CalledProcessError(code, cmd)
                if None not in codes:
                    return
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                time.sleep(0.1)
        finally:
            _reap_workers(workers, grace)


def _reap_workers(workers, grace):
    for worker in workers:
        if worker.poll() is None:
            worker.terminate()
    deadline = time.monotonic() + grace
    for worker in workers:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            break
    for worker in workers:
        if worker.poll() is None:
            worker.kill()
    for worker in workers:
        worker.wait(timeout=grace)


def test_cp2_timeout_reaps_workers(tmp_path):
    driver = tmp_path / "blocked.py"
    driver.write_text(
        "import os, signal, time\n"
        "from pathlib import Path\n"
        "if os.environ['RANK'] == '1':\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "Path(__file__).with_suffix('.' + os.environ['RANK']).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_cp2(driver, timeout=3, grace=1)
    for rank in ("0", "1"):
        pid = int(driver.with_suffix("." + rank).read_text(encoding="utf-8"))
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_cp2_small():
    if os.getenv("MINDIESD_TEST_REQUIRE_MC2") == "1":
        assert op.is_available(), "MC2 was requested but the schema is missing"
        assert torch.npu.device_count() >= 2, "MC2 requires two visible NPUs"
    elif not op.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires the optional MC2 operator and two NPUs")
    driver = Path(__file__).resolve().parents[1] / "plugin" / "mla_prolog_no_absorb_mc2_cp2.py"
    _run_cp2(driver)

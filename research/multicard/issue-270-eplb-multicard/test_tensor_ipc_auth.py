#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise tensor storage IPC with an independently started EPLB worker."""

import ast
import json
import logging
import multiprocessing
import os
import queue
import socket
import subprocess
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.eplb.test_scheduler_auth import AuthTestManager, load_auth_functions  # noqa: E402

UPLOAD = queue.Queue()
INSTRUCTION = queue.Queue()
AuthTestManager.register("get_upload_queues", callable=lambda rank: UPLOAD)
AuthTestManager.register("get_instruction_queues", callable=lambda rank: INSTRUCTION)


def load_worker_connect(auth):
    source = ROOT / "mindiesd/eplb/task_manager.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "connect_to_schedule_manager"
    ]
    from multiprocessing.connection import AuthenticationError

    namespace = {
        "multiprocessing": multiprocessing,
        "AuthenticationError": AuthenticationError,
        "logger": logging.getLogger("tensor-ipc-auth-test"),
        "get_manager_client": auth["get_manager_client"],
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["connect_to_schedule_manager"]


def worker_main(port, key):
    torch.multiprocessing.set_sharing_strategy("file_descriptor")
    before = bytes(multiprocessing.current_process().authkey)
    connect = load_worker_connect(load_auth_functions())
    instruction, upload = connect(0, "127.0.0.1", port, key)
    received = instruction.get(timeout=10)
    expected = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    if not torch.equal(received, expected):
        raise AssertionError("scheduler tensor payload changed")
    upload.put(received + 1)
    if instruction.get(timeout=10) != "verified":
        raise AssertionError("worker tensor reply was not verified")
    print(json.dumps({"status": "passed", "independent_initial_key": before != key.encode()}))


class TestTensorIpcAuth(unittest.TestCase):
    def test_independent_worker_receives_and_returns_tensor(self):
        previous_strategy = torch.multiprocessing.get_sharing_strategy()
        self.addCleanup(torch.multiprocessing.set_sharing_strategy, previous_strategy)
        torch.multiprocessing.set_sharing_strategy("file_descriptor")
        auth = load_auth_functions()
        original_key = bytes(multiprocessing.current_process().authkey)
        self.addCleanup(setattr, multiprocessing.current_process(), "authkey", original_key)
        key = "eplb-tensor-ipc-regression"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        auth["start_manager_server"](("127.0.0.1", port), key)
        expected = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        INSTRUCTION.put(expected)
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(ROOT)
        )
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(port), key],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            response = UPLOAD.get(timeout=20)
            self.assertTrue(torch.equal(response, expected + 1))
            INSTRUCTION.put("verified")
            stdout, stderr = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 0, stderr)
            record = json.loads(stdout)
            self.assertEqual(record["status"], "passed")
            self.assertTrue(record["independent_initial_key"])
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

    def test_failed_connection_preserves_process_authkey(self):
        auth = load_auth_functions()
        key = bytes(multiprocessing.current_process().authkey)
        from unittest import mock

        manager = mock.Mock()
        manager.connect.side_effect = OSError("fixture connection failed")
        with (
            mock.patch.dict(auth, {"get_manager_client": mock.Mock(return_value=manager)}),
            self.assertRaisesRegex(OSError, "fixture connection failed"),
        ):
            load_worker_connect(auth)(0, "127.0.0.1", 1, "unused-test-key")
        self.assertEqual(bytes(multiprocessing.current_process().authkey), key)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker_main(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

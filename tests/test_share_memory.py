#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
import sys
import os
import zmq
import torch
from torch import nn
from unittest.mock import MagicMock, call
import logging

from device import DEVICE_ID
import mindiesd.share_memory as msm

from mindiesd.share_memory import (
    ShareMemoryManager,
    init_share_memory,
    get_share_memory_manager,
    share_memory,
    _check_device_and_dtype,
    manager as global_manager,
)

# broadcast_handle now exchanges raw bytes via safe_dumps/safe_loads instead of
# ZMQ's send_pyobj/recv_pyobj, so the socket mocks must return serialized bytes.
from mindiesd.utils.safe_pickle import safe_dumps, safe_loads

mock_zmq_ctx = MagicMock(spec=zmq.Context)
msm.ZMQ_CONTEXT = mock_zmq_ctx

_PREVIOUS_LOGGING_DISABLE_LEVEL = logging.root.manager.disable
logging.disable(logging.CRITICAL)
os.environ["ZMQ_DISABLE_IPV6"] = "1"
os.environ["ASCEND_SIMULATOR"] = "1"


def tearDownModule():
    logging.disable(_PREVIOUS_LOGGING_DISABLE_LEVEL)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestShareMemoryManager(unittest.TestCase):
    def setUp(self):
        global global_manager
        self.original_manager = global_manager
        global_manager = None

        self.mock_socket = MagicMock()
        self.mock_socket.setsockopt.return_value = None
        # recv() now returns SafeUnpickler-serialized bytes (the NPU share handle).
        # 握手协议需要按轮次返回 READY / RECV_OK：固定返回整数值会让新握手无限等待（无超时的 mock）
        self.mock_socket.recv.side_effect = [
            b"READY:1:1",
            b"RECV_OK:1:1",
            safe_dumps((2, 123456)),
            b"READY:2:1",
            b"RECV_OK:2:1",
        ]
        mock_zmq_ctx.socket.return_value = self.mock_socket

        self.mock_socket.reset_mock()
        # reset_mock clears side_effect too, so re-arm it after reset.
        self.mock_socket.recv.side_effect = [
            b"READY:1:1",
            b"RECV_OK:1:1",
            safe_dumps((2, 123456)),
            b"READY:2:1",
            b"RECV_OK:2:1",
        ]

        self.device_id = 0
        self.world_size = 3
        self.default_master_addr = "127.0.0.1"
        self.default_base_port = 5555

    def tearDown(self):
        global global_manager
        global_manager = self.original_manager

    def test_manager_init_rank0(self):
        manager = ShareMemoryManager(
            instance_world_size=self.world_size,
            instance_id=0,
        )
        self.assertEqual(manager.instance_world_size, self.world_size)
        self.assertEqual(manager.instance_id, 0)
        self.assertEqual(manager.master_addr, self.default_master_addr)
        self.assertEqual(manager.base_port, self.default_base_port)
        self.assertTrue(manager.is_master)

    def test_manager_init_rank1(self):
        manager = ShareMemoryManager(
            instance_world_size=self.world_size, instance_id=1, master_addr="192.168.1.100", base_port=6666
        )
        self.assertEqual(manager.instance_id, 1)
        self.assertFalse(manager.is_master)
        self.assertEqual(manager.master_addr, "192.168.1.100")
        self.assertEqual(manager.base_port, 6666)

    def test_broadcast_handle_master(self):
        # 确认协议：握手收 READY → 发送 (seq, handle) 帧 → 收 RECV_OK
        self.mock_socket.recv.side_effect = [b"READY:1:1", b"RECV_OK:1:1"]
        manager = ShareMemoryManager(instance_world_size=2, instance_id=0)

        ret_handle = manager.broadcast_handle(99999)

        self.assertEqual(ret_handle, 99999)
        # Master 广播的帧是 (seq, handle)，经 safe_dumps 序列化
        sent = [c.args[0] for c in self.mock_socket.send.call_args_list if c.args and isinstance(c.args[0], bytes)]
        payloads = [p for p in sent if b"RECV_OK" not in p and p != b"ACK"]
        self.assertTrue(payloads, "应发送过一次负载帧")
        # R9-5（仍存在）：必须同时校验 **seq** 与 handle —— 此前只比第 2 项，
        # 若把首轮误编码成第二轮序号（seq 不递增）也照样通过。
        seq, handle = safe_loads(payloads[0])
        self.assertEqual(seq, 1, "首轮的帧序号应为 1")
        self.assertEqual(handle, 99999, "帧内 handle 应与传入一致")

    def test_broadcast_handle_slave(self):
        # 确认协议：slave 收 (seq=1, handle) 帧，回 READY:{seq}:{sid} 与 RECV_OK:{seq}:{sid}
        self.mock_socket.recv.side_effect = [b"ACK", safe_dumps((1, 123456)), b"ACK"]
        manager = ShareMemoryManager(instance_world_size=2, instance_id=1)

        ret_handle = manager.broadcast_handle(None)

        self.assertEqual(ret_handle, 123456)
        self.mock_socket.setsockopt.assert_has_calls([call(zmq.SUBSCRIBE, b""), call(zmq.RCVTIMEO, 5000)])
        sent = [c.args[0] for c in self.mock_socket.send.call_args_list if c.args]
        self.assertIn(b"READY:1:1", sent)
        self.assertIn(b"RECV_OK:1:1", sent)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestGetShareMemoryManager(unittest.TestCase):
    def setUp(self):
        global global_manager
        self.original_manager = global_manager
        global_manager = None
        msm.manager = None

    def tearDown(self):
        global global_manager
        global_manager = self.original_manager

    def test_singleton_pattern(self):
        manager1 = init_share_memory(instance_world_size=4, instance_id=0, master_addr="192.168.1.100", base_port=6666)
        self.assertIsInstance(manager1, ShareMemoryManager)

        manager2 = get_share_memory_manager()
        self.assertIs(manager1, manager2)

    def test_init_without_required_params(self):
        with self.assertRaises(msm.ParametersInvalid) as ctx:
            get_share_memory_manager()
        self.assertIn("ShareMemoryManager has not been initialized", str(ctx.exception))

    def test_dynamic_config_addr_port(self):
        manager = init_share_memory(instance_world_size=2, instance_id=0, master_addr="10.0.0.5", base_port=7777)
        self.assertEqual(manager.master_addr, "10.0.0.5")
        self.assertEqual(manager.base_port, 7777)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestMemoryShareTo(unittest.TestCase):
    def setUp(self):
        # R2-3：本类此前沿用旧协议的固定响应（recv 恒返回 safe_dumps(123456)），
        # 新握手只接受合法 READY → 会无限等待；且直接给 global_manager 赋值、未做单例隔离。
        # 现在：按轮次准备响应（签名轮 + 每个参数的 READY/RECV_OK），并用 saved manager 恢复。
        self.device = f'npu:{DEVICE_ID}'
        self.dtype = torch.float16

        self._saved_manager = msm.manager
        msm.manager = None
        self.mock_socket = MagicMock()
        self.mock_socket.setsockopt.return_value = None
        # 三轮：签名轮 + weight + bias（每轮 READY:{seq}:1 + RECV_OK:{seq}:1）
        self._replies = []
        for seq in (1, 2, 3):
            self._replies.append(b"READY:%d:1" % seq)
            self._replies.append(b"RECV_OK:%d:1" % seq)
        self.mock_socket.recv.side_effect = list(self._replies) * 5
        mock_zmq_ctx.socket.return_value = self.mock_socket
        # 只通过 msm.manager 设置本类的管理器（不污染全局 global_manager）
        msm.manager = ShareMemoryManager(instance_world_size=2, instance_id=0)

    def tearDown(self):
        msm.manager = self._saved_manager

    def test_share_memory_basic(self):
        module = nn.Linear(10, 10).cpu()
        result_module = share_memory(module, device=self.device, dtype=self.dtype)

        self.assertIs(result_module, module)
        self.assertEqual(next(module.parameters()).dtype, self.dtype)

    def test_share_memory_cpu_fallback(self):
        module = nn.Linear(5, 5).cpu()
        result_module = share_memory(module, device="cpu")
        self.assertIsInstance(result_module, nn.Linear)
        self.assertEqual(next(result_module.parameters()).device, torch.device("cpu"))


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestCheckDeviceDtype(unittest.TestCase):
    def test_check_device_dtype_npu_match(self):
        module = nn.Linear(10, 10).to(f'npu:{DEVICE_ID}')
        target_device = torch.device(f'npu:{DEVICE_ID}')

        should_fallback, result, _, _ = _check_device_and_dtype(module, target_device, torch.float16)
        self.assertTrue(should_fallback)
        self.assertIs(result, module)

    def test_check_invalid_dtype(self):
        module = nn.Linear(5, 5).cpu()
        target_device = torch.device(f'npu:{DEVICE_ID}')

        with self.assertRaises(msm.ParametersInvalid):
            _check_device_and_dtype(module, target_device, torch.int32)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestAllInOnePipeline(unittest.TestCase):
    def setUp(self):
        """R2-3：全流程测试需要独立 socket 桩，按轮次提供 READY / RECV_OK。

        新握手只接受合法 READY，旧的固定 MagicMock 返回值会让确认前无限等待
        （recv() 既不返回合法 READY 也不抛 zmq.Again）。
        """
        self.sock = MagicMock()
        self.sock.setsockopt.return_value = None
        # 轮次 1: 参数清单签名；轮次 2/3: Linear 的 weight/bias 各一轮
        replies = []
        for seq in (1, 2, 3):
            replies.append(b"READY:%d:1" % seq)
            replies.append(b"RECV_OK:%d:1" % seq)
        self.sock.recv.side_effect = replies * 10
        mock_zmq_ctx.socket.return_value = self.sock

    def test_full_pipeline(self):
        manager = init_share_memory(
            instance_world_size=2,
            instance_id=0,
        )
        self.assertIsInstance(manager, ShareMemoryManager)

        model = nn.Linear(10, 10)
        model = share_memory(model, device="npu:0", dtype=torch.bfloat16)

        self.assertIsInstance(model, nn.Linear)
        self.assertTrue(next(model.parameters()).is_npu)


if __name__ == '__main__':
    unittest.main(verbosity=2)

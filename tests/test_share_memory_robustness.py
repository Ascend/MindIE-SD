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

"""CPU-runnable robustness tests for mindiesd/share_memory.py (issue #119).

All tests mock ``torch.npu`` and the ZMQ context, so they run under
``MINDIE_TEST_MODE=CPU`` without NPU hardware (same mock pattern as
``test_share_memory.py``; see PR #687 lesson: tests must actually run on CPU CI).
"""

import os
import unittest

import zmq
import torch
from torch import nn
from unittest.mock import MagicMock, call

import mindiesd.share_memory as msm
from mindiesd.share_memory import ShareMemoryManager, share_memory, _check_device_and_dtype

from mindiesd.utils.safe_pickle import safe_dumps

mock_zmq_ctx = MagicMock(spec=zmq.Context)

os.environ.setdefault("ZMQ_DISABLE_IPV6", "1")


class _TorchShim:
    """只在 ``mindiesd.share_memory`` 命名空间内替换 ``torch`` 名（上游 DeviceTorch 同款思路）。

    产品代码里的 ``torch.device("npu:N")`` 由 shim 映射为 privateuseone（纯 CPU 也可构造），
    不触碰全局 ``torch``——绝不用 rename_privateuse1_backend：那是全局且不可撤销的注册表
    改名，会污染同进程其它测试（实测让 23 个 compilation 用例因 Tensor.is_npu 失败）。
    """

    class _Npu:  # noqa: D106 - 仅作属性容器
        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def empty_cache():
            return None

    npu = _Npu()

    @staticmethod
    def device(spec):
        if isinstance(spec, str) and spec.startswith("npu"):
            idx = spec.split(":", 1)[1] if ":" in spec else "0"
            return torch.device(f"privateuseone:{idx}")
        return torch.device(spec)

    def __getattr__(self, name):
        return getattr(torch, name)


def npu_dev(index=0):
    """测试侧构造 npu 设备对象（与产品代码经 shim 得到的对象一致）。"""
    return _TorchShim.device(f"npu:{index}")


def _install_torch_shim(case):
    case._saved_torch = msm.torch
    msm.torch = _TorchShim()


def _restore_torch_shim(case):
    saved = getattr(case, "_saved_torch", None)
    if saved is not None:
        msm.torch = saved
        case._saved_torch = None


# issue #119 要求的反序列化上限（与实现常量一致）
EXPECTED_FRAME_CAP = 1 << 20


def make_mock_socket(recv_seq=None):
    sock = MagicMock()
    sock.setsockopt.return_value = None
    sock.close.return_value = None
    if recv_seq is not None:
        sock.recv.side_effect = list(recv_seq)
    else:
        sock.recv.return_value = safe_dumps(123456)
    return sock


class TestArgumentValidation(unittest.TestCase):
    """⑥ init/构造参数校验。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_ctx = msm.ZMQ_CONTEXT
        msm.manager = None
        msm.ZMQ_CONTEXT = mock_zmq_ctx  # 借用本文件的 mock（不与同仓其他测试文件争夺模块级全局）
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = make_mock_socket()

    def tearDown(self):
        msm.ZMQ_CONTEXT = self.orig_ctx
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def _construct(self, **kwargs):
        args = {"instance_world_size": 2, "instance_id": 0}
        args.update(kwargs)
        return ShareMemoryManager(**args)

    def test_invalid_world_size(self):
        for bad in (0, -1, "2", 2.0, True):
            with self.assertRaises(msm.ParametersInvalid, msg=f"world_size={bad!r}"):
                self._construct(instance_world_size=bad)

    def test_invalid_instance_id(self):
        for bad in (-1, 2, 5, "0", None):
            with self.assertRaises(msm.ParametersInvalid, msg=f"instance_id={bad!r}"):
                self._construct(instance_id=bad)

    def test_invalid_master_addr(self):
        for bad in ("", "   ", None, 123):
            with self.assertRaises(msm.ParametersInvalid, msg=f"master_addr={bad!r}"):
                self._construct(master_addr=bad)

    def test_invalid_base_port(self):
        for bad in (0, -1, 65536, 70000, "5555"):
            with self.assertRaises(msm.ParametersInvalid, msg=f"base_port={bad!r}"):
                self._construct(base_port=bad)

    def test_valid_boundary_accepted(self):
        mgr = self._construct(instance_world_size=3, instance_id=2, master_addr=" 10.0.0.5 ", base_port=65535 - 101)
        self.assertTrue(mgr.is_master is False)
        self.assertEqual(mgr.master_addr, "10.0.0.5")  # strip 归一化


class TestPortConflictDetection(unittest.TestCase):
    """⑤ 端口冲突检测：bind 失败转 ParametersInvalid；推导端口范围校验。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_ctx = msm.ZMQ_CONTEXT
        msm.manager = None

    def tearDown(self):
        msm.ZMQ_CONTEXT = self.orig_ctx
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def test_bind_conflict_raises_parameters_invalid(self):
        real_ctx = zmq.Context()
        msm.ZMQ_CONTEXT = real_ctx
        port = 17301
        occupier = real_ctx.socket(zmq.REP)
        occupier.bind(f"tcp://127.0.0.1:{port}")
        try:
            with self.assertRaises(msm.ParametersInvalid) as ctx:
                ShareMemoryManager(instance_world_size=2, instance_id=0, base_port=port - 101)
            self.assertIn(str(port), str(ctx.exception))  # 错误信息含端口，可诊断
        finally:
            occupier.close(linger=0)
            real_ctx.term()

    def test_pub_conflict_rolls_back_rep_socket(self):
        """P2 回归：rep 绑定成功、pub 失败时，已绑定的 rep 必须被回滚关闭（不再泄漏）。"""
        real_ctx = zmq.Context()
        msm.ZMQ_CONTEXT = real_ctx
        port = 17311
        occupier = real_ctx.socket(zmq.PUB)  # 占住 pub 端口（rep 端口相邻且空闲）
        occupier.bind(f"tcp://127.0.0.1:{port}")
        try:
            with self.assertRaises(msm.ParametersInvalid):
                ShareMemoryManager(instance_world_size=2, instance_id=0, base_port=port - 100)
            # 回滚验证：rep 端口（base+101 = port+1）应已释放——若 rep 泄漏仍占用，重绑定将失败
            # R2-5：probe 的关闭用独立 try/finally 保证；绑定失败也不阻塞 term
            probe = real_ctx.socket(zmq.REP)
            try:
                probe.bind(f"tcp://127.0.0.1:{port + 1}")
            finally:
                probe.close(linger=0)
        finally:
            occupier.close(linger=0)
            real_ctx.destroy(linger=0)  # 用 destroy 兜底：残留 socket 不会让清理永久阻塞

    def test_derived_port_range_checked(self):
        # base_port 合法但 pub_port/base+100+device 越界（base=65535-100 → rep=65536 越界）
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = make_mock_socket()
        msm.ZMQ_CONTEXT = mock_zmq_ctx
        with self.assertRaises(msm.ParametersInvalid):
            ShareMemoryManager(instance_world_size=2, instance_id=0, base_port=65535 - 100)


class TestDeserializationCap(unittest.TestCase):
    """④ 反序列化内存上限：MAXMSGSIZE + 显式长度双闸。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_ctx = msm.ZMQ_CONTEXT
        msm.manager = None
        msm.ZMQ_CONTEXT = mock_zmq_ctx
        mock_zmq_ctx.reset_mock()
        self.sock = make_mock_socket()
        mock_zmq_ctx.socket.return_value = self.sock

    def tearDown(self):
        msm.ZMQ_CONTEXT = self.orig_ctx
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def test_sub_socket_sets_maxmsgsize(self):
        ShareMemoryManager(instance_world_size=2, instance_id=1)
        self.assertIn(call(zmq.MAXMSGSIZE, EXPECTED_FRAME_CAP), self.sock.setsockopt.call_args_list)

    def test_oversized_frame_rejected_before_safe_loads(self):
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        big = b"x" * (EXPECTED_FRAME_CAP + 1)
        self.sock.recv.side_effect = [b"ACK", big]  # req.recv(ACK) → sub.recv(超限帧)
        with self.assertRaises(msm.ParametersInvalid):
            mgr.broadcast_handle(None)


class TestBroadcastConfirmProtocol(unittest.TestCase):
    """③ 重发+确认协议：PUB 慢加入者防护。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_ctx = msm.ZMQ_CONTEXT
        self.sock = None
        msm.manager = None
        msm.ZMQ_CONTEXT = mock_zmq_ctx

    def tearDown(self):
        msm.ZMQ_CONTEXT = self.orig_ctx
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def test_master_resends_until_all_confirmed(self):
        self.sock = make_mock_socket(recv_seq=[b"READY:1:1", b"READY:1:2", b"RECV_OK:1:1", b"RECV_OK:1:2"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)

        ret = mgr.broadcast_handle((1, 2, 3))

        self.assertEqual(ret, (1, 2, 3))
        # 即时确认下应恰发送一次（收满即止，无 trailing 重发）；慢加入者由重发循环兜底
        sends = [
            c for c in self.sock.send.call_args_list if c.args and isinstance(c.args[0], bytes) and len(c.args[0]) > 8
        ]
        self.assertEqual(len(sends), 1)
        # 每条 REQ 消息都回了 ACK（READY×2 + RECV_OK×2 = 4 次）
        acks = [c for c in self.sock.send.call_args_list if c.args == (b"ACK",)]
        self.assertEqual(len(acks), 4)

    def test_master_stashes_next_round_ready_during_confirm(self):
        """评审①回归：确认阶段收到"未来轮 READY"（快进 slave）必须暂存，不得当本轮确认消费。

        失败链（修复前）：world_size=3 时，先完成的 slave A 会在 master 仍等 B 的 RECV_OK
        期间投递下一轮 READY；若该 READY 被当作普通消息消费而不暂存，下一轮 _wait_ready
        只等到 world_size-2 个 READY，最终 master 抛 "Master timeout waiting for child
        processes ready"，同时 slave A 在 sub_socket.recv() 抛 "timeout waiting for share handle"。
        """
        self.sock = make_mock_socket(
            recv_seq=[
                b"READY:1:1",
                b"READY:1:2",
                b"RECV_OK:1:1",
                b"READY:2:1",  # ← A 提前进入下一轮（本轮确认阶段收到）
                b"RECV_OK:1:2",
            ]
        )
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)

        ret = mgr.broadcast_handle((1, 2, 3))

        self.assertEqual(ret, (1, 2, 3), "本轮应正常完成，不得因未来轮 READY 而超时")
        self.assertIn("1", mgr._ready_stash, "A 的下一轮 READY 必须被暂存，否则下一轮会重复等待并超时")
        # 本轮只需 2 个 confirmed，A(1) 先到、B(2) 后到
        self.assertEqual(len(mgr._ready_stash), 1)

    def test_next_round_consumes_stashed_ready(self):
        """评审①回归（续）：暂存的未来轮 READY 必须被下一轮 _wait_ready 消费，不重复等待。"""
        self.sock = make_mock_socket(
            recv_seq=[
                b"READY:1:1",
                b"READY:1:2",
                b"RECV_OK:1:1",
                b"READY:2:1",  # 本轮确认阶段收到 → 存入 stash
                b"RECV_OK:1:2",
                b"READY:2:2",  # 下一轮只需再等 B 一个
                b"RECV_OK:2:1",
                b"RECV_OK:2:2",
            ]
        )
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)

        mgr.broadcast_handle((1, 2, 3))  # 第 1 轮
        ret2 = mgr.broadcast_handle((4, 5, 6))  # 第 2 轮：消费 stash 中的 A

        self.assertEqual(ret2, (4, 5, 6), "第 2 轮应利用暂存 READY 正常完成")

    def test_master_wait_ready_stashes_future_round_by_seq(self):
        """审计纠偏②回归：_wait_ready 自身的暂存路径必须有测试覆盖。
        场景：ws=3，第 1 轮握手中 slave2 已快进到第 2 轮（READY:2:2 先到）——
        暂存后第 2 轮握手直接消费，不再等 slave2 重发。
        """
        seq_plan = [
            b"READY:1:1",
            b"READY:2:2",
            b"READY:1:2",  # 第1轮握手（含未来轮）
            b"RECV_OK:1:1",
            b"RECV_OK:1:2",  # 第1轮确认
            b"READY:2:1",  # 第2轮握手（slave2 由暂存满足）
            b"RECV_OK:2:1",
            b"RECV_OK:2:2",  # 第2轮确认
        ]
        self.sock = make_mock_socket(recv_seq=seq_plan)
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)
        self.assertEqual(mgr.broadcast_handle(("h1",)), ("h1",))
        self.assertEqual(mgr.broadcast_handle(("h2",)), ("h2",))
        # 全部 8 条消息都被消费（暂存生效：第2轮握手只收了 1 条 READY）
        self.assertEqual(self.sock.recv.call_count, len(seq_plan))

    def test_stale_stash_does_not_satisfy_later_round(self):
        """审计纠偏③回归：过期轮的暂存不得静默满足后续轮次。"""
        self.sock = make_mock_socket(recv_seq=[b"READY:1:1", b"RECV_OK:1:1"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        mgr._ready_stash = {"stale_sid": 9}  # 人为注入过期轮残留（如超时路径遗留）
        mgr.broadcast_handle(("h",))
        # 若过期暂存被误消费（needed=1 直接满足），本轮不会等真实 READY —— recv 将少于 2 条
        self.assertEqual(self.sock.recv.call_count, 2, "过期轮暂存不得满足本轮握手")
        # 语义：过期项按 seq 保留（它属于第 9 轮，若该 slave 真在第 9 轮等待则届时正确消费）
        self.assertEqual(mgr._ready_stash.get("stale_sid"), 9)

    def test_valid_sid_rejects_forged_ids(self):
        """审计终验遗留项：sid 范围校验的直接护栏（变异敏感——恒 True 必倒）。"""
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)
        self.assertTrue(mgr._valid_sid("1"))
        self.assertTrue(mgr._valid_sid("2"))
        for bad in ("a", "0", "3", "99", "", " 1", "1.0", "-1", "1 ", None, 1, 1.0):
            self.assertFalse(mgr._valid_sid(bad), f"非本部署实例号应被拒: {bad!r}")

    def test_forged_ready_does_not_satisfy_handshake(self):
        """判别式输入（审计第五轮给出）：伪造 READY 不得让 master 完成握手。

        队列 = [伪造 READY, 合法 RECV_OK]：
          - 有校验（原版）：伪造被拒 → 凑不齐 needed → 继续 recv → StopIteration 暴露
          - 无校验（变异）：伪造即计票 → 握手完成 → 正常返回 ('h',)
        两条路径行为相反，故用 assertRaises，而非对总消费条数断言（那种断言不敏感）。
        """
        sock = make_mock_socket(recv_seq=[b"READY:1:a", b"RECV_OK:1:1"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        with self.assertRaises(StopIteration):
            mgr.broadcast_handle(("h",))

    def test_stash_helper_caps_growth(self):
        """stash 上限护栏（变异敏感——去掉上限必倒）。"""
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        for i in range(1200):
            mgr._stash_ready(f"sid{i + 1}", 5)  # 1200 个不同 sid，全部为未来轮
        self.assertEqual(len(mgr._ready_stash), 1000, "超过上限的暂存必须被丢弃")

    def test_master_single_instance_sends_once(self):
        self.sock = make_mock_socket()
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=1, instance_id=0)
        mgr.broadcast_handle((9,))
        sends = [
            c for c in self.sock.send.call_args_list if c.args and isinstance(c.args[0], bytes) and len(c.args[0]) > 8
        ]
        self.assertEqual(len(sends), 1, "world_size=1 应恰好发送一次")

    def test_master_timeout_when_no_confirmation(self):
        sock = MagicMock()
        sock.setsockopt.return_value = None

        def recv_timeout(*_a, **_k):
            if not getattr(recv_timeout, "ready_done", False):
                recv_timeout.ready_done = True
                return b"READY:1:1"
            import time as _t

            _t.sleep(0.05)
            raise zmq.Again()

        sock.recv.side_effect = recv_timeout
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        mgr._confirm_timeout_s = 0.3  # 缩短超时便于测试
        with self.assertRaises(TimeoutError):
            mgr.broadcast_handle((1,))

    def test_slave_skips_stale_duplicate_frames(self):
        """E2E 实证判例（DevEnv_395975 真机复现）：master 在收到 RECV_OK 前会周期重发，
        确认后残留的重复帧仍留在 SUB 队列，会被下一轮 broadcast 的 recv 误取。
        序列号协议：slave 按期望序号消费，旧序号帧丢弃。
        """
        sock = make_mock_socket(
            recv_seq=[
                b"ACK",  # bcast1: READY 的 ACK
                safe_dumps((1, ("h1",))),  # bcast1: 正常收到 seq1
                b"ACK",  # bcast1: RECV_OK 的 ACK
                b"ACK",  # bcast2: READY 的 ACK
                safe_dumps((1, ("h1",))),  # bcast2: 上一轮重发残留（应跳过）
                safe_dumps((2, ("h2",))),  # bcast2: 正常 seq2
                b"ACK",  # bcast2: RECV_OK 的 ACK
            ]
        )
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        h1 = mgr.broadcast_handle(None)
        self.assertEqual(h1, ("h1",))
        h2 = mgr.broadcast_handle(None)  # 必须跳过残留 seq1，取到 seq2
        self.assertEqual(h2, ("h2",))

    def test_slave_sends_recv_ok_after_receive(self):
        sock = make_mock_socket(recv_seq=[b"ACK", safe_dumps((1, (1, 2))), b"ACK"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        handle = mgr.broadcast_handle(None)
        self.assertEqual(handle, (1, 2))
        # 语义：slave 通过 REQ 发送带 seq/实例 id 的 READY 与 RECV_OK（master 按轮次区分消费）
        self.assertIn(call(b"READY:1:1"), sock.send.call_args_list)
        self.assertIn(call(b"RECV_OK:1:1"), sock.send.call_args_list)


def _fake_param(device, dtype):
    p = MagicMock()
    p.device = _TorchShim.device(device)  # npu:N 经 shim 映射为可构造设备
    p.dtype = dtype
    return p


def _fake_module(params):
    m = MagicMock()
    m.parameters.return_value = iter(params)
    m.named_parameters.return_value = [(f"p{i}", p) for i, p in enumerate(params)]
    m.named_buffers.return_value = []
    return m


class TestDtypeShortCircuitFix(unittest.TestCase):
    """① dtype 短路修复：设备命中但 dtype 不同 → 真转换；相同 → 保持短路。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_to = torch.nn.Module.to
        self.converted = MagicMock(name="converted_module")
        self.to_mock = MagicMock(return_value=self.converted)
        torch.nn.Module.to = self.to_mock

    def tearDown(self):
        torch.nn.Module.to = self.orig_to
        _restore_torch_shim(self)

    def test_dtype_matches_keeps_short_circuit(self):
        m = _fake_module([_fake_param("npu:0", torch.float16)])
        should_fb, result, _, _ = _check_device_and_dtype(m, npu_dev(0), torch.float16)
        self.assertTrue(should_fb)
        self.assertIs(result, m)  # 原语义保持：no-op 短路
        self.to_mock.assert_not_called()

    def test_dtype_differs_now_converts(self):
        m = _fake_module([_fake_param("npu:0", torch.float32)])
        should_fb, result, _, _ = _check_device_and_dtype(m, npu_dev(0), torch.float16)
        self.assertTrue(should_fb)
        self.assertIs(result, self.converted)  # bug 修复：不再吞 dtype
        self.to_mock.assert_called_once()

    def test_mixed_precision_module_needs_cast(self):
        # PR#381 机器人审查的 P2 回归用例：不能只看首个参数
        m = _fake_module([_fake_param("npu:0", torch.float16), _fake_param("npu:0", torch.float32)])
        _, result, _, _ = _check_device_and_dtype(m, npu_dev(0), torch.float16)
        self.assertIs(result, self.converted)
        self.to_mock.assert_called_once()

    def test_invalid_dtype_rejected_on_device_match(self):
        m = _fake_module([_fake_param("npu:0", torch.float32)])
        with self.assertRaises(msm.ParametersInvalid):
            _check_device_and_dtype(m, npu_dev(0), torch.int32)

    def test_cpu_branch_behavior_unchanged(self):
        m = _fake_module([_fake_param("cpu", torch.float32)])
        should_fb, result, _, _ = _check_device_and_dtype(m, None, None)
        self.assertTrue(should_fb)
        self.assertIs(result, self.converted)
        self.to_mock.assert_called_once_with(m, None, None)


def _identity_to(self, *args, **kwargs):  # pylint: disable=unused-argument
    return self


class TestTiedStorageDedup(unittest.TestCase):
    """② 共享底层 storage 的参数去重：tie 保持、共享/广播恰一次。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_to = torch.Tensor.to
        self.orig_share = getattr(torch.UntypedStorage, "_share_npu_", None)
        self.orig_new_shared = getattr(torch.UntypedStorage, "_new_shared_npu", None)
        self._orig_empty_like = None
        self._orig_set_ = None
        torch.Tensor.to = _identity_to
        msm.manager = None

    def _restore(self, name, orig):
        if orig is None:
            if hasattr(torch.UntypedStorage, name):
                delattr(torch.UntypedStorage, name)
        else:
            setattr(torch.UntypedStorage, name, orig)

    def tearDown(self):
        torch.Tensor.to = self.orig_to
        self._restore("_share_npu_", self.orig_share)
        self._restore("_new_shared_npu", self.orig_new_shared)
        if getattr(self, "_orig_empty_like", None) is not None:
            torch.empty_like = self._orig_empty_like
            self._orig_empty_like = None
        if getattr(self, "_orig_set_", None) is not None:
            torch.Tensor.set_ = self._orig_set_
            self._orig_set_ = None
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def _build_tied_module(self):
        m = nn.Module()
        w1 = nn.Parameter(torch.randn(8, 8))
        w2 = nn.Parameter(w1.data)  # 异对象同 storage（LLM tie weights 形态）
        m.p1 = w1
        m.p2 = w2
        m.p3 = nn.Parameter(torch.randn(4, 4))
        return m

    def test_master_shares_each_storage_once_and_keeps_tie(self):
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(self.data_ptr()) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = self._build_tied_module()
        share_memory(m, device="npu:0")

        self.assertEqual(len(share_calls), 2, "3 参数 2 个唯一 storage，_share_npu_ 应恰 2 次")
        self.assertEqual(mgr.broadcast_handle.call_count, 3, "广播次数 = 签名轮 + 唯一 storage 数(2)")
        self.assertEqual(m.p1.data_ptr(), m.p2.data_ptr(), "tie 被拆散：迁移后应仍共享 storage")

    def test_same_storage_different_offset_not_merged(self):
        """评审②回归：同一 storage 的不同偏移视图不得被判为 tie（否则权重静默覆盖）。

        修复前去重键只有 storage.data_ptr()：base[0] 与 base[1] 键相同，
        形状也相同时会执行 param.data = first，p2 的权重被静默替换成 p1 的权重。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(self.data_ptr()) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        base = torch.randn(2, 8, 8)
        m.p1 = nn.Parameter(base[0])  # 同 storage, offset 0
        m.p2 = nn.Parameter(base[1])  # 同 storage, offset 64*8
        before_p1 = m.p1.data_ptr()
        before_p2 = m.p2.data_ptr()

        share_memory(m, device="npu:0")

        self.assertEqual(m.p1.storage_offset(), 0)
        self.assertNotEqual(m.p1.storage_offset(), m.p2.storage_offset(), "两参数应位于不同偏移")
        self.assertEqual(len(share_calls), 2, "不同 offset 的视图应各自迁移（2 次 share），不得合并成 1 次")
        self.assertEqual(mgr.broadcast_handle.call_count, 3, "广播次数 = 签名轮 + 2（不同 offset 视图）")
        # 权重未被静默覆盖：两参数搬迁后仍指向不同源数据
        self.assertNotEqual(before_p1, before_p2, "源数据本就不同偏移")

    def test_view_with_different_shape_not_merged(self):
        """评审②回归：同 storage、形状不同的视图走独立迁移，而非抛 ParametersInvalid。"""
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(self.data_ptr()) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        w = torch.randn(16)
        m.p1 = nn.Parameter(w[:8])
        m.p2 = nn.Parameter(w)  # 同 storage 但形状不同
        share_memory(m, device="npu:0")  # 不得抛错

        self.assertEqual(len(share_calls), 2, "形状不同的视图应各自迁移")

    def test_interleaved_views_do_not_clobber_each_other(self):
        """R1-2 回归：同一 storage 的原视图→转置视图→原视图（另一 Parameter）交替出现时，
        不能互相覆盖去重缓存（否则第三个参数会丢失共享关系）。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        big = torch.randn(8, 8)
        m = nn.Module()
        m.a = nn.Parameter(big)  # 原视图
        m.b = nn.Parameter(big.t())  # 转置视图（同 ptr/offset，但 stride 不同）
        m.c = nn.Parameter(big.view(-1))  # 原数据的另一视图
        share_memory(m, device="npu:0")
        # 三种不同视图 → 三次独立共享，互不覆盖
        self.assertEqual(len(share_calls), 3)
        self.assertTrue(torch.equal(m.b.detach(), big.t()))
        self.assertTrue(torch.equal(m.a.detach(), big))

    def test_master_broadcast_carries_param_name(self):
        """R1-1 回归：master 广播必须携带参数名，供 slave 校验两端 tie 分组同构。"""
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: ("h",)
        m = nn.Module()
        m.a = nn.Parameter(torch.randn(8, 8))
        share_memory(m, device="npu:0")
        payload = mgr.broadcast_handle.call_args.args[0]
        self.assertIsInstance(payload, tuple)
        self.assertEqual(payload[1], "a", "广播负载应携带参数名用于从端同构校验")
        # 清理遍历对象（同 pytest 模块级 torch.npu 桩已由 setUp 安装）
        del self

    def test_transposed_view_not_silently_merged(self):
        """审计纠偏①回归：同 storage 同 offset 同 shape 的转置视图（stride 不同）
        不得被判为 tie 静默合并——那是数据损坏级回归。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        big = torch.randn(8, 8)
        m = nn.Module()
        m.a = nn.Parameter(big)  # stride (8,1)
        m.b = nn.Parameter(big.t())  # stride (1,8)：同 ptr/offset/shape/dtype
        orig_b = m.b.detach().clone()
        share_memory(m, device="npu:0")
        self.assertEqual(len(share_calls), 2, "转置视图必须独立迁移（2 次共享），不得合并")
        self.assertTrue(torch.equal(m.b.detach(), orig_b), "b 的数据被 a 覆盖 = 静默损坏")

    def _slave_manager_for(self, module, handle_factory=None):
        """构造 slave 侧 manager 桩。

        广播序列 = [签名轮] + [每个唯一 storage 的 (handle, 参数名)]；
        参数名按模块遍历顺序取每个 storage 组的首个出现者。
        """
        """构造 slave 侧 manager 桩：广播按轮返回（签名轮 + 逐 storage 句柄）。

        R2-4 引入"参数清单签名"首轮广播：slave 必须收到与本地签名一致的 payload，
        否则报 ParametersInvalid。这里直接用本地签名回灌，让测试聚焦在迁移行为上。
        """
        mgr = MagicMock()
        mgr.instance_id = 1
        mgr.instance_world_size = 2
        sig = msm._module_signature(module)
        # 每个唯一 storage 组的首个参数名（= 该组签名条目的 rep 字段）
        reps = []
        for entry in sig:
            if entry[4] not in reps:
                reps.append(entry[4])
        seq = [("__sig__", sig, None)]
        for i, rep in enumerate(reps):
            seq.append(handle_factory(i, rep))
        mgr.broadcast_handle.side_effect = list(seq)
        msm.manager = mgr
        return mgr

    def test_slave_maps_tied_params_onto_same_storage(self):
        fake_storage = torch.UntypedStorage(64)
        torch.UntypedStorage._new_shared_npu = staticmethod(lambda *a, **k: fake_storage)
        self._orig_empty_like = torch.empty_like if self._orig_empty_like is None else self._orig_empty_like
        torch.empty_like = lambda p, device=None, dtype=None: torch.empty(p.shape, dtype=dtype)  # CPU 上替代 npu 分配
        self._orig_set_ = torch.Tensor.set_ if self._orig_set_ is None else self._orig_set_
        torch.Tensor.set_ = MagicMock()  # 防真实 set_；tie 断言基于 param.data 指向
        m = self._build_tied_module()
        mgr = self._slave_manager_for(m, handle_factory=lambda i, rep: (("h",), rep))
        share_memory(m, device="npu:0")

        self.assertEqual(mgr.broadcast_handle.call_count, 3, "slave 收签名轮 + 唯一 storage 数(2)")
        # p2 应映射到与 p1 相同的共享 storage（.data 赋值会重建包装对象，以 data_ptr 判共享）
        self.assertEqual(m.p1.data_ptr(), m.p2.data_ptr(), "slave 侧 tie 被拆散")

    def test_slave_tied_with_dtype_cast(self):
        """评审③回归：slave 侧同时启用 tie 保持 + dtype 转换时不得误判为冲突。

        修复前一致性校验用 first.dtype（master 迁移后 = cast_dtype）比 cast_dtype，
        而 slave 侧 shared_storages 存的 first.dtype 是源 dtype（fp32），两者恒不相等
        → 第二个 tied 参数直接抛 ParametersInvalid，把合法 tie 判成冲突。
        """
        fake_storage = torch.UntypedStorage(64)
        torch.UntypedStorage._new_shared_npu = staticmethod(lambda *a, **k: fake_storage)
        self._orig_empty_like = torch.empty_like
        torch.empty_like = lambda p, device=None, dtype=None: torch.empty(p.shape, dtype=dtype)
        self._orig_set_ = torch.Tensor.set_
        torch.Tensor.set_ = MagicMock()
        m = self._build_tied_module()  # p1/p2 同 storage（fp32），p3 独立
        mgr = self._slave_manager_for(m, handle_factory=lambda i, rep: (("h",), rep))
        share_memory(m, device="npu:0", dtype=torch.float16)  # 不得抛 ParametersInvalid

        self.assertEqual(mgr.broadcast_handle.call_count, 3, "签名轮 + tie 组一次 + p3 一次")
        self.assertEqual(m.p1.data_ptr(), m.p2.data_ptr(), "slave 侧 tie 应保持")
        self.assertEqual(m.p1.dtype, torch.float16, "slave 侧应转换为目标 dtype")
        self.assertEqual(m.p3.dtype, torch.float16, "独立参数同样转换")


if __name__ == "__main__":
    unittest.main(verbosity=2)

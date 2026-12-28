#!/usr/bin/env python
# coding=utf-8
# pylint: disable=too-many-lines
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

from mindiesd.utils.safe_pickle import safe_dumps, safe_loads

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

    @staticmethod
    def _pick_port_pair(sock_type, real_ctx, attempts=20):
        """动态选一对可用端口（R2-11）：返回 (主体端口, 占用者 socket)。

        随机挑 high 端口段尝试 bind，避免并行测试/本机服务占用固定端口导致用例假失败。
        返回的 occupier 由调用方负责 close。
        """
        import random

        for _ in range(attempts):
            base = random.randrange(20000, 60000, 2)
            # R2-11：用例构造器会推导 base+100 / base+101 两个端口（本用例用作 base_port = port-101，
            # 于是用到 port 与 port+1）。只验 port 不够——相邻端口被占用时用例会在错误阶段失败。
            probe = real_ctx.socket(sock_type)
            try:
                probe.bind(f"tcp://127.0.0.1:{base}")
            except zmq.ZMQError:
                probe.close(linger=0)
                continue
            neighbour = real_ctx.socket(zmq.REP)
            try:
                neighbour.bind(f"tcp://127.0.0.1:{base + 1}")
            except zmq.ZMQError:
                neighbour.close(linger=0)
                probe.close(linger=0)
                continue
            neighbour.close(linger=0)
            return base, probe
        raise RuntimeError("could not find a free port pair for the test")

    def test_bind_conflict_raises_parameters_invalid(self):
        real_ctx = zmq.Context()
        msm.ZMQ_CONTEXT = real_ctx
        occupier = None
        # R8-4：清理必须**从上下文创建起**就覆盖（端口选择失败时也要销毁 ctx），
        # 且用 destroy(linger=0) 兜底——term() 会等待仍被引用的未关闭套接字而挂起。
        try:
            port, occupier = self._pick_port_pair(zmq.REP, real_ctx)
            with self.assertRaises(msm.ParametersInvalid) as ctx:
                ShareMemoryManager(instance_world_size=2, instance_id=0, base_port=port - 101)
            self.assertIn(str(port), str(ctx.exception))  # 错误信息含端口，可诊断
        finally:
            if occupier is not None:
                occupier.close(linger=0)
            real_ctx.destroy(linger=0)

    def test_pub_conflict_rolls_back_rep_socket(self):
        """P2 回归：rep 绑定成功、pub 失败时，已绑定的 rep 必须被回滚关闭（不再泄漏）。"""
        real_ctx = zmq.Context()
        msm.ZMQ_CONTEXT = real_ctx
        occupier = None
        # R8-4（仍存在）：`_pick_port_pair` 必须在 try **之内** —— 否则选端口失败时
        # real_ctx 还没被销毁、选到的 occupier 也没人关（"选择失败会跳过上下文销毁"）。
        # R4-2（第 3 次）：必须证明 **REP 真的绑定成功过**（不只是"socket 被创建过"）。
        # 第 2 次修法只判 `zmq.REP in created_types`——若实现只 socket(REP) 而不 bind，
        # 断言仍成立、回滚路径其实没跑。这次记录 bind() 的端口，逐个核验：
        #   rep_port (port+1) 曾被成功 bind —— 说明 REP 阶段真的过去了
        #   pub_port (port) 的 bind 失败 —— 冲突发生在 PUB 阶段
        bound_ports = []
        real_socket = real_ctx.socket

        def _recording_socket(sock_type, *a, **k):
            sock = real_socket(sock_type, *a, **k)
            real_bind = sock.bind

            def _bind(addr, *ba, **bk):
                try:
                    real_bind(addr, *ba, **bk)
                except Exception:
                    bound_ports.append((sock_type, addr, "FAILED"))
                    raise
                bound_ports.append((sock_type, addr, "OK"))

            sock.bind = _bind
            return sock

        # R6-7：清理必须覆盖**全过程**（构造 / 异常断言 / 顺序断言 / 端口重绑定）——
        # 之前清理块在最外层、且断言先执行：任一断言失败就会跳过 occupier.close/ctx.destroy，
        # 泄漏的套接字会让后续测试或进程 hang。
        try:
            port, occupier = self._pick_port_pair(zmq.PUB, real_ctx)
            real_ctx.socket = _recording_socket
            try:
                with self.assertRaises(msm.ParametersInvalid) as ctx:
                    ShareMemoryManager(instance_world_size=2, instance_id=0, base_port=port - 100)
            finally:
                real_ctx.socket = real_socket

            # R4-2：异常必须来自 **PUB**（REP 已绑定成功 → 回滚路径真的跑了）
            self.assertIn(str(port), str(ctx.exception), "异常应指向 PUB 端口")
            self.assertIn("pub", str(ctx.exception).lower(), "异常信息应指明是 pub socket 冲突")
            # R4-2（第3次）的关键：REP 必须**成功 bind**过（回滚路径才真被执行），
            # 且 PUB 的 bind 是失败的那一步。
            rep_binds = [b for b in bound_ports if b[0] == zmq.REP]
            pub_binds = [b for b in bound_ports if b[0] == zmq.PUB]
            self.assertTrue(rep_binds, "构造过程必须真的 bind 过 REP socket（否则回滚路径没走）")
            self.assertEqual(rep_binds[0][2], "OK", "REP 的 bind 必须成功（回滚路径的前提）")
            self.assertTrue(pub_binds, "构造过程必须尝试 bind PUB socket（冲突发生在这里）")
            self.assertEqual(pub_binds[0][2], "FAILED", "PUB 的 bind 必须失败（冲突点）")
            # R13-3：必须核对**实际绑定的地址**就是预期端口 —— 若 REP 误绑别的端口且没关闭，
            # 对"预期端口"的重绑仍会成功，回滚就没被真正验证。
            self.assertTrue(
                rep_binds[0][1].endswith(f":{port + 1}"),
                f"REP 必须绑在预期端口 {port + 1}，实际是 {rep_binds[0][1]!r}",
            )
            self.assertTrue(
                pub_binds[0][1].endswith(f":{port}"),
                f"PUB 的冲突地址必须是预期端口 {port}，实际是 {pub_binds[0][1]!r}",
            )
            # 顺序：REP 的 bind 成功发生在 PUB 的 bind 之前
            self.assertLess(
                bound_ports.index(rep_binds[0]), bound_ports.index(pub_binds[0]), "必须先 bind REP 再 bind PUB"
            )

            # 回滚验证：对**实际 bind 成功的那个地址**重绑定（R13-3）——若 rep 泄漏仍占用，会失败
            probe = real_ctx.socket(zmq.REP)
            try:
                probe.bind(rep_binds[0][1])
            finally:
                probe.close(linger=0)
        finally:
            if occupier is not None:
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
        """R2-13：SUB 与 REQ 分开 mock，断言 MAXMSGSIZE 设在 SUB 上、且在 connect 之前。"""
        sub_sock, req_sock = MagicMock(), MagicMock()

        def _socket_factory(sock_type, *a, **k):
            return sub_sock if sock_type == zmq.SUB else req_sock

        mock_zmq_ctx.socket.side_effect = _socket_factory
        try:
            ShareMemoryManager(instance_world_size=2, instance_id=1)
            sub_ops = [repr(c) for c in sub_sock.mock_calls]
            self.assertIn(str(call.setsockopt(zmq.MAXMSGSIZE, EXPECTED_FRAME_CAP)), sub_ops)
            # MAXMSGSIZE 必须出现在 connect 之前（ZMQ 只对之后建立的连接生效）
            first_maxmsg = min(i for i, op in enumerate(sub_ops) if "MAXMSGSIZE" in op)
            first_connect = min(i for i, op in enumerate(sub_ops) if "connect" in op)
            self.assertLess(first_maxmsg, first_connect, "MAXMSGSIZE 必须早于 connect（R1-3）")
            # R8-5：必须核对**首次 connect 前最后一次** MAXMSGSIZE 的**值**是 1 MiB ——
            # "连前设错、连后设对"的实现仍能让上面两条断言通过。
            last_before_connect = [c for c in sub_sock.mock_calls[:first_connect] if "MAXMSGSIZE" in repr(c)]
            self.assertTrue(last_before_connect, "connect 之前应有 MAXMSGSIZE 设置")
            self.assertIn(
                str(call.setsockopt(zmq.MAXMSGSIZE, EXPECTED_FRAME_CAP)),
                repr(last_before_connect[-1]),
                "connect 前最后一次 MAXMSGSIZE 的值必须是 1 MiB（R8-5）",
            )
            # 上限不应设在 REQ 上
            self.assertFalse(any("MAXMSGSIZE" in str(c) for c in req_sock.mock_calls), "MAXMSGSIZE 不得设在 REQ socket")
        finally:
            mock_zmq_ctx.socket.side_effect = None

    def test_oversized_frame_rejected_before_safe_loads(self):
        """R7-3：必须证明超限帧**根本没进 safe_loads**（不是解析失败后才转异常）。"""
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        big = b"x" * (EXPECTED_FRAME_CAP + 1)
        self.sock.recv.side_effect = [b"ACK", big]  # req.recv(ACK) → sub.recv(超限帧)

        calls = []
        real_loads = msm.safe_loads

        def _spy(data, *a, **k):
            calls.append(len(data))
            return real_loads(data, *a, **k)

        msm.safe_loads = _spy
        try:
            with self.assertRaises(msm.ParametersInvalid):
                mgr.broadcast_handle(None)
        finally:
            msm.safe_loads = real_loads

        self.assertEqual(calls, [], "超限帧不得进入 safe_loads（应在长度检查处就被拒，R7-3）")

        # 对照：合法限内帧必须真的走 safe_loads（证明监视点本身有效）
        ok_calls = []
        self.sock.recv.side_effect = [b"ACK", safe_dumps((1, ("h",))), b"ACK"]
        mgr2 = ShareMemoryManager(instance_world_size=2, instance_id=1)

        def _spy2(data, *a, **k):
            ok_calls.append(len(data))
            return real_loads(data, *a, **k)

        msm.safe_loads = _spy2
        try:
            mgr2.broadcast_handle(None)
        finally:
            msm.safe_loads = real_loads
        self.assertTrue(ok_calls, "限内帧应进入 safe_loads（监视点有效性自证）")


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
        """R8-3：REP 与 PUB 必须用**独立**的 mock —— 否则负载误发到 REP 也能通过。"""
        rep_sock = make_mock_socket(recv_seq=[b"READY:1:1", b"READY:1:2", b"RECV_OK:1:1", b"RECV_OK:1:2"])
        pub_sock = make_mock_socket()
        mock_zmq_ctx.reset_mock()
        # R9-6：side_effect 必须**和 try 同起点** —— 否则 ShareMemoryManager(...) 构造失败时
        # 工厂残留，后续用例的 return_value 会被它覆盖（污染）。
        try:
            mock_zmq_ctx.socket.side_effect = lambda sock_type, *a, **k: (
                rep_sock if sock_type == zmq.REP else pub_sock if sock_type == zmq.PUB else make_mock_socket()
            )
            self.sock = rep_sock
            mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)
            ret = mgr.broadcast_handle((1, 2, 3))
        finally:
            mock_zmq_ctx.socket.side_effect = None

        self.assertEqual(ret, (1, 2, 3))
        # R8-3：负载走 PUB，ACK 走 REP，互不串道
        pub_payloads = [c for c in pub_sock.send.call_args_list if c.args and isinstance(c.args[0], bytes)]
        self.assertEqual(len(pub_payloads), 1, "负载应只经 PUB 发送一次")
        self.assertFalse(
            any(c.args and c.args[0] == b"ACK" for c in pub_sock.send.call_args_list), "ACK 不得出现在 PUB"
        )
        self.assertFalse(
            any(c.args and isinstance(c.args[0], bytes) and len(c.args[0]) > 8 for c in rep_sock.send.call_args_list),
            "负载不得发到 REP（R8-3）",
        )
        self.assertTrue([c for c in rep_sock.send.call_args_list if c.args == (b"ACK",)], "ACK 应走 REP")
        # 以下沿用原断言（recv/send 数量）
        sends = [
            c for c in rep_sock.send.call_args_list if c.args and isinstance(c.args[0], bytes) and len(c.args[0]) > 8
        ]
        self.assertEqual(len(sends), 0, "REP 上不应有负载发送")
        # 每条 REQ 消息都回了 ACK（READY×2 + RECV_OK×2 = 4 次）；ACK 走 REP
        acks = [c for c in rep_sock.send.call_args_list if c.args == (b"ACK",)]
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
        self.assertIn(
            1, mgr._ready_stash, "A 的下一轮 READY 必须被暂存（键为归一化整数 sid），否则下一轮会重复等待并超时"
        )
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
        """审计纠偏③回归 + R2-17：过期轮暂存不得静默满足后续轮次。

        R2-17 指出旧用例注入的是"第 9 轮"（未来轮）记录，无法发现"把历史 READY 误当成
        当前轮就绪"的错误。这里改为：先完成第 1 轮，再注入**第 1 轮残留**，
        断言第 2 轮必须等到真实 READY 才能广播。
        """
        # 第 1 轮：READY:1:1 + RECV_OK:1:1；第 2 轮：READY:2:1 + RECV_OK:2:1
        self.sock = make_mock_socket(recv_seq=[b"READY:1:1", b"RECV_OK:1:1", b"READY:2:1", b"RECV_OK:2:1"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)

        self.assertEqual(mgr.broadcast_handle(("h1",)), ("h1",))
        recvs_after_round1 = self.sock.recv.call_count

        # 注入"上一轮"（seq=1）的残留：它是历史轮次，绝不能被第 2 轮当成就绪
        mgr._ready_stash = {1: 1}
        self.assertEqual(mgr.broadcast_handle(("h2",)), ("h2",))

        # 第 2 轮必须真实等待 READY:2:1（多消费 2 条），而不是被 seq=1 的残留满足
        self.assertEqual(
            self.sock.recv.call_count - recvs_after_round1,
            2,
            "第 2 轮不得被上一轮（seq=1）的残留满足；必须等真实 READY 与 RECV_OK",
        )
        self.assertNotIn(1, mgr._ready_stash, "历史轮次残留应被消费/清除，不得留在暂存里跨轮生效")

    def test_stale_stash_does_not_satisfy_handshake_discriminating(self):
        """R2-17 的判别式版本：用"不提供合法 READY"的队列暴露误用历史残留。

        队列只有伪造/过期内容时：
          - 正确实现：握手等不到 READY → 继续 recv → 队列耗尽 → StopIteration
          - 误用残留：握手被 stale 立即满足 → 直接进入确认阶段 → 正常返回
        这正是"seq 过滤"的可区分行为（先前用 recv 计数断言不敏感）。
        """
        self.sock = make_mock_socket(recv_seq=[b"READY:1:1", b"RECV_OK:1:1", b"RECV_OK:2:1"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = self.sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        self.assertEqual(mgr.broadcast_handle(("h1",)), ("h1",))

        # 第 2 轮：只剩一条 RECV_OK（没有本轮 READY）。注入 seq=1 的残留。
        mgr._ready_stash = {1: 1}
        with self.assertRaises(StopIteration):
            mgr.broadcast_handle(("h2",))

    def test_valid_sid_rejects_forged_ids(self):
        """审计终验遗留项：sid 范围校验的直接护栏（变异敏感——恒 True 必倒）。"""
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)
        self.assertTrue(mgr._valid_sid("1"))
        self.assertTrue(mgr._valid_sid("2"))
        for bad in ("a", "0", "3", "99", "", " 1", "1.0", "-1", "1 ", None, 1, 1.0):
            self.assertFalse(mgr._valid_sid(bad), f"非本部署实例号应被拒: {bad!r}")
        # R3-1：超长数字串（超过 CPython 的 int(str) 4300 位限制）不得抛出 ValueError，
        # 必须按"非法实例号"处理 —— 否则它会逃出去打断主端握手
        self.assertFalse(mgr._valid_sid("9" * 5000), "超长数字串应被判为非法而不是抛异常")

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
        """stash 上限护栏（R2-8：上限 = 合法从实例数 world_size-1，不是固定 1000）。

        变异敏感：去掉上限（或回到固定 1000）都会让本用例倒。
        """
        mgr = ShareMemoryManager(instance_world_size=3, instance_id=0)  # 2 个从实例 → 上限 2
        for sid in (1, 2, 3, 4, 5, 6):
            mgr._stash_ready(sid, 5)
        self.assertEqual(len(mgr._ready_stash), 2, "暂存上限应为 world_size-1（合法从实例数）")
        # 已存在的实例号可刷新（不改长度）
        mgr._stash_ready(1, 7)
        self.assertEqual(mgr._ready_stash[1], 7)
        self.assertEqual(len(mgr._ready_stash), 2)

    def test_master_resends_after_timeout_then_stops_on_confirm(self):
        """R2-12 回归：首次确认超时 → 重发；收到确认后停止。

        变异敏感：删掉周期性重发（只剩单次发送）时，本用例的"发送两次"断言会倒。
        """
        # 轮次：握手 1 条 READY → 确认阶段先 Again（触发重发），再 RECV_OK（收口）
        calls = {"n": 0}

        def recv_side_effect(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                return b"READY:1:1"  # 握手
            if calls["n"] == 2:
                raise zmq.Again()  # 确认超时 → 触发重发
            return b"RECV_OK:1:1"  # 重发后收到确认

        sock = make_mock_socket()
        sock.recv.side_effect = recv_side_effect
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)
        mgr._confirm_timeout_s = 2.0  # 别让用例等太久

        self.assertEqual(mgr.broadcast_handle(("h",)), ("h",))

        payload_sends = [
            c
            for c in sock.send.call_args_list
            if c.args
            and isinstance(c.args[0], bytes)
            and c.args[0] not in (b"ACK",)
            and not c.args[0].startswith(b"READY")
            and not c.args[0].startswith(b"RECV_OK")
        ]
        # R6-10：必须**恰好两次**——首次发送 + 超时后的那次重发。
        # 用 >=2 的话，收到确认后继续发送也能通过（漏检"收满即止"）。
        self.assertEqual(len(payload_sends), 2, "应恰好发送两次：首次 + 超时后重发一次（R6-10）")
        self.assertTrue(
            all(p.args[0] == payload_sends[0].args[0] for p in payload_sends),
            "两次发送的负载必须相同（同一轮的同一份 payload）",
        )

    def test_master_frame_seq_increments_across_rounds(self):
        """R9-5（仍存在）：**多轮**广播的帧序号必须递增（此前只验首轮 seq=1）。"""
        sock = make_mock_socket()
        sock.recv.side_effect = [
            b"READY:1:1",
            b"RECV_OK:1:1",  # 第 1 轮
            b"READY:2:1",
            b"RECV_OK:2:1",  # 第 2 轮
        ]
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=0)

        mgr.broadcast_handle(("h1",))
        mgr.broadcast_handle(("h2",))

        payloads = [
            c.args[0]
            for c in sock.send.call_args_list
            if c.args
            and isinstance(c.args[0], bytes)
            and c.args[0] != b"ACK"
            and not c.args[0].startswith(b"READY")
            and not c.args[0].startswith(b"RECV_OK")
        ]
        seqs = [safe_loads(p)[0] for p in payloads]
        self.assertEqual(seqs[:2], [1, 2], "多轮广播的帧序号必须递增（R9-5）")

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
        # R9-5：还要核对帧里的**序号**（首轮应为 seq=1）与 handle——
        # 若把首轮误编码成第二轮序号，预置回执仍能让旧断言通过，但真实从端会拒绝该帧。
        seq, handle = safe_loads(sends[0].args[0])
        self.assertEqual(seq, 1, "首轮广播的帧序号应为 1（R9-5）")
        self.assertEqual(handle, (9,), "帧内 handle 应与传入一致")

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
        """R10-4：REQ 与 SUB 必须**分开 mock** —— 否则"从 REQ 读负载 / 向 SUB 发确认"
        这类通道混用也能通过顺序断言。

        顺序要求：READY(REQ) → ACK/帧(SUB) → RECV_OK(REQ)。
        """
        req_sock = make_mock_socket(recv_seq=[b"ACK", b"ACK"])
        sub_sock = make_mock_socket(recv_seq=[safe_dumps((1, (1, 2)))])
        mock_zmq_ctx.reset_mock()
        # R11-4：安装工厂后**立即注册清理**（addCleanup）——否则构造/广播一旦抛异常，
        # side_effect 就残留，后续用例拿到被耗尽的替身（R9-6 同类，又漏了一处）。
        mock_zmq_ctx.socket.side_effect = lambda sock_type, *a, **k: (
            sub_sock if sock_type == zmq.SUB else req_sock if sock_type == zmq.REQ else make_mock_socket()
        )
        self.addCleanup(lambda: setattr(mock_zmq_ctx.socket, "side_effect", None))
        events = []
        for name, sk in (("req", req_sock), ("sub", sub_sock)):
            for kind in ("send", "recv"):
                orig = getattr(sk, kind)

                def _wrap(*a, _orig=orig, _name=name, _kind=kind, **k):
                    out = _orig(*a, **k)
                    events.append((_name, _kind, out if _kind == "recv" else (a[0] if a else None)))
                    return out

                setattr(sk, kind, _wrap)

        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        handle = mgr.broadcast_handle(None)

        self.assertEqual(handle, (1, 2))
        # R10-4：负载必须从 SUB 读、确认必须走 REQ（通道身份进断言）
        frame_ev = next(i for i, (n, k, d) in enumerate(events) if k == "recv" and n == "sub" and isinstance(d, bytes))
        recv_ok_ev = next(i for i, (n, k, d) in enumerate(events) if k == "send" and d == b"RECV_OK:1:1")
        self.assertLess(frame_ev, recv_ok_ev, "RECV_OK 必须在收到负载（帧）之后（R6-8）")
        self.assertEqual(events[recv_ok_ev][0], "req", "RECV_OK 必须经 REQ 发送（R10-4）")
        # 反向：SUB 上不应出现控制消息；REQ 上不应出现负载帧
        self.assertFalse(
            any(n == "sub" and k == "send" and d in (b"READY:1:1", b"RECV_OK:1:1") for n, k, d in events),
            "控制消息不得走 SUB（R10-4）",
        )
        self.assertFalse(
            any(n == "req" and k == "recv" and isinstance(d, bytes) and len(d) > 3 for n, k, d in events),
            "负载帧不得从 REQ 读（R10-4）",
        )
        # R11-5：断言**完整交互顺序**（不只是"帧先于 RECV_OK"）：
        # REQ 发 READY → REQ 收 ACK → SUB 收帧 → REQ 发 RECV_OK → REQ 收 ACK
        ridx = next(i for i, (n, k, d) in enumerate(events) if k == "send" and d == b"READY:1:1")
        ack1 = next(i for i, (n, k, d) in enumerate(events) if k == "recv" and d == b"ACK")
        framei = next(i for i, (n, k, d) in enumerate(events) if k == "recv" and n == "sub" and isinstance(d, bytes))
        roki = next(i for i, (n, k, d) in enumerate(events) if k == "send" and d == b"RECV_OK:1:1")
        last_ack = max(i for i, (n, k, d) in enumerate(events) if k == "recv" and d == b"ACK")
        self.assertLess(ridx, ack1, "应先发 READY 再收 ACK")
        self.assertLess(ack1, framei, "ACK 之后才从 SUB 收帧")
        self.assertLess(framei, roki, "收帧后才发 RECV_OK")
        self.assertLess(roki, last_ack, "发 RECV_OK 后还要收 ACK")


def _storage_rep_names(module):
    """每个唯一 storage 组的首个参数名（签名用的是摘要，测试桩改从这里取名字）。"""
    reps = []
    rep_by_key = {}
    for name, tensor in list(module.named_parameters()) + list(module.named_buffers(remove_duplicate=False)):
        key = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            str(tensor.dtype),
            tuple(tensor.stride()),
        )
        if key not in rep_by_key:
            rep_by_key[key] = name
            reps.append(name)
    return reps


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
        # R2-14：必须核对目标 dtype 与设备真的传给了 Module.to
        # （只 assert_called_once 的话，"调用了但传错 dtype" 也能通过）
        _args, _kwargs = self.to_mock.call_args
        target_dtype_seen = _kwargs.get("dtype", _args[2] if len(_args) > 2 else None)
        self.assertIs(target_dtype_seen, torch.float16, "Module.to 未收到目标 dtype")
        target_dev_seen = _kwargs.get("device", _args[1] if len(_args) > 1 else None)
        self.assertEqual(str(target_dev_seen), "privateuseone:0", "Module.to 未收到目标设备")

    def test_mixed_precision_module_needs_cast(self):
        # PR#381 机器人审查的 P2 回归用例：不能只看首个参数
        m = _fake_module([_fake_param("npu:0", torch.float16), _fake_param("npu:0", torch.float32)])
        _, result, _, _ = _check_device_and_dtype(m, npu_dev(0), torch.float16)
        self.assertIs(result, self.converted)
        self.to_mock.assert_called_once()
        _args, _kwargs = self.to_mock.call_args
        target_dtype_seen = _kwargs.get("dtype", _args[2] if len(_args) > 2 else None)
        self.assertIs(target_dtype_seen, torch.float16, "混合精度用例未把目标 dtype 传给 Module.to")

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


class TestModuleSignatureValidation(unittest.TestCase):
    """R2-4 签名校验的护栏（此前仅有真机验证、无单测）。

    变异敏感：删掉 _verify_parallel_module 的比对或调用点，这些用例必须倒。
    """

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_ctx = msm.ZMQ_CONTEXT
        msm.ZMQ_CONTEXT = mock_zmq_ctx

    def tearDown(self):
        msm.ZMQ_CONTEXT = self.orig_ctx
        msm.manager = self.orig_manager
        _restore_torch_shim(self)

    def _sig_of(self, build):
        m = build()
        return msm._module_signature(m)

    def test_signature_captures_tie_grouping(self):
        """签名必须反映 tie 分组：c 绑 a 与 c 绑 b 的签名必须不同。"""

        def build_a():
            m = nn.Module()
            a = nn.Parameter(torch.randn(4, 4))
            b = nn.Parameter(torch.randn(4, 4))
            c = nn.Parameter(a.data)
            m.a, m.b, m.c = a, b, c
            return m

        def build_b():
            m = nn.Module()
            a = nn.Parameter(torch.randn(4, 4))
            b = nn.Parameter(torch.randn(4, 4))
            c = nn.Parameter(b.data)
            m.a, m.b, m.c = a, b, c
            return m

        sa, sb = self._sig_of(build_a), self._sig_of(build_b)
        self.assertNotEqual(sa, sb, "tie 分组不同必须产出不同签名")
        self.assertIsInstance(sa, str)
        self.assertEqual(len(sa), 64, "签名应是固定长度摘要（R5-2/R5-4）")

    def test_slave_rejects_mismatched_signature(self):
        """slave 收到与本地不一致的签名 → 抛 ParametersInvalid。"""

        def build(tie_target):
            m = nn.Module()
            a = nn.Parameter(torch.randn(4, 4))
            b = nn.Parameter(torch.randn(4, 4))
            c = nn.Parameter(tie_target(a, b).data)
            m.a, m.b, m.c = a, b, c
            return m

        local = build(lambda a, b: a)  # 本地：c 绑 a
        other = build(lambda a, b: b)  # 对端：c 绑 b
        other_sig = msm._module_signature(other)

        # R8-1：签名比对已下沉到 broadcast_handle（从端在回 RECV_OK 之前比对）。
        # 这里用真实 manager + mock socket，让从端真的走一遍流程。
        sock = make_mock_socket(recv_seq=[b"ACK", safe_dumps((1, ("__sig__", other_sig, None))), b"ACK"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        with self.assertRaises(msm.ParametersInvalid) as ctx:
            msm._verify_parallel_module(local, mgr)
        self.assertIn("the module structure or the effective target dtype differs", str(ctx.exception))
        # 失败时不得回 RECV_OK（否则主端会以为校验通过）
        self.assertFalse(
            any(c.args and c.args[0] == b"RECV_OK:1:1" for c in sock.send.call_args_list),
            "签名比对失败时不应发送 RECV_OK（R8-1）",
        )

    def test_matching_signature_passes(self):
        """R6-9：匹配用例必须用**另一个独立模块**的摘要，不能自己比自己。

        自己比自己的话，签名若误含存储地址之类"实例相关"的信息，自比永远通过，
        而真实主从却会被拒绝（假绿灯）。
        """

        def build():
            m = nn.Module()
            a = nn.Parameter(torch.randn(4, 4))
            c = nn.Parameter(a.data)
            m.a, m.c = a, c
            return m

        local = build()
        peer = build()  # 另一个实例：结构同构、但张量各自独立（存储地址不同）
        peer_sig = msm._module_signature(peer)
        self.assertIsInstance(peer_sig, str)

        # R9-4：必须走**真实的** broadcast_handle（比对逻辑在其中），不能 mock 掉。
        # 用真实 manager + mock socket：收到同构对端的签名帧 → 应正常回 RECV_OK 并通过。
        sock = make_mock_socket(recv_seq=[b"ACK", safe_dumps((1, ("__sig__", peer_sig, None))), b"ACK"])
        mock_zmq_ctx.reset_mock()
        mock_zmq_ctx.socket.return_value = sock
        mgr = ShareMemoryManager(instance_world_size=2, instance_id=1)
        msm._verify_parallel_module(local, mgr)  # 不抛 = 通过（结构一致）
        # 匹配时应正常发送本轮 RECV_OK（证明真实比对路径走通）
        self.assertTrue(
            any(c.args and c.args[0] == b"RECV_OK:1:1" for c in sock.send.call_args_list),
            "签名匹配时应发送 RECV_OK（R9-4）",
        )

    def test_master_broadcasts_signature(self):
        m = nn.Module()
        m.a = nn.Parameter(torch.randn(4, 4))
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm._verify_parallel_module(m, mgr)
        payload = mgr.broadcast_handle.call_args.args[0]
        self.assertEqual(payload[0], "__sig__")
        self.assertIsInstance(payload[1], str, "签名应为摘要字符串")

    def test_same_device_dtype_cast_keeps_tie(self):
        """R2-1/R2-2 护栏（经生产入口，R3-3）。

        之前这个用例自己调 _collect/_restore —— 把生产代码里那两行删掉它仍然通过。
        现在用 monkeypatch 让 _check_device_and_dtype 真的走到「设备命中 + dtype 不同」
        分支（绕开 cpu/meta 两条早退分支），从而守住生产路径。
        """
        m = nn.Module()
        a = nn.Parameter(torch.randn(4, 4))
        c = nn.Parameter(a.data)  # tie
        m.a, m.c = a, c
        self.assertTrue(m.a.data_ptr() == m.c.data_ptr(), "构造后应共享")

        # 关键：本测试场景里 msm.torch 已被 setUp 换成 _TorchShim，函数内部的 torch.device
        # 走的是 shim —— 所以必须 patch shim 的 device，而不是全局 torch.device。
        shim = msm.torch

        class _FakeDev:
            """既非 cpu 也非 meta 的伪设备，避免被前面两条早退分支截走。"""

            def __init__(self, name):
                self.name = name

            def __eq__(self, other):
                return isinstance(other, _FakeDev) and other.name == self.name

            def __hash__(self):
                return hash(self.name)

            def __str__(self):
                return self.name

        fake_dev = _FakeDev("npu:0")
        real_ctor = torch.device
        orig_npu_cur = torch.npu.current_device
        orig_first = msm._first_param_device
        orig_shim_device = shim.device
        orig_to = torch.nn.Module.to

        shim.device = lambda spec: fake_dev if isinstance(spec, str) and spec.startswith("npu") else real_ctor(spec)
        torch.npu.current_device = lambda: 0
        msm._first_param_device = lambda _m: fake_dev
        torch.nn.Module.to = lambda self, *args, **kwargs: orig_to(self, real_ctor("cpu"), torch.float16)
        try:
            should_fb, result, _, _ = _check_device_and_dtype(m, fake_dev, torch.float16)
        finally:
            shim.device = orig_shim_device
            torch.npu.current_device = orig_npu_cur
            msm._first_param_device = orig_first
            torch.nn.Module.to = orig_to

        self.assertTrue(should_fb)
        self.assertEqual(result.a.data_ptr(), result.c.data_ptr(), "生产路径未恢复 tie（_restore_tie_groups 失效）")
        self.assertEqual(str(result.a.dtype), "torch.float16")

    def test_slave_req_send_timeout_raises(self):
        """_req_send 的异常路径：REQ 收不到 ACK 时转 TimeoutError（不裸抛 zmq.Again）。"""
        mgr = ShareMemoryManager.__new__(ShareMemoryManager)
        mgr.instance_id = 1
        req = MagicMock()
        req.recv.side_effect = zmq.Again()
        mgr.req_socket = req
        with self.assertRaises(TimeoutError):
            mgr._req_send("READY:1:1")

    def test_close_nulls_socket_refs(self):
        """close() 后各 socket 引用必须置 None（否则重复 close / term 会挂）。"""
        mgr = ShareMemoryManager.__new__(ShareMemoryManager)
        for name in ("rep_socket", "pub_socket", "sub_socket", "req_socket"):
            setattr(mgr, name, MagicMock())
        mgr.close()
        for name in ("rep_socket", "pub_socket", "sub_socket", "req_socket"):
            self.assertIsNone(getattr(mgr, name), f"{name} 关闭后未置 None")

    def test_signature_captures_effective_dtype(self):
        """R5-1/R5-3 护栏：签名必须反映**最终生效 dtype**，而不只是源 dtype。

        主从源 dtype 相同（fp16）但一端指定了目标 dtype（bf16）时，两端的
        源签名一模一样，却会按不同宽度解释同一份共享数据。
        """
        m = nn.Module()
        m.a = nn.Parameter(torch.randn(4, 4))
        src_sig = msm._module_signature(m, None)
        cast_sig = msm._module_signature(m, torch.bfloat16)
        self.assertNotEqual(src_sig, cast_sig, "签名必须区分最终生效 dtype（R5-1/R5-3）")

    def test_signature_is_digest_not_full_payload(self):
        """R5-2/R5-4 护栏：签名是定长摘要，不会因模型规模而超过 1 MiB 帧上限。"""
        m = nn.Module()
        for i in range(200):
            setattr(m, f"layer_{i}_weight", nn.Parameter(torch.randn(2, 2)))
        sig = msm._module_signature(m, None)
        self.assertIsInstance(sig, str)
        self.assertEqual(len(sig), 64, "sha256 摘要长度应为 64 字符（固定，不随模型大小增长）")
        self.assertLess(len(sig.encode()), 1 << 20, "签名必须远小于 1 MiB 帧上限")

    def test_signature_distinguishes_contiguous_vs_transposed(self):
        """R5-5 护栏：同名同形、但一个是连续视图一个是转置视图 → 签名必须不同。"""

        def build(transpose):
            m = nn.Module()
            big = torch.randn(4, 4)
            m.w = nn.Parameter(big.t() if transpose else big)
            return m

        s_contig = msm._module_signature(build(False), None)
        s_transposed = msm._module_signature(build(True), None)
        self.assertNotEqual(s_contig, s_transposed, "stride 必须进入签名（R5-5）")

    def test_duplicate_buffer_registration_keeps_both_names(self):
        """R5-6 护栏：同一 buffer 以两个名字注册时，tie 分组必须能枚举到两个名字。"""
        m = nn.Module()
        t = torch.randn(4)
        m.register_buffer("b1", t)
        m.register_buffer("b2", t)  # 同一 buffer 的第二个注册名
        groups = msm._collect_tie_groups(m)
        self.assertTrue(groups, "同名同一 buffer 应被收集为 tie 组")
        names = [n for v in groups.values() for n in v]
        self.assertIn("b1", names)
        self.assertIn("b2", names)

    def test_conjugate_view_not_merged(self):
        """R6-2 护栏：共轭视图与源张量共享 storage、元数据全同，但值不同，
        不得被去重逻辑当成同一视图合并（否则数据丢失）。
        """
        t = torch.tensor([1 + 2j, 3 + 4j])
        c = t.conj()  # 同 storage / 同 offset / 同 stride / 同 shape，但虚部取反
        self.assertEqual(t.untyped_storage().data_ptr(), c.untyped_storage().data_ptr())
        self.assertNotEqual(t.tolist(), c.tolist(), "共轭视图的值不同（前件）")
        self.assertNotEqual(msm._view_key(t), msm._view_key(c), "视图键必须区分共轭状态（R6-2）")

    def test_invalid_dtype_on_cpu_raises_parameters_invalid(self):
        """R6-6 护栏：cpu 回退路径上的非法 dtype 也必须抛 ParametersInvalid（不是 TypeError）。"""
        m = nn.Linear(2, 2).cpu()
        with self.assertRaises(msm.ParametersInvalid):
            _check_device_and_dtype(m, torch.device("cpu"), torch.int32)

    def test_split_handle_forms(self):
        """_split_handle 的两种负载形态：带名字的 (handle, name) 与裸 handle。"""
        h, n = msm._split_handle((("h",), "p1"))
        self.assertEqual(h, ("h",))
        self.assertEqual(n, "p1")
        h2, n2 = msm._split_handle(("h",))
        self.assertEqual(h2, ("h",))
        self.assertIsNone(n2, "裸 handle 不应被误判成 (handle, name)")

    def test_safe_tuple_defensive(self):
        """_safe_tuple 对 mock/None/非数值的防御（返回空 tuple，不抛）。"""
        self.assertEqual(msm._safe_tuple(torch.Size([2, 3])), (2, 3))
        self.assertEqual(msm._safe_tuple((1, 2)), (1, 2))
        self.assertEqual(msm._safe_tuple(None), ())
        self.assertEqual(msm._safe_tuple("abc"), ())
        self.assertEqual(msm._safe_tuple(5), ())

    def test_empty_module_raises_parameters_invalid(self):
        """确定性修复：空模块/仅有 buffer 的模块不再抛裸 StopIteration。"""
        with self.assertRaises(msm.ParametersInvalid):
            _check_device_and_dtype(nn.Module(), torch.device("cpu"), None)
        m_buf = nn.Module()
        m_buf.register_buffer("b", torch.randn(2))
        # 有 buffer 的模块：走 buffer 的设备（cpu），不抛
        should_fb, _, _, _ = _check_device_and_dtype(m_buf, None, None)
        self.assertTrue(should_fb)


class TestTiedStorageDedup(unittest.TestCase):
    """② 共享底层 storage 的参数去重：tie 保持、共享/广播恰一次。"""

    def setUp(self):
        _install_torch_shim(self)
        self.orig_manager = msm.manager
        self.orig_to = torch.Tensor.to
        self.orig_share = getattr(torch.UntypedStorage, "_share_npu_", None)
        self.orig_new_shared = getattr(torch.UntypedStorage, "_new_shared_npu", None)
        self._orig_empty_like = None
        self._orig_empty = None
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
        if getattr(self, "_orig_empty", None) is not None:
            torch.empty = self._orig_empty
            self._orig_empty = None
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
        """R10-3：迁移必须**真的换地址**才有意义 —— 恒等 to() 会让"缓存命中后重新绑定"
        这一步被漏掉也看不出来（两个参数本来就同指针）。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(self.data_ptr()) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = self._build_tied_module()
        before_p1 = m.p1.data_ptr()
        # 让迁移返回独立副本（地址会变），这样"缓存命中后是否重新绑定"才可观测
        orig_to = torch.Tensor.to
        torch.Tensor.to = lambda self, *a, **k: self.clone()
        try:
            share_memory(m, device="npu:0")
        finally:
            torch.Tensor.to = orig_to

        self.assertNotEqual(m.p1.data_ptr(), before_p1, "迁移后地址应变化（前件）")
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
        # R3-4：迁移**前**保存两份权重的内容副本，迁移后逐项比对——
        # 只比"迁移前的指针"对"迁移后权重被覆盖"完全看不出来。
        want_p1 = m.p1.detach().clone()
        want_p2 = m.p2.detach().clone()
        self.assertFalse(torch.equal(want_p1, want_p2), "两份源数据本就不同（前件）")

        share_memory(m, device="npu:0")

        # R12-1：切片共享前会被**克隆成零偏移的独立存储**（否则从端按整块重建会形状不符）。
        # 因此两个参数的 offset 迁移后都是 0 —— 但仍各自独立迁移（下面断言 2 次 share）。
        self.assertEqual(m.p1.storage_offset(), 0, "R12-1：迁移后应为零偏移")
        self.assertEqual(m.p2.storage_offset(), 0, "R12-1：切片同样零偏移")
        self.assertEqual(len(share_calls), 2, "不同 offset 的视图应各自迁移（2 次 share），不得合并成 1 次")
        self.assertEqual(mgr.broadcast_handle.call_count, 3, "广播次数 = 签名轮 + 2（不同 offset 视图）")
        # R3-4 的关键：迁移后的权重内容必须与各自的源一致（不同视图不得互相覆盖 / 错配）
        self.assertTrue(torch.equal(m.p1.detach(), want_p1), "p1 权重被覆盖（不同 offset 视图错配）")
        self.assertTrue(torch.equal(m.p2.detach(), want_p2), "p2 权重被覆盖（不同 offset 视图错配）")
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
        # R2-15：第三项与第一项视图属性完全一致（同 ptr/offset/shape/dtype/stride），
        # 使"只缓存最近视图"的错误实现会产生第 3 次共享 → 用例倒
        m.c = nn.Parameter(big.data)
        share_memory(m, device="npu:0")
        # a 与 c 同视图 → 命中缓存（共享 1 次）；b 转置视图独立迁移（1 次）；合计 2 次
        self.assertEqual(len(share_calls), 2, "同视图的 a/c 应命中缓存（共 2 次共享，不是 3 次）")
        self.assertEqual(m.a.data_ptr(), m.c.data_ptr(), "a 与 c 应共享同一 storage")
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
        # R12-2：携带的是**参数名摘要**（定长），不是全名（长名字会撑爆 1 MiB 帧上限）
        self.assertEqual(payload[1], msm._name_digest("a"), "广播负载应携带参数名摘要（R12-2）")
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

    def _slave_manager_for(self, module, handle_factory=None, target_dtype=None):
        """构造 slave 侧 manager 桩：广播按轮返回（签名轮 + 逐 storage 句柄）。

        R2-4 引入"参数清单签名"首轮广播：slave 必须收到与本地签名一致的 payload，
        否则报 ParametersInvalid。广播序列 = [签名轮] + [每个唯一 storage 的
        (handle, 参数名)]，参数名按模块遍历顺序取每个 storage 组的首个出现者。
        """
        mgr = MagicMock()
        mgr.instance_id = 1
        mgr.instance_world_size = 2
        # 签名含"最终生效 dtype"（R5-1/R5-3）：桩必须与 share_memory 用同一个 target_dtype，
        # 否则摘要先天不等、slave 会误判两端结构不同
        sig = msm._module_signature(module, target_dtype)
        # 每个唯一 storage 组的首个参数名（签名是摘要，名字改从模块直接算）
        reps = _storage_rep_names(module)
        seq = [("__sig__", sig, None)]
        for i, rep in enumerate(reps):
            # R12-2：广播里用的是**名字摘要**（不是全名）—— 桩必须喂同样的形态，
            # 否则从端比对必然失败（got_name != _name_digest(param_name)）
            seq.append(handle_factory(i, msm._name_digest(rep)))
        mgr.broadcast_handle.side_effect = list(seq)
        mgr.broadcast_sequence = list(seq)  # R7-4：留一份原始序列供断言读取
        msm.manager = mgr
        return mgr

    def test_slave_rebuild_is_contiguous_for_transposed(self):
        """R9-1/R9-2 对称性 + R10-2：转置参数在从端重建后必须是**连续**布局
        （empty_like 会继承非连续 stride → 与主端连续化后的布局不一致 → 数值错位）。

        变异敏感：改回 empty_like 的旧写法会让本用例倒。
        """
        storages = []
        shape_ctx = {"need": 0}
        # R11-1/R11-2：原函数必须存到 self._orig_empty（tearDown 读的是它）——
        # 之前只在局部变量里保存，self._orig_empty 仍为 None → tearDown 跳过恢复 → 泄漏。
        if self._orig_empty is None:
            self._orig_empty = torch.empty

        def _empty(shape, *a, **k):
            need = 1
            for d in shape:
                need *= int(d)
            shape_ctx["need"] = need * 4  # float32 = 4 字节
            return torch.zeros(tuple(shape), dtype=k.get("dtype"))

        def _new_shared(*handle_args):
            need = shape_ctx["need"] or 64
            st = torch.UntypedStorage(need)
            storages.append(st)
            return st

        torch.empty = _empty
        torch.UntypedStorage._new_shared_npu = staticmethod(_new_shared)

        m = nn.Module()
        base = torch.randn(4, 4)
        m.w = nn.Parameter(base.t())  # 转置视图（非连续）
        self.assertFalse(m.w.is_contiguous(), "构造后应为非连续（前件）")

        mgr = self._slave_manager_for(m, handle_factory=lambda i, rep: (("h",), rep))
        share_memory(m, device="npu:0")

        self.assertTrue(m.w.is_contiguous(), "slave 侧重建必须是连续布局（R10-2/R9-2）")
        self.assertEqual(mgr.broadcast_handle.call_count, 2, "签名轮 + 该参数一次广播")

    def test_slave_maps_tied_params_onto_same_storage(self):
        """R2-16：slave 侧必须真把参数绑到共享 storage 上（用真实 set_，不是空操作）。

        修复前 set_ 被替换成 MagicMock → 删掉绑定逻辑用例仍绿（断言只看本地指针）。
        现在走真实 set_，并核对：p1 的指针等于其共享存储的指针、p1/p2 指针相同、
        且模型参数指向的存储大小与参数一致。
        """
        # R3-2：按各参数真实字节数建独立存储（不再用一个"够大就行"的 256B 共用存储），
        # 并且不再吞异常——p3 的重建失败必须暴露出来
        storages = []
        shape_ctx = {"need": 0}
        # R4-1：原函数必须存到 self._orig_empty_like（tearDown 读的就是它）——
        # 之前存在局部变量里，tearDown 拿不到 → 替换会泄漏到后续所有测试
        if self._orig_empty_like is None:
            self._orig_empty_like = torch.empty_like
        _orig_empty_like_here = self._orig_empty_like

        def _empty_like(p, device=None, dtype=None):
            # 实现先 empty_like 再 set_；这里顺带记下当前参数所需字节数
            shape_ctx["need"] = int(p.numel()) * (p.element_size() if hasattr(p, "element_size") else 4)
            return _orig_empty_like_here(p, dtype=dtype)

        # R7-4：句柄与存储必须建立**对应关系**——每个代表参数发唯一句柄，
        # 重建桩按句柄返回**预建**的对应存储；否则"重复使用首个句柄"的错误实现
        # 也能通过（旧桩忽略句柄内容、每次新造一个存储）。
        by_handle = {}

        def _new_shared(*handle_args):
            h = handle_args[0] if handle_args else None
            need = shape_ctx["need"] or 64
            st = by_handle.get(h)
            if st is None:
                st = torch.UntypedStorage(need)
                by_handle[h] = st
                storages.append(st)
            return st

        # R10-2：实现已改为 torch.empty(..., memory_format=contiguous_format) 一次分配，
        # 测试桩必须同时拦 torch.empty（否则会真的分到 privateuseone）。
        if self._orig_empty is None:
            self._orig_empty = torch.empty

        def _empty(shape, *a, **k):
            shape_ctx["need"] = 1
            for d in shape:
                shape_ctx["need"] *= int(d)
            shape_ctx["need"] *= 4  # float32
            return torch.zeros(tuple(shape), dtype=k.get("dtype"))

        torch.empty = _empty
        torch.empty_like = _empty_like
        torch.UntypedStorage._new_shared_npu = staticmethod(_new_shared)

        m = self._build_tied_module()
        before_p1 = m.p1.data_ptr()
        before_p3 = m.p3.data_ptr()
        # 每个 rep 参数一个唯一句柄（(name, 序号) 保证互不相同）
        mgr = self._slave_manager_for(m, handle_factory=lambda i, rep: ((f"h{i}", rep), rep))
        share_memory(m, device="npu:0")  # 不得抛错（含 p3 的重建）

        # R7-4：每个参数用的必须是**它自己那个句柄**对应的存储，不是别人的
        # R7-4：masked 句柄是 broadcast_handle 的**返回值**（helper 存的原始序列）
        handles = getattr(mgr, "broadcast_sequence", [])
        # 句柄形如 (("h{i}", rep), rep)：从 rep 反推该参数用的句柄
        by_rep = {}
        for h in handles:
            if len(h) == 2 and isinstance(h[0], tuple):
                by_rep[h[1]] = h[0]
        # R12-2：广播里的"名字"是**摘要**（_name_digest），断言用摘要做 key
        d_p1 = msm._name_digest("p1")
        d_p3 = msm._name_digest("p3")
        self.assertIn(d_p1, by_rep, "p1 应拿到自己的句柄")
        self.assertIn(d_p3, by_rep, "p3 应拿到自己的句柄")
        self.assertEqual(m.p1.data_ptr(), by_handle[by_rep[d_p1][0]].data_ptr(), "p1 应映射到其句柄对应的存储（R7-4）")
        self.assertEqual(m.p3.data_ptr(), by_handle[by_rep[d_p3][0]].data_ptr(), "p3 应映射到其句柄对应的存储（R7-4）")
        self.assertNotEqual(m.p1.data_ptr(), m.p3.data_ptr(), "两个参数不应共用一个存储")

        bound_ptrs = {st.data_ptr() for st in storages}
        self.assertEqual(len(storages), 2, "应为 2 个唯一 storage 各建一次（tie 组 p1/p2 + p3）")
        self.assertIn(m.p1.data_ptr(), bound_ptrs, "p1 未绑定到共享存储（data_ptr 仍是本地）")
        self.assertNotEqual(m.p1.data_ptr(), before_p1, "p1 指针未变化，说明 set_ 未真正执行")
        self.assertEqual(m.p1.data_ptr(), m.p2.data_ptr(), "slave 侧 tie 被拆散")
        # R3-2 的关键：独立参数 p3 也必须完成绑定（此前重建失败会被 at 吞掉）
        self.assertIn(m.p3.data_ptr(), bound_ptrs, "p3 未绑定到共享存储（重建被吞掉了）")
        self.assertNotEqual(m.p3.data_ptr(), before_p3, "p3 指针未变化，说明 set_ 未真正执行")

        # 3 次广播（签名轮 + 2 个唯一 storage）
        self.assertEqual(mgr.broadcast_handle.call_count, 3, "slave 收签名轮 + 唯一 storage 数(2)")

    def test_master_materializes_conjugate_and_prefix_slice(self):
        """R13-2 / R12-1（仍存在）护栏：共轭视图要物化；前缀切片（offset 0 但存储更大）要克隆。"""
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        base_c = torch.tensor([1 + 2j, 3 + 4j])
        m.cj = nn.Parameter(base_c.conj())  # 共轭视图：is_conj=True
        base_p = torch.randn(4, 4)
        m.slice = nn.Parameter(base_p[:2])  # 前缀切片：offset 0，但 storage 比张量大

        self.assertTrue(bool(m.cj.is_conj()), "构造后应为共轭视图（前件）")
        self.assertEqual(m.slice.storage_offset(), 0, "前缀切片 offset 是 0（前件）")

        share_memory(m, device="npu:0")

        self.assertEqual(len(share_calls), 2, "两个视图各自迁移")
        self.assertFalse(bool(getattr(m.cj, "is_conj", lambda: False)()), "共轭视图应被物化（R13-2）")
        self.assertEqual(
            m.slice.untyped_storage().size(),
            m.slice.numel() * m.slice.element_size(),
            "前缀切片应克隆成恰好大小的存储（R12-1 仍存在）",
        )

    def test_master_slice_shared_as_zero_offset(self):
        """R12-1 护栏：切片参数（storage_offset != 0）共享前必须克隆成零偏移独立存储——
        否则从端按整块 storage 重建会形状不符。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        base = torch.randn(4, 4)
        m.w = nn.Parameter(base[1])  # 切片：storage_offset = 4
        self.assertNotEqual(m.w.storage_offset(), 0, "构造后应带非零偏移（前件）")

        share_memory(m, device="npu:0")

        self.assertEqual(m.w.storage_offset(), 0, "共享前应克隆成零偏移（R12-1）")
        self.assertEqual(len(share_calls), 1)

    def test_master_to_called_with_contiguous_memory_format(self):
        """R11-3 护栏：主端必须**在 to() 里**就指定 contiguous_format（避免两份张量）。"""
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        m.w = nn.Parameter(torch.randn(4, 4).t())  # 转置（非连续）

        seen = {}
        orig_to = torch.Tensor.to

        def _to(self, *a, **k):
            seen["memory_format"] = k.get("memory_format")
            return orig_to(self, *a, **k)

        torch.Tensor.to = _to
        try:
            share_memory(m, device="npu:0")
        finally:
            torch.Tensor.to = orig_to

        self.assertIs(
            seen.get("memory_format"),
            torch.contiguous_format,
            "主端 to() 应指定 memory_format=contiguous_format（R11-3，避免两份张量）",
        )

    def test_master_contiguous_for_transposed_view(self):
        """R9-1/R9-2 护栏：主端共享非连续视图（转置）前必须连续化——
        否则从端按连续布局解释同一存储会数值错位。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        base = torch.randn(4, 4)
        m.w = nn.Parameter(base.t())  # 转置：非连续（stride (1,4)）

        share_memory(m, device="npu:0")

        self.assertTrue(m.w.is_contiguous(), "主端共享后应连续（R9-1/R9-2）")
        self.assertEqual(len(share_calls), 1)

    def test_duplicate_buffer_registered_twice_shares_once(self):
        """R6-1/R6-3 护栏：同一 buffer 以两个名字注册时，只能共享/广播一次。

        边迁边算 key 时，第二次读到的已是迁移后的地址 → 命中不了缓存 → 会再共享一次，
        导致广播轮次与从端错位。
        """
        share_calls = []
        torch.UntypedStorage._share_npu_ = lambda self, *a, **k: share_calls.append(1) or ("h",)
        mgr = MagicMock()
        mgr.instance_id = 0
        mgr.instance_world_size = 2
        msm.manager = mgr

        m = nn.Module()
        t = torch.randn(4)
        m.register_buffer("b1", t)
        m.register_buffer("b2", t)  # 同一 buffer 的第二个注册名
        before_ptr = t.data_ptr()

        # R7-2：必须让迁移**真的换掉地址**（否则"边迁边算 key"的错误实现也能通过：
        # 地址没变，第二次算 key 当然还命中）。让 to() 返回独立副本、_share_npu_ 返新句柄。
        _orig_to = torch.Tensor.to

        def _to(self, *a, **k):
            return self.clone()  # 独立副本（地址不同）

        torch.Tensor.to = _to
        try:
            share_memory(m, device="npu:0")
        finally:
            torch.Tensor.to = _orig_to

        self.assertNotEqual(m.b1.data_ptr(), before_ptr, "迁移后地址应发生变化（前件）")
        self.assertEqual(len(share_calls), 1, "同一 buffer 的两个注册名只能共享一次（R6-1/R6-3）")
        self.assertEqual(mgr.broadcast_handle.call_count, 2, "签名轮 + 该 buffer 一次")
        self.assertEqual(m.b1.data_ptr(), m.b2.data_ptr(), "两个注册名应指向同一共享存储")

    def test_no_global_torch_patch_leaks_after_slave_tests(self):
        """R4-1 护栏：这些用例不得把 torch.empty_like / Tensor.set_ 的替换泄漏到外面。

        泄漏只能靠"跑完之后看全局是否被改"来发现（用例彼此不干扰时功能断言抓不住）。
        """
        orig_empty_like = torch.empty_like
        orig_set_ = torch.Tensor.set_
        orig_empty = torch.empty  # R11-1/R11-2：也要查 torch.empty 有没有被还原

        # 依次跑会做替换的用例（含 R11 指出的两个转置用例）
        for name in (
            "test_slave_maps_tied_params_onto_same_storage",
            "test_slave_tied_with_dtype_cast",
            "test_master_contiguous_for_transposed_view",
            "test_slave_rebuild_is_contiguous_for_transposed",
        ):
            case = self.__class__(name)
            case.setUp()
            try:
                getattr(case, name)()
            finally:
                case.tearDown()

        self.assertIs(torch.empty_like, orig_empty_like, "torch.empty_like 被替换后未还原（泄漏）")
        self.assertIs(torch.Tensor.set_, orig_set_, "torch.Tensor.set_ 被替换后未还原（泄漏）")
        self.assertIs(torch.empty, orig_empty, "torch.empty 被替换后未还原（R11-1/R11-2 泄漏）")

    def test_slave_tied_with_dtype_cast(self):
        """评审③回归：slave 侧同时启用 tie 保持 + dtype 转换时不得误判为冲突。

        修复前一致性校验用 first.dtype（master 迁移后 = cast_dtype）比 cast_dtype，
        而 slave 侧 shared_storages 存的 first.dtype 是源 dtype（fp32），两者恒不相等
        → 第二个 tied 参数直接抛 ParametersInvalid，把合法 tie 判成冲突。
        """
        # R2-16：本用例此前用 MagicMock 替换 set_（空操作），只检查本地指针 → 删掉句柄映射
        # 也照样通过。改为真实 set_，并按参数实际字节数造独立存储、核对绑定结果。
        storages = []
        shape_ctx = {"need": 0}
        if self._orig_empty_like is None:
            self._orig_empty_like = torch.empty_like
        _orig_empty_like_here = self._orig_empty_like

        def _empty_like(p, device=None, dtype=None):
            shape_ctx["need"] = int(p.numel()) * 2  # fp16 = 2 字节
            return _orig_empty_like_here(p, dtype=dtype)

        # R7-4（仍存在）：重建桩必须**按句柄**返回预建存储（而不是每次新造）——
        # 否则"重复使用同一个句柄"的错误实现也能通过。
        by_handle = {}

        def _new_shared(*handle_args):
            h = handle_args[0] if handle_args else None
            st = by_handle.get(h)
            if st is None:
                need = shape_ctx["need"] or 64
                st = torch.UntypedStorage(need)
                by_handle[h] = st
                storages.append(st)
            return st

        if self._orig_empty is None:
            self._orig_empty = torch.empty

        def _empty(shape, *a, **k):
            shape_ctx["need"] = 1
            for d in shape:
                shape_ctx["need"] *= int(d)
            shape_ctx["need"] *= 2  # fp16
            return torch.zeros(tuple(shape), dtype=k.get("dtype"))

        torch.empty = _empty
        torch.empty_like = _empty_like
        torch.UntypedStorage._new_shared_npu = staticmethod(_new_shared)
        m = self._build_tied_module()  # p1/p2 同 storage（fp32），p3 独立
        # R7-4（仍存在）：本用例同样要给**每个代表参数唯一句柄**（此前仍是相同的 ("h",)，
        # 重建桩忽略句柄内容 → "重复使用首个句柄"的错误实现也能通过）。
        mgr = self._slave_manager_for(
            m, handle_factory=lambda i, rep: ((f"h{i}", rep), rep), target_dtype=torch.float16
        )
        share_memory(m, device="npu:0", dtype=torch.float16)  # 不得抛 ParametersInvalid

        self.assertEqual(mgr.broadcast_handle.call_count, 3, "签名轮 + tie 组一次 + p3 一次")
        self.assertEqual(m.p1.data_ptr(), m.p2.data_ptr(), "slave 侧 tie 应保持")
        self.assertEqual(m.p1.dtype, torch.float16, "slave 侧应转换为目标 dtype")
        self.assertEqual(m.p3.dtype, torch.float16, "独立参数同样转换")
        # R2-16：真实句柄映射——p1 与 p3 的指针必须来自所建的两个共享存储（不是本地张量）
        bound = {st.data_ptr() for st in storages}
        self.assertEqual(len(storages), 2, "应建 2 个共享存储（tie 组 + p3）")
        self.assertIn(m.p1.data_ptr(), bound, "p1 未映射到共享句柄")
        self.assertIn(m.p3.data_ptr(), bound, "p3 未映射到共享句柄")
        self.assertNotEqual(m.p1.data_ptr(), m.p3.data_ptr(), "独立参数不应与 tie 组共用存储")


if __name__ == "__main__":
    unittest.main(verbosity=2)

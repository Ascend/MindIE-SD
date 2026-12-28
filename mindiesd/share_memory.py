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

import atexit
import hashlib
import json
import time
from typing import Optional, Union

import zmq
import torch
from .utils.exception import ParametersInvalid
from .utils.logs.logging import logger
from .utils.safe_pickle import safe_dumps, safe_loads

# 反序列化帧上限（issue #119 健壮性 3）：NPU 共享句柄是很小的元组，1 MiB 富余多个数量级。
# 双闸：socket 层 MAXMSGSIZE + 应用层显式长度检查。
_MAX_HANDLE_FRAME_BYTES = 1 << 20

# 广播确认协议（issue #119 健壮性 2）：PUB 对订阅未传播完成的订阅者会静默丢弃（慢加入者），
# 因此 master 周期性重发并等待 slave 经 REQ/REP 回执 RECV_OK，把时序竞态变成确定性协议。
_CONFIRM_POLL_MS = 200
_CONFIRM_TIMEOUT_S = 10.0


def _validate_init_args(instance_world_size: int, instance_id: int, master_addr: str, base_port: int) -> str:
    """issue #119 健壮性 5：构造参数前置校验（触碰 NPU/socket 之前）。"""
    if not isinstance(instance_world_size, int) or isinstance(instance_world_size, bool) or instance_world_size < 1:
        raise ParametersInvalid(f"instance_world_size must be an int >= 1, but got {instance_world_size!r}")
    if not isinstance(instance_id, int) or isinstance(instance_id, bool) or not 0 <= instance_id < instance_world_size:
        raise ParametersInvalid(f"instance_id must be an int in [0, {instance_world_size}), but got {instance_id!r}")
    if not isinstance(master_addr, str) or not master_addr.strip():
        raise ParametersInvalid(f"master_addr must be a non-empty str, but got {master_addr!r}")
    if not isinstance(base_port, int) or isinstance(base_port, bool) or not 0 < base_port <= 65535:
        raise ParametersInvalid(f"base_port must be an int in (0, 65535], but got {base_port!r}")
    return master_addr.strip()


def _validate_derived_ports(device_id: int, base_port: int) -> int:
    """推导端口（pub = base + device + 100, rep = pub + 1）必须落在 (0, 65535]。

    未先校验会在构造中途抛错——若此时旧管理器已被关闭/清空，既有的可用状态就被破坏了。
    """
    pub_port = base_port + device_id + 100
    rep_port = pub_port + 1
    if not (0 < pub_port <= 65535):
        raise ParametersInvalid(
            f"derived pub port {pub_port} out of range (base_port={base_port}, device_id={device_id})"
        )
    if not (0 < rep_port <= 65535):
        raise ParametersInvalid(
            f"derived rep port {rep_port} out of range (base_port={base_port}, device_id={device_id})"
        )
    return rep_port


class ShareMemoryManager:
    def __init__(
        self, instance_world_size: int, instance_id: int, master_addr: str = "127.0.0.1", base_port: int = 5555
    ):
        master_addr = _validate_init_args(instance_world_size, instance_id, master_addr, base_port)
        self.instance_world_size = instance_world_size
        self.instance_id = instance_id
        self.device_id = torch.npu.current_device()
        self.master_addr = master_addr
        self.base_port = base_port
        self.is_master = instance_id == 0
        self._confirm_timeout_s = _CONFIRM_TIMEOUT_S
        # 广播协议状态（跨 broadcast_handle 调用维护）
        self._bcast_seq = 0
        self._ready_stash: dict = {}  # sid -> seq：快进 slave 的未来轮 READY，按轮次绑定

        self.pub_port = self.base_port + self.device_id + 100
        self.rep_port = self.pub_port + 1
        _validate_derived_ports(self.device_id, self.base_port)

        if self.is_master:
            self.rep_socket = None
            self.pub_socket = None
            try:
                self.rep_socket = self._bind_socket(zmq.REP, self.rep_port, "rep", setsockopt={zmq.RCVTIMEO: 10000})
                self.pub_socket = self._bind_socket(zmq.PUB, self.pub_port, "pub")
            except Exception:
                self.close()  # rep 绑定成功而 pub 失败时同样不泄漏（P2 修复）
                raise
        else:
            self._expect_seq = 0
            self.sub_socket = ZMQ_CONTEXT.socket(zmq.SUB)
            # 反序列化上限闸 1：socket 层拒绝超限帧 —— MAXMSGSIZE 只对"设置之后建立的连接"生效，
            # 因此必须在 connect 之前设置（否则首条连接不受保护）
            self.sub_socket.setsockopt(zmq.MAXMSGSIZE, _MAX_HANDLE_FRAME_BYTES)
            self.sub_socket.setsockopt(zmq.SUBSCRIBE, b"")
            self.sub_socket.setsockopt(zmq.RCVTIMEO, 5000)
            self.sub_socket.connect(f"tcp://{self.master_addr}:{self.pub_port}")

            self.req_socket = ZMQ_CONTEXT.socket(zmq.REQ)
            self.req_socket.connect(f"tcp://{self.master_addr}:{self.rep_port}")
            # REQ 应答等待也设超时：master 超时/退出后 slave 不应永久阻塞（P2 修复）
            self.req_socket.setsockopt(zmq.RCVTIMEO, 10000)

    def _bind_socket(self, socket_type, port: int, role: str, setsockopt=None):
        """issue #119 健壮性 4：bind 失败给出可诊断错误，且不泄漏已创建的 socket。"""
        sock = ZMQ_CONTEXT.socket(socket_type)
        try:
            sock.bind(f"tcp://{self.master_addr}:{port}")
        except zmq.ZMQError as e:
            sock.close(linger=0)
            raise ParametersInvalid(
                f"failed to bind {self.master_addr}:{port} ({role} socket, port already in use?): {e}"
            ) from e
        for option, value in (setsockopt or {}).items():
            sock.setsockopt(option, value)
        return sock

    def close(self):
        """Close all ZMQ sockets owned by this manager."""
        for attr in ('rep_socket', 'pub_socket', 'sub_socket', 'req_socket'):
            sock = getattr(self, attr, None)
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    logger.warning("Failed to close ZMQ socket '%s'", attr, exc_info=True)
                setattr(self, attr, None)

    @classmethod
    def cleanup(cls):
        global ZMQ_CONTEXT, manager
        if manager is not None:
            manager.close()
            manager = None
        if ZMQ_CONTEXT:
            ZMQ_CONTEXT.term()
            ZMQ_CONTEXT = None

    def _sid_index(self, sid) -> int:
        """把 REQ 消息的 sid 归一化为整数实例号；非法返回 -1。

        归一化是必须的："1" 与 "01" 都会通过 isdigit，若不归一会被当作两个实例重复计票
        （R2-9）。合法范围 1..instance_world_size-1。
        """
        if not (isinstance(sid, str) and sid.isascii() and sid.isdigit()):
            return -1
        # R3-1：CPython 3.11+ 对 int(str) 有 4300 位限制，超长数字串会抛 ValueError；
        # 任何转换失败都必须退化为"非法实例号"，不能让它逃出去打断主端握手
        try:
            idx = int(sid)
        except ValueError:
            return -1
        return idx if 1 <= idx < self.instance_world_size else -1

    def _valid_sid(self, sid) -> bool:
        """sid 是否为合法实例号（范围校验，非身份认证；信任模型见文档"安全边界"）。"""
        return self._sid_index(sid) >= 0

    def _stash_ready(self, sid, seq: int):
        """暂存未来轮 READY（统一入口，两处调用点共享同一上限保护）。

        上限取"合法从实例数"而非固定 1000：超过 1000 个从实例时，固定上限会丢掉
        已 ACK 的合法 READY（R2-8）。归一化后的 sid 天然去重，每个实例只占一项。
        """
        limit = max(self.instance_world_size - 1, 1)
        if len(self._ready_stash) < limit or sid in self._ready_stash:
            self._ready_stash[sid] = seq

    def _wait_ready(self, needed: int, seq: int):
        """收齐本轮 READY。未来轮的 READY 按 seq 暂存（跨轮不误满足），过期轮丢弃。"""
        stash = self._ready_stash
        ready_ids = {sid for sid, s in stash.items() if s == seq}
        # 取舍说明：本轮条目消费后即清除——若随后超时失败，这些 READY 会被丢弃而非复用。
        # 这是有意的（宁可丢 READY 等 slave 重发，也不冒跨轮误放行的风险）。
        self._ready_stash = {sid: s for sid, s in stash.items() if s > seq}  # 更远的未来轮保留
        # R8-2：整轮超时用**单调时钟截止**，而不是"每次 recv 各自的 RCVTIMEO"——
        # 否则对方一直发重复/过期的 READY，每次 recv 都能及时返回，有效实例数永远不够，
        # 主端会永久等待。
        deadline = time.monotonic() + self._confirm_timeout_s
        while len(ready_ids) < needed:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                raise TimeoutError("Master timeout waiting for child processes ready")
            # R8-2（仍存在）：recv 的 RCVTIMEO 必须按**剩余时间**收紧 ——
            # 否则整轮截止到了，最后这一次 recv 还要白等 10 秒（固定 RCVTIMEO），
            # 截止后到达的 READY 也可能被计入。
            self.rep_socket.setsockopt(zmq.RCVTIMEO, min(remaining_ms, 10000))
            try:
                msg = self.rep_socket.recv()
            except zmq.Again as e:
                if time.monotonic() > deadline:
                    raise TimeoutError("Master timeout waiting for child processes ready") from e
                continue  # 收到无效消息（重复/过期 READY）后继续等，但受整轮死线约束
            self.rep_socket.send(b"ACK")
            kind, mseq, sid = _parse_req_msg(msg)
            sid_idx = self._sid_index(sid)
            if kind == "READY" and sid_idx < 0:
                logger.warning("Ignoring READY from out-of-range instance id %r", sid)
            elif kind == "READY" and mseq == seq:
                ready_ids.add(sid_idx)
            elif kind == "READY" and mseq > seq:
                self._stash_ready(sid_idx, mseq)  # 快进 slave 的未来轮 READY：绑定轮次暂存
        self.rep_socket.setsockopt(zmq.RCVTIMEO, 10000)  # 还原默认（与 _bind_socket 一致）

    def broadcast_handle(self, handle=None, expect_signature=None):
        if self.is_master:
            needed = self.instance_world_size - 1
            self._bcast_seq += 1
            seq = self._bcast_seq
            self._wait_ready(needed, seq)

            logger.debug("Master broadcasting handle on tcp://%s:%s", self.master_addr, self.pub_port)
            # 慢加入者防护：PUB 不为未完成订阅的 subscriber 排队，首帧可能被静默丢弃。
            # 重发 + 带 seq 的 RECV_OK 确认，收满即止（无 trailing 重发）。
            payload = safe_dumps((seq, handle))
            confirmed = set()
            deadline = time.monotonic() + self._confirm_timeout_s
            self.rep_socket.setsockopt(zmq.RCVTIMEO, _CONFIRM_POLL_MS)
            try:
                self.pub_socket.send(payload)
                while len(confirmed) < needed:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"Master timeout waiting receive confirmations ({len(confirmed)}/{needed}) "
                            f"for broadcast on tcp://{self.master_addr}:{self.pub_port}"
                        )
                    try:
                        msg = self.rep_socket.recv()
                        self.rep_socket.send(b"ACK")
                        kind, mseq, sid = _parse_req_msg(msg)
                        # 注：RECV_OK 的未来轮不暂存（与 READY 不对称）——这是安全的：
                        # slave 路径全同步（READY→等ACK→收帧→RECV_OK→等ACK），
                        # 不可能在 master 仍在第 N 轮确认时发出第 N+1 轮的 RECV_OK。
                        sid_idx = self._sid_index(sid)
                        if kind in ("RECV_OK", "READY", "SIG_BAD") and sid_idx < 0:
                            logger.warning("Ignoring %s from out-of-range instance id %r", kind, sid)
                        elif kind == "SIG_BAD" and mseq == seq:
                            # R7-1：从端报告签名不一致 —— 立即中止（此时还没改任何参数）
                            raise ParametersInvalid(
                                "share_memory: an instance reported a module-structure or "
                                "effective-dtype mismatch; aborting before any parameter is modified"
                            )
                        elif kind == "RECV_OK" and mseq == seq:
                            confirmed.add(sid_idx)
                        elif kind == "READY" and mseq > seq:
                            self._stash_ready(sid_idx, mseq)
                    except zmq.Again:
                        self.pub_socket.send(payload)  # 本窗口无回执，重发
            finally:
                self.rep_socket.setsockopt(zmq.RCVTIMEO, 10000)
            logger.debug("Master broadcasted handle: %s", handle)
            return handle
        else:
            logger.debug(
                "Device %s subscribing to handle on tcp://%s:%s", self.device_id, self.master_addr, self.pub_port
            )
            expected_seq = self._expect_seq + 1
            self._req_send(f"READY:{expected_seq}:{self.instance_id}")

            try:
                while True:
                    data = self.sub_socket.recv()
                    # 反序列化上限闸 2：应用层显式长度检查（防御 socket 选项未生效/被覆盖）
                    if len(data) > _MAX_HANDLE_FRAME_BYTES:
                        raise ParametersInvalid(
                            f"share handle frame {len(data)}B exceeds {_MAX_HANDLE_FRAME_BYTES}B cap"
                        )
                    seq, recv_handle = safe_loads(data)
                    if seq < expected_seq:
                        continue  # 上一轮广播的重发残留帧，丢弃（master 收到确认前会周期重发）
                    if seq > expected_seq:
                        raise ParametersInvalid(f"unexpected broadcast sequence {seq}, expected {expected_seq}")
                    self._expect_seq = expected_seq
                    break
            except zmq.Again as e:
                raise TimeoutError(f"Device {self.device_id} timeout waiting for share handle") from e

            # R8-1：签名轮必须**先比对、再回执**。
            # 以前是从端先回 RECV_OK（主端就此结束确认循环、开始动参数），
            # 之后才在 _verify_parallel_module 里比对签名 —— 已经晚了。
            # R9-3：指定了期望签名时，**必须**收到签名负载 —— 收到普通句柄/别的标记
            # 也说明这笔"签名轮"没对上，不能当成功回执（此前结构不符就跳过校验 → 发 RECV_OK）。
            if expect_signature is not None:
                is_sig_frame = isinstance(recv_handle, tuple) and recv_handle[:1] == ("__sig__",)
                got_sig = recv_handle[1] if (is_sig_frame and len(recv_handle) > 1) else None
                if (not is_sig_frame) or got_sig != expect_signature:
                    # 比对失败：用**本轮实际 seq** 回报 SIG_BAD（不是 _bcast_seq —— 从端从不递增它）
                    try:
                        self._req_send(f"SIG_BAD:{expected_seq}:{self.instance_id}")
                    except Exception:
                        logger.warning("failed to notify master about the signature mismatch", exc_info=True)
                    raise ParametersInvalid(
                        "share_memory: the module structure or the effective target dtype differs between "
                        "instances (parameter names / shapes / effective dtypes / strides / tied-weight "
                        "grouping and the `dtype` argument must all match across processes)"
                    )

            # 回执确认（带 seq 与实例 id），让 master 的重发循环收口
            self._req_send(f"RECV_OK:{expected_seq}:{self.instance_id}")
            logger.debug("Device %s received handle: %s", self.device_id, recv_handle)
            return recv_handle

    def _req_send(self, msg: str):
        """REQ 通道发送并等待 ACK；超时转 TimeoutError（master 超时/退出后不永久阻塞）。"""
        self.req_socket.send(msg.encode())
        try:
            self.req_socket.recv()
        except zmq.Again as e:
            raise TimeoutError(f"Device {self.instance_id} timeout waiting master reply to {msg.split(':')[0]}") from e


def _split_handle(payload):
    """广播负载拆成 (handle, name)。兼容只有 handle 的旧调用形状。"""
    if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], str):
        return payload[0], payload[1]
    return payload, None


def _parse_req_msg(msg) -> tuple:
    """解析 slave 的 REQ 消息：(kind, seq, instance_id)；非法格式返回 ("?", -1, "")。"""
    try:
        kind, seq, sid = msg.decode().split(":")
        return kind, int(seq), sid
    except Exception:
        logger.warning("Malformed REQ message on share-memory channel: %r", msg)
        return "?", -1, ""


ZMQ_CONTEXT = zmq.Context.instance()
manager: Optional[ShareMemoryManager] = None


def init_share_memory(
    instance_world_size: int, instance_id: int, master_addr: str = "127.0.0.1", base_port: int = 5555
) -> ShareMemoryManager:
    """
    设置共享内存管理器实例
    Args:
        instance_world_size: 总实例数
        instance_id: 当前实例ID
        master_addr: ZMQ通信主地址（默认127.0.0.1，支持跨机通信）
        base_port: ZMQ通信基础端口（默认5555，可自定义避免端口冲突）
    Returns:
        ShareMemoryManager: 单例管理器实例
    """
    global manager
    # R7-6：入口不再重复校验 —— 构造器（__init__）里已做参数与推导端口的全部校验，
    # 且"先构造新实例、成功后再替换 manager"的顺序（R2-6）本身就保证
    # "非法参数不破坏既有管理器"。这里再校验一遍会重复查 torch.npu.current_device()。
    old = manager
    # R2-6：先构造新管理器，成功后才关闭旧实例——新端口被占用（bind 失败）时旧管理器仍可用。
    # 旧实例占用的端口若与新实例重叠，构造会失败；此时保持 old 不变并上抛，调用方可原地重试。
    new = ShareMemoryManager(instance_world_size, instance_id, master_addr, base_port)
    manager = new
    if old is not None and old is not new:
        old.close()
    return manager


def get_share_memory_manager() -> ShareMemoryManager:
    if not manager:
        raise ParametersInvalid("ShareMemoryManager has not been initialized.Please call init_share_memory first.")
    return manager


def _validate_cast_dtype(target_dtype: Optional[torch.dtype]):
    # R2-7：非 torch.dtype 对象（如字符串）会以 AttributeError 泄漏，必须转成约定的 ParametersInvalid
    if target_dtype is not None and not isinstance(target_dtype, torch.dtype):
        raise ParametersInvalid(f"dtype must be a torch.dtype or None, but got {type(target_dtype).__name__}")
    if target_dtype is not None and not (target_dtype.is_floating_point or target_dtype.is_complex):
        raise ParametersInvalid(
            f'nn.Module.to only accepts floating point or complex dtypes, but got desired dtype={target_dtype}'
        )


def _module_matches_dtype(module: torch.nn.Module, target_dtype: torch.dtype) -> bool:
    """全参数检查：任一 parameter/buffer 的 dtype 与 target 不同即需要转换。

    不能只看首个参数——混精度模块（部分层 fp32 + 部分 fp16）会被漏判。
    """
    for _, tensor in list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    ):
        # 与 nn.Module.to 语义对齐：dtype 转换只作用于浮点/复数张量，
        # 整型参数/buffer（如 num_batches_tracked）不应使短路判定永远失效
        if tensor.dtype.is_floating_point or tensor.dtype.is_complex:
            if tensor.dtype != target_dtype:
                return False
    return True


def _verify_parallel_module(module: torch.nn.Module, sm_manager, target_dtype: Optional[torch.dtype] = None) -> None:
    """比对各并行实例的模块结构签名（tie 分组必须同构），不一致直接报错。

    master 广播 (handle, signature) —— 复用现有广播通道：确认协议保证送达，
    slave 收到后与本地签名比对。签名覆盖全部参数/buffer 及其 tie 组代表名，
    因此"首次出现参数名相同但绑定对象不同"也能被发现（R2-4）。
    """
    world_size = getattr(sm_manager, "instance_world_size", 1)
    if not isinstance(world_size, int) or world_size <= 1:
        return  # 单实例/无法判定时不做校验（mock 管理器等）
    sig = _module_signature(module, target_dtype)
    if sm_manager.instance_id == 0:
        # 主端广播签名；从端会在**回执之前**比对（见 broadcast_handle 的 expect_signature），
        # 不一致就回 SIG_BAD → 主端在自己的确认循环里立刻抛（在动任何参数之前，R7-1/R8-1）
        sm_manager.broadcast_handle(("__sig__", sig, None))
        return
    # 从端：把期望签名交给 broadcast_handle —— 它在收到帧后、发 RECV_OK 之前就会比对。
    # 比对失败时它发 SIG_BAD 并抛 ParametersInvalid（不再有"先回执后比对"的窗口）。
    sm_manager.broadcast_handle(None, expect_signature=sig)


def _view_key(tensor) -> tuple:
    """视图身份键：区分**共轭/负视图**（R6-2）。

    `t.conj()` 与 `t` 共享同一 storage，data_ptr/offset/shape/dtype/stride 全都相同，
    但值不同（虚部取反）——不把 is_conj/is_neg 纳入键，会把后者静默并到前者（数据丢失）。
    """
    return (
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        str(tensor.dtype),
        tuple(tensor.stride()),
        bool(getattr(tensor, "is_conj", lambda: False)()),
        bool(getattr(tensor, "is_neg", lambda: False)()),
    )


def _collect_migration_entries(module: torch.nn.Module) -> list:
    """迁移前一次性采集 (参数名, 张量, 源视图键)。

    R6-1/R6-3：必须**在改动任何 param.data 之前**把键全部算完，否则被多次注册的
    同一对象（buffer 别名 / Parameter 别名）第二次会读到迁移后的地址、命中不了缓存，
    被当成新条目再共享一次 → 广播轮次错位。
    """
    entries = []
    for name, tensor in list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    ):
        entries.append((name, tensor, _view_key(tensor)))
    return entries


def _collect_tie_groups(module: torch.nn.Module) -> dict:
    """同名同视图的参数（tie weights）分组：key = (data_ptr, offset, shape, dtype, stride)。"""
    groups: dict = {}
    # R5-6：named_buffers() 默认 remove_duplicate=True —— 同一 buffer 以两个名字注册时
    # 只会枚举到一个名字，恢复时无法重新绑定。这里显式保留全部注册名。
    for name, tensor in list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    ):
        try:
            key = _view_key(tensor)
        except Exception:  # 元数据不可读的张量不参与分组
            continue
        groups.setdefault(key, []).append(name)
    return {k: v for k, v in groups.items() if len(v) > 1}


def _restore_tie_groups(module: torch.nn.Module, groups: dict) -> None:
    """dtype 转换后恢复 tie 绑定：同组参数重新指向首个成员的 tensor。"""
    if not groups:
        return
    # R6-5：必须保留重复注册的别名（默认 remove_duplicate=True 会丢掉别名，
    # 导致别名恢复不回来 / 签名漏掉别名）
    params = dict(module.named_parameters(remove_duplicate=False))
    params.update(dict(module.named_buffers(remove_duplicate=False)))
    for names in groups.values():
        first = params.get(names[0])
        if first is None:
            continue
        for name in names[1:]:
            tensor = params.get(name)
            if tensor is not None and tensor.shape == first.shape:
                tensor.data = first.data


def _first_param_device(module: torch.nn.Module) -> torch.device:
    """取模块首个参数的设备；无参数时退化为首个 buffer 的设备；都没有则报 ParametersInvalid。

    原先直接 `next(module.parameters())`：空模块/只有 buffer 的模块会抛裸 StopIteration
    （调用方无法按约定捕获 ParametersInvalid）。
    """
    # R8-6：只取首个，**不要 list(...) 全量枚举**（大模块每次多分配一个临时列表）
    first = next(module.parameters(), None)
    if first is not None:
        return first.device
    first = next(module.buffers(), None)
    if first is not None:
        return first.device
    raise ParametersInvalid("share_memory: module has no parameters or buffers — nothing to migrate")


def _check_device_and_dtype(
    module: torch.nn.Module, target_device: Optional[torch.device], target_dtype: Optional[torch.dtype]
):
    cur_device = _first_param_device(module)
    cpu_device = torch.device("cpu")
    meta_device = torch.device("meta")

    # R6-6：dtype 合法性校验必须在设备回退判断**之前**统一做一遍。
    # 否则 cpu / meta 路径会先调 Module.to，对整型 dtype 抛裸 TypeError
    # （而文档承诺的是 ParametersInvalid）。
    _validate_cast_dtype(target_dtype)

    if cur_device == cpu_device and (target_device is None or target_device == cpu_device):
        return True, torch.nn.Module.to(module, target_device, target_dtype), None, None
    if meta_device in (cur_device, target_device):
        return True, torch.nn.Module.to(module, target_device, target_dtype), None, None

    device_id = torch.npu.current_device()
    npu_device = torch.device(f"npu:{device_id}")
    if cur_device == npu_device:
        # 设备命中时不再无条件短路（issue #119 bug）：dtype 需要转换时执行转换。
        # dtype 已一致（或未指定）时保持原短路语义——已在目标设备的模型跳过共享路径。
        if target_dtype is None or _module_matches_dtype(module, target_dtype):
            return True, module, None, None
        # Module.to 会对每个 Parameter 单独做 dtype 转换并各分配新存储 —— 那会拆散共享
        # 同一视图的 tie 权重（R2-1/R2-2）。先记录共享组，转换后恢复绑定。
        groups = _collect_tie_groups(module)
        module = torch.nn.Module.to(module, target_device, target_dtype)
        _restore_tie_groups(module, groups)
        return True, module, None, None

    return False, None, npu_device, device_id


def _safe_tuple(value):
    """把 shape/stride 之类的元数据转成可比较的 tuple；不可迭代（如 mock）时退化为空。"""
    try:
        return tuple(int(v) for v in value)
    except Exception:
        return ()


def _name_digest(name: str) -> str:
    """参数名的定长摘要（R12-2）。

    广播负载含参数名用于两端同构校验；但**长名字会让句柄帧超过 1 MiB 上限**
    （从端拒收 → 主端一直重发到超时）。改为定长摘要：两端用同样算法，
    不等价时仍能发现"两端参数名对不上"。
    """
    return "n" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def _effective_dtype(src_dtype: torch.dtype, target_dtype: Optional[torch.dtype]) -> torch.dtype:
    """该张量迁移后**实际生效**的 dtype（与迁移循环里的 cast_dtype 规则一致）。

    签名必须用它而不是源 dtype：主从两端若一个传了 dtype 一个没传，源签名相同
    却会按不同宽度解释同一份共享数据（R5-1/R5-3）。
    """
    if target_dtype is not None and (src_dtype.is_floating_point or src_dtype.is_complex):
        return target_dtype
    return src_dtype


def _module_signature(module: torch.nn.Module, target_dtype: Optional[torch.dtype] = None) -> str:
    """模块结构签名（sha256 摘要）。

    覆盖每个 parameter/buffer 的：名字、shape、**最终生效 dtype**、stride、共享组代表名。
    用摘要而非整份内容：参数名/元数据累计可能超过单帧 1 MiB 上限（R5-2/R5-4）。

    两端必须一致——否则 tie 分组或目标 dtype 不同构时，逐 storage 广播就会静默错配（R2-4/R5-1).
    """
    rep_by_storage: dict = {}
    entries = []
    for name, tensor in list(module.named_parameters(remove_duplicate=False)) + list(
        module.named_buffers(remove_duplicate=False)
    ):
        try:
            stride = tuple(int(v) for v in tensor.stride())  # R5-5：务必"调用"stride()
        except Exception:
            stride = ()
        try:
            key = _view_key(tensor)
        except Exception:
            key = (None, 0, tuple(getattr(tensor, "shape", ())), str(getattr(tensor, "dtype", "")), stride)
        rep = rep_by_storage.setdefault(key, name)
        entries.append(
            (
                name,
                _safe_tuple(getattr(tensor, "shape", ())),
                str(_effective_dtype(tensor.dtype, target_dtype)),  # R5-1/R5-3：最终生效 dtype
                stride,
                rep,
            )
        )
    payload = json.dumps(entries, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def share_memory(
    module: torch.nn.Module, device: Optional[Union[str, torch.device]] = None, dtype: Optional[torch.dtype] = None
) -> torch.nn.Module:
    """
    Args:
        module (torch.nn.Module): 待迁移的模型实例（必传，强类型校验）
        device (Union[str, torch.device], optional): 目标设备，如"npu:0"/torch.device("npu:0")
        dtype (torch.dtype, optional): 目标数据类型，如torch.float16/torch.bfloat16

    Returns:
        torch.nn.Module: 共享内存迁移后的模型实例

    Raises:
        ParametersInvalid: 模型类型非法、数据类型非法、管理器未初始化
        TimeoutError: 子进程接收共享句柄超时
    """
    if not isinstance(module, torch.nn.Module):
        raise ParametersInvalid(f'第一个参数必须是torch.nn.Module实例，当前传入：{type(module)}')

    target_device = torch.device(device) if isinstance(device, str) else device
    target_dtype = dtype

    cur_device = _first_param_device(module)
    logger.debug(
        "%s from device '%s' to device '%s' and dtype '%s'",
        type(module).__name__,
        cur_device,
        target_device,
        target_dtype,
    )

    should_fallback, fallback_result, _, _ = _check_device_and_dtype(module, target_device, target_dtype)
    if should_fallback:
        return fallback_result

    sm_manager = get_share_memory_manager()

    # issue #119 健壮性 1：以"迁移前"源 storage 的 data_ptr 为键去重。
    # tie weights（不同 Parameter 对象共享同一底层 storage）若不去重，param.to() 会为每个
    # 参数各拷一份新 NPU storage——tie 被静默拆散（显存翻倍 + 权重同步性破坏）。
    # 主从两侧遍历同一模块结构，去重序列天然一致，广播/重建序列保持对齐。
    # 去重键 = (源 storage 基址, storage_offset)：同一 storage 的不同偏移视图是不同数据，
    # 不得并入同一 tie 组（否则切片权重会被静默覆盖）。
    # R2-4：先交换完整参数清单并比对（覆盖所有参数与 tie 组，不只首次广播的那个）
    _verify_parallel_module(module, sm_manager, target_dtype)

    # R6-1/R6-3：**迁移前一次性**把所有条目的源视图键算好。
    # 边迁边算会出错：同一对象（如被两个名字注册的 buffer、或同一 Parameter 的别名）
    # 第一次迁移后就改了 param.data，第二次再算 key 时地址已变、命中不了缓存
    # → 会被当成新条目**再共享一次**，导致广播轮次与从端错位。
    entries = _collect_migration_entries(module)

    shared_storages = {}
    for param_name, param, key in entries:
        # 源侧属性必须在迁移前捕获：迁移后 param.data = <cast 结果> 会让 param.dtype 变成
        # cast_dtype，若此时再记录/比较会导致 slave 侧 tie 判定恒不相等（评审 #905-③）。
        src_dtype = param.dtype
        # R6-11：统一走 _effective_dtype，避免"签名"与"迁移"两处各自维护同一规则
        cast_dtype = _effective_dtype(src_dtype, target_dtype)

        if key in shared_storages:
            # key 已含 (data_ptr, offset, shape, dtype, stride)：命中等价于同一数据视图，
            # 直接复用已共享 storage（不同视图各自独立成 key，不会互相覆盖缓存）
            param.data = shared_storages[key]
            continue

        if sm_manager.instance_id == 0:
            # R9-1/R9-2：主端若保留非连续布局（如转置视图），从端按连续布局
            # set_+view 会解释出**错位的数值**。共享前先显式连续化，让两端布局一致。
            # R11-3：`to()` 之后再 `.contiguous()` 会**同时保留两份完整张量**
            # （大参数在显存只够一份时就会失败）—— 用 `to(..., memory_format=contiguous_format)`
            # 一次拿到连续结果，避免瞬时峰值翻倍。
            migrated = param.to(
                device=target_device,
                dtype=cast_dtype,
                memory_format=torch.contiguous_format,
            )
            if not migrated.is_contiguous():  # 兜底：极端实现可能忽略 memory_format
                migrated = migrated.contiguous()
            # R12-1（仍存在）：不只是 storage_offset != 0 —— **前缀切片**（offset 0 但共享
            # 整块更大的 storage，如 base[:2]）同样会被按整块共享/重建 → 形状不符。
            # 判据：storage 大小是否恰好等于本张量所需字节数。
            need_bytes = migrated.numel() * migrated.element_size()
            storage_bytes = migrated.untyped_storage().size()
            if migrated.storage_offset() != 0 or storage_bytes != need_bytes:
                migrated = migrated.clone()
            # R13-2：**共轭/取负视图**是"逻辑视图"（is_conj/is_neg 改变读出的值）——
            # 只共享 storage 的话，从端重建后那面标志没了 → 逻辑值不同。
            # 共享前把逻辑值**物化**到真实存储里。
            if bool(getattr(migrated, "is_conj", lambda: False)()) or bool(
                getattr(migrated, "is_neg", lambda: False)()
            ):
                migrated = migrated.resolve_conj().resolve_neg()
            param.data = migrated
            local_storage = param.untyped_storage()._share_npu_()
            # R1-1：广播 (handle, 参数名摘要) —— 让从端校验两端同构；
            # R12-2：用**定长摘要**而非全名，避免长名字撑爆 1 MiB 帧上限
            sm_manager.broadcast_handle((local_storage, _name_digest(param_name)))
        else:
            # slave 侧显式使用 cast_dtype，与 master 写入共享 storage 的实际 dtype 一致
            # R9-1/R9-2 对称性：主端已把非连续视图连续化，从端也必须用**连续**布局重建
            # （empty_like 会继承 param 的非连续 stride，若不显式连续化则两端布局不一致）
            new_tensor = torch.empty(
                tuple(param.shape),
                dtype=cast_dtype,
                device=target_device,
                memory_format=torch.contiguous_format,  # R10-2：一次就分配连续布局（不再二次分配）
            )
            recv_storage, got_name = _split_handle(sm_manager.broadcast_handle(None))
            if got_name is not None and got_name != _name_digest(param_name):
                raise ParametersInvalid(
                    f"share_memory: instance {sm_manager.instance_id} expects a parameter whose name "
                    f"digest is '{_name_digest(param_name)}' but master broadcast '{got_name}' — "
                    "the two processes must build the module identically "
                    "(same parameter names and same tied weights)"
                )
            rebuild_storage = torch.UntypedStorage._new_shared_npu(*recv_storage)  # pylint: disable=no-member
            new_tensor.set_(rebuild_storage)
            param.data = new_tensor.view(param.shape)

        shared_storages[key] = param.data  # R5-8：key 已含视图身份，只需缓存迁移结果

    torch.npu.empty_cache()
    return module


atexit.register(ShareMemoryManager.cleanup)

#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native MXFP8 exchange for dense Ulysses attention."""

import math

import torch
import torch.distributed as dist

from . import _layers, topology
from .quantized_attention_wire import exchange_mxfp8_qkv
from .state import ParallelState


def _validate_dense_context(q, k, v, state):
    if state.group is None:
        raise ValueError("state requires an explicit Ulysses group")
    if state.cp_group is not None or state.overlap_comm or state.head_major_qkv:
        raise ValueError("dense MXFP8 requires serial Ulysses with contiguous head ownership and no CP")
    world, rank = topology.resolve_world_rank(state.group)
    if not (
        world >= 2
        and 0 <= rank < world
        and all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in (q, k, v))
        and all(t.shape == q.shape and t.dtype == q.dtype and t.device == q.device for t in (k, v))
        and q.dtype in (torch.bfloat16, torch.float16)
        and min(q.shape) > 0
        and q.shape[2] % world == 0
        and q.shape[3] % 64 == 0
    ):
        raise ValueError(
            "expected equal BF16/FP16 BSND shards, world >= 2, heads divisible by world and D divisible by 64"
        )
    _layers.require_dense_mxfp8_runtime(q.device)
    if state.quantized_comm and not _can_pack(q):
        raise ValueError("direct MXFP8 QKV reuse unavailable; agree on original precision before calling")
    return world, rank


def supports_mxfp8_usp_reuse(q, k, v, *, state):
    """Check local eligibility for one packed QKV exchange without issuing collectives.

    All ranks must agree before entering distributed_mxfp8_attention.
    """
    if not isinstance(state, ParallelState) or not state.quantized_comm:
        return False
    try:
        world, rank = _validate_dense_context(q, k, v, state)
        state._check_execution()
        state._check_resolved_context(world, rank, q.device, bind=False)
    except (RuntimeError, ValueError):
        return False
    return True


def _can_pack(q):
    batch, tokens = q.shape[:2]
    if tokens % 64 and (batch != 1 or tokens < 128):
        return False
    if torch.compiler.is_compiling():
        return False
    capture = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    try:
        return callable(capture) and not capture()
    except RuntimeError:
        return False


def _forward_shard(x, group, world, counts):
    batch, tokens, heads, width = x.shape
    send = x.unflatten(2, (world, heads // world)).movedim(2, 0).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    counts["a2a_calls"] += 1
    return received.transpose(0, 1).reshape(batch, world * tokens, heads // world, width)


def _run_mxfp8_fa(query, key, value, *, q_rot, k_rot, scale, fia_head_chunk_size):
    """Split only local heads after exchange, leaving TND sequence boundaries intact."""

    def compute(q, k, v):
        return _layers.mxfp8_attention_forward(
            q,
            k,
            v,
            layout="BSND",
            q_rot=q_rot,
            k_rot=k_rot,
            scale=scale,
            pre_tokens=2147483647,
            next_tokens=2147483647,
        )

    if fia_head_chunk_size is None or query.shape[2] <= fia_head_chunk_size:
        return compute(query, key, value)
    chunks = (tensor.split(fia_head_chunk_size, dim=2) for tensor in (query, key, value))
    return torch.cat(
        [compute(q.contiguous(), k.contiguous(), v.contiguous()) for q, k, v in zip(*chunks, strict=True)], dim=2
    )


def _run_reused_mxfp8_fa(q, k, v, group, world, rank, *, counts, q_rot, k_rot, scale, fia_head_chunk_size):
    if q_rot is not None:
        q = torch.matmul(q, q_rot)
    if k_rot is not None:
        k = torch.matmul(k, k_rot)
    qk, (v8, vs) = exchange_mxfp8_qkv(q, k, v, group, world, rank, head_chunk_size=fia_head_chunk_size, counts=counts)
    batch, tokens, _, width = q.shape
    out_dtype = q.dtype
    del q, k
    length = tokens * world
    lengths = [length * (index + 1) for index in range(batch)]
    heads = v8.shape[1]
    chunk = fia_head_chunk_size or heads
    outputs = []
    for (q8, qs, k8, ks), v_part, vs_part in zip(qk, v8.split(chunk, dim=1), vs.split(chunk, dim=1), strict=True):
        output = _layers.prequantized_mxfp8_fia(
            (q8, qs),
            (k8, ks),
            (v_part.contiguous(), vs_part.contiguous()),
            q_seq_lens=lengths,
            kv_seq_lens=lengths,
            scale=scale,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            out_dtype=out_dtype,
        )
        outputs.append(output)
    result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    return result.reshape(batch, length, heads, width)


def distributed_mxfp8_attention(
    q, k, v, *, state: ParallelState, q_rot=None, k_rot=None, scale=None, fia_head_chunk_size=None
):
    """Dense noncausal attention on equally sized, fully valid BSND shards in group order.

    The caller owns a serial Ulysses state and supplies identical options on every rank.
    Quantized communication requires direct QKV reuse. Output always returns in the
    local input shape and dtype. A failed exchange must never be retried.
    """
    if not isinstance(state, ParallelState):
        raise TypeError("state must be a ParallelState")
    state._last_call_stats = None
    world, rank = _validate_dense_context(q, k, v, state)
    if fia_head_chunk_size is not None and (
        isinstance(fia_head_chunk_size, bool) or not isinstance(fia_head_chunk_size, int) or fia_head_chunk_size <= 0
    ):
        raise ValueError("fia_head_chunk_size must be a positive integer")
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite number")
    options = dict(
        q_rot=_layers.validate_rotation(q, q_rot, "q_rot"),
        k_rot=_layers.validate_rotation(k, k_rot, "k_rot"),
        scale=scale,
        fia_head_chunk_size=fia_head_chunk_size,
    )
    state._check_resolved_context(world, rank, q.device, bind=True)
    stream = torch.npu.current_stream(q.device)
    state._begin_serial_execution(stream)
    try:
        counts = {"a2a_calls": 0, "allreduce": 0}
        if state.quantized_comm:
            result = _run_reused_mxfp8_fa(q, k, v, state.group, world, rank, counts=counts, **options)
        else:
            shards = (_forward_shard(x, state.group, world, counts) for x in (q, k, v))
            result = _run_mxfp8_fa(*shards, **options)
        if result.shape[0] == 1:
            # Send each token's local heads as one row. This keeps contiguous FIA
            # output in place and gives every rank the same wire order regardless of strides.
            result = result.flatten(2).unsqueeze(2)
        send = topology.split_into_ranks(result, world)
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=state.group)
        counts["a2a_calls"] += 1
        output = topology.merge_ranks(received).view_as(q)
        event = torch.npu.Event()
        event.record(stream)
        state._finish_execution(event)
        state.a2a_total += counts["a2a_calls"]
        state.allreduce_total += counts["allreduce"]
        state._last_call_stats = {"precision": "mxfp8", "quantized_comm": state.quantized_comm, **counts}
        return output
    except Exception:
        state._fail_execution()
        raise

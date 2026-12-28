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

"""Optional low-overhead stage timer for one MHMoE layer (split/route/experts/merge).

Enabled only when ``MINDIE_MOE_STAGE_TIMER=1`` and only on global rank 0.
Each ``moe_stage(name)`` records a pair of async NPU stream events around the
wrapped call and appends them to an in-memory list (no host sync).  The caller
(LightX2V runner) calls ``flush_moe_stages(step_idx)`` once per DiT step after
the step already synchronised the device, which logs the per-layer average of
each stage:

    [MoeStageTimer] Rank 0 - step=N layers=36 per_layer_ms split_alltoall=...
    router_topk=... local_ffn=... alltoall_merge=... sum=...

Overhead: two async ``Event.record`` calls per stage per layer (rank 0 only).
"""

from __future__ import annotations

import contextlib
import os

import torch

from ...utils.logs.logging import logger

ENABLED = os.environ.get("MINDIE_MOE_STAGE_TIMER", "0") == "1"
_STAGES = ("split_alltoall", "router_topk", "local_ffn", "alltoall_merge")
_rank0: bool | None = None
_events: list[tuple[str, object, object]] = []


def _is_rank0() -> bool:
    global _rank0
    if _rank0 is None:
        try:
            import torch.distributed as dist

            _rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            _rank0 = True
    return _rank0


@contextlib.contextmanager
def moe_stage(name: str):
    if not ENABLED or not _is_rank0() or not torch.npu.is_available():
        yield
        return
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end.record()
        _events.append((name, start, end))


def flush_moe_stages(step_idx: int | None = None) -> None:
    if not _events:
        return
    try:
        torch.npu.synchronize()
    except Exception:  # nosec B110 - the optional stage timer must never break the inference step
        pass
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for name, start, end in _events:
        try:
            ms = float(start.elapsed_time(end))
        except Exception:
            continue
        totals[name] = totals.get(name, 0.0) + ms
        counts[name] = counts.get(name, 0) + 1
    _events.clear()
    if not all(stage in totals for stage in _STAGES):
        return
    n_layers = max(counts.values())
    per_layer = {stage: totals[stage] / counts[stage] for stage in _STAGES}
    detail = " ".join(f"{stage}={per_layer[stage]:.3f}" for stage in _STAGES)
    logger.info(
        "[MoeStageTimer] Rank 0 - step=%s layers=%s per_layer_ms %s sum=%.3f",
        step_idx,
        n_layers,
        detail,
        sum(per_layer.values()),
    )


__all__ = ["flush_moe_stages", "moe_stage"]

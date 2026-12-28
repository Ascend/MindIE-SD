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

"""Configuration data structures for the fused_mhmoe entry."""

from __future__ import annotations

import math
from dataclasses import dataclass


VALID_SCORE_FUNCS = ("sigmoid", "softmax")

# Fixed dimension profiles of the ``local_moe_ffn_mixed_w4a4_w8a8`` kernel:
# ``head_dim -> (routed_intermediate, top_k, hidden, shared_intermediate)``.
# Kept next to the pure-Python config so weight preparation and the operator
# metadata validator share one source of truth.
MIXED_W4A4_W8A8_PROFILES: dict[int, tuple[int, int, int, int]] = {
    256: (1280, 6, 3072, 1280),
    512: (2048, 8, 6144, 2048),
}

# Fixed dimension profile of the ``local_moe_ffn_w8a8`` kernel (all-W8A8:
# routed and shared/modality experts use OCP MXFP8):
# ``head_dim -> (routed_intermediate, top_k, hidden, shared_intermediate)``.
W8A8_PROFILES: dict[int, tuple[int, int, int, int]] = {
    512: (2048, 8, 6144, 2048),
}


def _require_int(name: str, value: object, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_range(name: str, value: object) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be a (start, end) tuple, got {value!r}")
    start, end = value
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise TypeError(f"{name} bounds must be ints, got {value!r}")
    if start < 0 or end <= start:
        raise ValueError(f"{name} must satisfy 0 <= start < end, got {value!r}")
    return value


@dataclass(frozen=True)
class MHMoEConfig:
    """Structure and routing semantics of a multi-head MoE layer."""

    num_heads: int
    head_dim: int
    num_experts: int
    top_k: int
    intermediate_size: int
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 1.0
    # Model hidden width (pre-norm input / merge output / shared-expert width).
    # ``None`` keeps the square convention ``num_heads * head_dim``; rectangular
    # models (e.g. hidden 6144, 16 heads x head_dim 512) pass it explicitly.
    hidden_size: int | None = None

    def __post_init__(self) -> None:
        num_heads = _require_int("num_heads", self.num_heads)
        head_dim = _require_int("head_dim", self.head_dim)
        num_experts = _require_int("num_experts", self.num_experts)
        top_k = _require_int("top_k", self.top_k)
        intermediate = _require_int("intermediate_size", self.intermediate_size)
        if self.hidden_size is None:
            object.__setattr__(self, "hidden_size", num_heads * head_dim)
        else:
            object.__setattr__(self, "hidden_size", _require_int("hidden_size", self.hidden_size))
        if top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must be <= num_experts ({num_experts})")
        if not isinstance(self.score_func, str) or self.score_func not in VALID_SCORE_FUNCS:
            raise ValueError(f"score_func must be one of {VALID_SCORE_FUNCS}, got {self.score_func!r}")
        if not isinstance(self.route_norm, bool):
            raise TypeError(f"route_norm must be a bool, got {type(self.route_norm).__name__}")
        if isinstance(self.route_scale, bool) or not isinstance(self.route_scale, (int, float)):
            raise TypeError(f"route_scale must be a number, got {type(self.route_scale).__name__}")
        if not math.isfinite(float(self.route_scale)) or self.route_scale <= 0:
            raise ValueError(f"route_scale must be finite and > 0, got {self.route_scale!r}")
        del num_heads, head_dim, num_experts, intermediate

    @property
    def split_merge_dim(self) -> int:
        """Width of the split-linear output / merge-linear input (``num_heads * head_dim``)."""

        return self.num_heads * self.head_dim

    @property
    def num_flat_experts(self) -> int:
        return self.num_heads * self.num_experts


def valid_head_parallel_sizes(num_heads: int, world_size: int) -> list[int]:
    """Return every ``head_parallel_size`` value that partitions ``num_heads`` over ``world_size``."""

    valid: list[int] = []
    for head_parallel_size in range(1, world_size + 1):
        if world_size % head_parallel_size:
            continue
        if num_heads % head_parallel_size:
            continue
        valid.append(head_parallel_size)
    return valid


@dataclass(frozen=True)
class MHMoEParallelConfig:
    """HEAD-parallel topology: W ranks on a P x G grid with full-mesh blocks.

    ``head_parallel_size`` (``G``) splits the MoE head axis into ``G``
    contiguous head segments; ``P = world_size // G`` ranks hold the same head
    segment (weights are replicated across positions, never sharded or
    gathered) and process different token shards.  Each rank owns head segment
    ``group_id = rank % G`` and token shard ``position = rank // G``.  Ranks
    with the same position form the exchange group for the token all-to-all:
    a contiguous block ``(p * G, ..., p * G + G - 1)``, which lands inside the
    same Ascend full-mesh card group (e.g. ranks 0..3 and ranks 4..7).

    Default rank layout: ``group_id = rank % G``, ``position = rank // G``;
    exchange group ``p`` is ``(p * G + g for g in 0..G-1)``.
    """

    head_parallel_size: int = 1
    exchange_group: object | None = None
    world_size: int = 1
    rank: int = 0

    def __post_init__(self) -> None:
        world_size = _require_int("world_size", self.world_size)
        head_parallel_size = _require_int("head_parallel_size", self.head_parallel_size)
        if world_size % head_parallel_size:
            valid = [g for g in range(1, world_size + 1) if world_size % g == 0]
            raise ValueError(
                f"head_parallel_size ({head_parallel_size}) must divide world_size ({world_size}); "
                f"valid head_parallel_size: {valid}"
            )
        rank = _require_int("rank", self.rank, minimum=0)
        if rank >= world_size:
            raise ValueError(f"rank ({rank}) must be in [0, {world_size - 1}]")

    @property
    def position_size(self) -> int:
        return self.world_size // self.head_parallel_size

    def exchange_groups(self) -> tuple[tuple[int, ...], ...]:
        """Resolve the default token-exchange groups (contiguous full-mesh blocks)."""

        group = self.head_parallel_size
        position_size = self.position_size
        return tuple(tuple(p * group + g for g in range(group)) for p in range(position_size))

    @property
    def group_id(self) -> int:
        """Head segment index owned by ``rank``."""

        return self.rank % self.head_parallel_size

    @property
    def position(self) -> int:
        """Token-shard index (exchange group) of ``rank``."""

        return self.rank // self.head_parallel_size

    def local_head_range(self, num_heads: int) -> tuple[int, int]:
        """Global head range ``[start, end)`` computed by this rank."""

        num_heads = _require_int("num_heads", num_heads)
        if num_heads % self.head_parallel_size:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by head_parallel_size ({self.head_parallel_size}); "
                f"valid head_parallel_size: {valid_head_parallel_sizes(num_heads, self.world_size)}"
            )
        heads_per_group = num_heads // self.head_parallel_size
        start = self.group_id * heads_per_group
        return start, start + heads_per_group

    def validate_for(self, config: MHMoEConfig) -> None:
        """Validate the head split for ``config``; errors list the legal values."""

        valid = valid_head_parallel_sizes(config.num_heads, self.world_size)
        if self.head_parallel_size not in valid:
            raise ValueError(
                f"head_parallel_size ({self.head_parallel_size}) is invalid for num_heads={config.num_heads}, "
                f"world_size={self.world_size}; valid head_parallel_size: {valid}"
            )


__all__ = [
    "MHMoEConfig",
    "MHMoEParallelConfig",
    "MIXED_W4A4_W8A8_PROFILES",
    "W8A8_PROFILES",
    "VALID_SCORE_FUNCS",
    "valid_head_parallel_sizes",
]

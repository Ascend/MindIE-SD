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

"""MHMoE HEAD-parallel topology and token exchange.

W ranks form a ``G`` (head_parallel_size) x ``P = W / G`` (position) grid.
Rank ``rank`` sits at ``group_id = rank % G`` and ``position = rank // G``:
it owns head segment ``group_id`` (``H / G`` heads) and computes it for the
tokens exchanged with the other head segments of its position ``p`` (the
contiguous block ``(p*G, ..., p*G + G - 1)``).  Every rank of a head segment
holds the complete ``(H / G) * E`` routed weight bank; weights are replicated
across the ``P`` positions (no sharding, no gather).

The exchange process groups are created by
:func:`resolve_parallel_config` after ``torch.distributed`` is initialized,
cached per ``(world_size, head_parallel_size)`` and bounded to the lifetime of
the current ``torch.distributed.group.WORLD`` (the cache is cleared when WORLD
is replaced or garbage-collected), and selected by position.  There is no
topology override: ``head_parallel_size > 1`` always needs an initialized
``torch.distributed`` process group.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .config import MHMoEConfig, MHMoEParallelConfig, _require_int
from .weights import require_head_parallel_weight_ref

__all__ = [
    "MHMoEParallelConfig",
    "HeadParallelTopology",
    "resolve_parallel_config",
    "resolve_topology",
    "local_mh_config",
    "require_head_parallel_weight_ref",
    "exchange_forward",
    "reverse_exchange",
]

# Created exchange process groups, keyed by (world_size, head_parallel_size,
# exchange groups).  The cache is bound to the current dist.group.WORLD object
# (see _bind_exchange_cache_to_world): switching or destroying the distributed
# environment drops the old groups instead of keeping freed process groups
# alive and never matches a stale entry by a reused id().
_EXCHANGE_GROUP_CACHE: dict[tuple, tuple[object, ...]] = {}
_CACHE_WORLD_REF: weakref.ReferenceType | None = None
_CACHE_WORLD_STRONG: object | None = None


def _current_world() -> object | None:
    return getattr(getattr(dist, "group", None), "WORLD", None)


def _on_world_dead(dead_ref: weakref.ReferenceType) -> None:
    """Drop cached groups when the bound WORLD dies (ignores stale callbacks)."""

    global _CACHE_WORLD_REF
    if _CACHE_WORLD_REF is dead_ref:
        _CACHE_WORLD_REF = None
        _EXCHANGE_GROUP_CACHE.clear()


def _bind_exchange_cache_to_world(world: object | None) -> None:
    """Bind the exchange-group cache to ``world``'s identity and lifetime."""

    global _CACHE_WORLD_REF, _CACHE_WORLD_STRONG
    if _CACHE_WORLD_REF is not None:
        if _CACHE_WORLD_REF() is world:
            return
    elif _CACHE_WORLD_STRONG is world:
        return
    _EXCHANGE_GROUP_CACHE.clear()
    _CACHE_WORLD_REF = None
    _CACHE_WORLD_STRONG = None
    if world is None:
        return
    try:
        _CACHE_WORLD_REF = weakref.ref(world, _on_world_dead)
    except TypeError:
        # Non-weakref-able WORLD: keep a strong identity token instead, so a
        # replacement is still detected by object identity (not id()).
        _CACHE_WORLD_STRONG = world


def resolve_parallel_config(head_parallel_size: int = 1) -> MHMoEParallelConfig:
    """Resolve the HEAD-parallel topology, creating the exchange group if needed.

    ``head_parallel_size == 1`` never touches ``torch.distributed`` and returns
    the trivial single-rank config.  ``head_parallel_size > 1`` reads
    ``dist.get_world_size()`` / ``dist.get_rank()``, creates the contiguous
    exchange groups with ``dist.new_group`` on first use per ``(world_size,
    head_parallel_size)``, caches them for the lifetime of the current
    ``dist.group.WORLD``, and returns the config holding this rank's group.
    """

    head_parallel_size = _require_int("head_parallel_size", head_parallel_size)
    if head_parallel_size == 1:
        return MHMoEParallelConfig()

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            f"head_parallel_size={head_parallel_size} requires an initialized torch.distributed process group"
        )
    _bind_exchange_cache_to_world(_current_world())
    distributed_world = dist.get_world_size()
    distributed_rank = dist.get_rank()
    layout = MHMoEParallelConfig(
        head_parallel_size=head_parallel_size,
        world_size=distributed_world,
        rank=distributed_rank,
    )
    groups = layout.exchange_groups()
    cache_key = (distributed_world, head_parallel_size, groups)
    created = _EXCHANGE_GROUP_CACHE.get(cache_key)
    if created is None:
        # Every rank creates the complete deterministic set in the same order.
        created = tuple(dist.new_group(ranks=list(group)) for group in groups)
        _EXCHANGE_GROUP_CACHE[cache_key] = created
    return MHMoEParallelConfig(
        head_parallel_size=head_parallel_size,
        exchange_group=created[layout.position],
        world_size=distributed_world,
        rank=distributed_rank,
    )


@dataclass(frozen=True)
class HeadParallelTopology:
    """Resolved rank-local view of an ``MHMoEParallelConfig``."""

    rank: int
    world_size: int
    head_parallel_size: int
    position_size: int
    group_id: int
    position: int
    local_heads: int
    local_total_experts: int
    head_range: tuple[int, int]
    exchange_rank_order: tuple[int, ...]
    exchange_group_ids: tuple[int, ...]
    self_index: int
    exchange_group: object | None


def resolve_topology(config: MHMoEConfig, parallel_config: MHMoEParallelConfig) -> HeadParallelTopology:
    """Validate the topology for ``config`` and resolve this rank's mapping."""

    if not isinstance(config, MHMoEConfig):
        raise TypeError(f"config must be an MHMoEConfig, got {type(config).__name__}")
    if not isinstance(parallel_config, MHMoEParallelConfig):
        raise TypeError(f"parallel_config must be an MHMoEParallelConfig, got {type(parallel_config).__name__}")
    parallel_config.validate_for(config)
    head_parallel_size = parallel_config.head_parallel_size
    world_size = parallel_config.world_size
    local_heads = config.num_heads // head_parallel_size
    exchange_groups = parallel_config.exchange_groups()
    group_id = parallel_config.group_id
    position = parallel_config.position
    order = exchange_groups[position]
    if len(order) != head_parallel_size:
        raise ValueError(
            f"exchange group at position {position} must contain {head_parallel_size} ranks, got {order!r}"
        )
    exchange_group_ids = tuple(rank % head_parallel_size for rank in order)
    if order[group_id] != parallel_config.rank:
        raise ValueError(
            f"rank ({parallel_config.rank}) must sit at grid position ({group_id}, {position}) in the "
            f"exchange group {order!r}"
        )
    head_range = parallel_config.local_head_range(config.num_heads)
    return HeadParallelTopology(
        rank=parallel_config.rank,
        world_size=world_size,
        head_parallel_size=head_parallel_size,
        position_size=parallel_config.position_size,
        group_id=group_id,
        position=position,
        local_heads=local_heads,
        local_total_experts=local_heads * config.num_experts,
        head_range=head_range,
        exchange_rank_order=tuple(order),
        exchange_group_ids=exchange_group_ids,
        self_index=group_id,
        exchange_group=parallel_config.exchange_group,
    )


def local_mh_config(config: MHMoEConfig, parallel_config: MHMoEParallelConfig) -> MHMoEConfig:
    """Return the per-rank ``MHMoEConfig`` (local head count) for routing/experts."""

    if not isinstance(parallel_config, MHMoEParallelConfig):
        raise TypeError(f"parallel_config must be an MHMoEParallelConfig, got {type(parallel_config).__name__}")
    parallel_config.validate_for(config)
    if parallel_config.head_parallel_size == 1:
        return config
    return MHMoEConfig(
        num_heads=config.num_heads // parallel_config.head_parallel_size,
        head_dim=config.head_dim,
        num_experts=config.num_experts,
        top_k=config.top_k,
        intermediate_size=config.intermediate_size,
        score_func=config.score_func,
        route_norm=config.route_norm,
        route_scale=config.route_scale,
        hidden_size=config.hidden_size,
    )


def _require_dist_exchange(topology: HeadParallelTopology) -> None:
    if topology.exchange_group is None:
        raise ValueError(
            "exchange_group is required for HEAD parallel execution; pass an initialized "
            "torch.distributed ProcessGroup or let prepare_mhmoe_weights create it"
        )
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("HEAD parallel execution requires an initialized torch.distributed group")


def _as_int_tuple(name: str, values: object) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"token_state {name} must be a tuple of ints, got {type(values).__name__}")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"token_state {name} entries must be int, got {type(value).__name__}")
        result.append(int(value))
    return tuple(result)


def _validate_exchange_state(
    topology: HeadParallelTopology,
    split_sizes: object,
    rank_order: object,
    group_ids: object,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Validate ``token_state`` routing metadata against the topology before any collective.

    ``group_ids`` must be a permutation of ``0..G-1`` (every head segment is
    written exactly once by :func:`reverse_exchange`) and match the topology's
    exchange group ids; ``rank_order`` must match the topology's exchange rank
    order.  Validation happens before communication so a bad state fails on all
    ranks consistently instead of leaving unwritten head slices.
    """

    head_parallel_size = topology.head_parallel_size
    split_sizes_t = _as_int_tuple("split_sizes", split_sizes)
    group_ids_t = _as_int_tuple("group_ids", group_ids)
    rank_order_t = _as_int_tuple("rank_order", rank_order)
    if len(split_sizes_t) != head_parallel_size or len(group_ids_t) != head_parallel_size:
        raise ValueError(
            f"token_state must describe {head_parallel_size} exchange members, got "
            f"split_sizes={split_sizes_t!r}, group_ids={group_ids_t!r}"
        )
    if any(size < 0 for size in split_sizes_t):
        raise ValueError(f"token_state split_sizes must be non-negative, got {split_sizes_t!r}")
    if sorted(group_ids_t) != list(range(head_parallel_size)):
        raise ValueError(f"token_state group_ids {group_ids_t!r} must be a permutation of 0..{head_parallel_size - 1}")
    expected_group_ids = tuple(topology.exchange_group_ids)
    if group_ids_t != expected_group_ids:
        raise ValueError(
            f"token_state group_ids {group_ids_t!r} do not match the topology exchange group ids {expected_group_ids!r}"
        )
    expected_rank_order = tuple(topology.exchange_rank_order)
    if rank_order_t != expected_rank_order:
        raise ValueError(
            f"token_state rank_order {rank_order_t!r} does not match the topology exchange rank order "
            f"{expected_rank_order!r}"
        )
    return split_sizes_t, group_ids_t, rank_order_t


def exchange_forward(
    hidden_states: torch.Tensor,
    topology: HeadParallelTopology,
    config: MHMoEConfig,
    split_sizes: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, dict | None]:
    """Gather the exchange group's tokens for this rank's head segment.

    Input ``[T_rank, H, D]`` (local tokens, all heads) -> output
    ``[sum(T_exchange), H/G, D]`` ordered by the exchange group's rank order.
    ``split_sizes`` may carry the already-resolved per-member token counts
    (in exchange sender order) to skip the ``all_gather`` and host sync; when
    omitted they are gathered from the exchange group.
    """

    if hidden_states.ndim != 3:
        raise ValueError(f"HEAD parallel hidden_states must be [T, H, D], got shape {tuple(hidden_states.shape)}")
    if tuple(hidden_states.shape[1:]) != (config.num_heads, config.head_dim):
        raise ValueError(
            f"HEAD parallel hidden_states must be [T, {config.num_heads}, {config.head_dim}], "
            f"got shape {tuple(hidden_states.shape)}"
        )
    if topology.head_parallel_size == 1:
        return hidden_states, None
    _require_dist_exchange(topology)

    head_parallel_size = topology.head_parallel_size
    local_heads = topology.local_heads
    head_dim = config.head_dim
    tokens = int(hidden_states.shape[0])

    if split_sizes is None:
        local_count = torch.tensor([tokens], dtype=torch.int64, device=hidden_states.device)
        counts = [torch.empty_like(local_count) for _ in range(head_parallel_size)]
        dist.all_gather(counts, local_count, group=topology.exchange_group)
        resolved_split_sizes = tuple(int(count.item()) for count in counts)
    else:
        if not isinstance(split_sizes, (tuple, list)):
            raise TypeError(f"split_sizes must be a tuple of ints, got {type(split_sizes).__name__}")
        resolved_split_sizes = tuple(int(size) for size in split_sizes)
        if len(resolved_split_sizes) != head_parallel_size:
            raise ValueError(
                f"split_sizes must contain {head_parallel_size} exchange members, got {resolved_split_sizes!r}"
            )
        if any(size < 0 for size in resolved_split_sizes):
            raise ValueError(f"split_sizes must be non-negative, got {resolved_split_sizes!r}")
        if resolved_split_sizes[topology.self_index] != tokens:
            raise ValueError(
                f"split_sizes[{topology.self_index}]={resolved_split_sizes[topology.self_index]} "
                f"does not match the local token count {tokens}"
            )

    # Each destination receives, from every sender, its full token slice with
    # the head block owned by the destination's head segment.  One ``stack``
    # copy collects the per-destination slices; no per-slice ``contiguous``.
    send_chunks = [
        hidden_states[:, gid * local_heads : (gid + 1) * local_heads, :] for gid in topology.exchange_group_ids
    ]
    send = torch.stack(send_chunks, dim=0).contiguous().view(-1)
    total_tokens = sum(resolved_split_sizes)
    recv = torch.empty(
        total_tokens * local_heads * head_dim,
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=[size * local_heads * head_dim for size in resolved_split_sizes],
        input_split_sizes=[tokens * local_heads * head_dim] * head_parallel_size,
        group=topology.exchange_group,
    )
    x_local = recv.view(total_tokens, local_heads, head_dim)
    state = {
        "split_sizes": resolved_split_sizes,
        "rank_order": topology.exchange_rank_order,
        "group_ids": topology.exchange_group_ids,
    }
    return x_local, state


def reverse_exchange(
    output_local: torch.Tensor,
    topology: HeadParallelTopology,
    token_state: dict | None,
    config: MHMoEConfig,
) -> torch.Tensor:
    """Send each token slice's head block back and restore ``[T_rank, H, D]``."""

    if topology.head_parallel_size == 1:
        if token_state is not None:
            raise ValueError("token_state must be None when head_parallel_size == 1")
        return output_local
    if token_state is None:
        raise ValueError("token_state is required to reverse a HEAD-parallel exchange")
    if not isinstance(token_state, dict):
        raise TypeError(f"token_state must be a dict or None, got {type(token_state).__name__}")
    if output_local.ndim != 3 or tuple(output_local.shape[1:]) != (
        topology.local_heads,
        config.head_dim,
    ):
        raise ValueError(
            f"local expert output must be [T_exchange, {topology.local_heads}, {config.head_dim}], "
            f"got shape {tuple(output_local.shape)}"
        )
    for key in ("split_sizes", "group_ids", "rank_order"):
        if key not in token_state:
            raise ValueError(f"token_state must provide {key!r} to reverse a HEAD-parallel exchange")
    split_sizes, group_ids, _ = _validate_exchange_state(
        topology,
        token_state["split_sizes"],
        token_state["rank_order"],
        token_state["group_ids"],
    )
    head_parallel_size = topology.head_parallel_size
    local_heads = topology.local_heads
    head_dim = config.head_dim
    if sum(split_sizes) != output_local.shape[0]:
        raise ValueError(
            f"exchange token count mismatch: sum(split_sizes)={sum(split_sizes)} != "
            f"output tokens={output_local.shape[0]}"
        )
    local_tokens = split_sizes[topology.self_index]
    recv = torch.empty(
        head_parallel_size * local_tokens * local_heads * head_dim,
        dtype=output_local.dtype,
        device=output_local.device,
    )
    dist.all_to_all_single(
        recv,
        output_local.contiguous().view(-1),
        output_split_sizes=[local_tokens * local_heads * head_dim] * head_parallel_size,
        input_split_sizes=[size * local_heads * head_dim for size in split_sizes],
        group=topology.exchange_group,
    )
    total_heads = config.num_heads
    out = torch.empty(
        (local_tokens, total_heads, head_dim),
        dtype=output_local.dtype,
        device=output_local.device,
    )
    recv_view = recv.view(head_parallel_size, local_tokens, local_heads, head_dim)
    for sender_idx, gid in enumerate(group_ids):
        out[:, gid * local_heads : (gid + 1) * local_heads, :] = recv_view[sender_idx]
    return out

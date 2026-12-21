# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Private DSA entry with the dev caller-owned state interface."""

from dataclasses import asdict
from functools import partial
from math import sqrt

import torch

from .config import build_parallel_config
from .pipeline import build_chain
from .state import ParallelState


def distributed_sparse_attention(
    q,
    k,
    v,
    spans,
    chunking=None,
    head_groups=None,
    *,
    state,
    world=None,
    rank=None,
    precision="mix",
    inner_precise=None,
    sparse_type="rf_v3",
    sparsity=0.8,
    scale=None,
    block_size_kv=128,
    used_len=None,
    bs=None,
    pre_rearranged=False,
    return_stats=False,
):
    """Return O in the input RF order, with the caller's local shard and head positions.

    The caller supplies RF-ordered BF16 Q/K/V shards [1, S, H, 128] with pre_rearranged=True
    and restores the original order after DSA. H must be divisible by the U group size.
    used_len counts valid tokens across all ranks, excluding padding. RF spans refer to
    this global sequence. A single span must end at used_len.

    For precision="mix", pass ParallelState(group=group, bsa_backend="eagle",
    quantized_comm=True). Each rank computes H/U heads using INT8 Q/K, E4M3 V and RF-v3
    masks. Pure USP (CP size 1) runs EQBSA once per head.

    For USP x Ring, also set cp_group and ring_degree=R on the state. The U and CP groups
    must cover WORLD as described by ParallelState. Each CP segment has U*S physical rows,
    a multiple of 128. The final segment must contain at least one valid row. Each head
    selects blocks once over all K summaries, keeps Q local and runs EQBSA on R KV segments.
    Merge partial outputs by their log-sum-exp weights before the reverse A2A.

    Both paths return BF16 O with zero padding. Set return_stats=True for (O, stats)
    including communication counts, cache usage, execution plan, strategy and mask type.
    Ring adds metadata_gathers and ring_hops to the per-layer tally.

    Set precision="placeholder" for a communication-only round trip. Each U group exchanges
    unquantized BF16 Q/K/V and returns Q + 2*K + V + global_head_id through reverse A2A.
    For precision="placeholder_mix", use quantized_comm=True and a single U group.
    The same formula uses the rounded INT8 Q/K and E4M3 V payloads with unit scales.
    Both diagnostics skip RF masking, attention and CP communication.
    """
    if not isinstance(state, ParallelState):
        raise TypeError("state must be a ParallelState")
    if not 0 <= sparsity <= 1:
        raise ValueError("sparsity must be in [0, 1]")
    # Per-call admission must also run on a cache hit.
    if not pre_rearranged:
        raise ValueError("provide RF-ordered Q/K/V and pre_rearranged=True")
    if q.dtype != torch.bfloat16 or q.ndim != 4 or q.shape[-1] != 128:
        raise ValueError("expected BF16 [1,S,H,128] inputs")
    if inner_precise not in (None, 4):
        raise ValueError("unsupported inner_precise")
    ulysses_size, ulysses_rank, cp_size = state.bind_or_validate_groups(q.device, world, rank)
    cfg = build_parallel_config(
        q,
        k,
        v,
        spans,
        ulysses_size=ulysses_size,
        ulysses_rank=ulysses_rank,
        cp_size=cp_size,
        cp_rank=state.cp_rank,
        chunking=chunking,
        head_groups=head_groups,
        precision=precision,
        sparse_type=sparse_type,
        block_size_kv=block_size_kv,
        valid_seq_len=used_len,
        bs=bs,
    )

    chain = state.get_or_build_chain(cfg, partial(build_chain, device=q.device))
    if scale is None:
        scale = 1 / sqrt(cfg.dim)
    if inner_precise is None:
        inner_precise = 4
    output, counts = chain.run(q, k, v, sparsity=sparsity, scale=scale, inner_precise=inner_precise)
    if return_stats:
        tally = asdict(counts)
        if not counts.ring_hops:
            tally.pop("ring_hops")
            tally.pop("metadata_gathers")
        return output, {"tally": tally, "state": state.stats(), **chain.diagnostics()}
    return output

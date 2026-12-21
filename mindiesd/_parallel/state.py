# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Caller-owned communicator binding and bounded per-process chain cache."""

from collections import OrderedDict

import torch.distributed as dist

from .topology import get_group_size_and_rank


class ParallelState:
    """Reuse chains on the same device and caller-owned process groups.

    For Mix and MXFP8, pass bsa_backend="eagle", quantized_comm=True and a Ulysses group
    of size U. Set precision on the DSA call. Each precision uses a separate cached chain.
    Pure USP uses ring_degree=1 with cp_group unset. For Ring, pass a CP group of size
    R=ring_degree > 1. WORLD must contain exactly U*R ranks for the sequence-wide MAX.
    Rank p*U+i belongs to U group [p*U, ..., (p+1)*U-1] and CP group [i, i+U, ..., i+(R-1)*U].
    For U4R2, rank 0 uses [0,1,2,3] and [0,4]. Reuse this state across layers.
    Scheduling and layout options distinguish cache entries but do not enable
    additional execution paths.
    """

    def __init__(
        self,
        *,
        group=None,
        cp_group=None,
        ring_degree=1,
        bsa_backend=None,
        overlap_comm=False,
        optimize_attention_pipeline=True,
        quantized_comm: bool = False,
        head_major_qkv: bool = False,
        qkv_layout_plan=None,
    ):
        self.group = group
        self.cp_group = cp_group
        self.ring_degree = ring_degree
        self.bsa_backend = bsa_backend
        self.overlap_comm = overlap_comm
        self.optimize_attention_pipeline = optimize_attention_pipeline
        self.quantized_comm = quantized_comm
        self.head_major_qkv = head_major_qkv
        self.qkv_layout_plan = qkv_layout_plan
        self._binding = None
        self._chains = OrderedDict()
        self._hits = 0

    def bind_or_validate_groups(self, device, world, rank):
        """Bind group identities and device once. A cached chain cannot migrate."""
        size, index = get_group_size_and_rank(self.group, world, rank)
        cp_size = 1 if self.cp_group is None else dist.get_world_size(self.cp_group)
        if cp_size < 1:
            raise ValueError("caller is not a member of the CP group")
        if isinstance(self.ring_degree, bool) or not isinstance(self.ring_degree, int) or self.ring_degree < 1:
            raise ValueError("ring_degree must be a positive integer")
        if self.ring_degree > 1 and self.ring_degree != cp_size:
            raise ValueError("ring_degree must equal the caller-owned CP group size")
        binding = (self.group, self.cp_group, device, size, index, cp_size)
        if self._binding is not None and self._binding != binding:
            raise ValueError("create a new ParallelState for a different group or device")
        self._binding = binding
        return size, index, cp_size

    @property
    def cp_rank(self):
        return dist.get_rank(self.cp_group) if self.ring_degree > 1 else 0

    def get_or_build_chain(self, config, build_chain):
        """Call the injected chain builder only on a cache miss. Evict the oldest insertion."""
        key = (
            config,
            self.ring_degree,
            self.bsa_backend,
            self.overlap_comm,
            self.optimize_attention_pipeline,
            self.quantized_comm,
            self.head_major_qkv,
            id(self.qkv_layout_plan),
        )
        if key in self._chains:
            self._hits += 1
            return self._chains[key]
        chain = build_chain(config, self)
        self._chains[key] = chain
        if len(self._chains) > 4:
            self._chains.popitem(last=False)
        return chain

    def stats(self):
        return {"cached_chains": len(self._chains), "cache_hits": self._hits}

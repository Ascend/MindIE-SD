# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Static inputs for one cached chain. Algorithm rules live with their owners."""

from dataclasses import dataclass
from types import MappingProxyType

import torch


@dataclass(frozen=True)
class QuantizationFormat:
    """Storage dtypes and the group size used to locate split groups across ranks."""

    qk_payload_dtype: torch.dtype
    qk_scale_dtype: torch.dtype
    v_payload_dtype: torch.dtype
    v_scale_dtype: torch.dtype
    token_group_size: int


# Pool original BF16 Q/K. Mix groups Q/K by token and V per channel. MXFP8 groups
# rotated Q/K by feature and V by token. token_group_size applies to the token axis only.
# A2A sends Q/K payload | scale | FP32 sum and V payload only. Ring forwards KV as bytes.
# EQBSA uses INT8 views with dtype tags for Mix, native E4M3 + E8M0 bytes for MXFP8.
# Both return BF16 O and FP32 LSE. Reverse A2A carries BF16 O.
MXFP8_FEATURE_GROUP_SIZE = 32
QUANTIZATION_FORMATS = MappingProxyType(
    {
        #                      Q/K payload   Q/K scale      V payload            V scale        token group
        "mix": QuantizationFormat(torch.int8, torch.float32, torch.float8_e4m3fn, torch.float32, 64),
        "mxfp8": QuantizationFormat(torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn, torch.uint8, 32),
    }
)


@dataclass(frozen=True)
class ParallelConfig:
    """Static cache key. Local length includes padding; valid length spans all ranks."""

    ulysses_size: int
    ulysses_rank: int
    cp_size: int
    local_seq_len: int
    heads: int
    dim: int
    num_rounds: int
    spans: tuple
    valid_seq_len: int
    precision: str
    sparse_type: str
    block_size_kv: int
    cp_rank: int = 0


def _derive_head_partition(heads, ulysses_size, chunking, head_groups):
    num_rounds, remainder = divmod(heads, ulysses_size)
    if remainder or chunking not in (None, num_rounds) or head_groups not in (None, num_rounds):
        raise ValueError("one head per destination requires chunking = head_groups = H/U")
    return num_rounds


def _span_key(span):
    start, shape = (span["start"], span["latent_shape"]) if isinstance(span, dict) else (span.start, span.latent_grid)
    return start, tuple(shape)


def build_parallel_config(
    q,
    k,
    v,
    spans,
    *,
    ulysses_size,
    ulysses_rank,
    cp_size,
    chunking,
    head_groups,
    precision,
    sparse_type,
    block_size_kv,
    valid_seq_len,
    bs,
    cp_rank=0,
):
    """Derive BSND dimensions, U rounds and a hashable layout from this call."""
    if q.ndim != 4 or any(t.shape != q.shape or t.dtype != q.dtype or t.device != q.device for t in (k, v)):
        raise ValueError("Q/K/V must have matching BSND shapes, dtype and device")
    batch, local_seq_len, heads, dim = q.shape
    if batch != 1 or bs not in (None, batch) or min(local_seq_len, heads, dim) < 1:
        raise ValueError("expected nonempty [1,S,H,D] inputs")
    num_rounds = _derive_head_partition(heads, ulysses_size, chunking, head_groups)
    if valid_seq_len is None or not 0 < valid_seq_len <= local_seq_len * ulysses_size * cp_size:
        raise ValueError("used_len must be within the global physical sequence")
    return ParallelConfig(
        ulysses_size,
        ulysses_rank,
        cp_size,
        local_seq_len,
        heads,
        dim,
        num_rounds,
        tuple(_span_key(span) for span in (spans or ())),
        valid_seq_len,
        precision,
        sparse_type,
        block_size_kv,
        cp_rank,
    )

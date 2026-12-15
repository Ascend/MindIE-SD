#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import dataclass
from functools import wraps
from collections import OrderedDict

import torch


def lru_cache_by_attn_param(maxsize=None):
    def decorator(func):
        cache = OrderedDict()

        @wraps(func)
        def wrapper(attn_param, *args, **kwargs):
            # Runtime dispatch caches a function bound to the call options. Keep static table hashes unchanged.
            cache_key = (attn_param.to_hash(), attn_param.has_mask, attn_param.fused_preprocess)
            if cache_key in cache:
                cache.move_to_end(cache_key)
                return cache[cache_key]

            result = func(attn_param, *args, **kwargs)
            cache[cache_key] = result

            if maxsize is not None and len(cache) > maxsize:
                cache.popitem(last=False)
            return result

        return wrapper

    return decorator


@dataclass
class AttentionParam:
    batch_size: int
    head_num: int
    head_dim: int
    q_seqlen: int
    kv_seqlen: int
    dtype: torch.dtype
    head_first: bool
    has_mask: bool = False
    fused_preprocess: bool = False

    def to_str(self):
        param_str = (
            f"batch_size:{self.batch_size}, head_num:{self.head_num}, head_dim:{self.head_dim},"
            f" q_seqlen:{self.q_seqlen}, kv_seqlen:{self.kv_seqlen}, dtype:{self.dtype}, head_fist: {self.head_first}"
        )
        return param_str

    def to_hash(self):
        return hash(
            (self.batch_size, self.head_num, self.head_dim, self.q_seqlen, self.kv_seqlen, self.dtype, self.head_first)
        )


def _get_bnsd_shape(tensor, layout) -> tuple[int, int, int, int]:
    """Return dimensions in BNSD order for BNSD/BSND input, without transposing it."""
    if not isinstance(tensor, torch.Tensor) or tensor.dim() != 4:
        raise ValueError("Q/K/V must be four-dimensional tensors.")
    if layout == "BNSD":
        batch, heads, sequence, dim = tensor.shape
    elif layout == "BSND":
        batch, sequence, heads, dim = tensor.shape
    else:
        raise ValueError(f"Unsupported layout: {layout}, expected 'BNSD' or 'BSND'.")
    if min(batch, heads, sequence, dim) <= 0:
        raise ValueError("Attention requires non-empty batch, head, sequence and head-dimension axes.")
    return batch, heads, sequence, dim

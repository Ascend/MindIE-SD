# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native FIA page metadata; valid lengths exclude padding and isolate heads."""

import math
from functools import lru_cache
import torch
from ..vsa_backend import fine_paged, prepare_paged  # noqa: F401  # Keep existing internal callers compatible.
from .policies import QWEN


@lru_cache(maxsize=32)
def qwen_metadata(device, b, h, t, keep):
    qb = QWEN.query_block
    kb = QWEN.key_block
    image_tokens = QWEN.image_tokens
    image_blocks = image_tokens // kb
    n = image_tokens + t
    nq = image_tokens // qb
    ntq = math.ceil(t / qb)
    ntk = math.ceil(t / kb)
    totalk = image_blocks + ntk
    image = (
        torch.arange(image_tokens, device=device)
        .reshape(
            QWEN.grid_width // QWEN.spatial_tile,
            QWEN.spatial_tile,
            QWEN.grid_width // QWEN.spatial_tile,
            QWEN.spatial_tile,
        )
        .permute(0, 2, 1, 3)
        .reshape(-1)
    )
    inverse = torch.empty_like(image)
    inverse.scatter_(0, image, torch.arange(image_tokens, device=device))
    text = torch.arange(t, device=device)
    orderq = torch.cat([image + t, text, torch.zeros(ntq * qb - t, device=device, dtype=torch.long)])
    orderk = torch.cat([image + t, text, torch.zeros(ntk * kb - t, device=device, dtype=torch.long)])
    restore = torch.cat([text + image_tokens, inverse])
    textpages = torch.arange(image_blocks, totalk, device=device).reshape(1, 1, 1, ntk).expand(b, h, nq, ntk)
    # Unused table slots are masked by lengths; dense text queries see all pages.
    zeros = torch.zeros((b, h, nq, totalk - keep - ntk), device=device, dtype=torch.long)
    dense = torch.arange(totalk, device=device).reshape(1, 1, 1, totalk).expand(b, h, ntq, totalk)
    offset = torch.arange(b * h, device=device).reshape(b, h, 1, 1) * totalk
    lengths = ([keep * kb + t] * nq + [n] * ntq) * (b * h)
    qlengths = ([qb] * nq + [min(qb, t - j * qb) for j in range(ntq)]) * (b * h)
    return (orderq, orderk, restore, textpages, zeros, dense, offset, lengths, qlengths)


def qwen_page_table(selected, meta):
    orderq, orderk, restore, text, zeros, dense, offset, lengths, qlengths = meta
    b, h, nq, keep = selected.shape
    totalq = nq + dense.shape[-2]
    totalk = dense.shape[-1]
    return (
        (torch.cat([torch.cat([selected, text, zeros], -1), dense], -2) + offset)
        .reshape(b * h * totalq, totalk)
        .to(torch.int32)
    )

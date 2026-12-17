# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fused BF16 mean pooling and stable partial-block compensation."""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _wan_pool(Q, K, V, QM, KM, VM, N: tl.constexpr, D: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(0)
    block = tl.program_id(1)
    row = block * BLOCK + tl.arange(0, BLOCK)
    feature = tl.arange(0, D)
    offset = (bh * N + row[:, None]) * D + feature[None, :]
    target = (bh * NB + block) * D + feature
    count = tl.minimum(BLOCK, N - block * BLOCK)
    value = tl.load(Q + offset, row[:, None] < N, 0).to(tl.float32)
    tl.store(QM + target, tl.sum(value, 0) / count)
    value = tl.load(K + offset, row[:, None] < N, 0).to(tl.float32)
    tl.store(KM + target, tl.sum(value, 0) / count)
    value = tl.load(V + offset, row[:, None] < N, 0).to(tl.float32)
    tl.store(VM + target, tl.sum(value, 0) / count)


@triton.jit
def _wan_combine(
    Q,
    KT,
    VT,
    FINE,
    COARSE,
    LSE,
    OUT,
    N: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    TAIL: tl.constexpr,
    LOG_RATIO: tl.constexpr,
    MIX: tl.constexpr,
):
    bh = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    features = tl.arange(0, D)
    offsets = (bh * N + rows[:, None]) * D + features[None, :]
    valid = rows < N
    fine = tl.load(FINE + offsets, valid[:, None], 0).to(tl.float32)
    coarse = tl.load(COARSE + offsets, valid[:, None], 0).to(tl.float32)
    if TAIL > 0:
        query = tl.load(Q + offsets, valid[:, None], 0).to(tl.float32)
        key = tl.load(KT + bh * D + features).to(tl.float32)
        value = tl.load(VT + bh * D + features).to(tl.float32)
        logit = tl.sum(query * key[None, :], 1) * D ** (-0.5)
        lse = tl.load(LSE + bh * N + rows, valid, 0)
        weight = 1.0 / (1.0 + tl.exp(lse - logit - LOG_RATIO))
        coarse = (1.0 - weight[:, None]) * coarse + weight[:, None] * value[None, :]
    tl.store(OUT + offsets, MIX * fine + (1.0 - MIX) * coarse, valid[:, None])


def wan_pool(q, k, v, block=128):
    b, h, n, d = q.shape
    nb = math.ceil(n / block)
    outputs = [torch.empty((b, h, nb, d), device=q.device, dtype=q.dtype) for _ in range(3)]
    _wan_pool[b * h, nb](q, k, v, *outputs, N=n, D=d, NB=nb, BLOCK=block)
    return outputs


def wan_combine(q, kt, vt, fine, coarse, lse, tail, block=128, mix=0.5):
    b, h, n, d = q.shape
    out = torch.empty_like(q)
    _wan_combine[b * h, triton.cdiv(n, 16)](
        q,
        kt.contiguous(),
        vt.contiguous(),
        fine.contiguous(),
        coarse.contiguous(),
        lse.reshape(b, h, n).contiguous(),
        out,
        N=n,
        D=d,
        ROWS=16,
        TAIL=tail,
        LOG_RATIO=math.log(tail / block) if tail else 0.0,
        MIX=mix,
    )
    return out


@triton.jit
def _qwen_pool(
    Q,
    K,
    V,
    QM,
    KM,
    VM,
    PQ: tl.constexpr,
    PK: tl.constexpr,
    D: tl.constexpr,
    QB: tl.constexpr,
    NQ: tl.constexpr,
    G: tl.constexpr,
):
    bh = tl.program_id(0)
    block = tl.program_id(1)
    row = block * QB + tl.arange(0, QB)
    feature = tl.arange(0, D)
    qsource = (bh * PQ + row[:, None]) * D + feature[None, :]
    ksource = (bh * PK + row[:, None]) * D + feature[None, :]
    value = tl.load(Q + qsource).to(tl.float32)
    tl.store(QM + (bh * NQ + block) * D + feature, tl.sum(value, 0) / QB)
    target = (bh * 144 + block * G + tl.arange(0, G)[:, None]) * D + feature[None, :]
    value = tl.load(K + ksource).to(tl.float32).reshape(G, 16, D)
    tl.store(KM + target, tl.sum(value, 1) / 16)
    value = tl.load(V + ksource).to(tl.float32).reshape(G, 16, D)
    tl.store(VM + target, tl.sum(value, 1) / 16)


def qwen_pool(q, k, v, qb):
    b, h, pq, d = q.shape
    pk = k.shape[-2]
    assert (
        pq >= 2304
        and pk >= 2304
        and (k.shape == v.shape)
        and (2304 % qb == 0)
        and (qb % 16 == 0)
        and all((x.is_contiguous() for x in [q, k, v]))
    )
    nq = 2304 // qb
    qm = torch.empty((b, h, nq, d), device=q.device, dtype=q.dtype)
    km = torch.empty((b, h, 144, d), device=q.device, dtype=q.dtype)
    vm = torch.empty_like(km)
    _qwen_pool[b * h, nq](q, k, v, qm, km, vm, PQ=pq, PK=pk, D=d, QB=qb, NQ=nq, G=qb // 16)
    return (qm, km, vm)

#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared non-test helpers and fake-op negative suites for MH-MoE CPU unit tests."""

from __future__ import annotations

import math

import torch

from mindiesd.layers._custom_ops import (
    local_moe_ffn_bf16_fake,
    local_moe_ffn_mixed_w4a4_w8a8_fake,
    local_moe_ffn_w4a4_fake,
    local_moe_ffn_w8a8_fake,
    moe_gating_top_k_fake,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    K_EXP_FP4,
    K_EXP_SCALE,
    K_HEAD_FP4,
    K_HEAD_SCALE,
    K_SH_SCALE,
    MIXED_REF_PROFILES,
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
    split_gate_dual_bf16,
)

_REGISTERED_CPU_OP_LIBS: list[torch.library.Library] = []


def ensure_registered_bf16_op():
    """Ensure ``torch.ops.mindiesd.local_moe_ffn_bf16`` is registered with its production fake."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "local_moe_ffn_bf16")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "local_moe_ffn_bf16(Tensor x, Tensor topk_probs, Tensor topk_indices, int num_experts, "
            "Tensor w_gate, Tensor w_up, Tensor w_down, Tensor? x_shared=None, "
            "Tensor? w_shared_fc1=None, Tensor? w_shared_fc2=None, int[]? shared_group_sizes=None, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::local_moe_ffn_bf16")(local_moe_ffn_bf16_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.local_moe_ffn_bf16


def ensure_registered_mixed_op():
    """Ensure ``torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8`` is registered with its fake."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "local_moe_ffn_mixed_w4a4_w8a8")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "local_moe_ffn_mixed_w4a4_w8a8(Tensor x, Tensor topk_probs, Tensor topk_indices, "
            "int num_experts, Tensor w_gate, Tensor w_gate_scale, Tensor w_up, Tensor w_up_scale, "
            "Tensor w_down, Tensor w_down_scale, Tensor? x_shared=None, Tensor? w_shared_fc1=None, "
            "Tensor? w_shared_fc1_scale=None, Tensor? w_shared_fc2=None, "
            "Tensor? w_shared_fc2_scale=None, int[]? shared_group_sizes=None, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::local_moe_ffn_mixed_w4a4_w8a8")(local_moe_ffn_mixed_w4a4_w8a8_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8


def ensure_registered_w8a8_op():
    """Ensure ``torch.ops.mindiesd.local_moe_ffn_w8a8`` is registered with its production fake."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "local_moe_ffn_w8a8")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "local_moe_ffn_w8a8(Tensor x, Tensor topk_probs, Tensor topk_indices, "
            "int num_experts, Tensor w_gate, Tensor w_gate_scale, Tensor w_up, Tensor w_up_scale, "
            "Tensor w_down, Tensor w_down_scale, Tensor? x_shared=None, Tensor? w_shared_fc1=None, "
            "Tensor? w_shared_fc1_scale=None, Tensor? w_shared_fc2=None, "
            "Tensor? w_shared_fc2_scale=None, int[]? shared_group_sizes=None, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::local_moe_ffn_w8a8")(local_moe_ffn_w8a8_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.local_moe_ffn_w8a8


def ensure_registered_w4a4_op():
    """Ensure ``torch.ops.mindiesd.local_moe_ffn_w4a4`` is registered with its production fake."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "local_moe_ffn_w4a4")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "local_moe_ffn_w4a4(Tensor x, Tensor topk_probs, Tensor topk_indices, "
            "int num_experts, Tensor w_gate, Tensor w_gate_scale, Tensor w_up, Tensor w_up_scale, "
            "Tensor w_down, Tensor w_down_scale, Tensor? x_shared=None, Tensor? w_shared_fc1=None, "
            "Tensor? w_shared_fc1_scale=None, Tensor? w_shared_fc2=None, "
            "Tensor? w_shared_fc2_scale=None, int[]? shared_group_sizes=None, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::local_moe_ffn_w4a4")(local_moe_ffn_w4a4_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.local_moe_ffn_w4a4


def make_bf16_case(
    *,
    s_len: int = 8,
    heads: int = 2,
    num_experts: int = 4,
    shared_group_sizes: tuple[int, ...] | None = (3, 2, 1),
    m_sh_override: int | None = None,
    with_shared: bool = True,
    routed_4d: bool = False,
    x_2d: bool = False,
    topk_2d: bool = False,
    d_head: int = D_HEAD,
    d_expert: int | None = None,
    d_hidden_sh: int | None = None,
    d_inter_sh: int | None = None,
    seed: int = 42,
):
    prof_expert, top_k, prof_hidden_sh, prof_inter_sh = MIXED_REF_PROFILES[d_head]
    d_expert = prof_expert if d_expert is None else d_expert
    d_hidden_sh = prof_hidden_sh if d_hidden_sh is None else d_hidden_sh
    d_inter_sh = prof_inter_sh if d_inter_sh is None else d_inter_sh
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_e = heads * num_experts

    if x_2d:
        assert heads == 1
        x = (torch.randn((s_len, d_head), generator=gen) * 0.2).to(torch.bfloat16)
    else:
        x = (torch.randn((s_len, heads, d_head), generator=gen) * 0.2).to(torch.bfloat16)

    if topk_2d:
        assert x_2d
        if s_len > 0:
            idx = torch.randint(0, num_experts, (s_len, top_k), generator=gen, dtype=torch.int32)
            probs = torch.softmax(torch.randn((s_len, top_k), generator=gen), dim=-1)
        else:
            idx = torch.zeros((0, top_k), dtype=torch.int32)
            probs = torch.zeros((0, top_k), dtype=torch.float32)
    else:
        if s_len > 0:
            idx = torch.randint(0, num_experts, (heads, s_len, top_k), generator=gen, dtype=torch.int32)
            probs = torch.softmax(torch.randn((heads, s_len, top_k), generator=gen), dim=-1)
        else:
            idx = torch.zeros((heads, 0, top_k), dtype=torch.int32)
            probs = torch.zeros((heads, 0, top_k), dtype=torch.float32)

    wg_shape = (heads, num_experts, d_head, d_expert) if routed_4d else (total_e, d_head, d_expert)
    wd_shape = (heads, num_experts, d_expert, d_head) if routed_4d else (total_e, d_expert, d_head)
    w_gate = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16)
    w_up = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16)
    w_down = (torch.randn(wd_shape, generator=gen) * 0.04).to(torch.bfloat16)

    if with_shared:
        if m_sh_override is not None:
            m_sh = m_sh_override
        elif shared_group_sizes is not None:
            m_sh = sum(shared_group_sizes)
        else:
            m_sh = 6
        n_shared = 1 if shared_group_sizes is None else 1 + len(shared_group_sizes)
        x_sh = (torch.randn((m_sh, d_hidden_sh), generator=gen) * 0.15).to(torch.bfloat16)
        w_shared_fc1 = (torch.randn((n_shared, 2 * d_inter_sh, d_hidden_sh), generator=gen) * 0.03).to(torch.bfloat16)
        w_shared_fc2 = (torch.randn((n_shared, d_hidden_sh, d_inter_sh), generator=gen) * 0.03).to(torch.bfloat16)
    else:
        x_sh, w_shared_fc1, w_shared_fc2 = None, None, None

    return x, probs, idx, w_gate, w_up, w_down, x_sh, w_shared_fc1, w_shared_fc2


def independent_swiglu7(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gc = g.clamp(max=SWIGLU_LIMIT).float()
    uc = u.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT).float()
    return (gc * torch.sigmoid(SWIGLU_ALPHA * gc) * (uc + 1.0)).to(torch.bfloat16)


def bf16_routed_and_dense_ref(
    x, probs, idx, num_experts, wg, wu, wd, x_sh, wsh1, wsh2, group_sizes, *, interleaved: bool = True
):
    s_len, heads, d_head = x.shape
    top_k = int(idx.shape[-1])
    d_hidden_sh = int(x_sh.shape[-1])
    d_inter_sh = int(wsh2.shape[-1])
    exp_r = torch.zeros((s_len, heads, d_head), dtype=torch.float32)
    for h in range(heads):
        for s in range(s_len):
            for k in range(top_k):
                e_id = h * num_experts + int(idx[h, s, k].item())
                g_val = (x[s, h].float() @ wg[e_id].float()).to(torch.bfloat16)
                u_val = (x[s, h].float() @ wu[e_id].float()).to(torch.bfloat16)
                hid = independent_swiglu7(g_val, u_val)
                y_val = (hid.float() @ wd[e_id].float()).to(torch.bfloat16)
                exp_r[s, h] += y_val.float() * probs[h, s, k].float()

    m_sh = x_sh.shape[0]
    exp_s = torch.empty((m_sh, d_hidden_sh), dtype=torch.bfloat16)
    if m_sh == 0:
        return exp_r.to(torch.bfloat16), exp_s

    def _split_fc1(w_fc1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if interleaved:
            return w_fc1[0::2].float().t(), w_fc1[1::2].float().t()
        return w_fc1[:d_inter_sh].float().t(), w_fc1[d_inter_sh:].float().t()

    g0, u0 = _split_fc1(wsh1[0])
    d0 = wsh2[0].float().t()
    if group_sizes is None:
        h0 = independent_swiglu7((x_sh.float() @ g0).to(torch.bfloat16), (x_sh.float() @ u0).to(torch.bfloat16))
        exp_s[:] = (h0.float() @ d0).to(torch.bfloat16)
    else:
        cursor = 0
        for mod_id, sz in enumerate(group_sizes):
            if sz == 0:
                continue
            part = x_sh[cursor : cursor + sz].float()
            h0 = independent_swiglu7((part @ g0).to(torch.bfloat16), (part @ u0).to(torch.bfloat16))
            gm, um = _split_fc1(wsh1[1 + mod_id])
            dm = wsh2[1 + mod_id].float().t()
            hm = independent_swiglu7((part @ gm).to(torch.bfloat16), (part @ um).to(torch.bfloat16))
            exp_s[cursor : cursor + sz] = (h0.float() @ d0 + hm.float() @ dm).to(torch.bfloat16)
            cursor += sz
    return exp_r.to(torch.bfloat16), exp_s


def slice_shared_weights(qw: dict[str, torch.Tensor | None], n_sh: int) -> dict[str, torch.Tensor | None]:
    wsh1 = qw["w_shared_fc1"]
    wsh1_s = qw["w_shared_fc1_scale"]
    wsh2 = qw["w_shared_fc2"]
    wsh2_s = qw["w_shared_fc2_scale"]
    assert wsh1 is not None and wsh1_s is not None and wsh2 is not None and wsh2_s is not None
    return {
        **qw,
        "w_shared_fc1": wsh1[:n_sh],
        "w_shared_fc1_scale": wsh1_s[:n_sh],
        "w_shared_fc2": wsh2[:n_sh],
        "w_shared_fc2_scale": wsh2_s[:n_sh],
    }


def routed_only_weights(qw: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor | None]:
    return {
        **qw,
        "w_shared_fc1": None,
        "w_shared_fc1_scale": None,
        "w_shared_fc2": None,
        "w_shared_fc2_scale": None,
    }


def make_4d_routed_weights_h1(
    qw: dict[str, torch.Tensor | None],
) -> dict[str, torch.Tensor | None]:
    wg, wgs = qw["w_gate"], qw["w_gate_scale"]
    wu, wus = qw["w_up"], qw["w_up_scale"]
    wd, wds = qw["w_down"], qw["w_down_scale"]
    wsh1, wsh1_s = qw["w_shared_fc1"], qw["w_shared_fc1_scale"]
    wsh2, wsh2_s = qw["w_shared_fc2"], qw["w_shared_fc2_scale"]
    assert wg is not None and wgs is not None and wu is not None and wus is not None
    assert wd is not None and wds is not None
    assert wsh1 is not None and wsh1_s is not None and wsh2 is not None and wsh2_s is not None
    return {
        "w_gate": wg[:4].view(1, 4, D_EXPERT, K_HEAD_FP4),
        "w_gate_scale": wgs[:4].view(1, 4, D_EXPERT, K_HEAD_SCALE),
        "w_up": wu[:4].view(1, 4, D_EXPERT, K_HEAD_FP4),
        "w_up_scale": wus[:4].view(1, 4, D_EXPERT, K_HEAD_SCALE),
        "w_down": wd[:4].view(1, 4, D_HEAD, K_EXP_FP4),
        "w_down_scale": wds[:4].view(1, 4, D_HEAD, K_EXP_SCALE),
        "w_shared_fc1": wsh1[:2],
        "w_shared_fc1_scale": wsh1_s[:2],
        "w_shared_fc2": wsh2[:2],
        "w_shared_fc2_scale": wsh2_s[:2],
    }


def build_bf16_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwg: torch.Tensor,
    fwu: torch.Tensor,
    fwd: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1_1: torch.Tensor,
    fwsh2_1: torch.Tensor,
) -> list[tuple]:
    fwsh1_2 = torch.empty((2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.bfloat16)
    fwsh2_2 = torch.empty((2, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.bfloat16)
    non_contig_wg = fwg.transpose(1, 2).contiguous().transpose(1, 2)
    non_contig_wsh1 = fwsh1_2.transpose(1, 2).contiguous().transpose(1, 2)
    return [
        (fx, fp, torch.empty((2, 8, 5), dtype=torch.int32), 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [5], 28),
        (fx, fp, fi.to(torch.int64), 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp.to(torch.bfloat16), fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, torch.empty((2, 8, 5), dtype=torch.float32), fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (
            torch.empty((0, 2, D_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 0, 6), dtype=torch.float32),
            torch.empty((2, 0, 6), dtype=torch.int32),
            4,
            fwg,
            fwu,
            fwd,
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            28,
        ),
        (
            torch.empty((8, 14, D_HEAD), dtype=torch.bfloat16),
            torch.empty((14, 8, 6), dtype=torch.float32),
            torch.empty((14, 8, 6), dtype=torch.int32),
            4,
            torch.empty((56, D_HEAD, D_EXPERT), dtype=torch.bfloat16),
            torch.empty((56, D_HEAD, D_EXPERT), dtype=torch.bfloat16),
            torch.empty((56, D_EXPERT, D_HEAD), dtype=torch.bfloat16),
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            28,
        ),
        (fx, fp, fi, 0, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 257, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 0),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 33),
        (
            fx,
            fp,
            fi,
            100,
            torch.empty((200, D_HEAD, D_EXPERT), dtype=torch.bfloat16),
            torch.empty((200, D_HEAD, D_EXPERT), dtype=torch.bfloat16),
            torch.empty((200, D_EXPERT, D_HEAD), dtype=torch.bfloat16),
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            1,
        ),
        (
            torch.empty((700_000, 2, D_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 700_000, 6), dtype=torch.float32),
            torch.empty((2, 700_000, 6), dtype=torch.int32),
            4,
            fwg,
            fwu,
            fwd,
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            28,
        ),
        (fx, fp, fi, 4, non_contig_wg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg.float(), fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (
            fx,
            fp,
            fi,
            4,
            torch.empty((4, D_HEAD, D_EXPERT), dtype=torch.bfloat16),
            fwu,
            fwd,
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            28,
        ),
        (
            fx,
            fp,
            fi,
            4,
            torch.empty((8, D_HEAD, D_EXPERT), dtype=torch.bfloat16, device="meta"),
            fwu,
            fwd,
            fxsh,
            fwsh1_2,
            fwsh2_2,
            [6],
            28,
        ),
        (fx, fp, fi, 4, fwg, fwu, fwd, None, None, None, None, 28),
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1_1,
            fwsh2_1,
            None,
            28,
        ),
        (fx, fp, fi, 4, fwg, fwu, fwd, torch.empty((6, 128), dtype=torch.bfloat16), fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, non_contig_wsh1, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, torch.empty((2, 2560, 1024), dtype=torch.bfloat16), fwsh2_2, [6], 28),
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            fxsh,
            fwsh1_2,
            torch.empty((2, D_HIDDEN_SHARED, 640), dtype=torch.bfloat16),
            [6],
            28,
        ),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, None, 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [-1], 28),
        (
            fx,
            fp,
            fi,
            4,
            fwg,
            fwu,
            fwd,
            torch.empty((21 * 128, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1_1,
            fwsh2_1,
            None,
            1,
        ),
    ]


def build_mixed_fake_tensor_negative_cases(
    fx: torch.Tensor,
    fp: torch.Tensor,
    fi: torch.Tensor,
    fwgq: torch.Tensor,
    fwgs: torch.Tensor,
    fwuq: torch.Tensor,
    fwus: torch.Tensor,
    fwdq: torch.Tensor,
    fwds: torch.Tensor,
    fxsh: torch.Tensor,
    fwsh1q_1: torch.Tensor,
    fwsh1s_1: torch.Tensor,
    fwsh2q_1: torch.Tensor,
    fwsh2s_1: torch.Tensor,
) -> list[tuple]:
    fwsh1q_2 = torch.empty((2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.uint8)
    fwsh1s_2 = torch.empty((2, 2 * D_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8)
    fwsh2q_2 = torch.empty((2, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.uint8)
    fwsh2s_2 = torch.empty((2, D_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8)
    nc_wgq = fwgq.transpose(1, 2).contiguous().transpose(1, 2)
    nc_wsh1s = fwsh1s_2.transpose(1, 2).contiguous().transpose(1, 2)
    base = (
        fx,
        fp,
        fi,
        4,
        fwgq,
        fwgs,
        fwuq,
        fwus,
        fwdq,
        fwds,
        fxsh,
        fwsh1q_2,
        fwsh1s_2,
        fwsh2q_2,
        fwsh2s_2,
        [6],
        28,
    )

    def _rep(pos: int, val):
        lst = list(base)
        lst[pos] = val
        return tuple(lst)

    return [
        _rep(2, torch.empty((2, 8, 5), dtype=torch.int32)),
        _rep(15, [5]),
        _rep(2, fi.to(torch.int64)),
        _rep(1, fp.to(torch.bfloat16)),
        _rep(1, torch.empty((2, 8, 5), dtype=torch.float32)),
        (
            torch.empty((0, 2, D_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 0, 6), dtype=torch.float32),
            torch.empty((2, 0, 6), dtype=torch.int32),
            *base[3:],
        ),
        (
            torch.empty((8, 14, D_HEAD), dtype=torch.bfloat16),
            torch.empty((14, 8, 6), dtype=torch.float32),
            torch.empty((14, 8, 6), dtype=torch.int32),
            4,
            torch.empty((56, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((56, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((56, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((56, D_HEAD, K_EXP_FP4), dtype=torch.uint8),
            torch.empty((56, D_HEAD, K_EXP_SCALE), dtype=torch.uint8),
            *base[10:],
        ),
        _rep(3, 0),
        _rep(3, 257),
        _rep(16, 0),
        _rep(16, 33),
        (
            fx,
            fp,
            fi,
            100,
            torch.empty((200, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((200, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8),
            torch.empty((200, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8),
            torch.empty((200, D_HEAD, K_EXP_FP4), dtype=torch.uint8),
            torch.empty((200, D_HEAD, K_EXP_SCALE), dtype=torch.uint8),
            *base[10:16],
            1,
        ),
        (
            torch.empty((700_000, 2, D_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 700_000, 6), dtype=torch.float32),
            torch.empty((2, 700_000, 6), dtype=torch.int32),
            *base[3:],
        ),
        _rep(4, nc_wgq),
        _rep(4, fwgq.to(torch.int8)),
        _rep(5, torch.empty((8, D_EXPERT, 4), dtype=torch.uint8)),
        _rep(4, torch.empty((8, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8, device="meta")),
        _rep(10, None),
        _rep(10, torch.empty((6, 128), dtype=torch.bfloat16)),
        _rep(12, nc_wsh1s),
        _rep(11, torch.empty((2, 2560, 1024), dtype=torch.uint8)),
        _rep(12, torch.empty((2, 2560, 32), dtype=torch.uint8)),
        _rep(13, torch.empty((2, D_HIDDEN_SHARED, 640), dtype=torch.uint8)),
        _rep(14, torch.empty((2, D_HIDDEN_SHARED, 20), dtype=torch.uint8)),
        _rep(15, None),
        _rep(15, [-1]),
        (
            *base[:10],
            torch.empty((21 * 128, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            fwsh1q_1,
            fwsh1s_1,
            fwsh2q_1,
            fwsh2s_1,
            None,
            1,
        ),
    ]


def make_mixed_fake_tensor_suite() -> dict[str, torch.Tensor]:
    fwgq = torch.empty((8, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8)
    fwgs = torch.empty((8, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8)
    fwuq = torch.empty((8, D_EXPERT, K_HEAD_FP4), dtype=torch.uint8)
    fwus = torch.empty((8, D_EXPERT, K_HEAD_SCALE), dtype=torch.uint8)
    fwdq = torch.empty((8, D_HEAD, K_EXP_FP4), dtype=torch.uint8)
    fwds = torch.empty((8, D_HEAD, K_EXP_SCALE), dtype=torch.uint8)
    return {
        "fx": torch.empty((8, 2, D_HEAD), dtype=torch.bfloat16),
        "fp": torch.empty((2, 8, 6), dtype=torch.float32),
        "fi": torch.empty((2, 8, 6), dtype=torch.int32),
        "fwgq": fwgq,
        "fwgs": fwgs,
        "fwuq": fwuq,
        "fwus": fwus,
        "fwdq": fwdq,
        "fwds": fwds,
        "fwgq4": fwgq.view(2, 4, D_EXPERT, K_HEAD_FP4),
        "fwgs4": fwgs.view(2, 4, D_EXPERT, K_HEAD_SCALE),
        "fwuq4": fwuq.view(2, 4, D_EXPERT, K_HEAD_FP4),
        "fwus4": fwus.view(2, 4, D_EXPERT, K_HEAD_SCALE),
        "fwdq4": fwdq.view(2, 4, D_HEAD, K_EXP_FP4),
        "fwds4": fwds.view(2, 4, D_HEAD, K_EXP_SCALE),
        "fxsh": torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fxsh0": torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16),
        "fwsh1q_1": torch.empty((1, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.uint8),
        "fwsh1s_1": torch.empty((1, 2 * D_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8),
        "fwsh2q_1": torch.empty((1, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.uint8),
        "fwsh2s_1": torch.empty((1, D_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8),
        "fx2": torch.empty((8, D_HEAD), dtype=torch.bfloat16),
        "fp2": torch.empty((8, 6), dtype=torch.float32),
        "fi2": torch.empty((8, 6), dtype=torch.int32),
    }


def ensure_registered_router_op():
    """Ensure ``torch.ops.mindiesd.moe_gating_top_k`` is registered with its production fake."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "moe_gating_top_k")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "moe_gating_top_k(Tensor x_heads, Tensor gate_hi, Tensor? gate_lo=None, Tensor? expert_bias=None, "
            "int num_experts=0, int top_k=6, bool route_norm=True, float route_scale=4.9, float norm_eps=1e-12, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::moe_gating_top_k")(moe_gating_top_k_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.moe_gating_top_k


def make_router_case(
    s_len: int = 19,
    heads: int = 3,
    d_head: int = 32,
    num_experts: int = 16,
    *,
    has_bias: bool = True,
    use_dual_bf16: bool = True,
    gate_3d: bool = False,
    bias_2d: bool = False,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Create deterministic CPU test tensors ``(x_heads, gate, gate_hi, gate_lo, expert_bias)``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_heads = (torch.randn((s_len, heads, d_head), generator=gen) * 0.5).to(torch.bfloat16)
    gate_shape = (heads, num_experts, d_head) if gate_3d else (heads * num_experts, d_head)
    gate = torch.randn(gate_shape, generator=gen) * (1.0 / math.sqrt(d_head))
    gate_hi, gate_lo = split_gate_dual_bf16(gate, use_dual_bf16=use_dual_bf16)
    if has_bias:
        bias_shape = (heads, num_experts) if bias_2d else (heads * num_experts,)
        bias: torch.Tensor | None = (torch.randn(bias_shape, generator=gen) * 0.05).to(torch.float32).contiguous()
    else:
        bias = None
    return x_heads, gate, gate_hi, gate_lo, bias


def build_router_fake_tensor_negative_cases(
    mode,
    s_len: int = 16,
    heads: int = 3,
    d_head: int = 32,
    num_experts: int = 16,
    top_k: int = 6,
) -> list[tuple[tuple, str]]:
    """Build ``(args, match_regex)`` pairs exercising every ``validate_moe_gating_top_k_meta`` check."""
    with mode:
        x_ok = torch.empty((s_len, heads, d_head), dtype=torch.bfloat16, device="cpu")
        ghi_2d = torch.empty((heads * num_experts, d_head), dtype=torch.bfloat16, device="cpu")
        ghi_3d = torch.empty((heads, num_experts, d_head), dtype=torch.bfloat16, device="cpu")
        glo_2d = torch.empty((heads * num_experts, d_head), dtype=torch.bfloat16, device="cpu")
        glo_3d = torch.empty((heads, num_experts, d_head), dtype=torch.bfloat16, device="cpu")
        b_1d = torch.empty((heads * num_experts,), dtype=torch.float32, device="cpu")

        def _args(**ov):
            return (
                ov.get("x_heads", x_ok),
                ov.get("gate_hi", ghi_2d),
                ov.get("gate_lo", glo_2d),
                ov.get("expert_bias", b_1d),
                ov.get("num_experts", num_experts),
                ov.get("top_k", top_k),
                ov.get("route_norm", True),
                ov.get("route_scale", 4.9),
                ov.get("norm_eps", 1e-12),
                ov.get("num_aic", 28),
            )

        return [
            (_args(num_aic=0), "1 <= num_aic <= 32"),
            (_args(num_aic=33), "1 <= num_aic <= 32"),
            (_args(x_heads=torch.empty((s_len, d_head), dtype=torch.bfloat16)), "3D x_heads"),
            (_args(x_heads=torch.empty((s_len, heads, d_head), dtype=torch.float32)), "BF16 x_heads"),
            (_args(gate_hi=torch.empty((heads * num_experts, d_head), dtype=torch.bfloat16, device="meta")), "device"),
            (_args(gate_hi=ghi_2d.t()), "contiguous"),
            (_args(gate_hi=torch.empty((heads * num_experts, d_head), dtype=torch.float32)), "BF16 gate_hi"),
            (_args(x_heads=torch.empty((0, heads, d_head), dtype=torch.bfloat16)), "S > 0"),
            (_args(x_heads=torch.empty((s_len, 0, d_head), dtype=torch.bfloat16)), "H > 0"),
            (_args(x_heads=torch.empty((s_len, heads, 0), dtype=torch.bfloat16)), "D > 0"),
            (_args(num_experts=-1), "num_experts >= 0"),
            (_args(gate_hi=torch.empty((heads * num_experts,), dtype=torch.bfloat16)), "2D.*or 3D"),
            (_args(gate_hi=torch.empty((heads + 1, num_experts, d_head), dtype=torch.bfloat16)), "3D gate_hi dim 0"),
            (_args(gate_hi=torch.empty((heads, num_experts, d_head + 1), dtype=torch.bfloat16)), "3D gate_hi dim 2"),
            (_args(gate_hi=torch.empty((heads * num_experts, d_head + 1), dtype=torch.bfloat16)), "2D gate_hi dim 1"),
            (_args(gate_hi=torch.empty((heads * num_experts + 1, d_head), dtype=torch.bfloat16)), "divisible by H"),
            (_args(gate_hi=torch.empty((0, d_head), dtype=torch.bfloat16), num_experts=0), "E > 0"),
            (_args(gate_hi=ghi_3d, num_experts=num_experts + 1), "must match num_experts"),
            (_args(top_k=0), "1 <= top_k <= min"),
            (_args(top_k=65), "1 <= top_k <= min"),
            (_args(top_k=num_experts + 1), "top_k <= E"),
            (_args(route_scale=float("nan")), "route_scale must be finite"),
            (_args(route_scale=1e300), "route_scale must be finite"),
            (_args(norm_eps=0.0), "norm_eps must be finite and positive"),
            (_args(norm_eps=1e300), "norm_eps must be finite and positive"),
            (_args(norm_eps=1e-46), "norm_eps must be finite and positive"),
            (
                _args(
                    x_heads=torch.empty((1, 1 << 20, 1 << 12), dtype=torch.bfloat16),
                    gate_hi=torch.empty((1 << 20, 1 << 12), dtype=torch.bfloat16),
                    gate_lo=None,
                    expert_bias=None,
                    num_experts=1,
                    top_k=1,
                ),
                "H\\*D exceeds",
            ),
            (
                _args(
                    x_heads=torch.empty((1 << 20, 1, 1 << 12), dtype=torch.bfloat16),
                    gate_hi=torch.empty((1, 1 << 12), dtype=torch.bfloat16),
                    gate_lo=None,
                    expert_bias=None,
                    num_experts=1,
                    top_k=1,
                ),
                "S\\*H\\*D exceeds",
            ),
            (
                _args(
                    x_heads=torch.empty((1, 1 << 16, 1), dtype=torch.bfloat16),
                    gate_hi=torch.empty((1 << 16, 1 << 16, 1), dtype=torch.bfloat16),
                    gate_lo=None,
                    expert_bias=None,
                    num_experts=1 << 16,
                    top_k=1,
                ),
                "H\\*E exceeds",
            ),
            (
                _args(
                    x_heads=torch.empty((1, 1 << 10, 1 << 12), dtype=torch.bfloat16),
                    gate_hi=torch.empty((1 << 10, 1 << 10, 1 << 12), dtype=torch.bfloat16),
                    gate_lo=None,
                    expert_bias=None,
                    num_experts=1 << 10,
                    top_k=1,
                ),
                "H\\*E\\*D exceeds",
            ),
            (
                _args(
                    x_heads=torch.empty((1 << 30, 1, 1), dtype=torch.bfloat16),
                    gate_hi=torch.empty((1, 4, 1), dtype=torch.bfloat16),
                    gate_lo=None,
                    expert_bias=None,
                    num_experts=4,
                    top_k=4,
                ),
                "H\\*S\\*K exceeds",
            ),
            (_args(gate_lo=torch.empty((heads * num_experts, d_head), dtype=torch.bfloat16, device="meta")), "device"),
            (_args(gate_lo=glo_2d.t()), "gate_lo.*contiguous"),
            (_args(gate_lo=torch.empty((heads * num_experts, d_head), dtype=torch.float32)), "BF16 gate_lo"),
            (_args(gate_lo=torch.empty((heads * num_experts,), dtype=torch.bfloat16)), "gate_lo must be 2D"),
            (_args(gate_lo=torch.empty((heads + 1, num_experts, d_head), dtype=torch.bfloat16)), "3D gate_lo dim 0"),
            (_args(gate_lo=torch.empty((heads, num_experts + 1, d_head), dtype=torch.bfloat16)), "3D gate_lo dim 1"),
            (_args(gate_lo=torch.empty((heads, num_experts, d_head + 1), dtype=torch.bfloat16)), "3D gate_lo dim 2"),
            (_args(gate_lo=torch.empty((heads * num_experts + 1, d_head), dtype=torch.bfloat16)), "2D gate_lo dim 0"),
            (_args(gate_lo=torch.empty((heads * num_experts, d_head + 1), dtype=torch.bfloat16)), "2D gate_lo dim 1"),
            (
                _args(
                    gate_lo=glo_3d, expert_bias=torch.empty((heads * num_experts,), dtype=torch.float32, device="meta")
                ),
                "expert_bias.*device",
            ),
            (_args(expert_bias=torch.empty((heads * num_experts, 2), dtype=torch.float32)[:, 0]), "contiguous"),
            (_args(expert_bias=torch.empty((heads * num_experts,), dtype=torch.bfloat16)), "FP32 expert_bias"),
            (_args(expert_bias=torch.empty((heads, num_experts, 1), dtype=torch.float32)), "1D.*or 2D"),
            (_args(expert_bias=torch.empty((heads + 1, num_experts), dtype=torch.float32)), "2D expert_bias dim 0"),
            (_args(expert_bias=torch.empty((heads, num_experts + 1), dtype=torch.float32)), "2D expert_bias dim 1"),
            (_args(expert_bias=torch.empty((heads * num_experts + 1,), dtype=torch.float32)), "1D expert_bias dim 0"),
        ]


def flat_index_to_coordinate(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Convert a C-order flat index into an N-D tensor coordinate."""
    result = []
    for size in reversed(shape):
        flat_index, index = divmod(flat_index, size)
        result.append(index)
    return tuple(reversed(result))


def assert_router_close(
    label: str,
    got_probs: torch.Tensor,
    got_indices: torch.Tensor,
    ref_probs: torch.Tensor,
    ref_indices: torch.Tensor,
    *,
    num_experts: int,
    large: bool = False,
    min_ordered_match_rate: float = 0.999,
    min_set_match_rate: float = 1.0,
    rel_l2_tol: float = 1e-4,
    cos_min: float = 0.99999,
    norm_ratio_range: tuple[float, float] = (0.999, 1.001),
    atol: float = 1e-5,
    rtol: float = 1e-5,
    required_matched_ratio: float = 0.999,
    absolute_floor: float = 1e-4,
    matched_row_max_abs_limit: float | None = 1e-5,
) -> dict[str, float]:
    """Validate router ``(topk_probs, topk_indices)`` with hybrid elementwise + global metrics."""
    assert got_probs.shape == ref_probs.shape, (
        f"[{label}] probs shape mismatch: got {tuple(got_probs.shape)} vs ref {tuple(ref_probs.shape)}"
    )
    assert got_indices.shape == ref_indices.shape, (
        f"[{label}] indices shape mismatch: got {tuple(got_indices.shape)} vs ref {tuple(ref_indices.shape)}"
    )
    assert got_probs.ndim == 3 and got_indices.ndim == 3, f"[{label}] expected 3D [H, S, K] outputs"
    assert got_probs.dtype == torch.float32, f"[{label}] probs dtype must be float32, got {got_probs.dtype}"
    assert got_indices.dtype == torch.int32, f"[{label}] indices dtype must be int32, got {got_indices.dtype}"
    assert got_probs.is_contiguous(), f"[{label}] probs must be contiguous, got stride={got_probs.stride()}"
    assert got_indices.is_contiguous(), f"[{label}] indices must be contiguous, got stride={got_indices.stride()}"

    if large:
        cp = got_probs.detach().to(dtype=torch.float32)
        rp = ref_probs.detach().to(device=got_probs.device, dtype=torch.float32)
        ci = got_indices.detach().to(dtype=torch.int64)
        ri = ref_indices.detach().to(device=got_indices.device, dtype=torch.int64)
    else:
        cp = got_probs.detach().to(device="cpu", dtype=torch.float64)
        rp = ref_probs.detach().to(device="cpu", dtype=torch.float64)
        ci = got_indices.detach().to(device="cpu", dtype=torch.int64)
        ri = ref_indices.detach().to(device="cpu", dtype=torch.int64)

    assert bool((torch.isfinite(cp).all() & torch.isfinite(rp).all()).item()), f"[{label}] nonfinite prob detected!"

    num_rows = int(ci.shape[0] * ci.shape[1])
    k = int(ci.shape[2])
    ci_2d = ci.reshape(num_rows, k)
    ri_2d = ri.reshape(num_rows, k)
    cp_2d = cp.reshape(num_rows, k)
    rp_2d = rp.reshape(num_rows, k)

    has_invalid = bool(((ci_2d < 0) | (ci_2d >= int(num_experts))).any().item())
    assert not has_invalid, f"[{label}] out-of-range expert index detected (num_experts={num_experts})"
    ci_sorted, ci_order = torch.sort(ci_2d, dim=-1)
    if k > 1:
        has_dup = bool((ci_sorted[:, 1:] == ci_sorted[:, :-1]).any().item())
        assert not has_dup, f"[{label}] duplicate expert indices detected in a row"
    ri_sorted, ri_order = torch.sort(ri_2d, dim=-1)

    ordered_row_match = (ci_2d == ri_2d).all(dim=-1)
    set_row_match = (ci_sorted == ri_sorted).all(dim=-1)
    ordered_match_rate = float(ordered_row_match.sum().item()) / num_rows if num_rows > 0 else 1.0
    set_match_rate = float(set_row_match.sum().item()) / num_rows if num_rows > 0 else 1.0

    # Align probabilities by expert id on set-matched rows so a 1-ULP biased-score tie-swap
    # compares each expert against its own golden weight rather than a different expert's bias.
    a = torch.where(set_row_match.unsqueeze(-1), cp_2d.gather(-1, ci_order), cp_2d).reshape(-1)
    g = torch.where(set_row_match.unsqueeze(-1), rp_2d.gather(-1, ri_order), rp_2d).reshape(-1)
    diff = (a - g).abs()
    worst = int(diff.argmax().item())
    max_abs = float(diff[worst].item())
    got_worst = float(a[worst].item())
    ref_worst = float(g[worst].item())
    value = abs(ref_worst)
    info = torch.finfo(got_probs.dtype)
    exponent = math.floor(math.log2(value)) if value >= info.tiny else math.log2(info.tiny)
    ulp = math.ldexp(info.eps, int(exponent))
    limit = max(absolute_floor, 32 * ulp)

    row_diff = (cp_2d - rp_2d).abs()
    matched_max_abs = float(row_diff[ordered_row_match].max().item()) if bool(ordered_row_match.any().item()) else 0.0
    matched_ratio = float((diff <= atol + rtol * g.abs()).sum().item()) / a.numel() if a.numel() > 0 else 1.0
    a_norm = float(torch.linalg.vector_norm(a).item())
    g_norm = float(torch.linalg.vector_norm(g).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = diff_norm / (g_norm + 1e-12)
    norm_ratio = a_norm / g_norm if g_norm > 0.0 else (1.0 if a_norm == 0.0 else math.inf)
    denom = a_norm * g_norm
    cos = float(torch.dot(a, g).item()) / denom if denom > 0.0 else (1.0 if diff_norm == 0.0 else 0.0)

    worst_row, worst_col = divmod(worst, k)
    if bool(set_row_match[worst_row].item()):
        worst_col = int(ci_order[worst_row, worst_col].item())
    coord = flat_index_to_coordinate(worst_row * k + worst_col, tuple(got_probs.shape))
    detail = (
        f"[{label}] worst_coord={coord} actual={got_worst:.9g} golden={ref_worst:.9g} "
        f"ordered={ordered_match_rate:.6f} set={set_match_rate:.6f} "
        f"max_abs={max_abs:.6g} matched_max_abs={matched_max_abs:.6g} limit={limit:.6g} ulp={ulp:.6g} "
        f"matched_ratio={matched_ratio:.6f} norm_ratio={norm_ratio:.6f} cos={cos:.7f} rel_l2={rel_l2:.3e}"
    )

    assert ordered_match_rate >= min_ordered_match_rate, (
        f"{detail}; ordered_match_rate={ordered_match_rate:.6f} < {min_ordered_match_rate}"
    )
    assert set_match_rate >= min_set_match_rate, f"{detail}; set_match_rate={set_match_rate:.6f} < {min_set_match_rate}"
    assert matched_ratio >= required_matched_ratio, (
        f"{detail}; matched_ratio={matched_ratio:.6f} < {required_matched_ratio}"
    )
    assert max_abs <= limit, f"{detail}; max_abs={max_abs:.6g} > limit={limit:.6g}"
    if matched_row_max_abs_limit is not None:
        assert matched_max_abs <= matched_row_max_abs_limit, (
            f"{detail}; matched_max_abs={matched_max_abs:.6g} > {matched_row_max_abs_limit}"
        )
    assert norm_ratio_range[0] <= norm_ratio <= norm_ratio_range[1], (
        f"{detail}; norm_ratio={norm_ratio:.6f} outside {list(norm_ratio_range)}"
    )
    assert cos > cos_min, f"{detail}; cos={cos:.7f} <= {cos_min}"
    assert rel_l2 < rel_l2_tol, f"{detail}; rel_l2={rel_l2:.3e} >= {rel_l2_tol}"
    return {
        "ordered_match_rate": ordered_match_rate,
        "set_match_rate": set_match_rate,
        "max_abs": max_abs,
        "matched_max_abs": matched_max_abs,
        "matched_ratio": matched_ratio,
        "norm_ratio": norm_ratio,
        "cos": cos,
        "rel_l2": rel_l2,
    }


# Ascend 950 BF16 Cube theoretical peak: 8,192 FLOP/cycle/AIC (16x16x16 BF16 MACs) at 1.65 GHz rated freq.
# For G=28 AICs this equals 28 * 1.65 * 8.192 = 378.47 TFLOP/s.
A5_BF16_TFLOPS_PER_AIC: float = 1.65 * 8192.0 / 1000.0


def compute_router_utilization(
    s_len: int,
    heads: int,
    d_head: int,
    num_experts: int,
    num_aic: int,
    pipe_ms: float,
    *,
    dual_bf16: bool,
) -> dict[str, float]:
    """Compute logical Model TFLOP/s (MFU) and padded Cube HW TFLOP/s (HFU) on Ascend 950.

    MFU uses the logical routing GEMM ``2 * H * S * D * E``, while HFU accounts for the actual
    Cube ``mmad`` tile dimensions executed in ``mindie_moe_gating_top_k_cube.h``
    (``M_hw = ceil(S/128)*128``, ``N_hw = ceil(E/128)*128``, ``K_hw = ceil(D/16)*16``) and the
    2x Dual-BF16 pass factor.
    """
    model_flops = 2.0 * float(heads) * float(s_len) * float(d_head) * float(num_experts)
    m_hw = ((s_len + 127) // 128) * 128
    n_hw = ((num_experts + 127) // 128) * 128
    k_hw = ((d_head + 15) // 16) * 16
    hw_flops = (2.0 if dual_bf16 else 1.0) * 2.0 * float(heads) * float(m_hw) * float(k_hw) * float(n_hw)
    peak_tflops = float(num_aic) * A5_BF16_TFLOPS_PER_AIC
    sec = pipe_ms * 1e-3
    model_tflops = model_flops / sec / 1e12
    hw_tflops = hw_flops / sec / 1e12
    return {
        "model_flops": model_flops,
        "hw_flops": hw_flops,
        "peak_tflops": peak_tflops,
        "model_tflops": model_tflops,
        "hw_tflops": hw_tflops,
        "mfu_pct": model_tflops / peak_tflops * 100.0,
        "hfu_pct": hw_tflops / peak_tflops * 100.0,
    }

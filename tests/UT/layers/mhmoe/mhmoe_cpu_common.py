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

import torch

from mindiesd.layers._custom_ops import (
    local_moe_ffn_bf16_fake,
    local_moe_ffn_mixed_w4a4_w8a8_fake,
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
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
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
    seed: int = 42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_e = heads * num_experts

    if x_2d:
        assert heads == 1
        x = (torch.randn((s_len, D_HEAD), generator=gen) * 0.2).to(torch.bfloat16)
    else:
        x = (torch.randn((s_len, heads, D_HEAD), generator=gen) * 0.2).to(torch.bfloat16)

    if topk_2d:
        assert x_2d
        if s_len > 0:
            idx = torch.randint(0, num_experts, (s_len, 6), generator=gen, dtype=torch.int32)
            probs = torch.softmax(torch.randn((s_len, 6), generator=gen), dim=-1)
        else:
            idx = torch.zeros((0, 6), dtype=torch.int32)
            probs = torch.zeros((0, 6), dtype=torch.float32)
    else:
        if s_len > 0:
            idx = torch.randint(0, num_experts, (heads, s_len, 6), generator=gen, dtype=torch.int32)
            probs = torch.softmax(torch.randn((heads, s_len, 6), generator=gen), dim=-1)
        else:
            idx = torch.zeros((heads, 0, 6), dtype=torch.int32)
            probs = torch.zeros((heads, 0, 6), dtype=torch.float32)

    wg_shape = (heads, num_experts, D_HEAD, D_EXPERT) if routed_4d else (total_e, D_HEAD, D_EXPERT)
    wd_shape = (heads, num_experts, D_EXPERT, D_HEAD) if routed_4d else (total_e, D_EXPERT, D_HEAD)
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
        x_sh = (torch.randn((m_sh, D_HIDDEN_SHARED), generator=gen) * 0.15).to(torch.bfloat16)
        w_shared_fc1 = (torch.randn((n_shared, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), generator=gen) * 0.03).to(
            torch.bfloat16
        )
        w_shared_fc2 = (torch.randn((n_shared, D_HIDDEN_SHARED, D_INTER_SHARED), generator=gen) * 0.03).to(
            torch.bfloat16
        )
    else:
        x_sh, w_shared_fc1, w_shared_fc2 = None, None, None

    return x, probs, idx, w_gate, w_up, w_down, x_sh, w_shared_fc1, w_shared_fc2


def independent_swiglu7(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gc = g.clamp(max=SWIGLU_LIMIT).float()
    uc = u.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT).float()
    return (gc * torch.sigmoid(SWIGLU_ALPHA * gc) * (uc + 1.0)).to(torch.bfloat16)


def bf16_routed_and_dense_ref(x, probs, idx, num_experts, wg, wu, wd, x_sh, wsh1, wsh2, group_sizes):
    s_len, heads, _ = x.shape
    exp_r = torch.zeros((s_len, heads, D_HEAD), dtype=torch.float32)
    for h in range(heads):
        for s in range(s_len):
            for k in range(6):
                e_id = h * num_experts + int(idx[h, s, k].item())
                g_val = (x[s, h].float() @ wg[e_id].float()).to(torch.bfloat16)
                u_val = (x[s, h].float() @ wu[e_id].float()).to(torch.bfloat16)
                hid = independent_swiglu7(g_val, u_val)
                y_val = (hid.float() @ wd[e_id].float()).to(torch.bfloat16)
                exp_r[s, h] += y_val.float() * probs[h, s, k].float()

    m_sh = x_sh.shape[0]
    exp_s = torch.empty((m_sh, D_HIDDEN_SHARED), dtype=torch.bfloat16)
    g0, u0, d0 = wsh1[0, 0::2].float().t(), wsh1[0, 1::2].float().t(), wsh2[0].float().t()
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
            gm = wsh1[1 + mod_id, 0::2].float().t()
            um = wsh1[1 + mod_id, 1::2].float().t()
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

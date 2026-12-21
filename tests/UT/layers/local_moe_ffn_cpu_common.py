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

"""Non-test helper builders and reference helpers for BF16 ``local_moe_ffn`` CPU unit tests."""

from __future__ import annotations

from pathlib import Path

import torch

from mindiesd.layers._custom_ops import local_moe_ffn_fake
from mindiesd.layers._local_moe_ffn import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
)

_REGISTERED_CPU_OP_LIBS: list[torch.library.Library] = []


def ensure_registered_local_moe_ffn_op():
    """Ensure ``torch.ops.mindiesd.local_moe_ffn`` is registered with its production fake on CPU."""
    if not (hasattr(torch.ops, "mindiesd") and hasattr(torch.ops.mindiesd, "local_moe_ffn")):
        lib = torch.library.Library("mindiesd", "FRAGMENT")
        lib.define(
            "local_moe_ffn(Tensor x, Tensor topk_probs, Tensor topk_indices, int num_experts, "
            "Tensor w_gate, Tensor w_up, Tensor w_down, Tensor? x_shared=None, "
            "Tensor? w_shared_fc1=None, Tensor? w_shared_fc2=None, int[]? shared_group_sizes=None, "
            "int num_aic=28) -> (Tensor, Tensor)"
        )
        torch.library.register_fake("mindiesd::local_moe_ffn")(local_moe_ffn_fake)
        _REGISTERED_CPU_OP_LIBS.append(lib)
    return torch.ops.mindiesd.local_moe_ffn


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


def create_mock_opapi_vendor_layout(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    custom_dir = tmp_path / "custom_vendor"
    custom_so = custom_dir / "op_api" / "lib" / "libcust_opapi.so"
    custom_so.parent.mkdir(parents=True)
    custom_so.write_bytes(b"custom")

    pkg_vendors = tmp_path / "pkg_vendors"
    pkg_so = pkg_vendors / "aie_ascendc" / "op_api" / "lib" / "libcust_opapi.so"
    pkg_so.parent.mkdir(parents=True)
    pkg_so.write_bytes(b"pkg")

    opp_dir = tmp_path / "opp"
    opp_vendors = opp_dir / "vendors"
    opp_so = opp_vendors / "customize" / "op_api" / "lib" / "libcust_opapi.so"
    opp_so.parent.mkdir(parents=True)
    opp_so.write_bytes(b"opp")
    (opp_vendors / "config.ini").write_text("load_priority=customize\n", encoding="utf-8")
    return custom_dir, custom_so, pkg_vendors, pkg_so, opp_dir, opp_so


def build_parameter_error_cases(
    x: torch.Tensor,
    probs: torch.Tensor,
    idx: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    x_sh: torch.Tensor,
    wsh1: torch.Tensor,
    wsh2: torch.Tensor,
) -> list[tuple[str, tuple, dict]]:
    common_kw = dict(
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(3, 2, 1),
    )
    routed_kw = dict(w_gate=wg, w_up=wu, w_down=wd)
    shared_kw = dict(w_gate=wg, w_up=wu, w_down=wd, x_shared=x_sh, w_shared_fc1=wsh1, w_shared_fc2=wsh2)

    bad_idx = idx.clone()
    bad_idx[0, 0, 0] = 4

    return [
        ("fused", (x, probs, idx, 4), {**common_kw, "fused": "yes"}),
        ("validate_indices", (x, probs, idx, 4), {**common_kw, "validate_indices": 1}),
        ("num_experts", (x, probs, idx, 0), common_kw),
        ("num_aic", (x, probs, idx, 4), {**common_kw, "num_aic": True}),
        ("x must be BF16 2D", (x.float(), probs, idx, 4), common_kw),
        ("last dim 256", (torch.zeros((4, 2, 128), dtype=torch.bfloat16), probs, idx, 4), common_kw),
        ("last dim 256", (torch.zeros((4, 128), dtype=torch.bfloat16), probs, idx, 4), common_kw),
        ("H > 0", (torch.zeros((4, 0, D_HEAD), dtype=torch.bfloat16), probs, idx, 4), common_kw),
        ("torch.Tensor", (x, probs, None, 4), common_kw),
        ("same device", (x, probs, torch.empty_like(idx, device="meta"), 4), common_kw),
        ("topk_indices must have shape", (x, probs, idx[:, :2, :], 4), common_kw),
        ("int32 or int64", (x, probs, idx.to(torch.int16), 4), common_kw),
        ("topk_probs must be floating-point", (x, idx, idx, 4), common_kw),
        ("topk_probs must be floating-point tensor of shape", (x, probs[:, :2, :], idx, 4), common_kw),
        ("topk_indices values must be in", (x, probs, bad_idx, 4), {**common_kw, "validate_indices": True}),
        ("When x_shared is None", (x, probs, idx, 4), {**routed_kw, "w_shared_fc1": wsh1}),
        ("When x_shared is None", (x, probs, idx, 4), {**routed_kw, "shared_group_sizes": (3, 2, 1)}),
        ("Routed weights", (x, probs, idx, 4), {**routed_kw, "w_gate": wg.float()}),
        ("requires x_shared", (x, probs, idx, 4), {**routed_kw, "fused": True}),
        ("x_shared must be BF16 2D", (x, probs, idx, 4), {**shared_kw, "x_shared": x_sh.float()}),
        ("last dim 3072", (x, probs, idx, 4), {**shared_kw, "x_shared": torch.zeros((6, 128), dtype=torch.bfloat16)}),
        (
            "x_shared device",
            (x, probs, idx, 4),
            {**shared_kw, "x_shared": torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16, device="meta")},
        ),
        ("must both be provided", (x, probs, idx, 4), {**routed_kw, "x_shared": x_sh}),
        ("BF16 contract", (x, probs, idx, 4), {**shared_kw, "w_gate": None}),
        ("shared_group_sizes is required", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": None}),
        (
            r"must equal 1 \+ len\(shared_group_sizes\)",
            (x, probs, idx, 4),
            {**shared_kw, "w_shared_fc1": wsh1[:1], "w_shared_fc2": wsh2[:1], "shared_group_sizes": (6,)},
        ),
        (
            r"must equal 1 \+ len\(shared_group_sizes\)",
            (x, probs, idx, 4),
            {**shared_kw, "w_shared_fc1": wsh1[:3], "w_shared_fc2": wsh2[:3], "shared_group_sizes": (3, 2, 1)},
        ),
        ("shared_group_sizes must be a sequence", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": "123"}),
        ("must have 1 to 3 entries", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": ()}),
        ("entries must be ints", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": (True, 3, 2)}),
        ("nonnegative ints", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": (-1, 4, 3)}),
        ("summing to M_sh", (x, probs, idx, 4), {**shared_kw, "shared_group_sizes": (1, 1, 1)}),
        ("requires Ascend 950", (x, probs, idx, 4), {**common_kw, "fused": True}),
    ]


def build_fake_tensor_negative_cases(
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
        # Reviewer-cited examples: topk_indices=[2, 8, 5] and shared_group_sizes=[5] for M_sh=6
        (fx, fp, torch.empty((2, 8, 5), dtype=torch.int32), 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [5], 28),
        # topk dtypes & shapes
        (fx, fp, fi.to(torch.int64), 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, fp.to(torch.bfloat16), fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        (fx, torch.empty((2, 8, 5), dtype=torch.float32), fi, 4, fwg, fwu, fwd, fxsh, fwsh1_2, fwsh2_2, [6], 28),
        # Static ranges & capacities: S=0, H=14, E=0/257, num_aic=0/33, H*E > 2*num_aic*96, N_cap overflow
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
        # Routed weights shape/dtype/contiguity/device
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
        # Shared input / weight / group_sizes / M_max > 20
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

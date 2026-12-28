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

"""Ascend 950 (A5) silicon verification suite for ``local_moe_ffn_bf16`` (d512 profile)."""

from __future__ import annotations

import gc

import pytest
import torch

from mindiesd.layers.mhmoe import is_local_moe_ffn_bf16_supported, local_moe_ffn_bf16
from mindiesd.layers.mhmoe.mhmoe_common import probe_device_num_groups
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice, get_npu_device
from tests.ops.local_moe_ffn_bf16.test_local_moe_ffn_bf16 import (
    _assert_close,
    _benchmark_op,
    _verify_repeated_runs,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    D512_TOP_K,
    torch_dense_moe_ffn_bf16_ref,
    torch_routed_moe_ffn_bf16_ref,
)


def _device_groups(device: torch.device) -> int:
    groups = probe_device_num_groups(device)
    assert groups is not None, f"Failed to probe Ascend 950 core groups on {device}"
    return groups


def _has_a5_npu() -> bool:
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    return get_npu_device() == NPUDevice.A5


pytestmark = pytest.mark.skipif(
    not _has_a5_npu(),
    reason="Requires Ascend 950 (NPUDevice.A5) device",
)


def _make_d512_inputs(
    device: torch.device,
    *,
    s_len: int,
    heads: int,
    num_experts: int,
    shared_group_sizes: tuple[int, ...] | None,
    m_sh: int | None = None,
    with_shared: bool = True,
    routed_4d: bool = False,
    x_2d: bool = False,
    skew_experts: list[int] | None = None,
    d_expert: int = D512_EXPERT,
    d_hidden_sh: int = D512_HIDDEN_SHARED,
    d_inter_sh: int = D512_INTER_SHARED,
    seed: int = 121,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_e = heads * num_experts

    if x_2d:
        assert heads == 1
        x = (torch.randn((s_len, D512_HEAD), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (s_len, D512_TOP_K), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (s_len, D512_TOP_K), generator=gen, dtype=torch.int32).to(device)
            probs = torch.softmax(torch.randn((s_len, D512_TOP_K), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((0, D512_TOP_K), dtype=torch.int32, device=device)
            probs = torch.zeros((0, D512_TOP_K), dtype=torch.float32, device=device)
    else:
        x = (torch.randn((s_len, heads, D512_HEAD), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (heads, s_len, D512_TOP_K), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (heads, s_len, D512_TOP_K), generator=gen, dtype=torch.int32).to(
                    device
                )
            probs = torch.softmax(torch.randn((heads, s_len, D512_TOP_K), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((heads, 0, D512_TOP_K), dtype=torch.int32, device=device)
            probs = torch.zeros((heads, 0, D512_TOP_K), dtype=torch.float32, device=device)

    wg_shape = (heads, num_experts, D512_HEAD, d_expert) if routed_4d else (total_e, D512_HEAD, d_expert)
    wd_shape = (heads, num_experts, d_expert, D512_HEAD) if routed_4d else (total_e, d_expert, D512_HEAD)
    w_gate = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)
    w_up = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)
    w_down = (torch.randn(wd_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)

    if with_shared:
        resolved_m_sh = sum(shared_group_sizes) if shared_group_sizes is not None else int(m_sh or 0)
        n_shared = 1 if shared_group_sizes is None else 1 + len(shared_group_sizes)
        x_sh = (torch.randn((resolved_m_sh, d_hidden_sh), generator=gen) * 0.15).to(torch.bfloat16).to(device)
        w_shared_fc1 = (
            (torch.randn((n_shared, 2 * d_inter_sh, d_hidden_sh), generator=gen) * 0.03).to(torch.bfloat16).to(device)
        )
        w_shared_fc2 = (
            (torch.randn((n_shared, d_hidden_sh, d_inter_sh), generator=gen) * 0.03).to(torch.bfloat16).to(device)
        )
    else:
        x_sh = None
        w_shared_fc1 = None
        w_shared_fc2 = None

    return x, probs, idx, w_gate, w_up, w_down, x_sh, w_shared_fc1, w_shared_fc2


def test_d512_dispatch_and_direct_op_npu():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_d512_inputs(
        device, s_len=4096, heads=2, num_experts=64, shared_group_sizes=group_sizes, seed=121
    )
    assert x_sh is not None and wsh1 is not None and wsh2 is not None

    r_fused, s_fused = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )
    torch.npu.synchronize()
    r_ref = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), 64, wg.cpu(), wu.cpu(), wd.cpu())
    s_ref = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes, interleaved=False)
    assert s_fused is not None
    _assert_close("D512_Core_4096_3mod_routed", r_fused, r_ref, rel_l2_tol=4e-3)
    _assert_close("D512_Core_4096_3mod_shared", s_fused, s_ref, rel_l2_tol=5e-3)

    # Direct torch.ops.mindiesd.local_moe_ffn_bf16 matches wrapper bit-for-bit
    r_op, s_op = torch.ops.mindiesd.local_moe_ffn_bf16(
        x, probs, idx, 64, wg, wu, wd, x_sh, wsh1, wsh2, list(group_sizes), _device_groups(device)
    )
    torch.npu.synchronize()
    assert torch.equal(r_op, r_fused) and torch.equal(s_op, s_fused)

    # Direct torch.ops pure-routed mode (x_shared=None) matches routed output bit-for-bit
    r_op_only, s_op_only = torch.ops.mindiesd.local_moe_ffn_bf16(
        x, probs, idx, 64, wg, wu, wd, None, None, None, None, _device_groups(device)
    )
    torch.npu.synchronize()
    assert torch.equal(r_op_only, r_fused) and tuple(s_op_only.shape) == (0, 256)


@pytest.mark.parametrize(
    ("name", "s_len", "heads", "num_experts", "group_sizes", "m_sh", "with_shared", "routed_4d", "x_2d", "skew"),
    [
        ("D512_Edge_S1_H1_E1_M1_N2", 1, 1, 1, (1,), None, True, False, True, None),
        ("D512_Edge_H1_skew_2D_4D_N4", 16, 1, 32, (13, 64, 1), None, True, True, True, [0, 1]),
        ("D512_Edge_H2_1mod_N2", 257, 2, 64, (37,), None, True, False, False, None),
        ("D512_Edge_H2_2mod_N3", 257, 2, 64, (37, 29), None, True, True, False, None),
        ("D512_Edge_H2_3mod_N4", 513, 2, 64, (65, 127, 99), None, True, False, False, None),
        ("D512_Edge_H4_shared_only_N1", 128, 4, 32, None, 256, True, False, False, None),
        ("D512_Edge_H2_routed_only_None", 128, 2, 32, None, None, False, True, False, None),
    ],
)
def test_d512_edge_shapes(name, s_len, heads, num_experts, group_sizes, m_sh, with_shared, routed_4d, x_2d, skew):
    device = torch.device("npu")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_d512_inputs(
        device,
        s_len=s_len,
        heads=heads,
        num_experts=num_experts,
        shared_group_sizes=group_sizes,
        m_sh=m_sh,
        with_shared=with_shared,
        routed_4d=routed_4d,
        x_2d=x_2d,
        skew_experts=skew,
        seed=222,
    )
    out_r, out_s = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        num_experts,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )
    torch.npu.synchronize()
    assert out_r.shape == x.shape
    ref_r = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), num_experts, wg.cpu(), wu.cpu(), wd.cpu())
    _assert_close(f"{name}_routed", out_r, ref_r, rel_l2_tol=4e-3)
    if with_shared:
        assert out_s is not None and x_sh is not None and wsh1 is not None and wsh2 is not None
        ref_s = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes, interleaved=False)
        _assert_close(f"{name}_shared", out_s, ref_s, rel_l2_tol=5e-3)
    else:
        assert out_s is None


@pytest.mark.parametrize(
    ("name", "d_expert", "d_hidden_sh", "d_inter_sh", "group_sizes"),
    [
        ("Gen_256_256_256_N4", 256, 256, 256, (150, 80, 40)),
        ("Gen_512_768_512_N4", 512, 768, 512, (200, 128, 33)),
        ("Gen_1280_3072_1280_N2", 1280, 3072, 1280, (300,)),
        ("Gen_3072_4096_2048_N1", 3072, 4096, 2048, None),
    ],
)
def test_d512_generalized_256_multiple_dims(name, d_expert, d_hidden_sh, d_inter_sh, group_sizes):
    device = torch.device("npu")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_d512_inputs(
        device,
        s_len=513,
        heads=2,
        num_experts=32,
        shared_group_sizes=group_sizes,
        m_sh=257 if group_sizes is None else None,
        d_expert=d_expert,
        d_hidden_sh=d_hidden_sh,
        d_inter_sh=d_inter_sh,
        seed=233,
    )
    assert x_sh is not None and wsh1 is not None and wsh2 is not None
    out_r, out_s = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        32,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )
    torch.npu.synchronize()
    assert out_s is not None
    ref_r = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), 32, wg.cpu(), wu.cpu(), wd.cpu())
    ref_s = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes, interleaved=False)
    _assert_close(f"{name}_routed", out_r, ref_r, rel_l2_tol=4e-3)
    _assert_close(f"{name}_shared", out_s, ref_s, rel_l2_tol=5e-3)


def test_d512_group_invariance_msh0_routed_only_and_guards():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_d512_inputs(
        device, s_len=4096, heads=2, num_experts=64, shared_group_sizes=group_sizes, seed=323
    )
    assert x_sh is not None and wsh1 is not None and wsh2 is not None
    max_groups = _device_groups(x.device)

    r_base, s_base = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
        num_aic=max_groups,
    )
    torch.npu.synchronize()
    assert s_base is not None
    ref_r_cpu = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), 64, wg.cpu(), wu.cpu(), wd.cpu())
    ref_s_cpu = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes, interleaved=False)
    _assert_close(f"D512_FullAic_{max_groups}_routed", r_base, ref_r_cpu, rel_l2_tol=4e-3)
    _assert_close(f"D512_FullAic_{max_groups}_shared", s_base, ref_s_cpu, rel_l2_tol=5e-3)

    if max_groups > 1:
        alt_aic = max(1, max_groups // 2)
        r_alt, s_alt = local_moe_ffn_bf16(
            x,
            probs,
            idx,
            64,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=group_sizes,
            num_aic=alt_aic,
        )
        torch.npu.synchronize()
        assert s_alt is not None
        _assert_close(f"D512_AltAic_{alt_aic}_routed", r_alt, ref_r_cpu, rel_l2_tol=4e-3)
        _assert_close(f"D512_AltAic_{alt_aic}_shared", s_alt, ref_s_cpu, rel_l2_tol=5e-3)

    # num_aic boundary check
    assert is_local_moe_ffn_bf16_supported(x[:16], probs[:, :16], idx[:, :16], 64, wg, wu, wd, num_aic=max_groups)
    assert not is_local_moe_ffn_bf16_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, wg, wu, wd, num_aic=max_groups + 1
    )
    with pytest.raises(ParametersInvalid, match=rf"device limit={max_groups}"):
        local_moe_ffn_bf16(x[:16], probs[:, :16], idx[:, :16], 64, wg, wu, wd, num_aic=max_groups + 1)

    # M_sh == 0 succeeds natively with bit-identical routed output
    x_sh_empty = torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    assert is_local_moe_ffn_bf16_supported(
        x,
        probs,
        idx,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh_empty,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(0, 0, 0),
    )
    r_m0, s_m0 = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh_empty,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(0, 0, 0),
    )
    torch.npu.synchronize()
    assert s_m0 is not None and tuple(s_m0.shape) == (0, D512_HIDDEN_SHARED) and torch.equal(r_m0, r_base)

    # Pure routed (x_shared=None) succeeds natively with bit-identical routed output
    assert is_local_moe_ffn_bf16_supported(x, probs, idx, 64, wg, wu, wd)
    r_only, s_none = local_moe_ffn_bf16(x, probs, idx, 64, wg, wu, wd)
    torch.npu.synchronize()
    assert s_none is None and torch.equal(r_only, r_base)

    # S=0 strict C++ plugin guard
    x_s0 = torch.empty((0, 2, D512_HEAD), dtype=torch.bfloat16, device=device)
    p_s0 = torch.empty((2, 0, D512_TOP_K), dtype=torch.float32, device=device)
    i_s0 = torch.empty((2, 0, D512_TOP_K), dtype=torch.int32, device=device)
    assert not is_local_moe_ffn_bf16_supported(x_s0, p_s0, i_s0, 64, wg, wu, wd)
    with pytest.raises(RuntimeError, match="S > 0"):
        local_moe_ffn_bf16(x_s0, p_s0, i_s0, 64, wg, wu, wd)

    # M_max > 96 strict C++ plugin guard (with G=1 so only 97*128 = 12,416 rows are allocated)
    x_bigsh = torch.empty((97 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    assert not is_local_moe_ffn_bf16_supported(
        x[:16],
        probs[:, :16],
        idx[:, :16],
        64,
        wg,
        wu,
        wd,
        x_shared=x_bigsh,
        w_shared_fc1=wsh1[:1],
        w_shared_fc2=wsh2[:1],
        num_aic=1,
    )
    with pytest.raises(RuntimeError, match="M_max=97"):
        local_moe_ffn_bf16(
            x[:16],
            probs[:, :16],
            idx[:, :16],
            64,
            wg,
            wu,
            wd,
            x_shared=x_bigsh,
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
            num_aic=1,
        )
    del x_bigsh

    # Non-256-multiple D_expert strict C++ plugin guard
    wg_bad = torch.empty((128, D512_HEAD, 384), dtype=torch.bfloat16, device=device)
    wu_bad = torch.empty((128, D512_HEAD, 384), dtype=torch.bfloat16, device=device)
    wd_bad = torch.empty((128, 384, D512_HEAD), dtype=torch.bfloat16, device=device)
    assert not is_local_moe_ffn_bf16_supported(x[:16], probs[:, :16], idx[:, :16], 64, wg_bad, wu_bad, wd_bad)
    with pytest.raises(RuntimeError, match="D_expert must be >= 256 and a multiple of 256"):
        local_moe_ffn_bf16(x[:16], probs[:, :16], idx[:, :16], 64, wg_bad, wu_bad, wd_bad)
    del wg_bad, wu_bad, wd_bad

    # Native op rejects extreme shared_group_sizes without signed int64 overflow
    huge_groups = [(1 << 63) - 1, (1 << 63) - 1, 3]
    x_sh_1 = x_sh[:1].contiguous()
    assert not is_local_moe_ffn_bf16_supported(
        x[:16],
        probs[:, :16],
        idx[:, :16],
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh_1,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=huge_groups,
    )
    with pytest.raises(RuntimeError, match="sum to M_sh"):
        torch.ops.mindiesd.local_moe_ffn_bf16(
            x[:16].contiguous(),
            probs[:, :16].contiguous(),
            idx[:, :16].contiguous(),
            64,
            wg,
            wu,
            wd,
            x_sh_1,
            wsh1,
            wsh2,
            huge_groups,
            max_groups,
        )


def test_d512_dual_stream_concurrent():
    device = torch.device("npu")
    max_groups = _device_groups(device)
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_d512_inputs(
        device, s_len=2048, heads=2, num_experts=64, shared_group_sizes=group_sizes, seed=621
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_d512_inputs(
        device,
        s_len=2048,
        heads=2,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        seed=622,
    )
    assert x_sh0 is not None and x_sh1 is not None and wsh1 is not None and wsh2 is not None

    r0_serial, s0_serial = local_moe_ffn_bf16(
        x0,
        p0,
        idx0,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh0,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
        num_aic=max_groups,
    )
    r1_serial, s1_serial = local_moe_ffn_bf16(
        x1,
        p1,
        idx1,
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh1,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
        num_aic=max_groups,
    )
    torch.npu.synchronize()
    assert s0_serial is not None and s1_serial is not None

    stream0 = torch.npu.Stream(device=device)
    stream1 = torch.npu.Stream(device=device)
    for round_idx in range(10):
        with torch.npu.stream(stream0):
            r0_cur, s0_cur = local_moe_ffn_bf16(
                x0,
                p0,
                idx0,
                64,
                wg,
                wu,
                wd,
                x_shared=x_sh0,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes=group_sizes,
                num_aic=max_groups,
            )
        with torch.npu.stream(stream1):
            r1_cur, s1_cur = local_moe_ffn_bf16(
                x1,
                p1,
                idx1,
                64,
                wg,
                wu,
                wd,
                x_shared=x_sh1,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes=group_sizes,
                num_aic=max_groups,
            )
        stream0.synchronize()
        stream1.synchronize()
        assert s0_cur is not None and s1_cur is not None
        assert torch.equal(r0_cur, r0_serial), f"DualStream stream0 round {round_idx} routed mismatch"
        assert torch.equal(s0_cur, s0_serial), f"DualStream stream0 round {round_idx} shared mismatch"
        assert torch.equal(r1_cur, r1_serial), f"DualStream stream1 round {round_idx} routed mismatch"
        assert torch.equal(s1_cur, s1_serial), f"DualStream stream1 round {round_idx} shared mismatch"


def test_d512_determinism_100x():
    device = torch.device("npu")
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_d512_inputs(
        device, s_len=2048, heads=2, num_experts=64, shared_group_sizes=group_sizes, seed=521
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_d512_inputs(
        device,
        s_len=2048,
        heads=2,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        seed=522,
    )
    assert x_sh0 is not None and x_sh1 is not None and wsh1 is not None and wsh2 is not None

    refs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for it in range(100):
        slot = it % 2
        xi, pi, idxi, xshi = (x1, p1, idx1, x_sh1) if slot else (x0, p0, idx0, x_sh0)
        r_out, s_out = local_moe_ffn_bf16(
            xi,
            pi,
            idxi,
            64,
            wg,
            wu,
            wd,
            x_shared=xshi,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=group_sizes,
        )
        torch.npu.synchronize()
        assert s_out is not None
        if it < 2:
            refs.append((r_out.clone(), s_out.clone()))
        else:
            assert torch.equal(r_out, refs[slot][0]) and torch.equal(s_out, refs[slot][1])


def test_d512_large_workload_accuracy_and_timing():
    device = torch.device("npu")
    s_len, heads, num_experts = 250_000, 2, 256
    m_sh = 31_250
    group_3 = (27_250, 3_500, 500)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_d512_inputs(
        device,
        s_len=s_len,
        heads=heads,
        num_experts=num_experts,
        shared_group_sizes=(m_sh, 0, 0),
        seed=797,
    )
    assert x_sh is not None and wsh1 is not None and wsh2 is not None
    num_aic = _device_groups(x.device)

    routed_flops = 6.0 * (heads * s_len * D512_TOP_K) * D512_HEAD * D512_EXPERT
    shared_flops_1 = 6.0 * m_sh * D512_HIDDEN_SHARED * D512_INTER_SHARED
    flops_3mod = routed_flops + 2.0 * shared_flops_1
    flops_nomod = routed_flops + shared_flops_1

    def _run_n4():
        return local_moe_ffn_bf16(
            x,
            probs,
            idx,
            num_experts,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=group_3,
        )

    def _run_n2():
        return local_moe_ffn_bf16(
            x,
            probs,
            idx,
            num_experts,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1[:2],
            w_shared_fc2=wsh2[:2],
            shared_group_sizes=(m_sh,),
        )

    def _run_n1():
        return local_moe_ffn_bf16(
            x, probs, idx, num_experts, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1]
        )

    def _run_routed():
        return local_moe_ffn_bf16(x, probs, idx, num_experts, wg, wu, wd)

    ref_r = torch_routed_moe_ffn_bf16_ref(x, probs, idx, num_experts, wg, wu, wd)
    ref_s_n4 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, group_3, interleaved=False)
    torch.npu.synchronize()

    r_n4, s_n4 = _run_n4()
    torch.npu.synchronize()
    assert s_n4 is not None
    m_r_n4 = _assert_close("D512_BF16_Large_N4_r", r_n4, ref_r, rel_l2_tol=4e-3, large=True)
    m_s_n4 = _assert_close("D512_BF16_Large_N4_s", s_n4, ref_s_n4, rel_l2_tol=5e-3, large=True)
    del ref_r, ref_s_n4
    _verify_repeated_runs("D512_BF16_Large_N4", _run_n4, r_n4, s_n4, iters=10)
    del s_n4

    r_n2, s_n2 = _run_n2()
    torch.npu.synchronize()
    assert s_n2 is not None and torch.equal(r_n2, r_n4)
    ref_s_n2 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:2], wsh2[:2], (m_sh,), interleaved=False)
    m_s_n2 = _assert_close("D512_BF16_Large_N2_s", s_n2, ref_s_n2, rel_l2_tol=5e-3, large=True)
    del r_n2, ref_s_n2
    _verify_repeated_runs("D512_BF16_Large_N2", _run_n2, r_n4, s_n2, iters=10)
    del s_n2

    r_n1, s_n1 = _run_n1()
    torch.npu.synchronize()
    assert s_n1 is not None and torch.equal(r_n1, r_n4)
    ref_s_n1 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None, interleaved=False)
    _assert_close("D512_BF16_Large_N1_s", s_n1, ref_s_n1, rel_l2_tol=5e-3, large=True)
    del r_n1, ref_s_n1
    _verify_repeated_runs("D512_BF16_Large_N1", _run_n1, r_n4, s_n1, iters=10)
    del s_n1

    r_only, s_none = _run_routed()
    torch.npu.synchronize()
    assert s_none is None and torch.equal(r_only, r_n4)
    del r_only
    _verify_repeated_runs("D512_BF16_Large_RoutedOnly", _run_routed, r_n4, None, iters=10)
    del r_n4
    gc.collect()
    torch.npu.empty_cache()

    t_n4 = _benchmark_op(_run_n4, flops=flops_3mod)
    t_n2 = _benchmark_op(_run_n2, flops=flops_3mod)
    t_n1 = _benchmark_op(_run_n1, flops=flops_nomod)
    t_routed = _benchmark_op(_run_routed, flops=routed_flops)
    print(
        f"\n[Large BF16 D512 S={s_len} H={heads} E={num_experts} M_sh={m_sh} G={num_aic}]\n"
        f"  N=4 (3-group) : med={t_n4['median_ms']:.3f} ms (min={t_n4['min_ms']:.3f} ms, {t_n4['tflops']:.1f} T, "
        f"+{t_n4['extra_hbm_mib']:.1f} MiB) | "
        f"r(cos={m_r_n4['cos']:.7f}, rel_l2={m_r_n4['rel_l2']:.2e}), "
        f"s(cos={m_s_n4['cos']:.7f}, rel_l2={m_s_n4['rel_l2']:.2e})\n"
        f"  N=2 (1-group) : med={t_n2['median_ms']:.3f} ms (min={t_n2['min_ms']:.3f} ms, {t_n2['tflops']:.1f} T, "
        f"+{t_n2['extra_hbm_mib']:.1f} MiB) | "
        f"s(cos={m_s_n2['cos']:.7f}, rel_l2={m_s_n2['rel_l2']:.2e})\n"
        f"  N=1 (shared)  : med={t_n1['median_ms']:.3f} ms (min={t_n1['min_ms']:.3f} ms, {t_n1['tflops']:.1f} T, "
        f"+{t_n1['extra_hbm_mib']:.1f} MiB)\n"
        f"  Routed-only   : med={t_routed['median_ms']:.3f} ms (min={t_routed['min_ms']:.3f} ms, "
        f"{t_routed['tflops']:.1f} T, +{t_routed['extra_hbm_mib']:.1f} MiB)",
        flush=True,
    )


def test_bf16_d512_2mi_boundary_npu():
    """Verify single-launch S=2Mi (2,097,152) sorted_output int64 offset accuracy (> 17.1B elems >> INT32_MAX)."""
    device = torch.device("npu")
    gc.collect()
    torch.npu.empty_cache()

    s_len, heads, num_experts = 2_097_152, 2, 256
    m_sh = 262_144
    group_sizes = (258_144, 3_500, 500)
    total_e = heads * num_experts

    torch.manual_seed(941)
    wg = (torch.randn((total_e, D512_HEAD, D512_EXPERT), device=device) * 0.04).to(torch.bfloat16)
    wu = (torch.randn((total_e, D512_HEAD, D512_EXPERT), device=device) * 0.04).to(torch.bfloat16)
    wd = (torch.randn((total_e, D512_EXPERT, D512_HEAD), device=device) * 0.04).to(torch.bfloat16)
    wsh1 = (torch.randn((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), device=device) * 0.03).to(torch.bfloat16)
    wsh2 = (torch.randn((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), device=device) * 0.03).to(torch.bfloat16)

    base_s = 1024
    x = (
        (torch.randn((base_s, heads, D512_HEAD), device=device) * 0.2)
        .to(torch.bfloat16)
        .repeat(s_len // base_s, 1, 1)
        .contiguous()
    )
    idx_base = torch.randint(0, num_experts, (heads, base_s, D512_TOP_K), dtype=torch.int32, device=device)
    idx = idx_base.repeat(1, s_len // base_s, 1).contiguous()
    # Pin the final 64 tokens across high experts [248..255] so Head 1 tail hits max sorted_output offset (> 17.17e9).
    idx[:, -64:, :] = torch.arange(num_experts - D512_TOP_K, num_experts, dtype=torch.int32, device=device).view(
        1, 1, D512_TOP_K
    )
    probs_base = torch.softmax(torch.randn((heads, base_s, D512_TOP_K), device=device), dim=-1)
    probs = probs_base.repeat(1, s_len // base_s, 1).contiguous()
    x_sh = (
        (torch.randn((base_s, D512_HIDDEN_SHARED), device=device) * 0.15)
        .to(torch.bfloat16)
        .repeat(m_sh // base_s, 1)
        .contiguous()
    )
    del idx_base, probs_base
    torch.npu.empty_cache()

    # Exact sorted_output element offset accounting (Align16 per expert).
    total_sorted_rows = 0
    for h in range(heads):
        cnts = torch.bincount(idx[h].reshape(-1).to(torch.int64), minlength=num_experts)
        total_sorted_rows += int((((cnts + 15) // 16) * 16).sum().item())
    max_sorted_elem_offset = (total_sorted_rows - 1) * D512_HEAD
    assert max_sorted_elem_offset > (1 << 31) - 1

    assert is_local_moe_ffn_bf16_supported(
        x,
        probs,
        idx,
        num_experts,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )

    out_r0, out_s0 = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        num_experts,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )
    torch.npu.synchronize()
    assert out_s0 is not None
    assert tuple(out_r0.shape) == (s_len, heads, D512_HEAD) and tuple(out_s0.shape) == (m_sh, D512_HIDDEN_SHARED)
    assert bool(torch.isfinite(out_r0).all().item()) and bool(torch.isfinite(out_s0).all().item())

    r_head = out_r0[:512].clone()
    r_tail = out_r0[-512:].clone()
    s_tail = out_s0[-512:].clone()
    del out_r0, out_s0
    gc.collect()
    torch.npu.empty_cache()

    out_r1, out_s1 = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        num_experts,
        wg,
        wu,
        wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
    )
    torch.npu.synchronize()
    assert out_s1 is not None
    assert torch.equal(out_r1[:512], r_head)
    assert torch.equal(out_r1[-512:], r_tail)
    assert torch.equal(out_s1[-512:], s_tail)
    del out_r1, out_s1

    ref_r_tail = torch_routed_moe_ffn_bf16_ref(x[-512:], probs[:, -512:], idx[:, -512:], num_experts, wg, wu, wd)
    m_r = _assert_close("BF16_2Mi_routed_tail", r_tail, ref_r_tail, rel_l2_tol=4e-3)
    ref_s_tail = torch_dense_moe_ffn_bf16_ref(x_sh[-500:], wsh1, wsh2, (0, 0, 500), interleaved=False)
    m_s = _assert_close("BF16_2Mi_shared_tail", s_tail[-500:], ref_s_tail, rel_l2_tol=5e-3)
    print(
        f"\n[BF16 D512 2Mi Boundary] S={s_len} H={heads} E={num_experts} "
        f"total_sorted_rows={total_sorted_rows} max_sorted_elem_offset={max_sorted_elem_offset:,} "
        f"({max_sorted_elem_offset / 2147483647.0:.2f}x INT32_MAX) | "
        f"r_tail(cos={m_r['cos']:.7f}, rel_l2={m_r['rel_l2']:.2e}, max_abs={m_r['max_abs']:.2e}), "
        f"s_tail(cos={m_s['cos']:.7f}, rel_l2={m_s['rel_l2']:.2e}, max_abs={m_s['max_abs']:.2e})",
        flush=True,
    )

    del x, idx, probs, x_sh, wg, wu, wd, wsh1, wsh2, r_head, r_tail, s_tail, ref_r_tail, ref_s_tail
    gc.collect()
    torch.npu.empty_cache()


def test_bf16_d512_routing_bounds_and_dtype_validation_npu():
    """Verify [0, E_per_h) in-kernel bounds guards (out-of-range ignored, E_per_h-1 exact) and routing dtype parity."""
    device = torch.device("npu")
    max_groups = _device_groups(device)
    num_experts = 8
    x, probs, _, wg, wu, wd, _, _, _ = _make_d512_inputs(
        device,
        s_len=1,
        heads=1,
        num_experts=num_experts,
        shared_group_sizes=None,
        with_shared=False,
        x_2d=True,
        seed=961,
    )

    # 1) Valid upper boundary E_per_h - 1 (int32 & int64) matches reference bit-identically
    idx_ok_i32 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device)
    idx_ok_i64 = idx_ok_i32.to(torch.int64)
    assert is_local_moe_ffn_bf16_supported(x, probs, idx_ok_i32, num_experts, wg, wu, wd)
    assert is_local_moe_ffn_bf16_supported(x, probs.to(torch.bfloat16), idx_ok_i64, num_experts, wg, wu, wd)
    out_i32, out_s = local_moe_ffn_bf16(x, probs, idx_ok_i32, num_experts, wg, wu, wd)
    out_i64, _ = local_moe_ffn_bf16(x, probs, idx_ok_i64, num_experts, wg, wu, wd)
    torch.npu.synchronize()
    assert out_s is None and torch.equal(out_i32, out_i64)
    ref_ok = torch_routed_moe_ffn_bf16_ref(
        x.unsqueeze(1).cpu(),
        probs.unsqueeze(0).cpu(),
        idx_ok_i32.unsqueeze(0).cpu(),
        num_experts,
        wg.cpu(),
        wu.cpu(),
        wd.cpu(),
    ).squeeze(1)
    _assert_close("BF16_D512_IdxBound_Eminus1", out_i32, ref_ok, rel_l2_tol=4e-3)

    # 2) Out-of-range indices (-1 and E_per_h) safely ignored in-kernel without host-syncing aminmax (zero contribution)
    probs_zero_slot7 = probs.clone()
    probs_zero_slot7[:, 7] = 0.0
    ref_masked = torch_routed_moe_ffn_bf16_ref(
        x.unsqueeze(1).cpu(),
        probs_zero_slot7.unsqueeze(0).cpu(),
        idx_ok_i32.unsqueeze(0).cpu(),
        num_experts,
        wg.cpu(),
        wu.cpu(),
        wd.cpu(),
    ).squeeze(1)
    probs_dirty_slot7 = probs.clone()
    probs_dirty_slot7[:, 7] = float("nan")
    for tag, bad_idx_vals in (("neg1", [0, 1, 2, 3, 4, 5, 6, -1]), ("oob_E", [0, 1, 2, 3, 4, 5, 6, num_experts])):
        bad_idx = torch.tensor([bad_idx_vals], dtype=torch.int32, device=device)
        out_wrap, out_wrap_s = local_moe_ffn_bf16(x, probs_dirty_slot7, bad_idx, num_experts, wg, wu, wd)
        out_direct, _ = torch.ops.mindiesd.local_moe_ffn_bf16(
            x, probs_dirty_slot7, bad_idx, num_experts, wg, wu, wd, None, None, None, None, max_groups
        )
        torch.npu.synchronize()
        assert out_wrap_s is None and torch.equal(out_wrap, out_direct)
        _assert_close(f"BF16_D512_OobSafe_{tag}", out_wrap, ref_masked, rel_l2_tol=4e-3)

    for all_bad_vals in ([-1] * D512_TOP_K, [num_experts] * D512_TOP_K):
        all_bad_idx = torch.tensor([all_bad_vals], dtype=torch.int32, device=device)
        out_zero, _ = local_moe_ffn_bf16(x, probs_dirty_slot7, all_bad_idx, num_experts, wg, wu, wd)
        torch.npu.synchronize()
        assert torch.isfinite(out_zero).all() and torch.count_nonzero(out_zero).item() == 0

    # 3) Float/bool indices and integer probs rejected by BOTH is_*_supported and wrapper before op call
    bad_idx_f32 = torch.tensor([[0.0, 1.9, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], dtype=torch.float32, device=device)
    bad_idx_bool = torch.ones((1, D512_TOP_K), dtype=torch.bool, device=device)
    bad_probs_i32 = torch.ones((1, D512_TOP_K), dtype=torch.int32, device=device)
    for bad_p, bad_i, pat in (
        (probs, bad_idx_f32, "non-bool integer"),
        (probs, bad_idx_bool, "non-bool integer"),
        (bad_probs_i32, idx_ok_i32, "floating-point"),
    ):
        assert not is_local_moe_ffn_bf16_supported(x, bad_p, bad_i, num_experts, wg, wu, wd)
        with pytest.raises(ParametersInvalid, match=pat):
            local_moe_ffn_bf16(x, bad_p, bad_i, num_experts, wg, wu, wd)

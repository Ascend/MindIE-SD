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

"""Ascend 950 (A5) silicon verification suite for internal BF16 ``local_moe_ffn_bf16``."""

from __future__ import annotations

import gc
import math
import statistics

import pytest
import torch

from mindiesd.layers.mhmoe import is_local_moe_ffn_bf16_supported, local_moe_ffn_bf16
from mindiesd.layers.mhmoe.mhmoe_common import probe_device_num_groups
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice, get_npu_device
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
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


def _coordinate(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    result = []
    for size in reversed(shape):
        flat_index, index = divmod(flat_index, size)
        result.append(index)
    return tuple(reversed(result))


def _assert_close(
    label: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    rel_l2_tol: float = 5e-3,
    large: bool = False,
    cos_min: float = 0.99999,
    norm_ratio_range: tuple[float, float] = (0.99, 1.01),
    atol: float = 2**-7,
    rtol: float = 2**-7,
    required_matched_ratio: float = 0.99,
    absolute_floor: float = 0.1,
) -> dict[str, float]:
    assert got.shape == ref.shape, f"[{label}] shape mismatch: got {tuple(got.shape)} vs ref {tuple(ref.shape)}"
    assert got.dtype == ref.dtype, f"[{label}] dtype mismatch: got {got.dtype} vs ref {ref.dtype}"
    assert got.is_contiguous(), f"[{label}] output must be contiguous, got stride={got.stride()}"

    if large:
        a = got.detach().to(dtype=torch.float32).reshape(-1)
        g = ref.detach().to(device=got.device, dtype=torch.float32).reshape(-1)
    else:
        a = got.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        g = ref.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    assert bool((torch.isfinite(a).all() & torch.isfinite(g).all()).item()), f"[{label}] nonfinite value detected!"
    if a.numel() == 0:
        return {
            "rel_l2": 0.0,
            "cos": 1.0,
            "max_abs": 0.0,
            "matched_ratio": 1.0,
            "norm_ratio": 1.0,
            "limit": float(absolute_floor),
            "ulp": 0.0,
        }

    diff = (a - g).abs()
    info = torch.finfo(got.dtype)
    eps_exp = int(round(math.log2(info.eps)))
    if large:
        abs_ref_f32 = g.abs().to(torch.float32).clamp(min=info.tiny)
        exp_i32 = torch.bitwise_right_shift(abs_ref_f32.view(torch.int32), 23) - 127
        biased_32ulp = exp_i32 + (eps_exp + 5 + 127)
        ulp32_tensor = torch.where(
            biased_32ulp > 0,
            torch.bitwise_left_shift(biased_32ulp.clamp(min=1, max=254), 23).view(torch.float32),
            torch.zeros_like(abs_ref_f32),
        )
        limit_tensor = ulp32_tensor.clamp(min=float(absolute_floor))
    else:
        _, exp_frexp = torch.frexp(g.abs().clamp(min=info.tiny))
        ulp_tensor = torch.ldexp(torch.full_like(g, info.eps), exp_frexp - 1)
        limit_tensor = torch.clamp(32.0 * ulp_tensor, min=float(absolute_floor))

    exceeded = diff > limit_tensor
    exceeded_count = int(exceeded.sum().item())
    max_abs = float(diff.max().item())
    if exceeded_count > 0:
        excess_ratio = torch.where(
            exceeded,
            diff / limit_tensor.clamp(min=float(info.tiny)),
            torch.full_like(diff, -1.0),
        )
        worst = int(excess_ratio.argmax().item())
    else:
        worst = int(diff.argmax().item())

    worst_err = float(diff[worst].item())
    got_worst = float(a[worst].item())
    ref_worst = float(g[worst].item())
    value = abs(ref_worst)
    exponent = math.floor(math.log2(value)) if value >= info.tiny else math.log2(info.tiny)
    ulp = math.ldexp(info.eps, int(exponent))
    limit = max(absolute_floor, 32 * ulp)

    matched_ratio = float((diff <= atol + rtol * g.abs()).to(torch.float32).mean().item())
    a_norm = float(torch.linalg.vector_norm(a).item())
    g_norm = float(torch.linalg.vector_norm(g).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = diff_norm / (g_norm + 1e-12)
    norm_ratio = a_norm / g_norm if g_norm > 0.0 else (1.0 if a_norm == 0.0 else math.inf)
    denom = a_norm * g_norm
    cos = float(torch.dot(a, g).item()) / denom if denom > 0.0 else (1.0 if diff_norm == 0.0 else 0.0)

    coord = _coordinate(worst, tuple(got.shape))
    detail = (
        f"[{label}] worst_coord={coord} actual={got_worst:.9g} golden={ref_worst:.9g} "
        f"worst_err={worst_err:.6g} limit={limit:.6g} ulp={ulp:.6g} "
        f"max_abs={max_abs:.6g} exceeded_count={exceeded_count} "
        f"matched_ratio={matched_ratio:.6f} norm_ratio={norm_ratio:.6f} "
        f"cos={cos:.7f} rel_l2={rel_l2:.3e}"
    )
    assert matched_ratio >= required_matched_ratio, (
        f"{detail}; matched_ratio={matched_ratio:.6f} < {required_matched_ratio}"
    )
    assert exceeded_count == 0, f"{detail}; worst_err={worst_err:.6g} > limit={limit:.6g}"
    assert norm_ratio_range[0] <= norm_ratio <= norm_ratio_range[1], (
        f"{detail}; norm_ratio={norm_ratio:.6f} outside {list(norm_ratio_range)}"
    )
    assert cos > cos_min, f"{detail}; cos={cos:.7f} <= {cos_min}"
    assert rel_l2 < rel_l2_tol, f"{detail}; rel_l2={rel_l2:.3e} >= {rel_l2_tol}"
    return {
        "rel_l2": float(rel_l2),
        "cos": float(cos),
        "max_abs": float(max_abs),
        "matched_ratio": float(matched_ratio),
        "norm_ratio": float(norm_ratio),
        "limit": float(limit),
        "ulp": float(ulp),
    }


def _describe_mismatch(actual: torch.Tensor, expected: torch.Tensor) -> str:
    a = actual.detach().to(torch.float32).reshape(-1)
    b = expected.detach().to(torch.float32).reshape(-1)
    diff = (a - b).abs()
    neq = a != b
    count = int(neq.sum().item())
    worst = int(diff.argmax().item())
    coord = _coordinate(worst, tuple(actual.shape))
    return (
        f"mismatch_count={count}, worst_coord={coord}, "
        f"actual={float(a[worst].item()):.9g}, expected={float(b[worst].item()):.9g}, "
        f"max_abs={float(diff[worst].item()):.6g}"
    )


def _verify_repeated_runs(
    scenario: str,
    fn,
    expected_routed: torch.Tensor,
    expected_shared: torch.Tensor | None,
    *,
    iters: int = 10,
) -> None:
    for round_idx in range(iters):
        r_out, s_out = fn()
        torch.npu.synchronize()
        if not torch.equal(r_out, expected_routed):
            detail = _describe_mismatch(r_out, expected_routed)
            raise AssertionError(f"[{scenario}] round {round_idx}/{iters} routed mismatch: {detail}")
        if expected_shared is not None:
            if s_out is None:
                raise AssertionError(f"[{scenario}] round {round_idx}/{iters} shared output unexpectedly None")
            if not torch.equal(s_out, expected_shared):
                detail = _describe_mismatch(s_out, expected_shared)
                raise AssertionError(f"[{scenario}] round {round_idx}/{iters} shared mismatch: {detail}")
        del r_out, s_out


def _make_inputs(
    device: torch.device,
    *,
    s_len: int,
    heads: int,
    num_experts: int,
    shared_group_sizes: tuple[int, ...] | None,
    m_sh: int | None = None,
    routed_4d: bool = False,
    x_2d: bool = False,
    skew_experts: list[int] | None = None,
    seed: int = 101,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_e = heads * num_experts

    if x_2d:
        assert heads == 1
        x = (torch.randn((s_len, D_HEAD), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (s_len, 6), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (s_len, 6), generator=gen, dtype=torch.int32).to(device)
            probs = torch.softmax(torch.randn((s_len, 6), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((0, 6), dtype=torch.int32, device=device)
            probs = torch.zeros((0, 6), dtype=torch.float32, device=device)
    else:
        x = (torch.randn((s_len, heads, D_HEAD), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (heads, s_len, 6), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (heads, s_len, 6), generator=gen, dtype=torch.int32).to(device)
            probs = torch.softmax(torch.randn((heads, s_len, 6), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((heads, 0, 6), dtype=torch.int32, device=device)
            probs = torch.zeros((heads, 0, 6), dtype=torch.float32, device=device)

    wg_shape = (heads, num_experts, D_HEAD, D_EXPERT) if routed_4d else (total_e, D_HEAD, D_EXPERT)
    wd_shape = (heads, num_experts, D_EXPERT, D_HEAD) if routed_4d else (total_e, D_EXPERT, D_HEAD)
    w_gate = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)
    w_up = (torch.randn(wg_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)
    w_down = (torch.randn(wd_shape, generator=gen) * 0.04).to(torch.bfloat16).to(device)

    resolved_m_sh = sum(shared_group_sizes) if shared_group_sizes is not None else int(m_sh or 0)
    n_shared = 1 if shared_group_sizes is None else 1 + len(shared_group_sizes)
    x_sh = (torch.randn((resolved_m_sh, D_HIDDEN_SHARED), generator=gen) * 0.15).to(torch.bfloat16).to(device)
    w_shared_fc1 = (
        (torch.randn((n_shared, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), generator=gen) * 0.03)
        .to(torch.bfloat16)
        .to(device)
    )
    w_shared_fc2 = (
        (torch.randn((n_shared, D_HIDDEN_SHARED, D_INTER_SHARED), generator=gen) * 0.03).to(torch.bfloat16).to(device)
    )

    return x, probs, idx, w_gate, w_up, w_down, x_sh, w_shared_fc1, w_shared_fc2


def test_assert_close_rejects_single_element_perturbation():
    ref = torch.ones((513, 3, D_HEAD), dtype=torch.bfloat16)
    got = ref.clone()
    got[0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="max_abs="):
        _assert_close("SinglePoint_513_3_256", got, ref, rel_l2_tol=4e-3)

    # Per-element ULP threshold: tied max_abs=0.125 at ref=16 vs ref=0 in both permutations (CPU + NPU large=True)
    for target_dev, large_flag in ((torch.device("cpu"), False), (torch.device("npu"), True)):
        ref_ulp = torch.full((1, 512), 16.0, dtype=torch.bfloat16, device=target_dev)
        ref_ulp[0, 1] = 0.0
        got_ulp = ref_ulp.clone()
        got_ulp[0, 0] = 16.125
        got_ulp[0, 1] = 0.125
        ref_swap = ref_ulp.clone()
        ref_swap[0, 0], ref_swap[0, 1] = ref_ulp[0, 1].clone(), ref_ulp[0, 0].clone()
        got_swap = got_ulp.clone()
        got_swap[0, 0], got_swap[0, 1] = got_ulp[0, 1].clone(), got_ulp[0, 0].clone()
        got_valid = ref_ulp.clone()
        got_valid[0, 0] = 16.125
        with pytest.raises(AssertionError, match=r"worst_coord=\(0, 1\).*limit=0\.1"):
            _assert_close("ULP_Perm1", got_ulp, ref_ulp, large=large_flag)
        with pytest.raises(AssertionError, match=r"worst_coord=\(0, 0\).*limit=0\.1"):
            _assert_close("ULP_Perm2", got_swap, ref_swap, large=large_flag)
        ok_m = _assert_close("ULP_ValidOnly", got_valid, ref_ulp, large=large_flag)
        assert ok_m["max_abs"] == pytest.approx(0.125) and ok_m["limit"] == pytest.approx(4.0)


def test_dispatch_and_direct_op_npu():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=101
    )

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
    s_ref = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes)
    assert s_fused is not None and s_ref is not None
    _assert_close("Core_4096_3mod_routed", r_fused, r_ref, rel_l2_tol=4e-3)
    _assert_close("Core_4096_3mod_shared", s_fused, s_ref, rel_l2_tol=5e-3)

    # Direct torch.ops.mindiesd.local_moe_ffn_bf16 call with unified shared/modality weights
    r_op, s_op = torch.ops.mindiesd.local_moe_ffn_bf16(
        x,
        probs,
        idx,
        64,
        wg,
        wu,
        wd,
        x_sh,
        wsh1,
        wsh2,
        list(group_sizes),
        _device_groups(device),
    )
    torch.npu.synchronize()
    assert torch.equal(r_op, r_fused) and torch.equal(s_op, s_fused)


@pytest.mark.parametrize(
    ("name", "s_len", "heads", "num_experts", "group_sizes", "m_sh", "routed_4d", "x_2d", "skew"),
    [
        ("Edge_S1_H1_E1_M1_N2", 1, 1, 1, (1,), None, False, True, None),
        ("Edge_H1_skew_2D_4D_N4", 16, 1, 32, (13, 64, 1), None, True, True, [0, 1]),
        ("Edge_H2_1mod_N2", 257, 2, 64, (37,), None, False, False, None),
        ("Edge_H2_2mod_N3", 257, 2, 64, (37, 29), None, True, False, None),
        ("Edge_H3_3mod_N4", 513, 3, 64, (65, 127, 99), None, False, False, None),
        ("Edge_H6_shared_only_N1", 128, 6, 32, None, 256, False, False, None),
    ],
)
def test_edge_shapes_bf16(name, s_len, heads, num_experts, group_sizes, m_sh, routed_4d, x_2d, skew):
    device = torch.device("npu")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device,
        s_len=s_len,
        heads=heads,
        num_experts=num_experts,
        shared_group_sizes=group_sizes,
        m_sh=m_sh,
        routed_4d=routed_4d,
        x_2d=x_2d,
        skew_experts=skew,
        seed=202,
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
    assert out_r.shape == x.shape and out_s is not None
    ref_r = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), num_experts, wg.cpu(), wu.cpu(), wd.cpu())
    ref_s = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes)
    _assert_close(f"{name}_routed", out_r, ref_r, rel_l2_tol=4e-3)
    _assert_close(f"{name}_shared", out_s, ref_s, rel_l2_tol=5e-3)


def test_group_invariance_and_strict_guards():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=303
    )
    max_groups = _device_groups(x.device)

    assert is_local_moe_ffn_bf16_supported(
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

    # Explicit smaller num_aic within hardware limit matches CPU reference
    if max_groups > 1:
        alt_aic = max(1, max_groups // 2)
        assert is_local_moe_ffn_bf16_supported(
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
        ref_r_cpu = torch_routed_moe_ffn_bf16_ref(x.cpu(), probs.cpu(), idx.cpu(), 64, wg.cpu(), wu.cpu(), wd.cpu())
        ref_s_cpu = torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1.cpu(), wsh2.cpu(), group_sizes)
        _assert_close(f"AltAic_{alt_aic}_routed", r_alt, ref_r_cpu, rel_l2_tol=4e-3)
        _assert_close(f"AltAic_{alt_aic}_shared", s_alt, ref_s_cpu, rel_l2_tol=5e-3)

    # Adjacent num_aic boundary (max_groups vs max_groups + 1): query=False and fail-fast ParametersInvalid
    assert is_local_moe_ffn_bf16_supported(
        x[:16],
        probs[:, :16],
        idx[:, :16],
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh[:16],
        w_shared_fc1=wsh1[:1],
        w_shared_fc2=wsh2[:1],
        num_aic=max_groups,
    )
    assert not is_local_moe_ffn_bf16_supported(
        x[:16],
        probs[:, :16],
        idx[:, :16],
        64,
        wg,
        wu,
        wd,
        x_shared=x_sh[:16],
        w_shared_fc1=wsh1[:1],
        w_shared_fc2=wsh2[:1],
        num_aic=max_groups + 1,
    )
    with pytest.raises(ParametersInvalid, match=rf"device limit={max_groups}"):
        local_moe_ffn_bf16(
            x[:16],
            probs[:, :16],
            idx[:, :16],
            64,
            wg,
            wu,
            wd,
            x_shared=x_sh[:16],
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
            num_aic=max_groups + 1,
        )

    # N=1 (shared-only) produces bit-identical out_routed
    r_nm, s_nm = local_moe_ffn_bf16(
        x, probs, idx, 64, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1]
    )
    torch.npu.synchronize()
    assert torch.equal(r_nm, r_base) and s_nm is not None
    _assert_close("Group_N1_shared", s_nm, torch_dense_moe_ffn_bf16_ref(x_sh.cpu(), wsh1[:1].cpu(), wsh2[:1].cpu()))

    # Pure routed (x_shared=None): unsupported and strict C++ plugin guard
    assert not is_local_moe_ffn_bf16_supported(x[:16], probs[:, :16], idx[:, :16], 64, wg, wu, wd)
    with pytest.raises(RuntimeError, match="requires non-empty x_shared"):
        local_moe_ffn_bf16(x[:16], probs[:, :16], idx[:, :16], 64, wg, wu, wd)

    # Strict C++ plugin guard when M_sh == 0
    x_sh_empty = torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    assert not is_local_moe_ffn_bf16_supported(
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
    with pytest.raises(RuntimeError, match="M_sh > 0"):
        local_moe_ffn_bf16(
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

    # S=0 strict C++ plugin guard
    x_s0 = torch.empty((0, 3, D_HEAD), dtype=torch.bfloat16, device=device)
    p_s0 = torch.empty((3, 0, 6), dtype=torch.float32, device=device)
    i_s0 = torch.empty((3, 0, 6), dtype=torch.int32, device=device)
    assert not is_local_moe_ffn_bf16_supported(
        x_s0, p_s0, i_s0, 64, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1]
    )
    with pytest.raises(RuntimeError, match="S > 0"):
        local_moe_ffn_bf16(
            x_s0, p_s0, i_s0, 64, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1]
        )

    # M_max > 20 strict C++ plugin guard
    num_aic = _device_groups(x.device)
    m_sh_overflow = (num_aic * 20 + 1) * 128
    x_bigsh = torch.empty((m_sh_overflow, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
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
    )
    with pytest.raises(RuntimeError, match="M_max=21"):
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
        )
    del x_bigsh


def test_dual_stream_concurrent_bf16():
    device = torch.device("npu")
    max_groups = _device_groups(device)
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_inputs(
        device, s_len=2048, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=601
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_inputs(
        device,
        s_len=2048,
        heads=3,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        seed=602,
    )

    # Serial baselines at full device group count G = max_groups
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

    # Two concurrent streams each requesting full G = max_groups (2 * G > physical cores)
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


def test_determinism_100x_bf16():
    device = torch.device("npu")
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_inputs(
        device, s_len=2048, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=501
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_inputs(
        device,
        s_len=2048,
        heads=3,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        seed=502,
    )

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


def _benchmark_op(fn, *, flops: float, warmup: int = 3, iters: int = 10) -> dict[str, float]:
    torch.npu.synchronize()
    for _ in range(warmup):
        out = fn()
        del out
    torch.npu.synchronize()
    gc.collect()
    torch.npu.empty_cache()

    base_alloc = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    out = fn()
    torch.npu.synchronize()
    peak_alloc = torch.npu.max_memory_allocated()
    del out
    torch.npu.synchronize()

    times = []
    ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    for _ in range(iters):
        ev0.record()
        out = fn()
        ev1.record()
        torch.npu.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
        del out

    med = statistics.median(times)
    return {
        "median_ms": med,
        "min_ms": min(times),
        "tflops": flops / (med * 1e-3) / 1e12,
        "extra_hbm_mib": (peak_alloc - base_alloc) / (1024.0 * 1024.0),
    }


def test_production_magi2_shapes_and_timing_bf16():
    device = torch.device("npu")
    s_len, heads, num_experts = 121010, 3, 256
    m_sh = 30253
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=s_len, heads=heads, num_experts=num_experts, shared_group_sizes=(m_sh, 0, 0), seed=777
    )
    num_aic = _device_groups(x.device)
    ref_r = torch_routed_moe_ffn_bf16_ref(x, probs, idx, num_experts, wg, wu, wd)
    torch.npu.synchronize()

    routed_flops = 6.0 * (heads * s_len * 6) * D_HEAD * D_EXPERT
    shared_flops_1 = 6.0 * m_sh * D_HIDDEN_SHARED * D_INTER_SHARED

    # 1) N=2 (1 shared + 1 modality: (30253,))
    def _run_1m():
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

    def _run_3m():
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
            shared_group_sizes=(28000, 1800, 453),
        )

    def _run_nm():
        return local_moe_ffn_bf16(
            x, probs, idx, num_experts, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1]
        )

    r_1m, s_1m = _run_1m()
    torch.npu.synchronize()
    assert s_1m is not None
    m_r_1m = _assert_close("Prod_1mod_routed", r_1m, ref_r, rel_l2_tol=4e-3, large=True)
    ref_s_1m = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:2], wsh2[:2], (m_sh,))
    m_s_1m = _assert_close("Prod_1mod_shared", s_1m, ref_s_1m, rel_l2_tol=5e-3, large=True)
    r_1m_base = r_1m.clone()
    s_1m_base = s_1m.clone()
    del r_1m, s_1m, ref_s_1m
    _verify_repeated_runs("Prod_BF16_N2_1mod", _run_1m, r_1m_base, s_1m_base, iters=10)

    # 2) N=4 (1 shared + 3 modalities: (28000, 1800, 453))
    r_3m, s_3m = _run_3m()
    torch.npu.synchronize()
    assert torch.equal(r_3m, r_1m_base) and s_3m is not None
    ref_s_3m = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (28000, 1800, 453))
    m_s_3m = _assert_close("Prod_3mod_shared", s_3m, ref_s_3m, rel_l2_tol=5e-3, large=True)
    del r_3m, ref_s_3m
    _verify_repeated_runs("Prod_BF16_N4_3mod", _run_3m, r_1m_base, s_3m, iters=10)
    del s_3m

    # 3) N=1 (shared-only)
    r_nm, s_nm = _run_nm()
    torch.npu.synchronize()
    assert torch.equal(r_nm, r_1m_base) and s_nm is not None
    ref_s_nm = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1])
    m_s_nm = _assert_close("Prod_N1_shared", s_nm, ref_s_nm, rel_l2_tol=5e-3, large=True)
    del r_nm, ref_s_nm, ref_r
    _verify_repeated_runs("Prod_BF16_N1_sh", _run_nm, r_1m_base, s_nm, iters=10)
    del s_nm

    # 4) DLO contiguous slab zero-copy views
    align_elems = 128
    tensors = [("wg", wg), ("wu", wu), ("wd", wd), ("wsh1", wsh1[:2]), ("wsh2", wsh2[:2])]
    offsets = []
    cur = 0
    for _, t in tensors:
        offsets.append(cur)
        cur = ((cur + t.numel() + align_elems - 1) // align_elems) * align_elems
    slab = torch.empty((cur,), dtype=torch.bfloat16, device=device)
    views = {}
    for (k, t), off in zip(tensors, offsets):
        v = slab[off : off + t.numel()].view(t.shape)
        v.copy_(t)
        views[k] = v
    r_dlo, s_dlo = local_moe_ffn_bf16(
        x,
        probs,
        idx,
        num_experts,
        views["wg"],
        views["wu"],
        views["wd"],
        x_shared=x_sh,
        w_shared_fc1=views["wsh1"],
        w_shared_fc2=views["wsh2"],
        shared_group_sizes=(m_sh,),
    )
    torch.npu.synchronize()
    assert s_dlo is not None and torch.equal(r_dlo, r_1m_base) and torch.equal(s_dlo, s_1m_base)
    del slab, views, r_dlo, s_dlo, r_1m_base, s_1m_base
    gc.collect()
    torch.npu.empty_cache()

    # 5) Pure timing + peak extra HBM across N=2 / N=4 / N=1
    t_1m = _benchmark_op(_run_1m, flops=routed_flops + 2.0 * shared_flops_1)
    t_3m = _benchmark_op(_run_3m, flops=routed_flops + 2.0 * shared_flops_1)
    t_nm = _benchmark_op(_run_nm, flops=routed_flops + shared_flops_1)

    print(
        f"\n[Prod BF16 S={s_len} H={heads} E={num_experts} M_sh={m_sh} G={num_aic}]\n"
        f"  N=2 (1mod) : med={t_1m['median_ms']:.3f} ms (min={t_1m['min_ms']:.3f} ms, {t_1m['tflops']:.1f} T, "
        f"+{t_1m['extra_hbm_mib']:.1f} MiB) | "
        f"r(rel_l2={m_r_1m['rel_l2']:.3e}, max={m_r_1m['max_abs']:.3e}, cos={m_r_1m['cos']:.7f}), "
        f"s(rel_l2={m_s_1m['rel_l2']:.3e}, max={m_s_1m['max_abs']:.3e}, cos={m_s_1m['cos']:.7f})\n"
        f"  N=4 (3mod) : med={t_3m['median_ms']:.3f} ms (min={t_3m['min_ms']:.3f} ms, {t_3m['tflops']:.1f} T, "
        f"+{t_3m['extra_hbm_mib']:.1f} MiB) | "
        f"s(rel_l2={m_s_3m['rel_l2']:.3e}, max={m_s_3m['max_abs']:.3e}, cos={m_s_3m['cos']:.7f})\n"
        f"  N=1 (sh)   : med={t_nm['median_ms']:.3f} ms (min={t_nm['min_ms']:.3f} ms, {t_nm['tflops']:.1f} T, "
        f"+{t_nm['extra_hbm_mib']:.1f} MiB) | "
        f"s(rel_l2={m_s_nm['rel_l2']:.3e}, max={m_s_nm['max_abs']:.3e}, cos={m_s_nm['cos']:.7f})",
        flush=True,
    )

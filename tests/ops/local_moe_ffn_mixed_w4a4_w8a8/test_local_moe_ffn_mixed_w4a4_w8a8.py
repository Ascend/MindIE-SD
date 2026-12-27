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

"""Ascend 950 (A5) silicon verification suite for internal mixed-quant ``local_moe_ffn_mixed_w4a4_w8a8``."""

from __future__ import annotations

import gc

import pytest
import torch

from mindiesd.layers.mhmoe import is_local_moe_ffn_mixed_w4a4_w8a8_supported, local_moe_ffn_mixed_w4a4_w8a8
from mindiesd.layers.mhmoe.mhmoe_common import probe_device_num_groups
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice, get_npu_device
from tests.ops.local_moe_ffn_mixed_w4a4_w8a8.local_moe_ffn_mixed_w4a4_w8a8_test_common import (
    _assert_close,
    _benchmark_op,
    _bf16_dense_ref,
    _bf16_routed_ref,
    _error_metrics,
    _make_inputs,
    _verify_repeated_runs,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    quantize_local_moe_ffn_mixed_w4a4_w8a8_weights,
    routed_weight_args,
    shared_weight_args,
    torch_dense_moe_ffn_w8a8_ref,
    torch_routed_moe_ffn_w4a4_ref,
    weights_nbytes,
    weights_to_device,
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


def test_assert_close_rejects_single_element_perturbation():
    ref = torch.ones((513, 3, D_HEAD), dtype=torch.bfloat16)
    got = ref.clone()
    got[0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="max_abs="):
        _assert_close("SinglePoint_513_3_256", got, ref)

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
            _assert_close("Mixed_ULP_Perm1", got_ulp, ref_ulp, large=large_flag)
        with pytest.raises(AssertionError, match=r"worst_coord=\(0, 0\).*limit=0\.1"):
            _assert_close("Mixed_ULP_Perm2", got_swap, ref_swap, large=large_flag)
        ok_m = _assert_close("Mixed_ULP_ValidOnly", got_valid, ref_ulp, large=large_flag)
        assert ok_m["max_abs"] == pytest.approx(0.125) and ok_m["limit"] == pytest.approx(4.0)


def test_mixed_w4a4_w8a8_dispatch_raw_and_quant_modes_npu():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=101
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    # 1) Wrapper (direct raw tensors) vs direct torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8
    mx_r, mx_s = local_moe_ffn_mixed_w4a4_w8a8(
        x,
        probs,
        idx,
        64,
        *routed_weight_args(qw),
        x_shared=x_sh,
        w_shared_fc1=qw["w_shared_fc1"],
        w_shared_fc1_scale=qw["w_shared_fc1_scale"],
        w_shared_fc2=qw["w_shared_fc2"],
        w_shared_fc2_scale=qw["w_shared_fc2_scale"],
        shared_group_sizes=group_sizes,
    )
    op_r, op_s = torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8(
        x,
        probs,
        idx,
        64,
        *routed_weight_args(qw),
        x_sh,
        *shared_weight_args(qw),
        list(group_sizes),
        _device_groups(device),
    )
    torch.npu.synchronize()
    assert mx_s is not None
    assert torch.equal(op_r, mx_r) and torch.equal(op_s, mx_s)

    # 2) Direct torch.ops call in pure-routed mode (x_shared=None) matches routed output bit-for-bit
    op_routed_r, op_routed_s = torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8(
        x,
        probs,
        idx,
        64,
        *routed_weight_args(qw),
        None,
        None,
        None,
        None,
        None,
        None,
        _device_groups(device),
    )
    torch.npu.synchronize()
    assert torch.equal(op_routed_r, mx_r) and tuple(op_routed_s.shape) == (0, D_HIDDEN_SHARED)

    # 3) Precision check across clip725 / mse / ocp using CPU-computed staged references
    x_cpu, probs_cpu, idx_cpu, x_sh_cpu = x.cpu(), probs.cpu(), idx.cpu(), x_sh.cpu()
    bf_ref_r = _bf16_routed_ref(x_cpu, probs_cpu, idx_cpu, 64, wg.cpu(), wu.cpu(), wd.cpu())
    bf_ref_s = _bf16_dense_ref(x_sh_cpu, wsh1.cpu(), wsh2.cpu(), group_sizes)
    for routed_mode in ("clip725", "mse", "ocp"):
        qwm = (
            qw
            if routed_mode == "clip725"
            else quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode=routed_mode)
        )
        out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, 64, x_shared=x_sh, shared_group_sizes=group_sizes, **qwm
        )
        torch.npu.synchronize()
        assert out_s is not None
        qwm_cpu = weights_to_device(qwm, "cpu")
        ref_r_f16 = torch_routed_moe_ffn_w4a4_ref(x_cpu, probs_cpu, idx_cpu, 64, *routed_weight_args(qwm_cpu))
        ref_r_f32 = torch_routed_moe_ffn_w4a4_ref(
            x_cpu, probs_cpu, idx_cpu, 64, *routed_weight_args(qwm_cpu), swiglu_dtype="f32"
        )
        ref_s = torch_dense_moe_ffn_w8a8_ref(x_sh_cpu, *shared_weight_args(qwm_cpu), group_sizes)
        _assert_close(f"MixedW4a4W8a8_{routed_mode}_routed", out_r, ref_r_f16)
        _assert_close(f"MixedW4a4W8a8_{routed_mode}_shared", out_s, ref_s)

        m_f16_bf16 = _error_metrics(out_r, bf_ref_r)
        m_f32_bf16 = _error_metrics(ref_r_f32, bf_ref_r)
        delta_cos = abs(m_f16_bf16["cos"] - m_f32_bf16["cos"])
        m_f16_f32 = _error_metrics(out_r, ref_r_f32)
        assert delta_cos <= 5e-4, f"[{routed_mode}] FP16 vs FP32 SwiGLU7 delta_cos={delta_cos:.2e} > 5e-4"
        assert m_f16_f32["cos"] > 0.999, f"[{routed_mode}] FP16 vs FP32 SwiGLU7 cos={m_f16_f32['cos']:.6f}"
        assert _error_metrics(out_s, bf_ref_s)["cos"] > 0.997


@pytest.mark.parametrize(
    ("name", "s_len", "heads", "num_experts", "group_sizes", "m_sh", "with_shared", "routed_4d", "x_2d", "skew"),
    [
        ("Edge_S1_H1_E1_M1_N2", 1, 1, 1, (1,), None, True, False, True, None),
        ("Edge_H1_skew_2D_4D_N4", 16, 1, 32, (13, 64, 1), None, True, True, True, [0, 1]),
        ("Edge_H2_1mod_N2", 257, 2, 64, (37,), None, True, False, False, None),
        ("Edge_H2_2mod_N3", 257, 2, 64, (37, 29), None, True, True, False, None),
        ("Edge_H3_3mod_N4", 513, 3, 64, (65, 127, 99), None, True, False, False, None),
        ("Edge_H6_shared_only_N1", 128, 6, 32, None, 256, True, False, False, None),
        ("Edge_H3_routed_only_None", 128, 3, 32, None, None, False, True, False, None),
    ],
)
def test_edge_shapes_mixed_w4a4_w8a8(
    name, s_len, heads, num_experts, group_sizes, m_sh, with_shared, routed_4d, x_2d, skew
):
    device = torch.device("npu")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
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
        seed=202,
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")
    out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
    )
    torch.npu.synchronize()
    assert out_r.shape == x.shape
    qw_cpu = weights_to_device(qw, "cpu")
    ref_r = torch_routed_moe_ffn_w4a4_ref(x.cpu(), probs.cpu(), idx.cpu(), num_experts, *routed_weight_args(qw_cpu))
    _assert_close(f"{name}_routed", out_r, ref_r)
    if with_shared:
        assert out_s is not None and x_sh is not None
        ref_s = torch_dense_moe_ffn_w8a8_ref(x_sh.cpu(), *shared_weight_args(qw_cpu), group_sizes)
        _assert_close(f"{name}_shared", out_s, ref_s)
    else:
        assert out_s is None


def test_mixed_w4a4_w8a8_fp16_odd_rows_and_extreme_neg_gate():
    """Stage F1/F4 boundary: odd rows (129 -> 128+1, 9) and extreme negative gate (g < -6.25)."""
    device = torch.device("npu")
    ex, ep, _, ewg, ewu, ewd, exsh, ew1, ew2 = _make_inputs(
        device, s_len=23, heads=1, num_experts=2, shared_group_sizes=None, m_sh=1, seed=404
    )
    ex = (ex.float() * 40.0).to(torch.bfloat16)
    eidx = torch.ones((1, 23, 6), dtype=torch.int32)
    eidx[:, :21, :] = 0
    eidx[:, 21, :3] = 0
    eidx = eidx.to(device)
    eqw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(ewg, ewu, ewd, ew1, ew2, routed_mode="clip725")
    er, _ = local_moe_ffn_mixed_w4a4_w8a8(ex, ep, eidx, 2, x_shared=exsh, **eqw)
    torch.npu.synchronize()
    eqw_cpu = weights_to_device(eqw, "cpu")
    ex_cpu, ep_cpu, eidx_cpu = ex.cpu(), ep.cpu(), eidx.cpu()
    eref_f16 = torch_routed_moe_ffn_w4a4_ref(ex_cpu, ep_cpu, eidx_cpu, 2, *routed_weight_args(eqw_cpu))
    eref_f32 = torch_routed_moe_ffn_w4a4_ref(
        ex_cpu, ep_cpu, eidx_cpu, 2, *routed_weight_args(eqw_cpu), swiglu_dtype="f32"
    )
    _assert_close("Edge_F1_odd129_9_neg_gate", er, eref_f16)
    m_f32 = _error_metrics(er, eref_f32)
    assert not m_f32["has_nan_or_inf"] and m_f32["cos"] > 0.999


def test_group_invariance_msh0_routed_only_and_guards():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=3, num_experts=64, shared_group_sizes=group_sizes, seed=303
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")
    qw_routed = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, routed_mode="clip725")
    max_groups = _device_groups(x.device)

    mx_r0, mx_s0 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, 64, x_shared=x_sh, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
    )
    torch.npu.synchronize()
    assert mx_s0 is not None

    # Explicit smaller num_aic within hardware limit matches CPU reference
    if max_groups > 1:
        alt_aic = max(1, max_groups // 2)
        mr_alt, ms_alt = local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, 64, x_shared=x_sh, shared_group_sizes=group_sizes, num_aic=alt_aic, **qw
        )
        torch.npu.synchronize()
        assert ms_alt is not None
        qw_cpu = weights_to_device(qw, "cpu")
        ref_r_cpu = torch_routed_moe_ffn_w4a4_ref(x.cpu(), probs.cpu(), idx.cpu(), 64, *routed_weight_args(qw_cpu))
        ref_s_cpu = torch_dense_moe_ffn_w8a8_ref(x_sh.cpu(), *shared_weight_args(qw_cpu), group_sizes)
        _assert_close(f"AltAic_{alt_aic}_routed", mr_alt, ref_r_cpu)
        _assert_close(f"AltAic_{alt_aic}_shared", ms_alt, ref_s_cpu)

    # Adjacent num_aic boundary (max_groups vs max_groups + 1): query=False and fail-fast ParametersInvalid
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups, **qw_routed
    )
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups + 1, **qw_routed
    )
    with pytest.raises(ParametersInvalid, match=rf"device limit={max_groups}"):
        local_moe_ffn_mixed_w4a4_w8a8(x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups + 1, **qw_routed)

    # M_sh == 0 succeeds natively with bit-identical routed output
    x_sh_empty = torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x, probs, idx, 64, x_shared=x_sh_empty, shared_group_sizes=(0, 0, 0), **qw
    )
    mr_m0, ms_m0 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, 64, x_shared=x_sh_empty, shared_group_sizes=(0, 0, 0), **qw
    )
    torch.npu.synchronize()
    assert ms_m0 is not None and tuple(ms_m0.shape) == (0, D_HIDDEN_SHARED) and torch.equal(mr_m0, mx_r0)

    # Pure routed (x_shared=None) succeeds natively on Ascend 950 with bit-identical routed output and None shared
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 64, **qw_routed)
    mr_only, ms_none = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 64, **qw_routed)
    torch.npu.synchronize()
    assert ms_none is None and torch.equal(mr_only, mx_r0)

    # Short-sequence peak extra HBM check (sh_ws / bucket_e / bucket_row removed -> saves ~35 MiB on S=1 N=2).
    # Actual allocations at S=1, H=1, E=1, M=1, G=28: sh_h_ws+sh_scale_ws (~9.02 MiB for N=2, ~4.51 MiB for N=1)
    # + user workspace (~5.12 MiB) + CANN LibApi sys workspace (~22.0 MiB) = ~36.2 MiB (vs ~71.2 MiB with sh_ws).
    sx, sp, si, swg, swu, swd, sxsh, sw1, sw2 = _make_inputs(
        device, s_len=1, heads=1, num_experts=1, shared_group_sizes=(1,), x_2d=True, seed=309
    )
    sqw_n2 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(swg, swu, swd, sw1, sw2, routed_mode="clip725")
    sqw_n1 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(swg, swu, swd, sw1[:1], sw2[:1], routed_mode="clip725")

    def _measure_peak_extra_mib(cur_x, cur_p, cur_i, cur_w, cur_xsh, cur_gs) -> float:
        torch.npu.synchronize()
        gc.collect()
        torch.npu.empty_cache()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        out = local_moe_ffn_mixed_w4a4_w8a8(
            cur_x, cur_p, cur_i, 1, x_shared=cur_xsh, shared_group_sizes=cur_gs, **cur_w
        )
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated()
        del out
        torch.npu.synchronize()
        return (peak - base) / (1024.0 * 1024.0)

    short_n2_mib = _measure_peak_extra_mib(sx, sp, si, sqw_n2, sxsh, (1,))
    short_n1_mib = _measure_peak_extra_mib(sx, sp, si, sqw_n1, sxsh, None)
    delta_mib = short_n2_mib - short_n1_mib
    expected_delta_mib = (max_groups * 5 * 128 * (256 + 8)) / (1024.0 * 1024.0)
    print(
        f"\n[Short S=1 H=1 E=1 M=1 G={max_groups}] peak extra HBM: "
        f"N=2 +{short_n2_mib:.2f} MiB, N=1 +{short_n1_mib:.2f} MiB, "
        f"delta=+{delta_mib:.2f} MiB (expected ~{expected_delta_mib:.2f} MiB)",
        flush=True,
    )
    assert short_n2_mib < 45.0, f"Expected <45 MiB after removing sh_ws/buckets, got {short_n2_mib:.2f} MiB"
    assert delta_mib < expected_delta_mib + 2.0, (
        f"Expected N=2 vs N=1 delta < {expected_delta_mib + 2.0:.2f} MiB (no sh_ws), got {delta_mib:.2f} MiB"
    )
    del sqw_n2, sqw_n1, sx, sp, si, swg, swu, swd, sxsh, sw1, sw2

    # S=0 strict C++ plugin guard & M_max > 20 strict C++ plugin guard
    x_s0 = torch.empty((0, 3, D_HEAD), dtype=torch.bfloat16, device=device)
    p_s0 = torch.empty((3, 0, 6), dtype=torch.float32, device=device)
    i_s0 = torch.empty((3, 0, 6), dtype=torch.int32, device=device)
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x_s0, p_s0, i_s0, 64, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
    )
    with pytest.raises(RuntimeError, match="S > 0"):
        local_moe_ffn_mixed_w4a4_w8a8(x_s0, p_s0, i_s0, 64, x_shared=x_sh, shared_group_sizes=group_sizes, **qw)

    m_sh_overflow = (max_groups * 20 + 1) * 128
    x_bigsh = torch.empty((m_sh_overflow, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    qw_n1 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1[:1], wsh2[:1], routed_mode="clip725")
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, x_shared=x_bigsh, **qw_n1
    )
    with pytest.raises(RuntimeError, match="M_max=21"):
        local_moe_ffn_mixed_w4a4_w8a8(x[:16], probs[:, :16], idx[:, :16], 64, x_shared=x_bigsh, **qw_n1)
    del x_bigsh


def test_dual_stream_concurrent_mixed_w4a4_w8a8():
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
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    r0_serial, s0_serial = local_moe_ffn_mixed_w4a4_w8a8(
        x0, p0, idx0, 64, x_shared=x_sh0, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
    )
    r1_serial, s1_serial = local_moe_ffn_mixed_w4a4_w8a8(
        x1, p1, idx1, 64, x_shared=x_sh1, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
    )
    torch.npu.synchronize()
    assert s0_serial is not None and s1_serial is not None

    stream0 = torch.npu.Stream(device=device)
    stream1 = torch.npu.Stream(device=device)
    for round_idx in range(10):
        with torch.npu.stream(stream0):
            r0_cur, s0_cur = local_moe_ffn_mixed_w4a4_w8a8(
                x0, p0, idx0, 64, x_shared=x_sh0, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
            )
        with torch.npu.stream(stream1):
            r1_cur, s1_cur = local_moe_ffn_mixed_w4a4_w8a8(
                x1, p1, idx1, 64, x_shared=x_sh1, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
            )
        stream0.synchronize()
        stream1.synchronize()
        assert s0_cur is not None and s1_cur is not None
        assert torch.equal(r0_cur, r0_serial), f"DualStream stream0 round {round_idx} routed mismatch"
        assert torch.equal(s0_cur, s0_serial), f"DualStream stream0 round {round_idx} shared mismatch"
        assert torch.equal(r1_cur, r1_serial), f"DualStream stream1 round {round_idx} routed mismatch"
        assert torch.equal(s1_cur, s1_serial), f"DualStream stream1 round {round_idx} shared mismatch"


def test_determinism_100x_mixed_w4a4_w8a8():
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
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    refs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for it in range(100):
        slot = it % 2
        xi, pi, idxi, xshi = (x1, p1, idx1, x_sh1) if slot else (x0, p0, idx0, x_sh0)
        mr, ms = local_moe_ffn_mixed_w4a4_w8a8(xi, pi, idxi, 64, x_shared=xshi, shared_group_sizes=group_sizes, **qw)
        torch.npu.synchronize()
        assert ms is not None
        if it < 2:
            refs.append((mr.clone(), ms.clone()))
        else:
            assert torch.equal(mr, refs[slot][0]) and torch.equal(ms, refs[slot][1])


def test_production_magi2_shapes_and_timing_mixed_w4a4_w8a8():
    device = torch.device("npu")
    s_len, heads, num_experts = 121010, 3, 256
    m_sh = 30253
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=s_len, heads=heads, num_experts=num_experts, shared_group_sizes=(m_sh, 0, 0), seed=777
    )
    num_aic = _device_groups(x.device)
    bf16_bytes = sum(t.numel() * t.element_size() for t in (wg, wu, wd, wsh1, wsh2))
    qw_n4 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")
    qw_n2 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1[:2], wsh2[:2], routed_mode="clip725")
    qw_n1 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1[:1], wsh2[:1], routed_mode="clip725")
    qw_routed = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, routed_mode="clip725")
    qw_n4_bytes = weights_nbytes(qw_n4)
    red_pct = (1.0 - qw_n4_bytes / bf16_bytes) * 100.0
    assert red_pct > 71.0

    routed_flops = 6.0 * (heads * s_len * 6) * D_HEAD * D_EXPERT
    shared_flops_1 = 6.0 * m_sh * D_HIDDEN_SHARED * D_INTER_SHARED
    flops_3mod = routed_flops + 2.0 * shared_flops_1
    flops_nomod = routed_flops + shared_flops_1

    def _run_n4():
        return local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=(28000, 1800, 453), **qw_n4
        )

    def _run_n2():
        return local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=(m_sh,), **qw_n2
        )

    def _run_n1():
        return local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, num_experts, x_shared=x_sh, **qw_n1)

    def _run_routed():
        return local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, num_experts, **qw_routed)

    # Accuracy + repeated stress checks (outside timing window) for N=4 / N=2 / N=1 / Routed-only
    bf_ref_r = _bf16_routed_ref(x, probs, idx, num_experts, wg, wu, wd)
    bf_ref_s = _bf16_dense_ref(x_sh, wsh1, wsh2, (28000, 1800, 453))
    mx_ref_r = torch_routed_moe_ffn_w4a4_ref(x, probs, idx, num_experts, *routed_weight_args(qw_n4))
    mx_ref_s = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n4), (28000, 1800, 453))

    mx_r, mx_s = _run_n4()
    torch.npu.synchronize()
    assert mx_s is not None
    m_mx_r = _assert_close("Prod_MixedW4a4W8a8_N4_r", mx_r, mx_ref_r, large=True)
    m_mx_s = _assert_close("Prod_MixedW4a4W8a8_N4_s", mx_s, mx_ref_s, large=True)
    m_mx_vs_bf_r = _error_metrics(mx_r, bf_ref_r)
    m_mx_vs_bf_s = _error_metrics(mx_s, bf_ref_s)
    assert m_mx_vs_bf_r["cos"] > 0.97 and m_mx_vs_bf_s["cos"] > 0.997
    del bf_ref_r, bf_ref_s, mx_ref_r, mx_ref_s
    _verify_repeated_runs("Prod_MixedW4a4W8a8_N4", _run_n4, mx_r, mx_s, iters=10)
    del mx_s

    mx_r_n2, mx_s_n2 = _run_n2()
    torch.npu.synchronize()
    assert mx_s_n2 is not None and torch.equal(mx_r_n2, mx_r)
    mx_ref_s_n2 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n2), (m_sh,))
    m_mx_s_n2 = _assert_close("Prod_MixedW4a4W8a8_N2_s", mx_s_n2, mx_ref_s_n2, large=True)
    del mx_r_n2, mx_ref_s_n2
    _verify_repeated_runs("Prod_MixedW4a4W8a8_N2", _run_n2, mx_r, mx_s_n2, iters=10)
    del mx_s_n2

    mx_r_n1, mx_s_n1 = _run_n1()
    torch.npu.synchronize()
    assert mx_s_n1 is not None and torch.equal(mx_r_n1, mx_r)
    mx_ref_s_n1 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n1))
    _assert_close("Prod_MixedW4a4W8a8_N1_s", mx_s_n1, mx_ref_s_n1, large=True)
    del mx_r_n1, mx_ref_s_n1
    _verify_repeated_runs("Prod_MixedW4a4W8a8_N1", _run_n1, mx_r, mx_s_n1, iters=10)
    del mx_s_n1

    mx_r_only, mx_s_none = _run_routed()
    torch.npu.synchronize()
    assert mx_s_none is None and torch.equal(mx_r_only, mx_r)
    del mx_r_only
    _verify_repeated_runs("Prod_MixedW4a4W8a8_RoutedOnly", _run_routed, mx_r, None, iters=10)
    del mx_r
    gc.collect()
    torch.npu.empty_cache()

    # Pure timing across N=4 (3mod) / N=2 (1mod) / N=1 (shared-only) / routed-only (x_shared=None)
    t_n4 = _benchmark_op(_run_n4, flops=flops_3mod)
    t_n2 = _benchmark_op(_run_n2, flops=flops_3mod)
    t_n1 = _benchmark_op(_run_n1, flops=flops_nomod)
    t_routed = _benchmark_op(_run_routed, flops=routed_flops)
    print(
        f"\n[Prod MixedW4a4W8a8 S={s_len} H={heads} E={num_experts} M_sh={m_sh} G={num_aic}] "
        f"Weights BF16={bf16_bytes / (1024**2):.1f} MiB -> MixedW4a4W8a8={qw_n4_bytes / (1024**2):.1f} MiB "
        f"(-{red_pct:.1f}%)\n"
        f"  N=4 (3mod)  : med={t_n4['median_ms']:.3f} ms (min={t_n4['min_ms']:.3f} ms, {t_n4['tflops']:.1f} T, "
        f"+{t_n4['extra_hbm_mib']:.1f} MiB) | "
        f"vs_exact: r(cos={m_mx_r['cos']:.7f}, rel_l2={m_mx_r['rel_l2']:.2e}), "
        f"s(cos={m_mx_s['cos']:.7f}, rel_l2={m_mx_s['rel_l2']:.2e}) | "
        f"vs_bf16: r(cos={m_mx_vs_bf_r['cos']:.6f}, rel_l2={m_mx_vs_bf_r['rel_l2']:.4f}), "
        f"s(cos={m_mx_vs_bf_s['cos']:.6f}, rel_l2={m_mx_vs_bf_s['rel_l2']:.4f})\n"
        f"  N=2 (1mod)  : med={t_n2['median_ms']:.3f} ms (min={t_n2['min_ms']:.3f} ms, {t_n2['tflops']:.1f} T, "
        f"+{t_n2['extra_hbm_mib']:.1f} MiB) | "
        f"vs_exact: s(cos={m_mx_s_n2['cos']:.7f}, rel_l2={m_mx_s_n2['rel_l2']:.2e})\n"
        f"  N=1 (sh)    : med={t_n1['median_ms']:.3f} ms (min={t_n1['min_ms']:.3f} ms, {t_n1['tflops']:.1f} T, "
        f"+{t_n1['extra_hbm_mib']:.1f} MiB)\n"
        f"  Routed-only : med={t_routed['median_ms']:.3f} ms (min={t_routed['min_ms']:.3f} ms, "
        f"{t_routed['tflops']:.1f} T, +{t_routed['extra_hbm_mib']:.1f} MiB)",
        flush=True,
    )

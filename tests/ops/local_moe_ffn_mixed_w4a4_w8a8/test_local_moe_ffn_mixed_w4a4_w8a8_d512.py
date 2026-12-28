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

"""Ascend 950 (A5) silicon verification suite for ``local_moe_ffn_mixed_w4a4_w8a8`` (d512 profile)."""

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
from tests.UT.layers.mhmoe.mhmoe_cpu_common import routed_only_weights, slice_shared_weights
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    D512_TOP_K,
    quantize_local_moe_ffn_mixed_w4a4_w8a8_weights,
    quantize_mxfp4_tensor,
    quantize_mxfp8_tensor,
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


def test_d512_dispatch_raw_and_quant_modes_npu():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=2, num_experts=64, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=111
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    # 1) Wrapper vs direct torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8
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

    # 2) Direct torch.ops pure-routed mode (x_shared=None) matches routed output bit-for-bit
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
    assert torch.equal(op_routed_r, mx_r) and tuple(op_routed_s.shape) == (0, D512_HIDDEN_SHARED)

    # 3) Precision check across clip725 / mse / ocp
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
        _assert_close(f"D512_{routed_mode}_routed", out_r, ref_r_f16)
        _assert_close(f"D512_{routed_mode}_shared", out_s, ref_s)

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
        d_head=D512_HEAD,
        seed=212,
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


def test_d512_fp16_odd_rows_and_extreme_neg_gate():
    """Boundary check: odd routed expert rows (129 -> 128+1, 7) and extreme negative gate (g < -6.25)."""
    device = torch.device("npu")
    ex, ep, _, ewg, ewu, ewd, exsh, ew1, ew2 = _make_inputs(
        device, s_len=17, heads=1, num_experts=2, shared_group_sizes=None, m_sh=1, d_head=D512_HEAD, seed=414
    )
    ex = (ex.float() * 40.0).to(torch.bfloat16)
    eidx = torch.ones((1, 17, D512_TOP_K), dtype=torch.int32)
    eidx[:, :16, :] = 0
    eidx[:, 16, :1] = 0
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
    _assert_close("D512_Edge_odd129_7_neg_gate", er, eref_f16)
    m_f32 = _error_metrics(er, eref_f32)
    assert not m_f32["has_nan_or_inf"] and m_f32["cos"] > 0.999


def test_d512_group_invariance_msh0_routed_only_and_guards():
    device = torch.device("npu")
    group_sizes = (1500, 800, 300)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device, s_len=4096, heads=2, num_experts=64, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=313
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")
    qw_routed = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, routed_mode="clip725")
    max_groups = _device_groups(x.device)

    mx_r0, mx_s0 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, 64, x_shared=x_sh, shared_group_sizes=group_sizes, num_aic=max_groups, **qw
    )
    torch.npu.synchronize()
    assert mx_s0 is not None
    qw_cpu = weights_to_device(qw, "cpu")
    ref_r_cpu = torch_routed_moe_ffn_w4a4_ref(x.cpu(), probs.cpu(), idx.cpu(), 64, *routed_weight_args(qw_cpu))
    ref_s_cpu = torch_dense_moe_ffn_w8a8_ref(x_sh.cpu(), *shared_weight_args(qw_cpu), group_sizes)
    _assert_close(f"D512_FullAic_{max_groups}_routed", mx_r0, ref_r_cpu)
    _assert_close(f"D512_FullAic_{max_groups}_shared", mx_s0, ref_s_cpu)

    if max_groups > 1:
        alt_aic = max(1, max_groups // 2)
        mr_alt, ms_alt = local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, 64, x_shared=x_sh, shared_group_sizes=group_sizes, num_aic=alt_aic, **qw
        )
        torch.npu.synchronize()
        assert ms_alt is not None
        _assert_close(f"D512_AltAic_{alt_aic}_routed", mr_alt, ref_r_cpu)
        _assert_close(f"D512_AltAic_{alt_aic}_shared", ms_alt, ref_s_cpu)

    # num_aic boundary check
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups, **qw_routed
    )
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups + 1, **qw_routed
    )
    with pytest.raises(ParametersInvalid, match=rf"device limit={max_groups}"):
        local_moe_ffn_mixed_w4a4_w8a8(x[:16], probs[:, :16], idx[:, :16], 64, num_aic=max_groups + 1, **qw_routed)

    # M_sh == 0 succeeds natively with bit-identical routed output
    x_sh_empty = torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x, probs, idx, 64, x_shared=x_sh_empty, shared_group_sizes=(0, 0, 0), **qw
    )
    mr_m0, ms_m0 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, 64, x_shared=x_sh_empty, shared_group_sizes=(0, 0, 0), **qw
    )
    torch.npu.synchronize()
    assert ms_m0 is not None and tuple(ms_m0.shape) == (0, D512_HIDDEN_SHARED) and torch.equal(mr_m0, mx_r0)

    # Pure routed (x_shared=None) succeeds natively with bit-identical routed output
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 64, **qw_routed)
    mr_only, ms_none = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 64, **qw_routed)
    torch.npu.synchronize()
    assert ms_none is None and torch.equal(mr_only, mx_r0)

    # S=0 strict C++ plugin guard
    x_s0 = torch.empty((0, 2, D512_HEAD), dtype=torch.bfloat16, device=device)
    p_s0 = torch.empty((2, 0, D512_TOP_K), dtype=torch.float32, device=device)
    i_s0 = torch.empty((2, 0, D512_TOP_K), dtype=torch.int32, device=device)
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x_s0, p_s0, i_s0, 64, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
    )
    with pytest.raises(RuntimeError, match="S > 0"):
        local_moe_ffn_mixed_w4a4_w8a8(x_s0, p_s0, i_s0, 64, x_shared=x_sh, shared_group_sizes=group_sizes, **qw)

    # M_max > 96 strict C++ plugin guard (with G=1 so only 97*128 = 12,416 rows are allocated)
    x_bigsh = torch.empty((97 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16, device=device)
    qw_n1 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1[:1], wsh2[:1], routed_mode="clip725")
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, x_shared=x_bigsh, num_aic=1, **qw_n1
    )
    with pytest.raises(RuntimeError, match="M_max=97"):
        local_moe_ffn_mixed_w4a4_w8a8(x[:16], probs[:, :16], idx[:, :16], 64, x_shared=x_bigsh, num_aic=1, **qw_n1)
    del x_bigsh

    # Native op rejects extreme shared_group_sizes without signed int64 overflow
    huge_groups = [(1 << 63) - 1, (1 << 63) - 1, 3]
    x_sh_1 = x_sh[:1].contiguous()
    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x[:16], probs[:, :16], idx[:, :16], 64, x_shared=x_sh_1, shared_group_sizes=huge_groups, **qw
    )
    with pytest.raises(RuntimeError, match="sum to M_sh"):
        torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8(
            x[:16].contiguous(),
            probs[:, :16].contiguous(),
            idx[:, :16].contiguous(),
            64,
            *routed_weight_args(qw),
            x_sh_1,
            *shared_weight_args(qw),
            huge_groups,
            max_groups,
        )


def test_d512_dual_stream_concurrent():
    device = torch.device("npu")
    max_groups = _device_groups(device)
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_inputs(
        device, s_len=2048, heads=2, num_experts=64, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=611
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_inputs(
        device,
        s_len=2048,
        heads=2,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        d_head=D512_HEAD,
        seed=612,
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


def test_d512_determinism_100x():
    device = torch.device("npu")
    group_sizes = (1100, 500, 150)
    x0, p0, idx0, wg, wu, wd, x_sh0, wsh1, wsh2 = _make_inputs(
        device, s_len=2048, heads=2, num_experts=64, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=511
    )
    x1, p1, idx1, _, _, _, x_sh1, _, _ = _make_inputs(
        device,
        s_len=2048,
        heads=2,
        num_experts=64,
        shared_group_sizes=group_sizes,
        skew_experts=[0, 3, 7, 15, 35, 63],
        d_head=D512_HEAD,
        seed=512,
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


def test_d512_large_workload_accuracy_and_timing():
    device = torch.device("npu")
    s_len, heads, num_experts = 250_000, 2, 256
    m_sh = 31_250
    group_3 = (27_250, 3_500, 500)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_inputs(
        device,
        s_len=s_len,
        heads=heads,
        num_experts=num_experts,
        shared_group_sizes=(m_sh, 0, 0),
        d_head=D512_HEAD,
        seed=787,
    )
    num_aic = _device_groups(x.device)
    bf16_bytes = sum(t.numel() * t.element_size() for t in (wg, wu, wd, wsh1, wsh2))
    qw_n4 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")
    qw_n2 = slice_shared_weights(qw_n4, 2)
    qw_n1 = slice_shared_weights(qw_n4, 1)
    qw_routed = routed_only_weights(qw_n4)
    qw_n4_bytes = weights_nbytes(qw_n4)
    red_pct = (1.0 - qw_n4_bytes / bf16_bytes) * 100.0
    assert red_pct > 71.0

    routed_flops = 6.0 * (heads * s_len * D512_TOP_K) * D512_HEAD * D512_EXPERT
    shared_flops_1 = 6.0 * m_sh * D512_HIDDEN_SHARED * D512_INTER_SHARED
    flops_3mod = routed_flops + 2.0 * shared_flops_1
    flops_nomod = routed_flops + shared_flops_1

    def _run_n4():
        return local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=group_3, **qw_n4
        )

    def _run_n2():
        return local_moe_ffn_mixed_w4a4_w8a8(
            x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=(m_sh,), **qw_n2
        )

    def _run_n1():
        return local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, num_experts, x_shared=x_sh, **qw_n1)

    def _run_routed():
        return local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, num_experts, **qw_routed)

    bf_ref_r = _bf16_routed_ref(x, probs, idx, num_experts, wg, wu, wd)
    bf_ref_s = _bf16_dense_ref(x_sh, wsh1, wsh2, group_3)
    mx_ref_r = torch_routed_moe_ffn_w4a4_ref(x, probs, idx, num_experts, *routed_weight_args(qw_n4))
    mx_ref_s = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n4), group_3)
    del wg, wu, wd, wsh1, wsh2
    gc.collect()
    torch.npu.empty_cache()

    mx_r, mx_s = _run_n4()
    torch.npu.synchronize()
    assert mx_s is not None
    m_mx_r = _assert_close("D512_Large_N4_r", mx_r, mx_ref_r, large=True)
    m_mx_s = _assert_close("D512_Large_N4_s", mx_s, mx_ref_s, large=True)
    m_mx_vs_bf_r = _error_metrics(mx_r, bf_ref_r)
    m_mx_vs_bf_s = _error_metrics(mx_s, bf_ref_s)
    assert m_mx_vs_bf_r["cos"] > 0.97 and m_mx_vs_bf_s["cos"] > 0.997
    del bf_ref_r, bf_ref_s, mx_ref_r, mx_ref_s
    _verify_repeated_runs("D512_Large_N4", _run_n4, mx_r, mx_s, iters=10)
    del mx_s

    mx_r_n2, mx_s_n2 = _run_n2()
    torch.npu.synchronize()
    assert mx_s_n2 is not None and torch.equal(mx_r_n2, mx_r)
    mx_ref_s_n2 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n2), (m_sh,))
    m_mx_s_n2 = _assert_close("D512_Large_N2_s", mx_s_n2, mx_ref_s_n2, large=True)
    del mx_r_n2, mx_ref_s_n2
    _verify_repeated_runs("D512_Large_N2", _run_n2, mx_r, mx_s_n2, iters=10)
    del mx_s_n2

    mx_r_n1, mx_s_n1 = _run_n1()
    torch.npu.synchronize()
    assert mx_s_n1 is not None and torch.equal(mx_r_n1, mx_r)
    mx_ref_s_n1 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n1))
    _assert_close("D512_Large_N1_s", mx_s_n1, mx_ref_s_n1, large=True)
    del mx_r_n1, mx_ref_s_n1
    _verify_repeated_runs("D512_Large_N1", _run_n1, mx_r, mx_s_n1, iters=10)
    del mx_s_n1

    mx_r_only, mx_s_none = _run_routed()
    torch.npu.synchronize()
    assert mx_s_none is None and torch.equal(mx_r_only, mx_r)
    del mx_r_only
    _verify_repeated_runs("D512_Large_RoutedOnly", _run_routed, mx_r, None, iters=10)
    del mx_r
    gc.collect()
    torch.npu.empty_cache()

    t_n4 = _benchmark_op(_run_n4, flops=flops_3mod)
    t_n2 = _benchmark_op(_run_n2, flops=flops_3mod)
    t_n1 = _benchmark_op(_run_n1, flops=flops_nomod)
    t_routed = _benchmark_op(_run_routed, flops=routed_flops)
    print(
        f"\n[Large D512 S={s_len} H={heads} E={num_experts} M_sh={m_sh} G={num_aic}] "
        f"Weights BF16={bf16_bytes / (1024**2):.1f} MiB -> MixedW4a4W8a8={qw_n4_bytes / (1024**2):.1f} MiB "
        f"(-{red_pct:.1f}%)\n"
        f"  N=4 (3-group) : med={t_n4['median_ms']:.3f} ms (min={t_n4['min_ms']:.3f} ms, {t_n4['tflops']:.1f} T, "
        f"+{t_n4['extra_hbm_mib']:.1f} MiB) | "
        f"vs_exact: r(cos={m_mx_r['cos']:.7f}, rel_l2={m_mx_r['rel_l2']:.2e}), "
        f"s(cos={m_mx_s['cos']:.7f}, rel_l2={m_mx_s['rel_l2']:.2e}) | "
        f"vs_bf16: r(cos={m_mx_vs_bf_r['cos']:.6f}, rel_l2={m_mx_vs_bf_r['rel_l2']:.4f}), "
        f"s(cos={m_mx_vs_bf_s['cos']:.6f}, rel_l2={m_mx_vs_bf_s['rel_l2']:.4f})\n"
        f"  N=2 (1-group) : med={t_n2['median_ms']:.3f} ms (min={t_n2['min_ms']:.3f} ms, {t_n2['tflops']:.1f} T, "
        f"+{t_n2['extra_hbm_mib']:.1f} MiB) | "
        f"vs_exact: s(cos={m_mx_s_n2['cos']:.7f}, rel_l2={m_mx_s_n2['rel_l2']:.2e})\n"
        f"  N=1 (shared)  : med={t_n1['median_ms']:.3f} ms (min={t_n1['min_ms']:.3f} ms, {t_n1['tflops']:.1f} T, "
        f"+{t_n1['extra_hbm_mib']:.1f} MiB)\n"
        f"  Routed-only   : med={t_routed['median_ms']:.3f} ms (min={t_routed['min_ms']:.3f} ms, "
        f"{t_routed['tflops']:.1f} T, +{t_routed['extra_hbm_mib']:.1f} MiB)",
        flush=True,
    )


def test_mixed_d512_online_head0_unpermute_sync_npu():
    """Regression for online Head-0 unpermute FIX->S sync (tail cols 384:512) and h0_my_tiles==0 edge."""
    device = torch.device("npu")
    max_groups = _device_groups(device)

    # Case 1: S=256, H=2, E=8/head, G=2, uniform [0..7] -> head0_tiles=8, total_tiles=16, h0_my_tiles=4 per group.
    if max_groups >= 2:
        x, probs, _, wg, wu, wd, _, _, _ = _make_inputs(
            device,
            s_len=256,
            heads=2,
            num_experts=8,
            shared_group_sizes=None,
            with_shared=False,
            d_head=D512_HEAD,
            seed=911,
        )
        idx = torch.arange(D512_TOP_K, dtype=torch.int32, device=device).view(1, 1, D512_TOP_K).expand(2, 256, -1)
        idx = idx.contiguous()
        qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, routed_mode="clip725")
        qw_cpu = weights_to_device(qw, "cpu")
        ref_r = torch_routed_moe_ffn_w4a4_ref(x.cpu(), probs.cpu(), idx.cpu(), 8, *routed_weight_args(qw_cpu))
        first_out = None
        for r_i in range(20):
            out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 8, num_aic=2, **qw)
            torch.npu.synchronize()
            assert out_s is None
            _assert_close(f"Mixed_H0Sync_G2_round{r_i}_full", out_r, ref_r)
            _assert_close(
                f"Mixed_H0Sync_G2_round{r_i}_tail128",
                out_r[:, 0, 384:512].contiguous(),
                ref_r[:, 0, 384:512].contiguous(),
            )
            if first_out is None:
                first_out = out_r.clone()
            else:
                assert torch.equal(out_r, first_out), f"Mixed_H0Sync_G2 nondeterminism at round {r_i}"

    # Case 2: head0_tiles=1 < G=4, total_tiles=5 (total_tiles - head0_tiles == G) -> groups 1..3 have h0_my_tiles==0.
    if max_groups >= 4:
        x2, probs2, _, wg2, wu2, wd2, _, _, _ = _make_inputs(
            device,
            s_len=16,
            heads=2,
            num_experts=4,
            shared_group_sizes=None,
            with_shared=False,
            d_head=D512_HEAD,
            seed=912,
        )
        idx2 = torch.zeros((2, 16, D512_TOP_K), dtype=torch.int32, device=device)
        idx2[1] = torch.arange(D512_TOP_K, dtype=torch.int32, device=device).view(1, D512_TOP_K) % 4
        qw2 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg2, wu2, wd2, routed_mode="clip725")
        qw2_cpu = weights_to_device(qw2, "cpu")
        ref_r2 = torch_routed_moe_ffn_w4a4_ref(x2.cpu(), probs2.cpu(), idx2.cpu(), 4, *routed_weight_args(qw2_cpu))
        first_out2 = None
        for r_i in range(20):
            out_r2, out_s2 = local_moe_ffn_mixed_w4a4_w8a8(x2, probs2, idx2, 4, num_aic=4, **qw2)
            torch.npu.synchronize()
            assert out_s2 is None
            _assert_close(f"Mixed_H0ZeroTiles_G4_round{r_i}_full", out_r2, ref_r2)
            _assert_close(
                f"Mixed_H0ZeroTiles_G4_round{r_i}_tail128",
                out_r2[:, 0, 384:512].contiguous(),
                ref_r2[:, 0, 384:512].contiguous(),
            )
            if first_out2 is None:
                first_out2 = out_r2.clone()
            else:
                assert torch.equal(out_r2, first_out2), f"Mixed_H0ZeroTiles_G4 nondeterminism at round {r_i}"


def test_mixed_d512_2mi_boundary_npu():
    """Verify single-launch S=2Mi (2,097,152) sorted_output int64 offset accuracy (> 17.1B elems >> INT32_MAX)."""
    device = torch.device("npu")
    gc.collect()
    torch.npu.empty_cache()

    s_len, heads, num_experts = 2_097_152, 2, 256
    m_sh = 262_144
    group_sizes = (258_144, 3_500, 500)
    total_e = heads * num_experts

    torch.manual_seed(942)
    wg_q, wg_s = quantize_mxfp4_tensor(
        (torch.randn((total_e, D512_EXPERT, D512_HEAD), device=device) * 0.04).to(torch.bfloat16)
    )
    wu_q, wu_s = quantize_mxfp4_tensor(
        (torch.randn((total_e, D512_EXPERT, D512_HEAD), device=device) * 0.04).to(torch.bfloat16)
    )
    wd_q, wd_s = quantize_mxfp4_tensor(
        (torch.randn((total_e, D512_HEAD, D512_EXPERT), device=device) * 0.04).to(torch.bfloat16)
    )
    wsh1_q, wsh1_s = quantize_mxfp8_tensor(
        (torch.randn((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), device=device) * 0.03).to(torch.bfloat16)
    )
    wsh2_q, wsh2_s = quantize_mxfp8_tensor(
        (torch.randn((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), device=device) * 0.03).to(torch.bfloat16)
    )
    qw = {
        "w_gate": wg_q,
        "w_gate_scale": wg_s,
        "w_up": wu_q,
        "w_up_scale": wu_s,
        "w_down": wd_q,
        "w_down_scale": wd_s,
        "w_shared_fc1": wsh1_q,
        "w_shared_fc1_scale": wsh1_s,
        "w_shared_fc2": wsh2_q,
        "w_shared_fc2_scale": wsh2_s,
    }

    base_s = 1024
    x = (
        (torch.randn((base_s, heads, D512_HEAD), device=device) * 0.2)
        .to(torch.bfloat16)
        .repeat(s_len // base_s, 1, 1)
        .contiguous()
    )
    idx_base = torch.randint(0, num_experts, (heads, base_s, D512_TOP_K), dtype=torch.int32, device=device)
    idx = idx_base.repeat(1, s_len // base_s, 1).contiguous()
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

    total_sorted_rows = 0
    for h in range(heads):
        cnts = torch.bincount(idx[h].reshape(-1).to(torch.int64), minlength=num_experts)
        total_sorted_rows += int((((cnts + 15) // 16) * 16).sum().item())
    max_sorted_elem_offset = (total_sorted_rows - 1) * D512_HEAD
    assert max_sorted_elem_offset > (1 << 31) - 1

    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
    )

    out_r0, out_s0 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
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

    out_r1, out_s1 = local_moe_ffn_mixed_w4a4_w8a8(
        x, probs, idx, num_experts, x_shared=x_sh, shared_group_sizes=group_sizes, **qw
    )
    torch.npu.synchronize()
    assert out_s1 is not None
    assert torch.equal(out_r1[:512], r_head)
    assert torch.equal(out_r1[-512:], r_tail)
    assert torch.equal(out_s1[-512:], s_tail)
    del out_r1, out_s1

    ref_r_tail = torch_routed_moe_ffn_w4a4_ref(
        x[-512:], probs[:, -512:], idx[:, -512:], num_experts, *routed_weight_args(qw)
    )
    m_r = _assert_close("Mixed_2Mi_routed_tail", r_tail, ref_r_tail)
    ref_s_tail = torch_dense_moe_ffn_w8a8_ref(x_sh[-500:], *shared_weight_args(qw), (0, 0, 500))
    m_s = _assert_close("Mixed_2Mi_shared_tail", s_tail[-500:], ref_s_tail)
    print(
        f"\n[Mixed D512 2Mi Boundary] S={s_len} H={heads} E={num_experts} "
        f"total_sorted_rows={total_sorted_rows} max_sorted_elem_offset={max_sorted_elem_offset:,} "
        f"({max_sorted_elem_offset / 2147483647.0:.2f}x INT32_MAX) | "
        f"r_tail(cos={m_r['cos']:.7f}, rel_l2={m_r['rel_l2']:.2e}, max_abs={m_r['max_abs']:.2e}), "
        f"s_tail(cos={m_s['cos']:.7f}, rel_l2={m_s['rel_l2']:.2e}, max_abs={m_s['max_abs']:.2e})",
        flush=True,
    )

    del x, idx, probs, x_sh, qw, r_head, r_tail, s_tail, ref_r_tail, ref_s_tail
    gc.collect()
    torch.npu.empty_cache()


def test_mixed_d512_routing_bounds_and_dtype_validation_npu():
    """Verify [0, E_per_h) in-kernel bounds guards (out-of-range ignored, E_per_h-1 exact) and routing dtype parity."""
    device = torch.device("npu")
    max_groups = _device_groups(device)
    num_experts = 8
    x, probs, _, wg, wu, wd, _, _, _ = _make_inputs(
        device,
        s_len=1,
        heads=1,
        num_experts=num_experts,
        shared_group_sizes=None,
        with_shared=False,
        x_2d=True,
        d_head=D512_HEAD,
        seed=962,
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, routed_mode="clip725")
    qw_cpu = weights_to_device(qw, "cpu")

    # 1) Valid upper boundary E_per_h - 1 (int32 & int64) matches reference bit-identically
    idx_ok_i32 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=device)
    idx_ok_i64 = idx_ok_i32.to(torch.int64)
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx_ok_i32, num_experts, **qw)
    assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs.to(torch.bfloat16), idx_ok_i64, num_experts, **qw)
    out_i32, out_s = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx_ok_i32, num_experts, **qw)
    out_i64, _ = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx_ok_i64, num_experts, **qw)
    torch.npu.synchronize()
    assert out_s is None and torch.equal(out_i32, out_i64)
    ref_ok = torch_routed_moe_ffn_w4a4_ref(
        x.unsqueeze(1).cpu(),
        probs.unsqueeze(0).cpu(),
        idx_ok_i32.unsqueeze(0).cpu(),
        num_experts,
        *routed_weight_args(qw_cpu),
    ).squeeze(1)
    _assert_close("Mixed_D512_IdxBound_Eminus1", out_i32, ref_ok)

    # 2) Out-of-range indices (-1 and E_per_h) safely ignored in-kernel without host-syncing aminmax (zero contribution)
    probs_zero_slot7 = probs.clone()
    probs_zero_slot7[:, 7] = 0.0
    ref_masked = torch_routed_moe_ffn_w4a4_ref(
        x.unsqueeze(1).cpu(),
        probs_zero_slot7.unsqueeze(0).cpu(),
        idx_ok_i32.unsqueeze(0).cpu(),
        num_experts,
        *routed_weight_args(qw_cpu),
    ).squeeze(1)
    probs_dirty_slot7 = probs.clone()
    probs_dirty_slot7[:, 7] = float("nan")
    for tag, bad_idx_vals in (("neg1", [0, 1, 2, 3, 4, 5, 6, -1]), ("oob_E", [0, 1, 2, 3, 4, 5, 6, num_experts])):
        bad_idx = torch.tensor([bad_idx_vals], dtype=torch.int32, device=device)
        out_wrap, out_wrap_s = local_moe_ffn_mixed_w4a4_w8a8(x, probs_dirty_slot7, bad_idx, num_experts, **qw)
        out_direct, _ = torch.ops.mindiesd.local_moe_ffn_mixed_w4a4_w8a8(
            x,
            probs_dirty_slot7,
            bad_idx,
            num_experts,
            *routed_weight_args(qw),
            None,
            None,
            None,
            None,
            None,
            None,
            max_groups,
        )
        torch.npu.synchronize()
        assert out_wrap_s is None and torch.equal(out_wrap, out_direct)
        _assert_close(f"Mixed_D512_OobSafe_{tag}", out_wrap, ref_masked)

    for all_bad_vals in ([-1] * D512_TOP_K, [num_experts] * D512_TOP_K):
        all_bad_idx = torch.tensor([all_bad_vals], dtype=torch.int32, device=device)
        out_zero, _ = local_moe_ffn_mixed_w4a4_w8a8(x, probs_dirty_slot7, all_bad_idx, num_experts, **qw)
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
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, bad_p, bad_i, num_experts, **qw)
        with pytest.raises(ParametersInvalid, match=pat):
            local_moe_ffn_mixed_w4a4_w8a8(x, bad_p, bad_i, num_experts, **qw)

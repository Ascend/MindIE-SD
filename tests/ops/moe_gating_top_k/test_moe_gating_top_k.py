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

"""Ascend 950PR (A5) silicon operator verification suite for internal ``moe_gating_top_k``."""

from __future__ import annotations

import gc
import math
import statistics

import pytest
import torch

from mindiesd.layers.mhmoe import is_moe_gating_top_k_supported, moe_gating_top_k
from mindiesd.layers.mhmoe.mhmoe_common import probe_device_num_groups
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice, get_npu_device
from tests.UT.layers.mhmoe.mhmoe_cpu_common import (
    assert_router_close,
    compute_router_utilization,
    flat_index_to_coordinate,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROUTE_SCALE,
    split_gate_dual_bf16,
    torch_moe_gating_top_k_dual_bf16_ref,
    torch_moe_gating_top_k_ref,
)


def _require_device_num_groups(device: torch.device) -> int:
    groups = probe_device_num_groups(device)
    assert groups is not None and 1 <= groups <= 32, f"Failed to probe Ascend 950 groups: {groups}"
    return groups


def _has_a5_npu() -> bool:
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return False
    return get_npu_device() == NPUDevice.A5


pytestmark = pytest.mark.skipif(
    not _has_a5_npu(),
    reason="Requires Ascend 950 (NPUDevice.A5) device",
)


def _describe_mismatch(actual: torch.Tensor, expected: torch.Tensor) -> str:
    a = actual.detach().to(torch.float32).reshape(-1)
    b = expected.detach().to(torch.float32).reshape(-1)
    diff = (a - b).abs()
    count = int((a != b).sum().item())
    worst = int(diff.argmax().item())
    coord = flat_index_to_coordinate(worst, tuple(actual.shape))
    return (
        f"mismatch_count={count}, worst_coord={coord}, "
        f"actual={float(a[worst].item()):.9g}, expected={float(b[worst].item()):.9g}, "
        f"max_abs={float(diff[worst].item()):.6g}"
    )


def _verify_repeated_runs(
    scenario: str,
    fn,
    expected_probs: torch.Tensor,
    expected_indices: torch.Tensor,
    *,
    iters: int = 10,
) -> None:
    for round_idx in range(iters):
        p_out, i_out = fn()
        torch.npu.synchronize()
        if not torch.equal(i_out, expected_indices):
            detail = _describe_mismatch(i_out, expected_indices)
            raise AssertionError(f"[{scenario}] round {round_idx}/{iters} topk_indices mismatch: {detail}")
        if not torch.equal(p_out, expected_probs):
            detail = _describe_mismatch(p_out, expected_probs)
            raise AssertionError(f"[{scenario}] round {round_idx}/{iters} topk_probs mismatch: {detail}")
        del p_out, i_out


def _make_cpu_and_npu_case(
    device: torch.device,
    *,
    s_len: int,
    heads: int,
    d_head: int,
    num_experts: int,
    has_bias: bool = True,
    use_dual_bf16: bool = True,
    gate_3d: bool = False,
    bias_2d: bool = False,
    seed: int = 42,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_cpu = (torch.randn((s_len, heads, d_head), generator=gen) * 0.5).to(torch.bfloat16)
    gate_shape = (heads, num_experts, d_head) if gate_3d else (heads * num_experts, d_head)
    gate_cpu = torch.randn(gate_shape, generator=gen) * (1.0 / math.sqrt(d_head))
    if has_bias:
        bias_shape = (heads, num_experts) if bias_2d else (heads * num_experts,)
        bias_cpu = torch.randn(bias_shape, generator=gen) * 0.05
    else:
        bias_cpu = None

    gate_hi_cpu, gate_lo_cpu = split_gate_dual_bf16(gate_cpu, use_dual_bf16=use_dual_bf16)
    bias_f32_cpu = None if bias_cpu is None else bias_cpu.to(torch.float32).contiguous()
    x_npu = x_cpu.to(device)
    gate_hi_npu = gate_hi_cpu.to(device)
    gate_lo_npu = None if gate_lo_cpu is None else gate_lo_cpu.to(device)
    bias_npu = None if bias_f32_cpu is None else bias_f32_cpu.to(device)
    return (x_cpu, gate_cpu, gate_hi_cpu, gate_lo_cpu, bias_f32_cpu), (x_npu, gate_hi_npu, gate_lo_npu, bias_npu)


def test_dispatch_and_num_aic_bounds_npu():
    device = torch.device("npu")
    max_groups = _require_device_num_groups(device)
    (x_cpu, gate_cpu, gate_hi_cpu, gate_lo_cpu, bias_cpu), (x_npu, gate_hi_npu, gate_lo_npu, bias_npu) = (
        _make_cpu_and_npu_case(
            device, s_len=257, heads=3, d_head=128, num_experts=64, gate_3d=True, bias_2d=True, seed=101
        )
    )

    assert is_moe_gating_top_k_supported(
        x_npu, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=6, num_aic=max_groups
    )
    assert not is_moe_gating_top_k_supported(
        x_npu, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=6, num_aic=max_groups + 1
    )

    # 3D gate + 2D bias path vs 2D gate + 1D bias path must match bit-for-bit
    gate_hi_2d, gate_lo_2d = split_gate_dual_bf16(gate_cpu.reshape(3 * 64, 128), use_dual_bf16=True)
    assert bias_cpu is not None and gate_lo_2d is not None
    p_3d, i_3d = moe_gating_top_k(
        x_npu, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=6, num_aic=max_groups
    )
    p_2d, i_2d = moe_gating_top_k(
        x_npu,
        gate_hi_2d.to(device),
        gate_lo_2d.to(device),
        bias_cpu.reshape(3 * 64).to(device),
        num_experts=64,
        top_k=6,
        num_aic=max_groups,
    )
    torch.npu.synchronize()
    assert torch.equal(p_3d, p_2d) and torch.equal(i_3d, i_2d)

    # Non-contiguous x_heads is handled by the C++ plugin after validation and matches contiguous bit-for-bit.
    x_non_contig = x_npu.transpose(0, 1).contiguous().transpose(0, 1)
    assert not x_non_contig.is_contiguous()
    p_nc, i_nc = moe_gating_top_k(
        x_non_contig, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=6, num_aic=max_groups
    )
    torch.npu.synchronize()
    assert torch.equal(p_nc, p_3d) and torch.equal(i_nc, i_3d)
    with pytest.raises(RuntimeError, match="top_k"):
        moe_gating_top_k(x_non_contig, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=65, num_aic=max_groups)

    p_ref, i_ref = torch_moe_gating_top_k_dual_bf16_ref(
        x_cpu, gate_hi_cpu, gate_lo_cpu, bias_cpu, num_experts=64, top_k=6
    )
    assert_router_close("Dispatch_fused", p_3d, i_3d, p_ref, i_ref, num_experts=64)

    # Adjacent num_aic > max_groups fails fast with ParametersInvalid
    with pytest.raises(ParametersInvalid, match="device limit"):
        moe_gating_top_k(x_npu, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=64, top_k=6, num_aic=max_groups + 1)


@pytest.mark.parametrize(
    "name,cfg",
    [
        ("E1_K1_S1_D16_nobias", dict(s_len=1, heads=1, d_head=16, num_experts=1, top_k=1, has_bias=False, seed=201)),
        ("E2_K2_S7_D16_bias", dict(s_len=7, heads=2, d_head=16, num_experts=2, top_k=2, has_bias=True, seed=202)),
        ("E3_K3_S13_D24_bias", dict(s_len=13, heads=2, d_head=24, num_experts=3, top_k=3, has_bias=True, seed=203)),
        ("E5_K5_S7_D24_unaligned", dict(s_len=7, heads=3, d_head=24, num_experts=5, top_k=5, has_bias=True, seed=204)),
        (
            "E16_K2_S63_D32_nonorm",
            dict(
                s_len=63,
                heads=2,
                d_head=32,
                num_experts=16,
                top_k=2,
                route_norm=False,
                route_scale=2.0,
                seed=205,
            ),
        ),
        ("E60_K4_S65_D64", dict(s_len=65, heads=4, d_head=64, num_experts=60, top_k=4, seed=206)),
        (
            "E64_K8_S127_D128_nobias",
            dict(s_len=127, heads=2, d_head=128, num_experts=64, top_k=8, has_bias=False, seed=207),
        ),
        ("E128_K16_S129_D256", dict(s_len=129, heads=2, d_head=256, num_experts=128, top_k=16, seed=208)),
        ("E200_K6_S257_D192", dict(s_len=257, heads=3, d_head=192, num_experts=200, top_k=6, seed=209)),
        ("E256_K6_S513_D256_dual", dict(s_len=513, heads=3, d_head=256, num_experts=256, top_k=6, seed=210)),
        (
            "E256_K6_S513_D256_single",
            dict(s_len=513, heads=3, d_head=256, num_experts=256, top_k=6, use_dual_bf16=False, seed=210),
        ),
        ("E258_K6_S19_stream2_tail2", dict(s_len=19, heads=2, d_head=64, num_experts=258, top_k=6, seed=211)),
        ("E259_K8_S23_stream2_tail3", dict(s_len=23, heads=2, d_head=64, num_experts=259, top_k=8, seed=212)),
        ("E300_K12_S513_D256_stream2", dict(s_len=513, heads=2, d_head=256, num_experts=300, top_k=12, seed=213)),
        ("E512_K32_S260_D320_stream2", dict(s_len=260, heads=2, d_head=320, num_experts=512, top_k=32, seed=214)),
        ("E768_K64_S135_D512_stream3", dict(s_len=135, heads=1, d_head=512, num_experts=768, top_k=64, seed=215)),
    ],
)
def test_small_and_general_shapes_accuracy_npu(name: str, cfg: dict):
    device = torch.device("npu")
    s_len = cfg["s_len"]
    heads = cfg["heads"]
    d_head = cfg["d_head"]
    num_experts = cfg["num_experts"]
    top_k = cfg["top_k"]
    has_bias = cfg.get("has_bias", True)
    use_dual_bf16 = cfg.get("use_dual_bf16", True)
    route_norm = cfg.get("route_norm", True)
    route_scale = cfg.get("route_scale", DEFAULT_ROUTE_SCALE)
    seed = cfg["seed"]

    (x_cpu, gate_cpu, ghi_cpu, glo_cpu, b_cpu), (x_npu, ghi_npu, glo_npu, b_npu) = _make_cpu_and_npu_case(
        device,
        s_len=s_len,
        heads=heads,
        d_head=d_head,
        num_experts=num_experts,
        has_bias=has_bias,
        use_dual_bf16=use_dual_bf16,
        seed=seed,
    )

    got_p, got_i = moe_gating_top_k(
        x_npu,
        ghi_npu,
        glo_npu,
        b_npu,
        num_experts=num_experts,
        top_k=top_k,
        route_norm=route_norm,
        route_scale=route_scale,
        norm_eps=DEFAULT_NORM_EPS,
    )
    torch.npu.synchronize()

    # CPU golden references (hardware-faithful Dual/Single-BF16 and exact FP32)
    hw_p, hw_i = torch_moe_gating_top_k_dual_bf16_ref(
        x_cpu,
        ghi_cpu,
        glo_cpu,
        b_cpu,
        num_experts=num_experts,
        top_k=top_k,
        route_norm=route_norm,
        route_scale=route_scale,
        norm_eps=DEFAULT_NORM_EPS,
    )
    num_rows = heads * s_len
    min_hw_ordered = 0.999 if num_rows >= 1000 else max(0.99, (num_rows - 1) / max(num_rows, 1))
    assert_router_close(
        f"{name}_vs_hw",
        got_p,
        got_i,
        hw_p,
        hw_i,
        num_experts=num_experts,
        min_ordered_match_rate=min_hw_ordered,
        min_set_match_rate=1.0,
        rel_l2_tol=1e-4,
        cos_min=0.99999,
        norm_ratio_range=(0.999, 1.001),
        atol=1e-5,
        rtol=1e-5,
        required_matched_ratio=0.999,
        absolute_floor=1e-4,
        matched_row_max_abs_limit=1e-5,
    )

    if use_dual_bf16:
        fp32_p, fp32_i = torch_moe_gating_top_k_ref(
            x_cpu,
            gate_cpu,
            b_cpu,
            num_experts=num_experts,
            top_k=top_k,
            route_norm=route_norm,
            route_scale=route_scale,
            norm_eps=DEFAULT_NORM_EPS,
        )
        assert_router_close(
            f"{name}_vs_fp32",
            got_p,
            got_i,
            fp32_p,
            fp32_i,
            num_experts=num_experts,
            min_ordered_match_rate=0.99,
            min_set_match_rate=0.995,
            rel_l2_tol=5e-3,
            cos_min=0.9999,
            norm_ratio_range=(0.995, 1.005),
            atol=1e-2,
            rtol=1e-2,
            required_matched_ratio=0.99,
            absolute_floor=0.1,
            matched_row_max_abs_limit=1e-2,
        )


def test_tie_breaking_fp24_collision_and_extremes_npu():
    device = torch.device("npu")

    # 1. Exact smallest-id tie-breaking (single block E=256 K=6, 2-chunk E=300 K=8 & K=10, 3-chunk E=600 K=12)
    tie_cases = [
        (256, 6, [3, 64, 127, 128, 195, 255], [3, 64, 127, 128, 195, 255]),
        (300, 8, [3, 64, 127, 128, 195, 255, 256, 299], [3, 64, 127, 128, 195, 255, 256, 299]),
        (300, 10, [3, 64, 127, 128, 195, 255, 256, 299], [3, 64, 127, 128, 195, 255, 256, 299, 10, 200]),
        (
            600,
            12,
            [3, 64, 127, 128, 195, 255, 256, 299, 512, 599],
            [3, 64, 127, 128, 195, 255, 256, 299, 512, 599, 10, 200],
        ),
    ]
    for num_experts, top_k, tied_ids, expected in tie_cases:
        s_len, heads, d_head = 17, 1, 32
        x = torch.zeros((s_len, heads, d_head), dtype=torch.bfloat16, device=device)
        w = torch.zeros((heads * num_experts, d_head), dtype=torch.bfloat16, device=device)
        bias = torch.full((heads * num_experts,), -1.0, dtype=torch.float32)
        for eid in tied_ids:
            bias[eid] = 0.5
        if len(expected) > len(tied_ids):
            bias[10] = 0.25
            bias[200] = 0.25
        bias_npu = bias.to(device)
        probs, idx = moe_gating_top_k(x, w, None, bias_npu, num_experts=num_experts, top_k=top_k)
        torch.npu.synchronize()
        exp_t = torch.tensor(expected, dtype=torch.int32).view(1, 1, top_k).expand(heads, s_len, top_k)
        assert torch.equal(idx.cpu(), exp_t), f"Tie-break failed for E={num_experts} K={top_k}: {idx.cpu()[0, 0]}"
        assert torch.isfinite(probs).all()

    # 2. FP24 top-24-bit collision: low-8-bit mantissa ordering must be resolved exactly in FP32 re-rank
    x_col = torch.zeros((5, 1, 16), dtype=torch.bfloat16, device=device)
    w_col = torch.zeros((256, 16), dtype=torch.bfloat16, device=device)
    bias_col = torch.full((256,), -10.0, dtype=torch.float32)
    base_val = 1.0
    for idx_i, eid in enumerate((10, 20, 30, 40)):
        bias_col[eid] = 2.0 - idx_i * 0.01
    # Experts 200 and 250 share identical top-24 FP32 bits but 250 has larger low-8-bit mantissa
    bias_col[200] = base_val + 1e-6
    bias_col[250] = base_val + 3e-6
    bias_col[150] = base_val
    _, idx_col = moe_gating_top_k(x_col, w_col, None, bias_col.to(device), num_experts=256, top_k=6)
    torch.npu.synchronize()
    assert idx_col.cpu()[0, 0].tolist() == [10, 20, 30, 40, 250, 200]

    # 3. Extreme logits (+/-3200) + all-underflow eps-floor
    x_ext = torch.full((4, 1, 32), 10.0, dtype=torch.bfloat16)
    w_ext = torch.full((256, 32), -10.0, dtype=torch.bfloat16)
    w_ext[5] = 10.0
    w_ext[17] = 10.0
    p_ext, i_ext = moe_gating_top_k(x_ext.to(device), w_ext.to(device), None, None, num_experts=256, top_k=4)
    torch.npu.synchronize()
    assert torch.isfinite(p_ext).all()
    assert i_ext.cpu()[0, 0, :2].tolist() == [5, 17]
    assert torch.allclose(p_ext.cpu()[0, 0, :2], torch.tensor([DEFAULT_ROUTE_SCALE / 2.0] * 2), atol=1e-5)

    w_all_neg = torch.full((64, 32), -10.0, dtype=torch.bfloat16)
    p_neg, i_neg = moe_gating_top_k(x_ext.to(device), w_all_neg.to(device), None, None, num_experts=64, top_k=4)
    torch.npu.synchronize()
    assert torch.isfinite(p_neg).all()
    assert torch.all(p_neg.cpu() == 0.0)
    assert i_neg.cpu()[0, 0].tolist() == [0, 1, 2, 3]


def test_dynamic_num_aic_invariance_npu():
    device = torch.device("npu")
    max_groups = _require_device_num_groups(device)
    g_candidates = sorted({1, min(2, max_groups), min(7, max_groups), max_groups})
    if len(g_candidates) < 2:
        pytest.skip(f"Dynamic num_aic invariance requires at least 2 core groups, got max_groups={max_groups}")
    _, (x_npu, ghi_npu, glo_npu, b_npu) = _make_cpu_and_npu_case(
        device, s_len=1033, heads=3, d_head=256, num_experts=256, seed=303
    )
    ref_p, ref_i = None, None
    for g_val in g_candidates:
        cur_p, cur_i = moe_gating_top_k(x_npu, ghi_npu, glo_npu, b_npu, num_experts=256, top_k=6, num_aic=g_val)
        torch.npu.synchronize()
        if ref_p is None:
            ref_p, ref_i = cur_p.clone(), cur_i.clone()
        else:
            assert torch.equal(cur_p, ref_p), f"Probs drifted between G={g_candidates[0]} and G={g_val}"
            assert torch.equal(cur_i, ref_i), f"Indices drifted between G={g_candidates[0]} and G={g_val}"


def test_dual_stream_oversubscribed_concurrency_npu():
    """Verify same-card dual-stream concurrency with 2 * max_groups > physical_groups.

    Checks: no deadlock, bit-exact match vs serial execution, and no post-concurrency single-stream perf regression.
    """
    device = torch.device("npu")
    max_groups = _require_device_num_groups(device)
    _, (x0, ghi0, glo0, b0) = _make_cpu_and_npu_case(device, s_len=8192, heads=3, d_head=256, num_experts=256, seed=401)
    _, (x1, ghi1, glo1, b1) = _make_cpu_and_npu_case(device, s_len=8192, heads=3, d_head=256, num_experts=256, seed=402)

    def _run_s0():
        return moe_gating_top_k(x0, ghi0, glo0, b0, num_experts=256, top_k=6, num_aic=max_groups)

    def _run_s1():
        return moe_gating_top_k(x1, ghi1, glo1, b1, num_experts=256, top_k=6, num_aic=max_groups)

    p0_serial, i0_serial = _run_s0()
    p1_serial, i1_serial = _run_s1()
    torch.npu.synchronize()

    t_before = _benchmark_op(_run_s0, warmup=5, iters=20)["pipe_ms"]

    stream0 = torch.npu.Stream(device=device)
    stream1 = torch.npu.Stream(device=device)
    for round_idx in range(10):
        with torch.npu.stream(stream0):
            p0_cur, i0_cur = _run_s0()
        with torch.npu.stream(stream1):
            p1_cur, i1_cur = _run_s1()
        stream0.synchronize()
        stream1.synchronize()
        assert torch.equal(p0_cur, p0_serial), f"DualStream stream0 round {round_idx} probs mismatch"
        assert torch.equal(i0_cur, i0_serial), f"DualStream stream0 round {round_idx} indices mismatch"
        assert torch.equal(p1_cur, p1_serial), f"DualStream stream1 round {round_idx} probs mismatch"
        assert torch.equal(i1_cur, i1_serial), f"DualStream stream1 round {round_idx} indices mismatch"

    t_after = _benchmark_op(_run_s0, warmup=5, iters=20)["pipe_ms"]
    assert t_after <= t_before * 1.35 + 0.05, (
        f"Single-stream latency regressed after oversubscribed dual-stream run: "
        f"before={t_before:.3f} ms, after={t_after:.3f} ms"
    )
    print(
        f"\n[DualStream Oversubscribed 2x{max_groups}] PASS bit-exact x10 | "
        f"single-stream before={t_before:.3f} ms, after={t_after:.3f} ms",
        flush=True,
    )


def test_determinism_100x_npu():
    device = torch.device("npu")
    for name, s_len, heads, d_head, num_experts, top_k in (
        ("magi2_S121010_H3_E256_K6", 121010, 3, 256, 256, 6),
        ("stream_S4096_H2_E512_K8", 4096, 2, 256, 512, 8),
    ):
        _, (x0, ghi_npu, glo_npu, b_npu) = _make_cpu_and_npu_case(
            device, s_len=s_len, heads=heads, d_head=d_head, num_experts=num_experts, seed=501
        )
        _, (x1, _, _, _) = _make_cpu_and_npu_case(
            device, s_len=s_len, heads=heads, d_head=d_head, num_experts=num_experts, seed=502
        )
        refs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for it in range(100):
            slot = it % 2
            xi = x1 if slot else x0
            p_out, i_out = moe_gating_top_k(xi, ghi_npu, glo_npu, b_npu, num_experts=num_experts, top_k=top_k)
            torch.npu.synchronize()
            if it < 2:
                refs.append((p_out.clone(), i_out.clone()))
            else:
                assert torch.equal(i_out, refs[slot][1]), f"[{name}] iter {it} indices drift"
                assert torch.equal(p_out, refs[slot][0]), f"[{name}] iter {it} probs drift"


def _benchmark_op(fn, *, warmup: int = 5, iters: int = 20) -> dict[str, float]:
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

    # Back-to-back pipelined device execution (amortizes empty-stream host launch latency)
    ev0.record()
    for _ in range(iters):
        out = fn()
        del out
    ev1.record()
    torch.npu.synchronize()
    pipe_avg_ms = float(ev0.elapsed_time(ev1)) / float(iters)

    times.sort()
    p90_idx = min(len(times) - 1, int(math.ceil(0.9 * len(times))) - 1)
    return {
        "median_ms": statistics.median(times),
        "p90_ms": times[p90_idx],
        "pipe_ms": pipe_avg_ms,
        "extra_hbm_mib": (peak_alloc - base_alloc) / (1024.0 * 1024.0),
    }


def _run_production_shape_benchmark(
    device: torch.device,
    num_aic: int,
    name: str,
    s_len: int,
    heads: int,
    d_head: int,
    num_experts: int,
    top_k: int,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(777)
    x_npu = (torch.randn((s_len, heads, d_head), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    gate_f32_npu = (torch.randn((heads * num_experts, d_head), generator=gen) * (1.0 / math.sqrt(d_head))).to(device)
    bias_npu = (torch.randn((heads * num_experts,), generator=gen) * 0.05).to(device)
    gate_hi_npu, gate_lo_npu = split_gate_dual_bf16(gate_f32_npu, use_dual_bf16=True)

    def _run_dual():
        return moe_gating_top_k(x_npu, gate_hi_npu, gate_lo_npu, bias_npu, num_experts=num_experts, top_k=top_k)

    def _run_single():
        return moe_gating_top_k(x_npu, gate_hi_npu, None, bias_npu, num_experts=num_experts, top_k=top_k)

    def _run_eager_for_gate(gate_f32: torch.Tensor):
        x_f32 = x_npu.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        w_f32 = gate_f32.reshape(heads, num_experts, d_head).to(torch.float32)
        logits = torch.einsum("hsd,hed->hse", x_f32, w_f32)
        scores = torch.sigmoid(logits)
        sel = scores + bias_npu.reshape(heads, 1, num_experts)
        idx = torch.topk(sel, top_k, dim=-1, largest=True, sorted=True).indices
        probs = scores.gather(-1, idx)
        probs = torch.nn.functional.normalize(probs, p=1, dim=-1, eps=DEFAULT_NORM_EPS) * DEFAULT_ROUTE_SCALE
        return probs.contiguous(), idx.to(torch.int32).contiguous()

    def _run_eager():
        return _run_eager_for_gate(gate_f32_npu)

    p_dual, i_dual = _run_dual()
    p_single, i_single = _run_single()
    p_ref, i_ref = _run_eager()
    p_ref_single, i_ref_single = _run_eager_for_gate(gate_hi_npu.to(torch.float32))
    torch.npu.synchronize()

    m_dual = assert_router_close(
        f"{name}_dual_vs_fp32",
        p_dual,
        i_dual,
        p_ref,
        i_ref,
        num_experts=num_experts,
        large=True,
        min_ordered_match_rate=0.999,
        min_set_match_rate=0.9995,
        rel_l2_tol=2e-3,
        cos_min=0.99999,
        norm_ratio_range=(0.999, 1.001),
        atol=1e-2,
        rtol=1e-2,
        required_matched_ratio=0.999,
        absolute_floor=0.2,
        matched_row_max_abs_limit=1e-2,
    )
    assert_router_close(
        f"{name}_single_vs_hw",
        p_single,
        i_single,
        p_ref_single,
        i_ref_single,
        num_experts=num_experts,
        large=True,
        min_ordered_match_rate=0.999,
        min_set_match_rate=0.9995,
        rel_l2_tol=5e-4,
        cos_min=0.99999,
        norm_ratio_range=(0.999, 1.001),
        atol=1e-5,
        rtol=1e-5,
        required_matched_ratio=0.999,
        absolute_floor=0.2,
        matched_row_max_abs_limit=1e-5,
    )
    p_dual_base, i_dual_base = p_dual.clone(), i_dual.clone()
    p_single_base, i_single_base = p_single.clone(), i_single.clone()
    del p_dual, i_dual, p_single, i_single, p_ref, i_ref, p_ref_single, i_ref_single

    # Production repeated stability check outside timing window
    _verify_repeated_runs(f"{name}_dual", _run_dual, p_dual_base, i_dual_base, iters=10)
    _verify_repeated_runs(f"{name}_single", _run_single, p_single_base, i_single_base, iters=10)
    del p_dual_base, i_dual_base, p_single_base, i_single_base
    gc.collect()
    torch.npu.empty_cache()

    # Pure timing window (50x back-to-back async stream average matching real inference pipeline)
    t_eager = _benchmark_op(_run_eager, warmup=10, iters=50)
    t_dual = _benchmark_op(_run_dual, warmup=10, iters=50)
    t_single = _benchmark_op(_run_single, warmup=10, iters=50)
    u_eager = compute_router_utilization(
        s_len, heads, d_head, num_experts, num_aic, t_eager["pipe_ms"], dual_bf16=False
    )
    u_dual = compute_router_utilization(s_len, heads, d_head, num_experts, num_aic, t_dual["pipe_ms"], dual_bf16=True)
    u_single = compute_router_utilization(
        s_len, heads, d_head, num_experts, num_aic, t_single["pipe_ms"], dual_bf16=False
    )
    speedup = t_eager["pipe_ms"] / t_dual["pipe_ms"]
    delta_pct = (t_dual["pipe_ms"] / t_single["pipe_ms"] - 1.0) * 100.0
    print(
        f"\n[{name} G={num_aic} peak={u_dual['peak_tflops']:.2f} T] "
        f"Eager={t_eager['pipe_ms']:.3f} ms ({u_eager['model_tflops']:.1f} T, MFU={u_eager['mfu_pct']:.2f}%, "
        f"+{t_eager['extra_hbm_mib']:.1f} MiB) | "
        f"Dual={t_dual['pipe_ms']:.3f} ms ({u_dual['model_tflops']:.1f} T / HW {u_dual['hw_tflops']:.1f} T, "
        f"MFU={u_dual['mfu_pct']:.1f}%, HFU={u_dual['hfu_pct']:.1f}%, "
        f"+{t_dual['extra_hbm_mib']:.1f} MiB, {speedup:.2f}x) | "
        f"Single={t_single['pipe_ms']:.3f} ms ({u_single['model_tflops']:.1f} T, MFU={u_single['mfu_pct']:.1f}%, "
        f"Dual-vs-Single={delta_pct:+.2f}%) | "
        f"idx={m_dual['ordered_match_rate'] * 100:.3f}% rel_l2={m_dual['rel_l2']:.2e}",
        flush=True,
    )


def test_production_magi2_shapes_and_timing_npu():
    device = torch.device("npu")
    num_aic = _require_device_num_groups(device)
    shapes = [
        ("MAGI2_SP4_S121010_H3_E256_K6", 121010, 3, 256, 256, 6),
        ("MAGI2_SP4_S121010_H2_E256_K6", 121010, 2, 256, 256, 6),
        ("MAGI2_S29400_H3_E256_K6", 29400, 3, 256, 256, 6),
        ("MAGI2_1Card_S29400_H12_E256_K6", 29400, 12, 256, 256, 6),
        ("General_S32768_H2_E512_K8", 32768, 2, 256, 512, 8),
        ("General_S65536_H4_E60_K4", 65536, 4, 128, 60, 4),
    ]

    for name, s_len, heads, d_head, num_experts, top_k in shapes:
        _run_production_shape_benchmark(device, num_aic, name, s_len, heads, d_head, num_experts, top_k)

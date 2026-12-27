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

"""Shared accuracy, reference, input-generation, and timing helpers for mixed W4A4/W8A8 NPU operator tests."""

from __future__ import annotations

import gc
import math
import statistics

import torch

from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    EXP_ARG_CAP,
    MIXED_REF_PROFILES,
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
)


def _coordinate(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    result = []
    for size in reversed(shape):
        flat_index, index = divmod(flat_index, size)
        result.append(index)
    return tuple(reversed(result))


def _error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a = actual.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    b = expected.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    diff = a - b
    b_norm = torch.linalg.norm(b).item()
    a_norm = torch.linalg.norm(a).item()
    diff_norm = torch.linalg.norm(diff).item()
    rel_l2 = diff_norm / (b_norm + 1e-12)
    denom = a_norm * b_norm
    cos = float(torch.dot(a, b).item() / denom) if denom > 0.0 else (1.0 if diff_norm == 0.0 else 0.0)
    return {
        "rel_l2": float(rel_l2),
        "cos": float(cos),
        "max_abs": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "has_nan_or_inf": bool((~torch.isfinite(a)).any().item()),
    }


def _assert_close(
    label: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    cos_tol: float = 0.9999,
    rel_l2_tol: float = 4e-3,
    large: bool = False,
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
    assert cos > cos_tol, f"{detail}; cos={cos:.7f} <= {cos_tol}"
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
    count = int((a != b).sum().item())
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
        if expected_shared is None:
            if s_out is not None:
                raise AssertionError(f"[{scenario}] round {round_idx}/{iters} expected shared=None, got {s_out.shape}")
        else:
            if s_out is None:
                raise AssertionError(f"[{scenario}] round {round_idx}/{iters} shared output unexpectedly None")
            if not torch.equal(s_out, expected_shared):
                detail = _describe_mismatch(s_out, expected_shared)
                raise AssertionError(f"[{scenario}] round {round_idx}/{iters} shared mismatch: {detail}")
        del r_out, s_out


def _swiglu7_bf16(gate_bf16: torch.Tensor, up_bf16: torch.Tensor) -> torch.Tensor:
    g = gate_bf16.clamp(max=SWIGLU_LIMIT).to(torch.float32)
    u = up_bf16.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT).to(torch.float32)
    neg_arg = (-SWIGLU_ALPHA * g).clamp(max=EXP_ARG_CAP)
    return ((g * (u + 1.0)) / (1.0 + torch.exp(neg_arg))).to(torch.bfloat16)


def _bf16_routed_ref(x, probs, idx, num_experts, wg, wu, wd) -> torch.Tensor:
    s_len, heads, d_head = x.shape
    d_expert = int(wg.shape[-1])
    wg_3d = wg.view(heads * num_experts, d_head, d_expert)
    wu_3d = wu.view(heads * num_experts, d_head, d_expert)
    wd_3d = wd.view(heads * num_experts, d_expert, d_head)
    out_f32 = torch.zeros((s_len, heads, d_head), device=x.device, dtype=torch.float32)
    for h in range(heads):
        x_h = x[:, h, :].to(torch.bfloat16)
        idx_h = idx[h].to(torch.int64)
        prob_h = probs[h].to(torch.float32)
        s_grid = torch.arange(s_len, device=x.device, dtype=torch.int64).unsqueeze(1).expand_as(idx_h)
        order = torch.argsort(idx_h.reshape(-1), stable=True)
        sorted_e = idx_h.reshape(-1)[order]
        sorted_s = s_grid.reshape(-1)[order]
        sorted_p = prob_h.reshape(-1)[order]
        counts = torch.bincount(sorted_e.cpu(), minlength=num_experts).tolist()
        cursor = 0
        for local_e, m_e in enumerate(counts):
            if m_e == 0:
                continue
            tok_idx = sorted_s[cursor : cursor + m_e]
            tok_prob = sorted_p[cursor : cursor + m_e]
            cursor += m_e
            fe = h * num_experts + local_e
            xe = x_h.index_select(0, tok_idx).to(torch.float32)
            hid = _swiglu7_bf16(
                (xe @ wg_3d[fe].float()).to(torch.bfloat16), (xe @ wu_3d[fe].float()).to(torch.bfloat16)
            )
            ye = (hid.float() @ wd_3d[fe].float()).to(torch.bfloat16)
            out_f32[:, h, :].index_add_(0, tok_idx, ye.float() * tok_prob.unsqueeze(-1))
    return out_f32.to(torch.bfloat16)


def _bf16_dense_ref(x_sh, wsh1, wsh2, group_sizes, *, row_chunk: int = 4096) -> torch.Tensor:
    m_sh = int(x_sh.shape[0])
    d_hidden_sh = int(x_sh.shape[-1])
    out = torch.empty((m_sh, d_hidden_sh), dtype=torch.bfloat16, device=x_sh.device)
    g0 = wsh1[0, 0::2].float().t().contiguous()
    u0 = wsh1[0, 1::2].float().t().contiguous()
    d0 = wsh2[0].float().t().contiguous()
    if group_sizes is None:
        for c0 in range(0, m_sh, row_chunk):
            c1 = min(c0 + row_chunk, m_sh)
            part = x_sh[c0:c1].float()
            h0 = _swiglu7_bf16((part @ g0).to(torch.bfloat16), (part @ u0).to(torch.bfloat16))
            out[c0:c1] = (h0.float() @ d0).to(torch.bfloat16)
        return out
    cursor = 0
    for mod_id, sz in enumerate(group_sizes):
        if sz == 0:
            continue
        gm = wsh1[1 + mod_id, 0::2].float().t().contiguous()
        um = wsh1[1 + mod_id, 1::2].float().t().contiguous()
        dm = wsh2[1 + mod_id].float().t().contiguous()
        for c0 in range(0, sz, row_chunk):
            c1 = min(c0 + row_chunk, sz)
            part = x_sh[cursor + c0 : cursor + c1].float()
            h0 = _swiglu7_bf16((part @ g0).to(torch.bfloat16), (part @ u0).to(torch.bfloat16))
            hm = _swiglu7_bf16((part @ gm).to(torch.bfloat16), (part @ um).to(torch.bfloat16))
            out[cursor + c0 : cursor + c1] = (h0.float() @ d0 + hm.float() @ dm).to(torch.bfloat16)
        cursor += sz
    return out


def _make_inputs(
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
    d_head: int = D_HEAD,
    seed: int = 101,
):
    d_expert, top_k, d_hidden_sh, d_inter_sh = MIXED_REF_PROFILES[d_head]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_e = heads * num_experts

    if x_2d:
        assert heads == 1
        x = (torch.randn((s_len, d_head), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (s_len, top_k), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (s_len, top_k), generator=gen, dtype=torch.int32).to(device)
            probs = torch.softmax(torch.randn((s_len, top_k), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((0, top_k), dtype=torch.int32, device=device)
            probs = torch.zeros((0, top_k), dtype=torch.float32, device=device)
    else:
        x = (torch.randn((s_len, heads, d_head), generator=gen) * 0.2).to(torch.bfloat16).to(device)
        if s_len > 0:
            if skew_experts is not None:
                pool = torch.tensor(skew_experts, dtype=torch.int32)
                idx = pool[torch.randint(0, len(skew_experts), (heads, s_len, top_k), generator=gen)].to(device)
            else:
                idx = torch.randint(0, num_experts, (heads, s_len, top_k), generator=gen, dtype=torch.int32).to(device)
            probs = torch.softmax(torch.randn((heads, s_len, top_k), generator=gen), dim=-1).to(device)
        else:
            idx = torch.zeros((heads, 0, top_k), dtype=torch.int32, device=device)
            probs = torch.zeros((heads, 0, top_k), dtype=torch.float32, device=device)

    wg_shape = (heads, num_experts, d_head, d_expert) if routed_4d else (total_e, d_head, d_expert)
    wd_shape = (heads, num_experts, d_expert, d_head) if routed_4d else (total_e, d_expert, d_head)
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
        x_sh, w_shared_fc1, w_shared_fc2 = None, None, None

    return x, probs, idx, w_gate, w_up, w_down, x_sh, w_shared_fc1, w_shared_fc2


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

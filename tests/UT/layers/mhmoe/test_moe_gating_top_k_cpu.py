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

"""CPU unit tests for the Ascend 950 ``mindiesd.layers.mhmoe.moe_gating_top_k`` operator."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import mindiesd
import mindiesd.layers as layers_pkg
import mindiesd.layers._custom_ops as custom_ops
import mindiesd.layers.mhmoe as mhmoe_pkg
from mindiesd.layers.mhmoe import is_moe_gating_top_k_supported, moe_gating_top_k
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice
from tests.UT.layers.mhmoe.mhmoe_cpu_common import (
    assert_router_close,
    build_router_fake_tensor_negative_cases,
    compute_router_utilization,
    ensure_registered_router_op,
    make_router_case,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    split_gate_dual_bf16,
    torch_moe_gating_top_k_dual_bf16_ref,
    torch_moe_gating_top_k_ref,
)

common_mod = importlib.import_module("mindiesd.layers.mhmoe.mhmoe_common")
router_mod = importlib.import_module("mindiesd.layers.mhmoe.moe_gating_top_k")


def test_internal_only_and_minimal_exports():
    """Router stays internal to ``mindiesd.layers.mhmoe`` and mirrors ``local_moe_ffn_*`` exports."""
    for symbol in ("moe_gating_top_k", "is_moe_gating_top_k_supported", "MoeGatingTopKWeights"):
        assert not hasattr(mindiesd, symbol)
        assert not hasattr(layers_pkg, symbol)
    assert not hasattr(mhmoe_pkg, "MoeGatingTopKWeights")
    assert mhmoe_pkg.__all__ == [
        "is_local_moe_ffn_bf16_supported",
        "is_local_moe_ffn_mixed_w4a4_w8a8_supported",
        "is_local_moe_ffn_w4a4_supported",
        "is_local_moe_ffn_w8a8_supported",
        "is_moe_gating_top_k_supported",
        "local_moe_ffn_bf16",
        "local_moe_ffn_mixed_w4a4_w8a8",
        "local_moe_ffn_w4a4",
        "local_moe_ffn_w8a8",
        "moe_gating_top_k",
        "MHMoEConfig",
        "MHMoEParallelConfig",
        "MHMoEWeight",
        "MHMoEWeights",
        "SharedExpertWeights",
        "MHMoEQuantWeight",
        "HeadParallelTopology",
        "full_forward",
        "exchange_forward",
        "local_mh_config",
        "resolve_topology",
        "reverse_exchange",
    ]


def test_router_references_and_tie_breaking():
    """Verify Dual-BF16 split, FP32/Dual-BF16 reference parity, smallest-id tie-breaking, and extreme logits."""
    for s_len, heads, d_head, num_experts, top_k, has_bias, route_norm, gate_3d, bias_2d in (
        (1, 1, 16, 1, 1, False, True, False, False),
        (17, 3, 24, 5, 5, True, True, True, True),
        (33, 2, 64, 64, 8, True, False, False, True),
        (19, 2, 128, 300, 12, True, True, True, False),
    ):
        x, gate, gate_hi, gate_lo, bias = make_router_case(
            s_len=s_len,
            heads=heads,
            d_head=d_head,
            num_experts=num_experts,
            has_bias=has_bias,
            use_dual_bf16=True,
            gate_3d=gate_3d,
            bias_2d=bias_2d,
            seed=100 + num_experts,
        )
        assert gate_hi.dtype == torch.bfloat16 and gate_hi.is_contiguous()
        assert gate_lo is not None and gate_lo.dtype == torch.bfloat16 and gate_lo.is_contiguous()
        assert float(((gate_hi.float() + gate_lo.float()) - gate.float()).abs().max().item()) < 2e-5

        p_fp32, i_fp32 = torch_moe_gating_top_k_ref(
            x, gate, bias, num_experts=num_experts, top_k=top_k, route_norm=route_norm
        )
        p_dual, i_dual = torch_moe_gating_top_k_dual_bf16_ref(
            x, gate_hi, gate_lo, bias, num_experts=num_experts, top_k=top_k, route_norm=route_norm
        )
        assert p_fp32.shape == (heads, s_len, top_k) and p_fp32.dtype == torch.float32
        assert i_fp32.shape == (heads, s_len, top_k) and i_fp32.dtype == torch.int32
        assert torch.allclose(p_dual, p_fp32, atol=2e-3, rtol=2e-3)
        assert float((i_dual == i_fp32).float().mean().item()) >= 0.99

    g_hi_single, g_lo_single = split_gate_dual_bf16(torch.randn((8, 16)), use_dual_bf16=False)
    assert g_hi_single.dtype == torch.bfloat16 and g_lo_single is None

    # Exact smallest-id tie-breaking
    x_zero = torch.zeros((4, 1, 16), dtype=torch.bfloat16)
    gate_zero = torch.zeros((16, 16), dtype=torch.float32)
    bias_tie = torch.full((16,), -1.0, dtype=torch.float32)
    for eid in (1, 4, 7, 15):
        bias_tie[eid] = 0.5
    _, idx_tie = torch_moe_gating_top_k_ref(x_zero, gate_zero, bias_tie, num_experts=16, top_k=4)
    assert idx_tie[0, 0].tolist() == [1, 4, 7, 15]

    # Extreme negative logits underflow safely with eps floor
    x_ext = torch.full((2, 1, 32), 10.0, dtype=torch.bfloat16)
    w_neg = torch.full((8, 32), -10.0, dtype=torch.bfloat16)
    p_neg, i_neg = torch_moe_gating_top_k_dual_bf16_ref(x_ext, w_neg, None, None, num_experts=8, top_k=4)
    assert torch.isfinite(p_neg).all() and torch.all(p_neg == 0.0)
    assert i_neg[0, 0].tolist() == [0, 1, 2, 3]


def test_is_supported_and_wrapper_validation_dispatch():
    """Verify ``is_moe_gating_top_k_supported`` zero-alloc checks and ``moe_gating_top_k`` validation/dispatch."""
    x, _, gate_hi, gate_lo, bias = make_router_case(s_len=12, heads=2, d_head=32, num_experts=16)

    # Weight tensor type & scalar argument validation
    with pytest.raises(ParametersInvalid, match="gate_hi must be a torch.Tensor"):
        moe_gating_top_k(x, "bad-gate")  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="gate_lo must be a torch.Tensor or None"):
        moe_gating_top_k(x, gate_hi, "bad-lo")  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="expert_bias must be a torch.Tensor or None"):
        moe_gating_top_k(x, gate_hi, gate_lo, "bad-bias")  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="num_experts must be a nonnegative int"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=-1)
    with pytest.raises(ParametersInvalid, match="num_experts must be a nonnegative int"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=True)  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="top_k must be a positive int"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, top_k=0)
    with pytest.raises(ParametersInvalid, match="top_k must be a positive int"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="route_norm must be a bool"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, route_norm=1)  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="route_scale must be a real number"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, route_scale=True)  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="route_scale overflows float range"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, route_scale=10**400)
    with pytest.raises(ParametersInvalid, match="norm_eps must be a real number"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, norm_eps=False)  # type: ignore[arg-type]
    with pytest.raises(ParametersInvalid, match="norm_eps overflows float range"):
        moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16, norm_eps=10**400)

    # Backend unavailable => is_supported returns False and moe_gating_top_k fails fast
    with patch.object(router_mod, "is_op_backend_available", return_value=False):
        assert not is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16)

    fake_dev = SimpleNamespace(type="npu", index=0)
    with (
        patch.object(router_mod, "resolve_num_aic", return_value=28),
        patch.object(common_mod, "is_op_backend_available", return_value=False),
    ):
        with pytest.raises(ParametersInvalid, match="backend is unavailable"):
            moe_gating_top_k(x, gate_hi, gate_lo, bias, num_experts=16)

    # is_supported on mocked A5: rejects invalid args/shapes, accepts valid raw tensors
    with (
        patch.object(router_mod, "is_op_backend_available", return_value=True),
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
    ):
        assert is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16, top_k=6)
        assert is_moe_gating_top_k_supported(x, gate_hi, None, None, num_experts=0, top_k=6, num_aic=28)
        assert not is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16, num_aic=29)
        assert not is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16, top_k=17)
        assert not is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16, route_scale=10**400)
        assert not is_moe_gating_top_k_supported(x, gate_hi, gate_lo, bias, num_experts=16, norm_eps=10**400)
        assert not is_moe_gating_top_k_supported(x, "bad-gate", gate_lo, bias, num_experts=16)  # type: ignore[arg-type]

    # Mocked A5 dispatch forwards contiguous x_heads, raw tensors, explicit num_aic, and default num_aic resolution
    captured: list[tuple] = []
    resolved_calls: list[int | None] = []
    orig_resolve_num_aic = router_mod.resolve_num_aic

    def _spy_resolve_num_aic(op_label, x_arg, num_experts_arg, num_aic_arg):
        resolved_calls.append(num_aic_arg)
        return orig_resolve_num_aic(op_label, x_arg, num_experts_arg, num_aic_arg)

    def _fake_custom_op(*args):
        captured.append(args)
        return (
            torch.empty((2, 12, 6), dtype=torch.float32),
            torch.empty((2, 12, 6), dtype=torch.int32),
        )

    x_non_contig = x.transpose(0, 1).contiguous().transpose(0, 1)
    assert not x_non_contig.is_contiguous()
    with (
        patch.object(router_mod, "resolve_num_aic", side_effect=_spy_resolve_num_aic),
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(router_mod, "require_op_backend_available", return_value=None),
        patch.object(router_mod, "_moe_gating_top_k_op", side_effect=_fake_custom_op),
    ):
        probs, idx = moe_gating_top_k(
            x_non_contig,
            gate_hi,
            gate_lo,
            bias,
            num_experts=16,
            top_k=6,
            route_norm=False,
            route_scale=2.5,
            norm_eps=1e-9,
            num_aic=14,
        )
        assert probs.shape == (2, 12, 6) and idx.shape == (2, 12, 6)
        assert resolved_calls == [14]
        assert len(captured) == 1
        forwarded = captured[0]
        # Non-contiguous x_heads must be forwarded as-is so the C++ plugin validates before copying.
        assert forwarded[0] is x_non_contig and not forwarded[0].is_contiguous()
        assert forwarded[1] is gate_hi
        assert forwarded[2] is gate_lo
        assert forwarded[3] is bias
        assert forwarded[4:] == (16, 6, False, 2.5, 1e-9, 14)

        # Default num_aic=None resolves against probed device limit (28)
        probs_def, idx_def = moe_gating_top_k(x, gate_hi, None, None, num_experts=16, top_k=6)
        assert probs_def.shape == (2, 12, 6) and idx_def.shape == (2, 12, 6)
        assert resolved_calls == [14, None]
        assert len(captured) == 2
        assert captured[1][1] is gate_hi and captured[1][2] is None and captured[1][3] is None
        assert captured[1][4:] == (16, 6, True, 4.9, 1e-12, 28)


def test_moe_gating_top_k_fake_tensor_and_custom_ops(monkeypatch):
    """Verify ``validate_moe_gating_top_k_meta``, ``moe_gating_top_k_fake`` (with SymInt), and ``_custom_ops``."""
    ensure_registered_router_op()

    # Non-tensor guards directly on validate_moe_gating_top_k_meta
    x_cpu, _, ghi_cpu, _, _ = make_router_case(s_len=4, heads=2, d_head=16, num_experts=8)
    with pytest.raises(RuntimeError, match="required arguments must be tensors"):
        custom_ops.validate_moe_gating_top_k_meta("bad", ghi_cpu)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="gate_lo must be a tensor or None"):
        custom_ops.validate_moe_gating_top_k_meta(x_cpu, ghi_cpu, gate_lo="bad")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="expert_bias must be a tensor or None"):
        custom_ops.validate_moe_gating_top_k_meta(x_cpu, ghi_cpu, expert_bias="bad")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="route_scale must be finite in FP32"):
        custom_ops.validate_moe_gating_top_k_meta(x_cpu, ghi_cpu, num_experts=8, route_scale=10**400)
    with pytest.raises(RuntimeError, match="norm_eps must be finite and positive in FP32"):
        custom_ops.validate_moe_gating_top_k_meta(x_cpu, ghi_cpu, num_experts=8, norm_eps=10**400)

    mode = FakeTensorMode()
    with mode:
        x_2d = torch.empty((19, 3, 32), dtype=torch.bfloat16)
        ghi_2d = torch.empty((3 * 16, 32), dtype=torch.bfloat16)
        glo_2d = torch.empty((3 * 16, 32), dtype=torch.bfloat16)
        b_1d = torch.empty((3 * 16,), dtype=torch.float32)
        p_out, i_out = torch.ops.mindiesd.moe_gating_top_k(x_2d, ghi_2d, glo_2d, b_1d, 16, 6, True, 4.9, 1e-12, 28)
        assert tuple(p_out.shape) == (3, 19, 6) and p_out.dtype == torch.float32
        assert tuple(i_out.shape) == (3, 19, 6) and i_out.dtype == torch.int32

        # 3D gate_hi/gate_lo, 2D bias, and num_experts=0 auto-infer + Optional=None fast paths
        ghi_3d = torch.empty((3, 16, 32), dtype=torch.bfloat16)
        glo_3d = torch.empty((3, 16, 32), dtype=torch.bfloat16)
        b_2d = torch.empty((3, 16), dtype=torch.float32)
        p_3d, i_3d = torch.ops.mindiesd.moe_gating_top_k(x_2d, ghi_3d, glo_3d, b_2d, 0, 4, False, 1.0, 1e-6, 1)
        assert tuple(p_3d.shape) == (3, 19, 4) and tuple(i_3d.shape) == (3, 19, 4)

        p_min, i_min = torch.ops.mindiesd.moe_gating_top_k(x_2d, ghi_2d, None, None, 16, 6, True, 4.9, 1e-12, 28)
        assert tuple(p_min.shape) == (3, 19, 6) and tuple(i_min.shape) == (3, 19, 6)

    # SymInt symbolic shape propagation
    shape_env = ShapeEnv()
    sym_mode = FakeTensorMode(shape_env=shape_env)
    with sym_mode:
        s_sym = shape_env.create_unbacked_symint()
        torch._check(s_sym >= 1)
        torch._check(s_sym <= 1024)
        x_sym = torch.empty((s_sym, 3, 32), dtype=torch.bfloat16)
        ghi_sym = torch.empty((3 * 16, 32), dtype=torch.bfloat16)
        p_sym, i_sym = torch.ops.mindiesd.moe_gating_top_k(x_sym, ghi_sym, None, None, 16, 6, True, 4.9, 1e-12, 28)
        assert p_sym.shape == (3, s_sym, 6) and i_sym.shape == (3, s_sym, 6)

    # Negative cases covering every torch._check guard in validate_moe_gating_top_k_meta
    for bad_args, match_re in build_router_fake_tensor_negative_cases(mode):
        with mode, pytest.raises(RuntimeError, match=match_re):
            torch.ops.mindiesd.moe_gating_top_k(*bad_args)

    # Direct forwarding of mindiesd.layers._custom_ops.moe_gating_top_k preserves argument identity and order
    seen: list[tuple] = []
    fake_ns = SimpleNamespace(moe_gating_top_k=lambda *a: seen.append(a) or ("p", "i"))
    monkeypatch.setattr(torch.ops, "mindiesd", fake_ns, raising=False)
    fwd_x = torch.empty((2, 1, 16), dtype=torch.bfloat16)
    fwd_ghi = torch.empty((4, 16), dtype=torch.bfloat16)
    fwd_glo = torch.empty((4, 16), dtype=torch.bfloat16)
    fwd_bias = torch.empty((4,), dtype=torch.float32)
    res = custom_ops.moe_gating_top_k(fwd_x, fwd_ghi, fwd_glo, fwd_bias, 4, 2, False, 3.25, 1e-7, 7)
    assert res == ("p", "i") and len(seen) == 1
    fwd_args = seen[0]
    assert len(fwd_args) == 10
    assert fwd_args[0] is fwd_x
    assert fwd_args[1] is fwd_ghi
    assert fwd_args[2] is fwd_glo
    assert fwd_args[3] is fwd_bias
    assert fwd_args[4:] == (4, 2, False, 3.25, 1e-7, 7)


def test_assert_router_close_single_point_perturbation_and_coords():
    """Verify ``assert_router_close`` isolates max_abs limit and reports original rank coordinates on CPU."""
    # Small single-point perturbation (2e-4) passes rel_l2/cos/norm_ratio/matched_ratio
    # and must fail solely on the max_abs <= limit guard (with matched_row_max_abs_limit disabled).
    ref_p = torch.full((3, 513, 6), 0.8, dtype=torch.float32)
    ref_i = torch.arange(6, dtype=torch.int32).view(1, 1, 6).expand(3, 513, 6).contiguous()
    got_p = ref_p.clone()
    got_p[0, 0, 0] = 0.8 + 2e-4
    with pytest.raises(AssertionError, match=r"; max_abs=.* > limit="):
        assert_router_close(
            "SinglePoint_3_513_6",
            got_p,
            ref_i,
            ref_p,
            ref_i,
            num_experts=256,
            matched_row_max_abs_limit=None,
        )

    # Set-matched row with unsorted indices [7, 2] must report original rank 0 (expert 7), not sorted slot 1.
    ref_p_unsorted = torch.full((1, 513, 2), 0.8, dtype=torch.float32)
    ref_i_unsorted = torch.tensor([7, 2], dtype=torch.int32).view(1, 1, 2).expand(1, 513, 2).contiguous()
    got_p_unsorted = ref_p_unsorted.clone()
    got_p_unsorted[0, 0, 0] = 0.8 + 2e-4
    with pytest.raises(AssertionError, match=r"worst_coord=\(0, 0, 0\).*; max_abs=.* > limit="):
        assert_router_close(
            "UnsortedCoord_1_513_2",
            got_p_unsorted,
            ref_i_unsorted,
            ref_p_unsorted,
            ref_i_unsorted,
            num_experts=16,
            matched_row_max_abs_limit=None,
        )

    # Non-set-matched row must preserve its original rank coordinate without applying ci_order.
    got_i_mismatch = ref_i_unsorted.clone()
    got_i_mismatch[0, 0] = torch.tensor([7, 3], dtype=torch.int32)
    got_p_mismatch = ref_p_unsorted.clone()
    got_p_mismatch[0, 0, 1] = 0.8 + 2e-4
    with pytest.raises(AssertionError, match=r"worst_coord=\(0, 0, 1\).*; max_abs=.* > limit="):
        assert_router_close(
            "MismatchSetCoord_1_513_2",
            got_p_mismatch,
            got_i_mismatch,
            ref_p_unsorted,
            ref_i_unsorted,
            num_experts=16,
            min_ordered_match_rate=0.0,
            min_set_match_rate=0.0,
            matched_row_max_abs_limit=None,
        )


def test_compute_router_utilization_padded_cube_flops():
    """Verify HFU counts padded Cube mmad FLOPs (M=128, N=128, K=16) while MFU keeps logical FLOPs."""
    # General_S65536_H4_E60_K4: D=128, E=60 pads N from 60 -> 128 on Cube mmad
    u_e60 = compute_router_utilization(65536, 4, 128, 60, 28, 0.113, dual_bf16=True)
    expected_model = 2.0 * 4 * 65536 * 128 * 60
    expected_hw = 2.0 * 2.0 * 4 * 65536 * 128 * 128
    assert u_e60["model_flops"] == expected_model
    assert u_e60["hw_flops"] == expected_hw
    assert abs(u_e60["hfu_pct"] / u_e60["mfu_pct"] - (2.0 * 128.0 / 60.0)) < 1e-12

    # Unaligned S=129 -> 256, D=24 -> 32, E=257 -> 384 (Single-BF16 pass factor = 1)
    u_unaligned = compute_router_utilization(129, 3, 24, 257, 28, 1.0, dual_bf16=False)
    assert u_unaligned["model_flops"] == 2.0 * 3 * 129 * 24 * 257
    assert u_unaligned["hw_flops"] == 2.0 * 3 * 256 * 32 * 384

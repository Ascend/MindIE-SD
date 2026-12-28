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

"""CPU unit tests for internal Ascend 950 W4A4/W8A8 ``local_moe_ffn_mixed_w4a4_w8a8`` operator."""

from __future__ import annotations

import importlib
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import mindiesd
import mindiesd.layers as layers_pkg
import mindiesd.layers.mhmoe as mhmoe_pkg
from mindiesd.layers._custom_ops import (
    local_moe_ffn_mixed_w4a4_w8a8 as local_moe_ffn_mixed_w4a4_w8a8_op,
)
from mindiesd.layers.mhmoe import (
    is_local_moe_ffn_mixed_w4a4_w8a8_supported,
    local_moe_ffn_mixed_w4a4_w8a8,
)
from mindiesd.layers.mhmoe.mhmoe_common import (
    _ACLNN_AVAILABLE_CACHE,
    _DEVICE_GROUPS_CACHE,
    probe_device_num_groups,
)
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice
from tests.ops.local_moe_ffn_mixed_w4a4_w8a8.local_moe_ffn_mixed_w4a4_w8a8_test_common import (
    _assert_close as npu_assert_close,
)
from tests.UT.layers.mhmoe.mhmoe_cpu_common import (
    bf16_routed_and_dense_ref as _bf16_routed_and_dense_ref,
    build_mixed_fake_tensor_negative_cases,
    ensure_registered_mixed_op as _ensure_registered_mixed_op,
    make_4d_routed_weights_h1,
    make_bf16_case as _make_bf16_case,
    make_mixed_fake_tensor_suite,
    routed_only_weights,
    slice_shared_weights,
)
from tests.UT.layers.mhmoe.mhmoe_d512_cpu_common import (
    build_mixed_d512_fake_tensor_negative_cases,
    make_mixed_d512_fake_tensor_suite,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    D512_K_EXP_FP4,
    D512_K_EXP_SCALE,
    D512_K_HEAD_FP4,
    D512_K_HEAD_SCALE,
    D512_K_SH_SCALE,
    D512_TOP_K,
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    K_EXP_FP4,
    K_EXP_SCALE,
    K_HEAD_FP4,
    K_HEAD_SCALE,
    K_SH_SCALE,
    dequantize_mxfp4_to_f32,
    dequantize_mxfp8_to_f32,
    encode_f32_to_e4m3fn_u8,
    pack_fp4_e2m1,
    quantize_local_moe_ffn_mixed_w4a4_w8a8_weights,
    quantize_mxfp4_act_clip725,
    quantize_mxfp4_tensor,
    quantize_mxfp8_act_ocp,
    quantize_mxfp8_tensor,
    routed_weight_args,
    shared_weight_args,
    torch_dense_moe_ffn_w8a8_ref,
    torch_routed_moe_ffn_w4a4_ref,
    unpack_e4m3fn_u8_to_f32,
    unpack_fp4_e2m1_to_f32,
    weights_nbytes,
    weights_to_device,
)

common_mod = importlib.import_module("mindiesd.layers.mhmoe.mhmoe_common")
op_mod = importlib.import_module("mindiesd.layers.mhmoe.local_moe_ffn")


def test_internal_only_and_minimal_exports():
    for symbol in (
        "local_moe_ffn_mixed_w4a4_w8a8",
        "is_local_moe_ffn_mixed_w4a4_w8a8_supported",
        "LocalMoeFfnMixedW4a4W8a8Weights",
        "quantize_local_moe_ffn_mixed_w4a4_w8a8_weights",
    ):
        assert not hasattr(mindiesd, symbol)
        assert not hasattr(layers_pkg, symbol)
    assert not hasattr(mhmoe_pkg, "LocalMoeFfnBf16Weights")
    assert not hasattr(mhmoe_pkg, "LocalMoeFfnMixedW4a4W8a8Weights")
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


def test_mixed_quantizer_primitives_and_bundle():
    vals = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, -7.5],
        dtype=torch.float32,
    )
    assert torch.equal(
        unpack_fp4_e2m1_to_f32(pack_fp4_e2m1(vals)),
        torch.tensor(
            [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 6.0, -6.0],
            dtype=torch.float32,
        ),
    )

    f8_in = torch.tensor([0.0, -0.0, 1.0 / 512.0, 0.015625, 1.5, 448.0, -600.0], dtype=torch.float32)
    f8_u8 = encode_f32_to_e4m3fn_u8(f8_in)
    assert int(f8_u8[1].item()) == 0x80 and int(f8_u8[5].item()) == 0x7E and int(f8_u8[6].item()) == 0xFE
    f8_back = unpack_e4m3fn_u8_to_f32(f8_u8)
    assert torch.allclose(f8_back[:6], f8_in[:6], atol=1e-6) and float(f8_back[6].item()) == -448.0

    gen = torch.Generator(device="cpu").manual_seed(11)
    w = torch.randn((4, 64), generator=gen) * 0.2
    for mode_name in ("clip725", "mse", "ocp"):
        q4, s4 = quantize_mxfp4_tensor(w, mode=mode_name, chunk_rows=2)
        deq4 = dequantize_mxfp4_to_f32(q4, s4)
        assert torch.nn.functional.cosine_similarity(deq4.reshape(-1), w.reshape(-1), dim=0).item() > 0.94
        q4_c1, s4_c1 = quantize_mxfp4_tensor(w, mode=mode_name, chunk_rows=1)
        assert torch.equal(q4_c1, q4) and torch.equal(s4_c1, s4)

    q8, s8 = quantize_mxfp8_tensor(w, chunk_rows=2)
    deq8 = dequantize_mxfp8_to_f32(q8, s8)
    assert torch.nn.functional.cosine_similarity(deq8.reshape(-1), w.reshape(-1), dim=0).item() > 0.998
    q8_c1, s8_c1 = quantize_mxfp8_tensor(w, chunk_rows=1)
    assert torch.equal(q8_c1, q8) and torch.equal(s8_c1, s8)

    qa4, sa4, da4 = quantize_mxfp4_act_clip725(w, via_bf16=True)
    qa8, sa8, da8 = quantize_mxfp8_act_ocp(w)
    assert qa4.shape == (4, 32) and sa4.shape == (4, 2) and da4.shape == (4, 64)
    assert qa8.shape == (4, 64) and sa8.shape == (4, 2) and da8.shape == (4, 64)

    for bad_chunk in (-1, 0, True, False):
        with pytest.raises(ParametersInvalid, match="chunk_rows must be a positive int"):
            quantize_mxfp4_tensor(torch.ones((1, 32), dtype=torch.float32), chunk_rows=bad_chunk)
        with pytest.raises(ParametersInvalid, match="chunk_rows must be a positive int"):
            quantize_mxfp8_tensor(torch.ones((1, 32), dtype=torch.float32), chunk_rows=bad_chunk)


def test_e8m0_special_codes_raw_bytes_mxfp4_and_mxfp8():
    """Verify OCP MX v1.0 Table 7 E8M0 raw bytes (0x00, 0x01, 0xfe, 0xff) on MXFP4 and MXFP8."""
    raw_scales = torch.tensor([[0x00], [0x01], [0xFE], [0xFF]], dtype=torch.uint8)

    q4_two = torch.full((4, 16), 0x44, dtype=torch.uint8)
    q4_two[2, :] = 0x22
    deq4 = dequantize_mxfp4_to_f32(q4_two, raw_scales)
    assert torch.equal(deq4[0], torch.full((32,), math.ldexp(1.0, -126), dtype=torch.float32))
    assert torch.equal(deq4[1], torch.full((32,), math.ldexp(1.0, -125), dtype=torch.float32))
    assert torch.equal(deq4[2], torch.full((32,), math.ldexp(1.0, 127), dtype=torch.float32))
    assert bool(torch.isnan(deq4[3]).all().item())

    q4_one = torch.full((4, 16), 0x22, dtype=torch.uint8)
    deq4_one = dequantize_mxfp4_to_f32(q4_one, raw_scales)
    assert torch.equal(deq4_one[0], torch.full((32,), math.ldexp(1.0, -127), dtype=torch.float32))
    assert torch.equal(deq4_one[1], torch.full((32,), math.ldexp(1.0, -126), dtype=torch.float32))
    assert torch.equal(deq4_one[2], torch.full((32,), math.ldexp(1.0, 127), dtype=torch.float32))
    assert bool(torch.isnan(deq4_one[3]).all().item())

    q8_two = torch.full((4, 32), 0x40, dtype=torch.uint8)
    q8_two[2, :] = 0x38
    deq8 = dequantize_mxfp8_to_f32(q8_two, raw_scales)
    assert torch.equal(deq8[0], torch.full((32,), math.ldexp(1.0, -126), dtype=torch.float32))
    assert torch.equal(deq8[1], torch.full((32,), math.ldexp(1.0, -125), dtype=torch.float32))
    assert torch.equal(deq8[2], torch.full((32,), math.ldexp(1.0, 127), dtype=torch.float32))
    assert bool(torch.isnan(deq8[3]).all().item())

    q8_one = torch.full((4, 32), 0x38, dtype=torch.uint8)
    deq8_one = dequantize_mxfp8_to_f32(q8_one, raw_scales)
    assert torch.equal(deq8_one[0], torch.full((32,), math.ldexp(1.0, -127), dtype=torch.float32))
    assert torch.equal(deq8_one[1], torch.full((32,), math.ldexp(1.0, -126), dtype=torch.float32))
    assert torch.equal(deq8_one[2], torch.full((32,), math.ldexp(1.0, 127), dtype=torch.float32))
    assert bool(torch.isnan(deq8_one[3]).all().item())


def test_mixed_w4a4_w8a8_reference_accuracy_and_row_chunk():
    group_sizes = (3, 0, 2)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=6, heads=2, num_experts=4, shared_group_sizes=group_sizes, seed=7
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    mr_f16 = torch_routed_moe_ffn_w4a4_ref(x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, *routed_weight_args(qw))
    ms_w8 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw), group_sizes)
    bf_r, bf_s = _bf16_routed_and_dense_ref(
        x, probs.to(torch.bfloat16), idx, 4, wg, wu, wd, x_sh, wsh1, wsh2, group_sizes
    )
    assert torch.nn.functional.cosine_similarity(mr_f16.float().reshape(-1), bf_r.float().reshape(-1), dim=0) > 0.94
    assert torch.nn.functional.cosine_similarity(ms_w8.float().reshape(-1), bf_s.float().reshape(-1), dim=0) > 0.995

    mr_f32 = torch_routed_moe_ffn_w4a4_ref(
        x, probs.to(torch.bfloat16), idx, 4, *routed_weight_args(qw), swiglu_dtype="f32"
    )
    assert torch.nn.functional.cosine_similarity(mr_f16.float().reshape(-1), mr_f32.float().reshape(-1), dim=0) > 0.999

    qw_n1 = slice_shared_weights(qw, 1)
    s_n1 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n1))
    for bad_chunk in (-1, 0, True, False):
        with pytest.raises(ParametersInvalid, match="row_chunk must be a positive int"):
            torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw), group_sizes, row_chunk=bad_chunk)
    assert torch.allclose(
        torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw), group_sizes, row_chunk=1).float(),
        ms_w8.float(),
        atol=2**-7,
        rtol=2**-7,
    )
    assert torch.allclose(
        torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw_n1), row_chunk=1).float(),
        s_n1.float(),
        atol=2**-7,
        rtol=2**-7,
    )


def test_num_aic_hardware_limit_and_mocked_a5_dispatch_mixed(monkeypatch):
    _DEVICE_GROUPS_CACHE.clear()
    monkeypatch.setenv("LOCAL_MOE_FFN_MIXED_W4A4_W8A8_NUM_GROUPS", "16")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2)
    qw_routed = routed_only_weights(qw)

    with pytest.raises(ParametersInvalid, match="requires Ascend 950"):
        local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw)

    assert weights_nbytes(qw) > weights_nbytes(qw_routed) > 0
    qw_copy = weights_to_device(qw, "cpu")
    assert weights_nbytes(qw_copy) == weights_nbytes(qw) and qw_copy["w_gate"].is_contiguous()

    fake_dev = SimpleNamespace(type="npu", index=0)
    captured: dict[str, tuple] = {}
    captured_aic: list[int] = []
    probe_state = {"fail": True}

    def _flaky_props(_idx):
        if probe_state["fail"]:
            raise RuntimeError("transient device probe error")
        return SimpleNamespace(cube_core_num=28, vector_core_num=56)

    fake_npu_flaky = SimpleNamespace(
        is_available=lambda: True, current_device=lambda: 0, get_device_properties=_flaky_props
    )

    def _fake_op(*op_args):
        captured["args"] = op_args
        captured_aic.append(op_args[16])
        sh_rows = 0 if op_args[10] is None else int(op_args[10].shape[0])
        return torch.zeros_like(op_args[0]), torch.empty((sh_rows, D_HIDDEN_SHARED), dtype=torch.bfloat16)

    with (
        patch.object(torch, "npu", fake_npu_flaky, create=True),
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "is_op_backend_available", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(op_mod, "_local_moe_ffn_mixed_w4a4_w8a8_op", side_effect=_fake_op),
    ):
        assert probe_device_num_groups(0) is None and 0 not in _DEVICE_GROUPS_CACHE
        with pytest.raises(ParametersInvalid, match="failed to probe Ascend 950 device core topology"):
            local_moe_ffn_mixed_w4a4_w8a8(
                x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), num_aic=28, **qw
            )
        assert 0 not in _DEVICE_GROUPS_CACHE

        probe_state["fail"] = False
        # Positional + keyword raw tensor path
        out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8(
            x,
            probs.to(torch.bfloat16),
            idx.to(torch.int64),
            4,
            *routed_weight_args(qw),
            x_shared=x_sh,
            w_shared_fc1=qw["w_shared_fc1"],
            w_shared_fc1_scale=qw["w_shared_fc1_scale"],
            w_shared_fc2=qw["w_shared_fc2"],
            w_shared_fc2_scale=qw["w_shared_fc2_scale"],
            shared_group_sizes=(3, 2, 1),
        )
        assert (
            len(captured["args"]) == 17 and out_r.shape == x.shape and out_s is not None and out_s.shape == x_sh.shape
        )
        assert captured["args"][1].dtype == torch.float32 and captured["args"][2].dtype == torch.int32
        assert captured["args"][4] is qw["w_gate"] and captured["args"][11] is qw["w_shared_fc1"]
        assert captured["args"][15] == [3, 2, 1] and captured["args"][16] == 28

        # Pure routed (x_shared=None) returns (out_routed, None)
        out_r_only, out_s_none = local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 4, num_aic=16, **qw_routed)
        assert out_r_only.shape == x.shape and out_s_none is None
        assert captured["args"][10:16] == (None, None, None, None, None, None)

        # 2D x + 4D routed weights zero-copy
        x2, p2, i2, _, _, _, xsh2, _, _ = _make_bf16_case(
            s_len=5, heads=1, num_experts=4, shared_group_sizes=(6,), routed_4d=True, x_2d=True, topk_2d=True
        )
        qw4 = make_4d_routed_weights_h1(qw)
        r2, s2 = local_moe_ffn_mixed_w4a4_w8a8(x2, p2, i2, 4, x_shared=xsh2, shared_group_sizes=(6,), **qw4)
        assert r2.shape == (5, D_HEAD) and s2 is not None and s2.shape == (6, D_HIDDEN_SHARED)
        assert (
            captured["args"][0].data_ptr() == x2.data_ptr()
            and captured["args"][4].data_ptr() == qw4["w_gate"].data_ptr()
        )
        assert captured_aic == [28, 16, 28]

        # Weight type & num_aic guards
        with pytest.raises(ParametersInvalid, match="w_gate must be a torch.Tensor"):
            local_moe_ffn_mixed_w4a4_w8a8(
                x,
                probs,
                idx,
                4,
                "bad",
                qw["w_gate_scale"],
                qw["w_up"],
                qw["w_up_scale"],
                qw["w_down"],
                qw["w_down_scale"],  # type: ignore[arg-type]
            )
        # Routing dtype parity: float/bool indices and integer probs fail BEFORE invoking underlying op
        calls_before = len(captured_aic)
        for bad_probs, bad_idx, err_pat in (
            (probs, idx.to(torch.float32) + 0.9, "non-bool integer"),
            (probs, idx.ne(0), "non-bool integer"),
            (torch.ones_like(idx), idx, "floating-point"),
        ):
            assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, bad_probs, bad_idx, 4, **qw_routed)
            with pytest.raises(ParametersInvalid, match=err_pat):
                local_moe_ffn_mixed_w4a4_w8a8(x, bad_probs, bad_idx, 4, **qw_routed)
        assert len(captured_aic) == calls_before
        with pytest.raises(ParametersInvalid, match=r"num_aic <= 28.*device limit=28"):
            local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 4, num_aic=29, **qw_routed)
    _DEVICE_GROUPS_CACHE.clear()


def test_is_supported_and_aclnn_backend_availability_mixed(tmp_path, monkeypatch):
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2)
    qw_n1 = slice_shared_weights(qw, 1)
    qw_routed = routed_only_weights(qw)

    assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
        x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw
    )

    custom_lib = tmp_path / "custom_vendor" / "op_api" / "lib" / "libcust_opapi.so"
    custom_lib.parent.mkdir(parents=True)
    custom_lib.write_bytes(b"")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path / "custom_vendor"))
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)

    fake_dev = SimpleNamespace(type="npu", index=0)
    fake_schema = SimpleNamespace(local_moe_ffn_mixed_w4a4_w8a8=object())

    # Regression: torch.ops schema present, but libcust_opapi.so missing ACLNN GetWorkspaceSize symbol
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=SimpleNamespace(aclnnLocalMoeFfnMixedW4a4W8a8=object())),
    ):
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 4, **qw_routed)
        with pytest.raises(ParametersInvalid, match="operator backend is unavailable"):
            local_moe_ffn_mixed_w4a4_w8a8(x, probs, idx, 4, **qw_routed)
        assert not _ACLNN_AVAILABLE_CACHE

    valid_handle = SimpleNamespace(
        aclnnLocalMoeFfnMixedW4a4W8a8=object(),
        aclnnLocalMoeFfnMixedW4a4W8a8GetWorkspaceSize=object(),
    )
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=valid_handle),
    ):
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw
        )
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 4, num_aic=28, **qw_routed)
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x, probs, idx, 4, x_shared=torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16), **qw_n1
        )
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 4, num_aic=29, **qw_routed)
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x, probs, idx, 4, **qw)
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x,
            probs,
            idx,
            4,
            "bad",
            qw["w_gate_scale"],
            qw["w_up"],
            qw["w_up_scale"],
            qw["w_down"],
            qw["w_down_scale"],  # type: ignore[arg-type]
        )
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x, probs, torch.empty((2, 8, 5), dtype=torch.int32), 4, **qw_routed
        )
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(5,), **qw
        )
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x,
            probs,
            idx,
            4,
            x_shared=torch.empty((28 * 20 * 128 + 1, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            **qw_n1,
        )
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()


def test_custom_op_wrapper_and_fake_tensor():
    op = _ensure_registered_mixed_op()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2)

    with FakeTensorMode():
        ft = make_mixed_fake_tensor_suite()
        fx, fp, fi, fxsh, fxsh0 = ft["fx"], ft["fp"], ft["fi"], ft["fxsh"], ft["fxsh0"]
        routed3 = (ft["fwgq"], ft["fwgs"], ft["fwuq"], ft["fwus"], ft["fwdq"], ft["fwds"])
        routed4 = (ft["fwgq4"], ft["fwgs4"], ft["fwuq4"], ft["fwus4"], ft["fwdq4"], ft["fwds4"])

        for n_sh, gsizes in ((1, None), (2, [6]), (3, [4, 2]), (4, [3, 2, 1])):
            sh = (
                torch.empty((n_sh, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.uint8),
                torch.empty((n_sh, 2 * D_INTER_SHARED, K_SH_SCALE), dtype=torch.uint8),
                torch.empty((n_sh, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.uint8),
                torch.empty((n_sh, D_HIDDEN_SHARED, K_EXP_SCALE), dtype=torch.uint8),
            )
            out_r, out_s = op(fx, fp, fi, 4, *routed3, fxsh, *sh, gsizes, 28)
            assert tuple(out_r.shape) == (8, 2, D_HEAD) and tuple(out_s.shape) == (6, D_HIDDEN_SHARED)
            out_r4, out_s4 = op(fx, fp, fi, 4, *routed4, fxsh, *sh, gsizes, 28)
            assert tuple(out_r4.shape) == (8, 2, D_HEAD) and tuple(out_s4.shape) == (6, D_HIDDEN_SHARED)

        sh1 = (ft["fwsh1q_1"], ft["fwsh1s_1"], ft["fwsh2q_1"], ft["fwsh2s_1"])
        mr0, ms0 = op(fx, fp, fi, 4, *routed3, fxsh0, *sh1, None, 28)
        assert tuple(mr0.shape) == (8, 2, D_HEAD) and tuple(ms0.shape) == (0, D_HIDDEN_SHARED)

        fx2, fp2, fi2 = ft["fx2"], ft["fp2"], ft["fi2"]
        routed_h1 = tuple(t[:4] for t in routed3)
        routed_h1_4d = (
            ft["fwgq"][:4].view(1, 4, D_EXPERT, K_HEAD_FP4),
            ft["fwgs"][:4].view(1, 4, D_EXPERT, K_HEAD_SCALE),
            ft["fwuq"][:4].view(1, 4, D_EXPERT, K_HEAD_FP4),
            ft["fwus"][:4].view(1, 4, D_EXPERT, K_HEAD_SCALE),
            ft["fwdq"][:4].view(1, 4, D_HEAD, K_EXP_FP4),
            ft["fwds"][:4].view(1, 4, D_HEAD, K_EXP_SCALE),
        )
        mr2, ms2 = op(fx2, fp2, fi2, 4, *routed_h1, None, None, None, None, None, None, 28)
        assert tuple(mr2.shape) == (8, D_HEAD) and tuple(ms2.shape) == (0, D_HIDDEN_SHARED)
        mr2_3d, _ = op(
            fx2, fp2.unsqueeze(0), fi2.unsqueeze(0), 4, *routed_h1_4d, None, None, None, None, None, None, 28
        )
        assert tuple(mr2_3d.shape) == (8, D_HEAD)

        for bad_args in build_mixed_fake_tensor_negative_cases(fx, fp, fi, *routed3, fxsh, *sh1):
            with pytest.raises(RuntimeError):
                op(*bad_args)

    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shared_n1 = [t[:1] for t in shared_weight_args(qw)]
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        fx_sym = fake_mode.from_tensor(x, static_shapes=False, source=ConstantSource("x"))
        fxsh_sym = fake_mode.from_tensor(x_sh, static_shapes=False, source=ConstantSource("x_sh"))
        routed_sym = [fake_mode.from_tensor(t, static_shapes=True) for t in routed_weight_args(qw)]
        shared_sym = [fake_mode.from_tensor(t, static_shapes=True) for t in shared_n1]
        out_rs, out_ss = op(
            fx_sym,
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.float32),
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.int32),
            4,
            *routed_sym,
            fxsh_sym,
            *shared_sym,
            None,
            28,
        )
        assert isinstance(out_rs.shape[0], torch.SymInt) and isinstance(out_ss.shape[0], torch.SymInt)
        assert out_rs.shape[0] == fx_sym.shape[0] and out_ss.shape[0] == fxsh_sym.shape[0]

    called = {}

    def _stub(*args):
        called["n"] = len(args)
        return x, x_sh

    with patch.object(torch.ops, "mindiesd", SimpleNamespace(local_moe_ffn_mixed_w4a4_w8a8=_stub), create=True):
        raw_t = (*routed_weight_args(qw), x_sh, *shared_weight_args(qw))
        out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8_op(x, probs, idx, 4, *raw_t, [3, 2, 1])
        assert called["n"] == 17 and out_r is x and out_s is x_sh


def test_assert_close_single_point_perturbation_and_guards():
    ref = torch.ones((513, 3, D_HEAD), dtype=torch.bfloat16)
    metrics = npu_assert_close("exact_ones", ref.clone(), ref)
    assert metrics["matched_ratio"] == 1.0 and metrics["max_abs"] == 0.0 and metrics["norm_ratio"] == 1.0

    got_single = ref.clone()
    got_single[0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="max_abs="):
        npu_assert_close("single_point_drop", got_single, ref)

    got_spread = ref.clone()
    got_spread[:10] = 1.05
    with pytest.raises(AssertionError, match="matched_ratio="):
        npu_assert_close("spread_mismatch", got_spread, ref, rel_l2_tol=1e-1)

    got_scaled = (ref.float() * 1.02).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="norm_ratio="):
        npu_assert_close("norm_scaled", got_scaled, ref, rel_l2_tol=1e-1, atol=0.1, rtol=0.1)

    with pytest.raises(AssertionError, match="contiguous"):
        npu_assert_close("non_contig", ref.transpose(0, 1), ref.transpose(0, 1).contiguous())
    got_nan = ref.clone()
    got_nan[0, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="nonfinite"):
        npu_assert_close("nan_val", got_nan, ref)
    with pytest.raises(AssertionError, match="shape mismatch"):
        npu_assert_close("shape_bad", ref[:10], ref)
    with pytest.raises(AssertionError, match="dtype mismatch"):
        npu_assert_close("dtype_bad", ref.float(), ref)

    # Per-element ULP threshold: tied max_abs=0.125 at ref=16 (limit=4.0) vs ref=0 (limit=0.1) in both permutations
    ref_ulp = torch.full((1, D512_HEAD), 16.0, dtype=torch.bfloat16)
    ref_ulp[0, 1] = 0.0
    got_ulp = ref_ulp.clone()
    got_ulp[0, 0] = 16.125
    got_ulp[0, 1] = 0.125
    ref_ulp_swap = ref_ulp.clone()
    ref_ulp_swap[0, 0], ref_ulp_swap[0, 1] = ref_ulp[0, 1], ref_ulp[0, 0]
    got_ulp_swap = got_ulp.clone()
    got_ulp_swap[0, 0], got_ulp_swap[0, 1] = got_ulp[0, 1], got_ulp[0, 0]
    got_valid_only = ref_ulp.clone()
    got_valid_only[0, 0] = 16.125
    for large_flag in (False, True):
        with pytest.raises(AssertionError, match=r"worst_coord=\(0, 1\).*limit=0\.1"):
            npu_assert_close(f"mixed_ulp_perm1_large{large_flag}", got_ulp, ref_ulp, large=large_flag)
        with pytest.raises(AssertionError, match=r"worst_coord=\(0, 0\).*limit=0\.1"):
            npu_assert_close(f"mixed_ulp_perm2_large{large_flag}", got_ulp_swap, ref_ulp_swap, large=large_flag)
        ok_m = npu_assert_close(f"mixed_ulp_valid_only_large{large_flag}", got_valid_only, ref_ulp, large=large_flag)
        assert ok_m["max_abs"] == pytest.approx(0.125) and ok_m["limit"] == pytest.approx(4.0)


def test_mixed_w4a4_w8a8_d512_reference_accuracy():
    group_sizes = (3, 0, 2)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=19
    )
    qw = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg, wu, wd, wsh1, wsh2, routed_mode="clip725")

    mr_f16 = torch_routed_moe_ffn_w4a4_ref(x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, *routed_weight_args(qw))
    ms_w8 = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw), group_sizes)
    bf_r, bf_s = _bf16_routed_and_dense_ref(
        x, probs.to(torch.bfloat16), idx, 4, wg, wu, wd, x_sh, wsh1, wsh2, group_sizes
    )
    assert mr_f16.shape == (4, 2, D512_HEAD) and ms_w8.shape == (5, D512_HIDDEN_SHARED)
    assert torch.nn.functional.cosine_similarity(mr_f16.float().reshape(-1), bf_r.float().reshape(-1), dim=0) > 0.94
    assert torch.nn.functional.cosine_similarity(ms_w8.float().reshape(-1), bf_s.float().reshape(-1), dim=0) > 0.995

    mr_f32 = torch_routed_moe_ffn_w4a4_ref(
        x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, *routed_weight_args(qw), swiglu_dtype="f32"
    )
    assert torch.nn.functional.cosine_similarity(mr_f16.float().reshape(-1), mr_f32.float().reshape(-1), dim=0) > 0.999


def test_d512_dispatch_and_aclnn_symbol_isolation(tmp_path, monkeypatch):
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()
    x256, p256, i256, wg256, wu256, wd256, _, _, _ = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, with_shared=False, d_head=D_HEAD, seed=21
    )
    qw256 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg256, wu256, wd256)
    x512, p512, i512, wg512, wu512, wd512, xsh512, wsh1_512, wsh2_512 = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, shared_group_sizes=(3, 2, 1), d_head=D512_HEAD, seed=22
    )
    qw512 = quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(wg512, wu512, wd512, wsh1_512, wsh2_512)
    qw512_routed = routed_only_weights(qw512)

    custom_lib = tmp_path / "custom_vendor" / "op_api" / "lib" / "libcust_opapi.so"
    custom_lib.parent.mkdir(parents=True)
    custom_lib.write_bytes(b"")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path / "custom_vendor"))
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)

    fake_dev = SimpleNamespace(type="npu", index=0)
    fake_schema = SimpleNamespace(local_moe_ffn_mixed_w4a4_w8a8=object())

    # Only d256 ACLNN symbol present -> d256 supported, d512 rejected cleanly
    d256_only_handle = SimpleNamespace(
        aclnnLocalMoeFfnMixedW4a4W8a8=object(),
        aclnnLocalMoeFfnMixedW4a4W8a8GetWorkspaceSize=object(),
    )
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=d256_only_handle),
    ):
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x256, p256, i256, 4, **qw256)
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x512, p512, i512, 4, **qw512_routed)
        with pytest.raises(ParametersInvalid, match="aclnnLocalMoeFfnMixedW4a4W8a8D512"):
            local_moe_ffn_mixed_w4a4_w8a8(x512, p512, i512, 4, **qw512_routed)

    # Only d512 ACLNN symbol present -> d512 supported & dispatches, d256 rejected cleanly
    _ACLNN_AVAILABLE_CACHE.clear()
    d512_only_handle = SimpleNamespace(
        aclnnLocalMoeFfnMixedW4a4W8a8D512=object(),
        aclnnLocalMoeFfnMixedW4a4W8a8D512GetWorkspaceSize=object(),
    )
    captured: dict[str, tuple] = {}

    def _fake_d512_op(*op_args):
        captured["args"] = op_args
        sh_rows = 0 if op_args[10] is None else int(op_args[10].shape[0])
        return torch.zeros_like(op_args[0]), torch.empty((sh_rows, D512_HIDDEN_SHARED), dtype=torch.bfloat16)

    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=d512_only_handle),
        patch.object(op_mod, "_local_moe_ffn_mixed_w4a4_w8a8_op", side_effect=_fake_d512_op),
    ):
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x256, p256, i256, 4, **qw256)
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(
            x512, p512, i512, 4, x_shared=xsh512, shared_group_sizes=(3, 2, 1), **qw512
        )
        assert is_local_moe_ffn_mixed_w4a4_w8a8_supported(x512, p512, i512, 4, **qw512_routed)
        out_r, out_s = local_moe_ffn_mixed_w4a4_w8a8(
            x512, p512, i512, 4, x_shared=xsh512, shared_group_sizes=(3, 2, 1), **qw512
        )
        assert out_r.shape == x512.shape and out_s is not None and out_s.shape == xsh512.shape
        assert len(captured["args"]) == 17 and captured["args"][16] == 28

        # Unsupported d_head fails fast
        x_bad = torch.empty((4, 2, 384), dtype=torch.bfloat16)
        assert not is_local_moe_ffn_mixed_w4a4_w8a8_supported(x_bad, p512, i512, 4, **qw512_routed)
        with pytest.raises(ParametersInvalid, match="last dim in \\(256, 512\\)"):
            local_moe_ffn_mixed_w4a4_w8a8(x_bad, p512, i512, 4, **qw512_routed)
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()


def test_d512_fake_tensor_positive_negative_and_symint():
    op = _ensure_registered_mixed_op()

    with FakeTensorMode():
        ft = make_mixed_d512_fake_tensor_suite()
        fx, fp, fi, fxsh, fxsh0 = ft["fx"], ft["fp"], ft["fi"], ft["fxsh"], ft["fxsh0"]
        routed3 = (ft["fwgq"], ft["fwgs"], ft["fwuq"], ft["fwus"], ft["fwdq"], ft["fwds"])
        routed4 = (ft["fwgq4"], ft["fwgs4"], ft["fwuq4"], ft["fwus4"], ft["fwdq4"], ft["fwds4"])

        for n_sh, gsizes in ((1, None), (2, [6]), (3, [4, 2]), (4, [3, 2, 1])):
            sh = (
                torch.empty((n_sh, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
                torch.empty((n_sh, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
                torch.empty((n_sh, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
                torch.empty((n_sh, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
            )
            out_r, out_s = op(fx, fp, fi, 4, *routed3, fxsh, *sh, gsizes, 28)
            assert tuple(out_r.shape) == (8, 2, D512_HEAD) and tuple(out_s.shape) == (6, D512_HIDDEN_SHARED)
            out_r4, out_s4 = op(fx, fp, fi, 4, *routed4, fxsh, *sh, gsizes, 28)
            assert tuple(out_r4.shape) == (8, 2, D512_HEAD) and tuple(out_s4.shape) == (6, D512_HIDDEN_SHARED)

        sh1 = (ft["fwsh1q_1"], ft["fwsh1s_1"], ft["fwsh2q_1"], ft["fwsh2s_1"])
        mr0, ms0 = op(fx, fp, fi, 4, *routed3, fxsh0, *sh1, None, 28)
        assert tuple(mr0.shape) == (8, 2, D512_HEAD) and tuple(ms0.shape) == (0, D512_HIDDEN_SHARED)

        # 2D x + pure-routed + 2M sequence-length ceiling (S=2,097,152, H=2, M_max=96 @ G=28)
        fx2, fp2, fi2 = ft["fx2"], ft["fp2"], ft["fi2"]
        routed_h1 = tuple(t[:4] for t in routed3)
        mr2, ms2 = op(fx2, fp2, fi2, 4, *routed_h1, None, None, None, None, None, None, 28)
        assert tuple(mr2.shape) == (8, D512_HEAD) and tuple(ms2.shape) == (0, D512_HIDDEN_SHARED)

        mr_2m, ms_2m = op(
            torch.empty((2_097_152, 2, D512_HEAD), dtype=torch.bfloat16),
            torch.empty((2, 2_097_152, D512_TOP_K), dtype=torch.float32),
            torch.empty((2, 2_097_152, D512_TOP_K), dtype=torch.int32),
            4,
            *routed3,
            torch.empty((28 * 96 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            *sh1,
            None,
            28,
        )
        assert tuple(mr_2m.shape) == (2_097_152, 2, D512_HEAD)
        assert tuple(ms_2m.shape) == (28 * 96 * 128, D512_HIDDEN_SHARED)

        for bad_args in build_mixed_d512_fake_tensor_negative_cases(fx, fp, fi, *routed3, fxsh, *sh1):
            with pytest.raises(RuntimeError):
                op(*bad_args)

        with pytest.raises(RuntimeError, match="sum to M_sh"):
            op(
                fx,
                fp,
                fi,
                4,
                *routed3,
                torch.empty((1, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
                torch.empty((4, 2 * D512_INTER_SHARED, D512_HIDDEN_SHARED), dtype=torch.uint8),
                torch.empty((4, 2 * D512_INTER_SHARED, D512_K_SH_SCALE), dtype=torch.uint8),
                torch.empty((4, D512_HIDDEN_SHARED, D512_INTER_SHARED), dtype=torch.uint8),
                torch.empty((4, D512_HIDDEN_SHARED, D512_K_EXP_SCALE), dtype=torch.uint8),
                [(1 << 63) - 1, (1 << 63) - 1, 3],
                28,
            )

    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    x512 = torch.empty((4, 2, D512_HEAD), dtype=torch.bfloat16)
    xsh512 = torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16)
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        ft_sym = make_mixed_d512_fake_tensor_suite()
        fx_sym = fake_mode.from_tensor(x512, static_shapes=False, source=ConstantSource("x512"))
        fxsh_sym = fake_mode.from_tensor(xsh512, static_shapes=False, source=ConstantSource("xsh512"))
        routed_sym = (ft_sym["fwgq"], ft_sym["fwgs"], ft_sym["fwuq"], ft_sym["fwus"], ft_sym["fwdq"], ft_sym["fwds"])
        shared_sym = (ft_sym["fwsh1q_1"], ft_sym["fwsh1s_1"], ft_sym["fwsh2q_1"], ft_sym["fwsh2s_1"])
        out_rs, out_ss = op(
            fx_sym,
            torch.empty((2, fx_sym.size(0), D512_TOP_K), dtype=torch.float32),
            torch.empty((2, fx_sym.size(0), D512_TOP_K), dtype=torch.int32),
            4,
            *routed_sym,
            fxsh_sym,
            *shared_sym,
            None,
            28,
        )
        assert isinstance(out_rs.shape[0], torch.SymInt) and isinstance(out_ss.shape[0], torch.SymInt)
        assert out_rs.shape[0] == fx_sym.shape[0] and out_ss.shape[0] == fxsh_sym.shape[0]
        assert int(out_rs.shape[2]) == D512_HEAD and int(out_ss.shape[1]) == D512_HIDDEN_SHARED

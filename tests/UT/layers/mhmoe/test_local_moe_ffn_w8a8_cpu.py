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

"""CPU unit tests for internal Ascend 950 W8A8 (all-layer OCP MXFP8) ``local_moe_ffn_w8a8`` operator."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import mindiesd
import mindiesd.layers as layers_pkg
import mindiesd.layers.mhmoe as mhmoe_pkg
from mindiesd.layers._custom_ops import local_moe_ffn_w8a8 as local_moe_ffn_w8a8_op
from mindiesd.layers.mhmoe import is_local_moe_ffn_w8a8_supported, local_moe_ffn_w8a8
from mindiesd.layers.mhmoe.mhmoe_common import (
    _ACLNN_AVAILABLE_CACHE,
    _DEVICE_GROUPS_CACHE,
    probe_device_num_groups,
)
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice
from tests.UT.layers.mhmoe.mhmoe_cpu_common import (
    bf16_routed_and_dense_ref as _bf16_routed_and_dense_ref,
    ensure_registered_w8a8_op as _ensure_registered_w8a8_op,
    make_bf16_case as _make_bf16_case,
    routed_only_weights,
    slice_shared_weights,
)
from tests.UT.layers.mhmoe.mhmoe_d512_cpu_common import (
    build_w8a8_d512_fake_tensor_negative_cases,
    make_w8a8_d512_fake_tensor_suite,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    D512_K_EXP_FP8,
    D512_K_EXP_SCALE,
    D512_K_HEAD_FP8,
    D512_K_HEAD_SCALE,
    D512_K_SH_SCALE,
    D512_TOP_K,
    D_HEAD,
    routed_weight_args,
    shared_weight_args,
    torch_dense_moe_ffn_w8a8_ref,
    weights_nbytes,
    weights_to_device,
)
from tests.UT.layers.mhmoe.mhmoe_w8a8_ref import (
    quantize_local_moe_ffn_w8a8_weights,
    torch_routed_moe_ffn_w8a8_ref,
)

common_mod = importlib.import_module("mindiesd.layers.mhmoe.mhmoe_common")
op_mod = importlib.import_module("mindiesd.layers.mhmoe.local_moe_ffn")


def _make_4d_w8a8_weights_h1(qw: dict[str, torch.Tensor | None]) -> dict[str, torch.Tensor | None]:
    wg, wgs = qw["w_gate"], qw["w_gate_scale"]
    wu, wus = qw["w_up"], qw["w_up_scale"]
    wd, wds = qw["w_down"], qw["w_down_scale"]
    wsh1, wsh1_s = qw["w_shared_fc1"], qw["w_shared_fc1_scale"]
    wsh2, wsh2_s = qw["w_shared_fc2"], qw["w_shared_fc2_scale"]
    assert wg is not None and wgs is not None and wu is not None and wus is not None
    assert wd is not None and wds is not None
    assert wsh1 is not None and wsh1_s is not None and wsh2 is not None and wsh2_s is not None
    return {
        "w_gate": wg[:4].view(1, 4, D512_EXPERT, D512_K_HEAD_FP8),
        "w_gate_scale": wgs[:4].view(1, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "w_up": wu[:4].view(1, 4, D512_EXPERT, D512_K_HEAD_FP8),
        "w_up_scale": wus[:4].view(1, 4, D512_EXPERT, D512_K_HEAD_SCALE),
        "w_down": wd[:4].view(1, 4, D512_HEAD, D512_K_EXP_FP8),
        "w_down_scale": wds[:4].view(1, 4, D512_HEAD, D512_K_EXP_SCALE),
        "w_shared_fc1": wsh1[:2],
        "w_shared_fc1_scale": wsh1_s[:2],
        "w_shared_fc2": wsh2[:2],
        "w_shared_fc2_scale": wsh2_s[:2],
    }


def test_internal_only_and_minimal_exports():
    for symbol in (
        "local_moe_ffn_w8a8",
        "is_local_moe_ffn_w8a8_supported",
        "LocalMoeFfnW8a8Weights",
        "quantize_local_moe_ffn_w8a8_weights",
    ):
        assert not hasattr(mindiesd, symbol)
        assert not hasattr(layers_pkg, symbol)
    assert not hasattr(mhmoe_pkg, "LocalMoeFfnW8a8Weights")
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


def test_w8a8_quantizer_and_reference_accuracy():
    group_sizes = (3, 0, 2)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, shared_group_sizes=group_sizes, d_head=D512_HEAD, seed=41
    )
    qw = quantize_local_moe_ffn_w8a8_weights(wg, wu, wd, wsh1, wsh2)
    assert qw["w_gate"] is not None and tuple(qw["w_gate"].shape) == (8, D512_EXPERT, D512_K_HEAD_FP8)
    assert qw["w_gate_scale"] is not None and tuple(qw["w_gate_scale"].shape) == (8, D512_EXPERT, D512_K_HEAD_SCALE)
    assert qw["w_down"] is not None and tuple(qw["w_down"].shape) == (8, D512_HEAD, D512_K_EXP_FP8)
    assert qw["w_down_scale"] is not None and tuple(qw["w_down_scale"].shape) == (8, D512_HEAD, D512_K_EXP_SCALE)
    assert qw["w_shared_fc1"] is not None and tuple(qw["w_shared_fc1"].shape) == (
        4,
        2 * D512_INTER_SHARED,
        D512_HIDDEN_SHARED,
    )
    assert qw["w_shared_fc1_scale"] is not None and tuple(qw["w_shared_fc1_scale"].shape) == (
        4,
        2 * D512_INTER_SHARED,
        D512_K_SH_SCALE,
    )
    assert qw["w_shared_fc2"] is not None and tuple(qw["w_shared_fc2"].shape) == (
        4,
        D512_HIDDEN_SHARED,
        D512_INTER_SHARED,
    )
    assert qw["w_shared_fc2_scale"] is not None and tuple(qw["w_shared_fc2_scale"].shape) == (
        4,
        D512_HIDDEN_SHARED,
        D512_K_EXP_SCALE,
    )

    out_r = torch_routed_moe_ffn_w8a8_ref(x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, *routed_weight_args(qw))
    out_s = torch_dense_moe_ffn_w8a8_ref(x_sh, *shared_weight_args(qw), group_sizes)
    bf_r, bf_s = _bf16_routed_and_dense_ref(
        x, probs.to(torch.bfloat16), idx, 4, wg, wu, wd, x_sh, wsh1, wsh2, group_sizes, interleaved=False
    )
    assert out_r.shape == (4, 2, D512_HEAD) and out_s.shape == (5, D512_HIDDEN_SHARED)
    assert torch.nn.functional.cosine_similarity(out_r.float().reshape(-1), bf_r.float().reshape(-1), dim=0) > 0.995
    assert torch.nn.functional.cosine_similarity(out_s.float().reshape(-1), bf_s.float().reshape(-1), dim=0) > 0.995

    # 4D routed weight equivalence
    qw_4d = quantize_local_moe_ffn_w8a8_weights(
        wg.view(2, 4, D512_HEAD, D512_EXPERT),
        wu.view(2, 4, D512_HEAD, D512_EXPERT),
        wd.view(2, 4, D512_EXPERT, D512_HEAD),
    )
    out_r_4d = torch_routed_moe_ffn_w8a8_ref(
        x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, *routed_weight_args(qw_4d)
    )
    assert torch.equal(out_r_4d, out_r)

    # d256 weights are rejected by quantize_local_moe_ffn_w8a8_weights
    _, _, _, wg256, wu256, wd256, _, _, _ = _make_bf16_case(
        s_len=2, heads=1, num_experts=2, with_shared=False, d_head=D_HEAD, seed=42
    )
    with pytest.raises(ParametersInvalid, match="512, 2048"):
        quantize_local_moe_ffn_w8a8_weights(wg256, wu256, wd256)


def test_num_aic_hardware_limit_and_mocked_a5_dispatch_w8a8(monkeypatch):
    _DEVICE_GROUPS_CACHE.clear()
    monkeypatch.setenv("LOCAL_MOE_FFN_W8A8_NUM_GROUPS", "16")
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, shared_group_sizes=(3, 2, 1), d_head=D512_HEAD, seed=43
    )
    qw = quantize_local_moe_ffn_w8a8_weights(wg, wu, wd, wsh1, wsh2)
    qw_routed = routed_only_weights(qw)

    with pytest.raises(ParametersInvalid, match="requires Ascend 950"):
        local_moe_ffn_w8a8(x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw)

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
        return torch.zeros_like(op_args[0]), torch.empty((sh_rows, D512_HIDDEN_SHARED), dtype=torch.bfloat16)

    with (
        patch.object(torch, "npu", fake_npu_flaky, create=True),
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "is_op_backend_available", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(op_mod, "_local_moe_ffn_w8a8_op", side_effect=_fake_op),
    ):
        assert probe_device_num_groups(0) is None and 0 not in _DEVICE_GROUPS_CACHE
        with pytest.raises(ParametersInvalid, match="failed to probe Ascend 950 device core topology"):
            local_moe_ffn_w8a8(x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), num_aic=28, **qw)
        assert 0 not in _DEVICE_GROUPS_CACHE

        probe_state["fail"] = False
        out_r, out_s = local_moe_ffn_w8a8(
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
        out_r_only, out_s_none = local_moe_ffn_w8a8(x, probs, idx, 4, num_aic=16, **qw_routed)
        assert out_r_only.shape == x.shape and out_s_none is None
        assert captured["args"][10:16] == (None, None, None, None, None, None)

        # 2D x + 4D routed weights zero-copy
        x2, p2, i2, _, _, _, xsh2, _, _ = _make_bf16_case(
            s_len=5,
            heads=1,
            num_experts=4,
            shared_group_sizes=(6,),
            routed_4d=True,
            x_2d=True,
            topk_2d=True,
            d_head=D512_HEAD,
        )
        qw4 = _make_4d_w8a8_weights_h1(qw)
        r2, s2 = local_moe_ffn_w8a8(x2, p2, i2, 4, x_shared=xsh2, shared_group_sizes=(6,), **qw4)
        assert r2.shape == (5, D512_HEAD) and s2 is not None and s2.shape == (6, D512_HIDDEN_SHARED)
        assert (
            captured["args"][0].data_ptr() == x2.data_ptr()
            and captured["args"][4].data_ptr() == qw4["w_gate"].data_ptr()
        )
        assert captured_aic == [28, 16, 28]

        # Pure d512 guard: d256 input rejected cleanly
        x256 = torch.empty((4, 2, D_HEAD), dtype=torch.bfloat16)
        with pytest.raises(ParametersInvalid, match="last dim 512"):
            local_moe_ffn_w8a8(x256, probs, idx, 4, **qw_routed)

        # Weight type & num_aic guards
        with pytest.raises(ParametersInvalid, match="w_gate must be a torch.Tensor"):
            local_moe_ffn_w8a8(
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
        with pytest.raises(ParametersInvalid, match=r"num_aic <= 28.*device limit=28"):
            local_moe_ffn_w8a8(x, probs, idx, 4, num_aic=29, **qw_routed)

        # Routing dtype parity: float/bool indices and integer probs rejected by BOTH is_*_supported & wrapper pre-op
        calls_before = len(captured_aic)
        for bad_probs, bad_idx, err_pat in (
            (probs, idx.to(torch.float32) + 0.9, "non-bool integer"),
            (probs, idx.ne(0), "non-bool integer"),
            (torch.ones_like(idx), idx, "floating-point"),
        ):
            assert not is_local_moe_ffn_w8a8_supported(x, bad_probs, bad_idx, 4, **qw_routed)
            with pytest.raises(ParametersInvalid, match=err_pat):
                local_moe_ffn_w8a8(x, bad_probs, bad_idx, 4, **qw_routed)
        assert len(captured_aic) == calls_before
    _DEVICE_GROUPS_CACHE.clear()


def test_is_supported_and_aclnn_backend_availability_w8a8(tmp_path, monkeypatch):
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=4, heads=2, num_experts=4, shared_group_sizes=(3, 2, 1), d_head=D512_HEAD, seed=44
    )
    qw = quantize_local_moe_ffn_w8a8_weights(wg, wu, wd, wsh1, wsh2)
    qw_n1 = slice_shared_weights(qw, 1)
    qw_routed = routed_only_weights(qw)

    assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw)

    custom_lib = tmp_path / "custom_vendor" / "op_api" / "lib" / "libcust_opapi.so"
    custom_lib.parent.mkdir(parents=True)
    custom_lib.write_bytes(b"")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path / "custom_vendor"))
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)

    fake_dev = SimpleNamespace(type="npu", index=0)
    fake_schema = SimpleNamespace(local_moe_ffn_w8a8=object())

    # Regression: torch.ops schema present, but libcust_opapi.so missing GetWorkspaceSize symbol
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=SimpleNamespace(aclnnLocalMoeFfnW8a8D512=object())),
    ):
        assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, **qw_routed)
        with pytest.raises(ParametersInvalid, match="aclnnLocalMoeFfnW8a8D512"):
            local_moe_ffn_w8a8(x, probs, idx, 4, **qw_routed)
        assert not _ACLNN_AVAILABLE_CACHE

    # Symbol isolation: only Mixed D512 present -> W8A8 rejected cleanly
    mixed_only_handle = SimpleNamespace(
        aclnnLocalMoeFfnMixedW4a4W8a8D512=object(),
        aclnnLocalMoeFfnMixedW4a4W8a8D512GetWorkspaceSize=object(),
    )
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=mixed_only_handle),
    ):
        assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, **qw_routed)

    # W8A8 D512 symbols present -> positive & negative metadata checks
    valid_handle = SimpleNamespace(
        aclnnLocalMoeFfnW8a8D512=object(),
        aclnnLocalMoeFfnW8a8D512GetWorkspaceSize=object(),
    )
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=valid_handle),
    ):
        assert is_local_moe_ffn_w8a8_supported(
            x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, x_shared=x_sh, shared_group_sizes=(3, 2, 1), **qw
        )
        assert is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, num_aic=28, **qw_routed)
        assert is_local_moe_ffn_w8a8_supported(
            x, probs, idx, 4, x_shared=torch.empty((0, D512_HIDDEN_SHARED), dtype=torch.bfloat16), **qw_n1
        )
        assert not is_local_moe_ffn_w8a8_supported(
            torch.empty((4, 2, D_HEAD), dtype=torch.bfloat16), probs, idx, 4, **qw_routed
        )
        assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, num_aic=29, **qw_routed)
        assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, **qw)
        assert not is_local_moe_ffn_w8a8_supported(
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
        assert not is_local_moe_ffn_w8a8_supported(x, probs, torch.empty((2, 4, 6), dtype=torch.int32), 4, **qw_routed)
        assert not is_local_moe_ffn_w8a8_supported(x, probs, idx, 4, x_shared=x_sh, shared_group_sizes=(5,), **qw)
        assert not is_local_moe_ffn_w8a8_supported(
            x,
            probs,
            idx,
            4,
            x_shared=torch.empty((97 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
            num_aic=1,
            **qw_n1,
        )
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()


def test_w8a8_custom_op_wrapper_fake_tensor_and_symint():
    op = _ensure_registered_w8a8_op()

    with FakeTensorMode():
        ft = make_w8a8_d512_fake_tensor_suite()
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

        fx2, fp2, fi2 = ft["fx2"], ft["fp2"], ft["fi2"]
        routed_h1 = tuple(t[:4] for t in routed3)
        routed_h1_4d = (
            ft["fwgq"][:4].view(1, 4, D512_EXPERT, D512_K_HEAD_FP8),
            ft["fwgs"][:4].view(1, 4, D512_EXPERT, D512_K_HEAD_SCALE),
            ft["fwuq"][:4].view(1, 4, D512_EXPERT, D512_K_HEAD_FP8),
            ft["fwus"][:4].view(1, 4, D512_EXPERT, D512_K_HEAD_SCALE),
            ft["fwdq"][:4].view(1, 4, D512_HEAD, D512_K_EXP_FP8),
            ft["fwds"][:4].view(1, 4, D512_HEAD, D512_K_EXP_SCALE),
        )
        mr2, ms2 = op(fx2, fp2, fi2, 4, *routed_h1, None, None, None, None, None, None, 28)
        assert tuple(mr2.shape) == (8, D512_HEAD) and tuple(ms2.shape) == (0, D512_HIDDEN_SHARED)
        mr2_3d, _ = op(
            fx2, fp2.unsqueeze(0), fi2.unsqueeze(0), 4, *routed_h1_4d, None, None, None, None, None, None, 28
        )
        assert tuple(mr2_3d.shape) == (8, D512_HEAD)

        # 2Mi boundary and >INT32_MAX flat offset (x_flat / x_flat_mx8 / sorted_output / out_routed all use int64)
        for s_big in (2_097_152, 2_200_000):
            mr_big, ms_big = op(
                torch.empty((s_big, 2, D512_HEAD), dtype=torch.bfloat16),
                torch.empty((2, s_big, D512_TOP_K), dtype=torch.float32),
                torch.empty((2, s_big, D512_TOP_K), dtype=torch.int32),
                4,
                *routed3,
                torch.empty((28 * 96 * 128, D512_HIDDEN_SHARED), dtype=torch.bfloat16),
                *sh1,
                None,
                28,
            )
            assert tuple(mr_big.shape) == (s_big, 2, D512_HEAD)
            assert tuple(ms_big.shape) == (28 * 96 * 128, D512_HIDDEN_SHARED)

        for bad_args in build_w8a8_d512_fake_tensor_negative_cases(fx, fp, fi, *routed3, fxsh, *sh1):
            with pytest.raises(RuntimeError):
                op(*bad_args)

        # Isolated N_cap > INT32_MAX check (H*S_pad*8 <= INT32_MAX while N_cap exceeds INT32_MAX)
        with pytest.raises(RuntimeError, match="N_cap"):
            op(
                torch.empty((268_435_440, 1, D512_HEAD), dtype=torch.bfloat16),
                torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.float32),
                torch.empty((1, 268_435_440, D512_TOP_K), dtype=torch.int32),
                8,
                *routed3,
                None,
                None,
                None,
                None,
                None,
                None,
                28,
            )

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

    x = torch.empty((4, 2, D512_HEAD), dtype=torch.bfloat16)
    x_sh = torch.empty((6, D512_HIDDEN_SHARED), dtype=torch.bfloat16)
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        ft_sym = make_w8a8_d512_fake_tensor_suite()
        fx_sym = fake_mode.from_tensor(x, static_shapes=False, source=ConstantSource("x_w8"))
        fxsh_sym = fake_mode.from_tensor(x_sh, static_shapes=False, source=ConstantSource("xsh_w8"))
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

    called = {}

    def _stub(*args):
        called["n"] = len(args)
        return x, x_sh

    probs_stub = torch.empty((2, 4, D512_TOP_K), dtype=torch.float32)
    idx_stub = torch.empty((2, 4, D512_TOP_K), dtype=torch.int32)
    w_stub = torch.empty((1,), dtype=torch.uint8)
    with patch.object(torch.ops, "mindiesd", SimpleNamespace(local_moe_ffn_w8a8=_stub), create=True):
        out_r, out_s = local_moe_ffn_w8a8_op(
            x,
            probs_stub,
            idx_stub,
            4,
            w_stub,
            w_stub,
            w_stub,
            w_stub,
            w_stub,
            w_stub,
            x_sh,
            w_stub,
            w_stub,
            w_stub,
            w_stub,
            [3, 2, 1],
        )
        assert called["n"] == 17 and out_r is x and out_s is x_sh

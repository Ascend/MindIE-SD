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

"""CPU unit tests for internal Ascend 950 BF16 ``local_moe_ffn_bf16`` operator."""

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
from mindiesd.layers._custom_ops import local_moe_ffn_bf16 as local_moe_ffn_bf16_op
from mindiesd.layers.mhmoe import is_local_moe_ffn_bf16_supported, local_moe_ffn_bf16
from mindiesd.layers.mhmoe.mhmoe_common import (
    _ACLNN_AVAILABLE_CACHE,
    _DEVICE_GROUPS_CACHE,
    probe_device_num_groups,
)
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice
from tests.ops.local_moe_ffn_bf16.test_local_moe_ffn_bf16 import _assert_close as npu_assert_close
from tests.UT.layers.mhmoe.mhmoe_cpu_common import (
    build_bf16_fake_tensor_negative_cases,
    ensure_registered_bf16_op as _ensure_registered_bf16_op,
    independent_swiglu7 as _independent_swiglu7,
    make_bf16_case as _make_bf16_case,
)
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    torch_dense_moe_ffn_bf16_ref,
    torch_routed_moe_ffn_bf16_ref,
)

common_mod = importlib.import_module("mindiesd.layers.mhmoe.mhmoe_common")
op_mod = importlib.import_module("mindiesd.layers.mhmoe.local_moe_ffn")


def test_internal_only_and_minimal_exports():
    for symbol in (
        "local_moe_ffn",
        "local_moe_ffn_bf16",
        "local_moe_ffn_mixed_w4a4_w8a8",
        "is_local_moe_ffn_bf16_supported",
        "is_local_moe_ffn_mixed_w4a4_w8a8_supported",
        "LocalMoeFfnBf16Weights",
    ):
        assert not hasattr(mindiesd, symbol)
        assert not hasattr(layers_pkg, symbol)
    assert not hasattr(mhmoe_pkg, "LocalMoeFfnBf16Weights")
    assert not hasattr(mhmoe_pkg, "LocalMoeFfnMixedW4a4W8a8Weights")
    assert mhmoe_pkg.__all__ == [
        "is_local_moe_ffn_bf16_supported",
        "is_local_moe_ffn_mixed_w4a4_w8a8_supported",
        "is_moe_gating_top_k_supported",
        "local_moe_ffn_bf16",
        "local_moe_ffn_mixed_w4a4_w8a8",
        "moe_gating_top_k",
    ]


def test_bf16_reference_accuracy_and_row_chunk():
    group_sizes = (3, 0, 2)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=6, heads=2, num_experts=4, shared_group_sizes=group_sizes, seed=7
    )
    out_r = torch_routed_moe_ffn_bf16_ref(x, probs.to(torch.bfloat16), idx.to(torch.int64), 4, wg, wu, wd)
    out_s = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, group_sizes)
    assert out_r.shape == (6, 2, D_HEAD) and out_r.dtype == torch.bfloat16
    assert out_s.shape == (5, D_HIDDEN_SHARED) and out_s.dtype == torch.bfloat16

    exp_r = torch.zeros((6, 2, D_HEAD), dtype=torch.float32)
    for h in range(2):
        for s in range(6):
            for k in range(6):
                e_id = h * 4 + int(idx[h, s, k].item())
                g_val = (x[s, h].float() @ wg[e_id].float()).to(torch.bfloat16)
                u_val = (x[s, h].float() @ wu[e_id].float()).to(torch.bfloat16)
                hid = _independent_swiglu7(g_val, u_val)
                y_val = (hid.float() @ wd[e_id].float()).to(torch.bfloat16)
                exp_r[s, h] += y_val.float() * probs.to(torch.bfloat16)[h, s, k].float()
    assert torch.allclose(out_r.float(), exp_r.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)

    out_r_4d = torch_routed_moe_ffn_bf16_ref(
        x,
        probs.to(torch.bfloat16),
        idx,
        4,
        wg.view(2, 4, D_HEAD, D_EXPERT),
        wu.view(2, 4, D_HEAD, D_EXPERT),
        wd.view(2, 4, D_EXPERT, D_HEAD),
    )
    assert torch.equal(out_r_4d, out_r)

    out_s_n1 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None)
    assert torch.equal(
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:2], wsh2[:2], (5,)),
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (5, 0, 0)),
    )
    assert torch.equal(
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:3], wsh2[:3], (3, 2)),
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (3, 2, 0)),
    )

    # row_chunk validation (-1, 0, bool rejected; 1 matches default)
    for bad_chunk in (-1, 0, True, False):
        with pytest.raises(ParametersInvalid, match="row_chunk must be a positive int"):
            torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, group_sizes, row_chunk=bad_chunk)
    assert torch.allclose(
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, group_sizes, row_chunk=1).float(),
        out_s.float(),
        atol=2**-7,
        rtol=2**-7,
    )
    assert torch.allclose(
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None, row_chunk=1).float(),
        out_s_n1.float(),
        atol=2**-7,
        rtol=2**-7,
    )


def test_num_aic_hardware_limit_and_platform_guards(monkeypatch):
    _DEVICE_GROUPS_CACHE.clear()
    monkeypatch.setenv("LOCAL_MOE_FFN_NUM_GROUPS", "16")
    monkeypatch.setenv("LOCAL_MOE_FFN_BF16_NUM_GROUPS", "16")
    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda _idx: SimpleNamespace(cube_core_num=28, vector_core_num=56),
    )
    with patch.object(torch, "npu", fake_npu, create=True):
        assert probe_device_num_groups(None) == 28
        assert probe_device_num_groups(torch.device("cpu")) == 28

    _DEVICE_GROUPS_CACHE.clear()
    with patch.object(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: False,
            get_device_properties=lambda _idx: SimpleNamespace(cube_core_num=40, vector_core_num=80),
        ),
        create=True,
    ):
        assert probe_device_num_groups(0) == 32

    _DEVICE_GROUPS_CACHE.clear()
    with patch.object(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: False,
            get_device_properties=lambda _idx: SimpleNamespace(cube_core_num=24, vector_core_num=0),
        ),
        create=True,
    ):
        assert probe_device_num_groups(1) == 24

    _DEVICE_GROUPS_CACHE.clear()
    with patch.object(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: False,
            get_device_properties=lambda _idx: SimpleNamespace(cube_core_num=20, vector_core_num=1),
        ),
        create=True,
    ):
        with pytest.raises(ParametersInvalid, match="Unsupported NPU core topology"):
            probe_device_num_groups(3)
        assert 3 not in _DEVICE_GROUPS_CACHE

    # Transient probe failure must NOT poison cache; recovery allows 28 and blocks 29
    _DEVICE_GROUPS_CACHE.clear()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()

    common_kw = dict(
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(3, 2, 1),
    )
    # Wrong weight tensor type rejected directly
    with pytest.raises(ParametersInvalid, match="w_gate must be a torch.Tensor"):
        local_moe_ffn_bf16(x, probs, idx, 4, "bad", wu, wd)  # type: ignore[arg-type]
    # CPU / non-A5 rejected directly
    with pytest.raises(ParametersInvalid, match="requires Ascend 950"):
        local_moe_ffn_bf16(x, probs, idx, 4, **common_kw)

    fake_dev = SimpleNamespace(type="npu", index=0)
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A2),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
    ):
        with pytest.raises(ParametersInvalid, match="requires Ascend 950"):
            local_moe_ffn_bf16(x, probs, idx, 4, **common_kw)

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
        captured_aic.append(op_args[11])
        return torch.zeros_like(op_args[0]), torch.zeros_like(op_args[7])

    with (
        patch.object(torch, "npu", fake_npu_flaky, create=True),
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "is_op_backend_available", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(op_mod, "_local_moe_ffn_bf16_op", side_effect=_fake_op),
    ):
        assert probe_device_num_groups(0) is None
        assert 0 not in _DEVICE_GROUPS_CACHE
        with pytest.raises(ParametersInvalid, match="failed to probe Ascend 950 device core topology"):
            local_moe_ffn_bf16(x, probs, idx, 4, num_aic=28, **common_kw)
        assert 0 not in _DEVICE_GROUPS_CACHE

        probe_state["fail"] = False
        local_moe_ffn_bf16(x, probs, idx, 4, **common_kw)
        local_moe_ffn_bf16(x, probs, idx, 4, num_aic=16, **common_kw)
        local_moe_ffn_bf16(x, probs, idx, 4, num_aic=28, **common_kw)
        assert _DEVICE_GROUPS_CACHE[0] == 28 and captured_aic == [28, 16, 28]

        with pytest.raises(ParametersInvalid, match=r"num_aic <= 28.*device limit=28"):
            local_moe_ffn_bf16(x, probs, idx, 4, num_aic=29, **common_kw)
        with pytest.raises(ParametersInvalid, match="num_aic must be an int or None"):
            local_moe_ffn_bf16(x, probs, idx, 4, num_aic=True, **common_kw)
        with pytest.raises(ParametersInvalid, match="num_experts must be a positive int"):
            local_moe_ffn_bf16(x, probs, idx, 0, **common_kw)
        with pytest.raises(ParametersInvalid, match="shared_group_sizes"):
            local_moe_ffn_bf16(
                x,
                probs,
                idx,
                4,
                wg,
                wu,
                wd,
                x_shared=x_sh,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes="bad",
            )
    _DEVICE_GROUPS_CACHE.clear()


def test_mocked_a5_dispatch_bf16():
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    fake_dev = SimpleNamespace(type="npu", index=0)
    captured: dict[str, tuple] = {}

    def _fake_op(*op_args):
        captured["args"] = op_args
        return torch.zeros_like(op_args[0]), torch.zeros_like(op_args[7])

    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(common_mod, "is_op_backend_available", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(op_mod, "_local_moe_ffn_bf16_op", side_effect=_fake_op),
    ):
        out_r, out_s = local_moe_ffn_bf16(
            x,
            probs.to(torch.bfloat16),
            idx.to(torch.int64),
            4,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=(3, 2, 1),
        )
        assert out_r.shape == x.shape and out_s.shape == x_sh.shape
        assert captured["args"][1].dtype == torch.float32 and captured["args"][2].dtype == torch.int32
        assert captured["args"][8] is wsh1 and captured["args"][9] is wsh2
        assert captured["args"][10] == [3, 2, 1] and captured["args"][11] == 28

        # N=1 (shared-only -> None) + 2D x + 4D routed weights zero-copy
        x2, p2, i2, wg4, wu4, wd4, xsh2, wsh1_1, wsh2_1 = _make_bf16_case(
            s_len=5, heads=1, num_experts=4, shared_group_sizes=None, routed_4d=True, x_2d=True, topk_2d=True
        )
        r2, s2 = local_moe_ffn_bf16(x2, p2, i2, 4, wg4, wu4, wd4, xsh2, wsh1_1, wsh2_1)
        assert r2.shape == (5, D_HEAD) and s2.shape == (6, D_HIDDEN_SHARED)
        assert captured["args"][0].data_ptr() == x2.data_ptr()
        assert captured["args"][4].data_ptr() == wg4.data_ptr()
        assert captured["args"][10] is None


def test_is_supported_and_aclnn_backend_availability_bf16(tmp_path, monkeypatch):
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()

    # CPU tensor is unsupported without NPU
    assert not is_local_moe_ffn_bf16_supported(
        x, probs, idx, 4, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1, w_shared_fc2=wsh2, shared_group_sizes=(3, 2, 1)
    )

    custom_lib = tmp_path / "custom_vendor" / "op_api" / "lib" / "libcust_opapi.so"
    custom_lib.parent.mkdir(parents=True)
    custom_lib.write_bytes(b"")
    opp_vendors = tmp_path / "opp" / "vendors"
    opp_lib = opp_vendors / "v1" / "op_api" / "lib" / "libcust_opapi.so"
    opp_lib.parent.mkdir(parents=True)
    opp_lib.write_bytes(b"")
    (opp_vendors / "config.ini").write_text("load_priority=v1\n", encoding="utf-8")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path / "custom_vendor"))
    monkeypatch.setenv("ASCEND_OPP_PATH", str(tmp_path / "opp"))

    fake_dev = SimpleNamespace(type="npu", index=0)
    fake_schema = SimpleNamespace(local_moe_ffn_bf16=object())

    # Regression: torch.ops schema present, but libcust_opapi.so missing exec or GetWorkspaceSize symbol
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=SimpleNamespace(aclnnLocalMoeFfnBf16=object())),
    ):
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            idx,
            4,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=(3, 2, 1),
        )
        with pytest.raises(ParametersInvalid, match="operator backend is unavailable"):
            local_moe_ffn_bf16(
                x,
                probs,
                idx,
                4,
                wg,
                wu,
                wd,
                x_shared=x_sh,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes=(3, 2, 1),
            )
        assert not _ACLNN_AVAILABLE_CACHE

    # Both exec and GetWorkspaceSize symbols present -> positive & negative metadata checks
    valid_handle = SimpleNamespace(aclnnLocalMoeFfnBf16=object(), aclnnLocalMoeFfnBf16GetWorkspaceSize=object())
    with (
        patch.object(common_mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(common_mod, "probe_device_num_groups", return_value=28),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(torch.ops, "mindiesd", fake_schema, create=True),
        patch.object(common_mod.ctypes, "CDLL", return_value=valid_handle),
    ):
        assert is_local_moe_ffn_bf16_supported(
            x,
            probs.to(torch.bfloat16),
            idx.to(torch.int64),
            4,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1,
            w_shared_fc2=wsh2,
            shared_group_sizes=(3, 2, 1),
        )
        assert is_local_moe_ffn_bf16_supported(
            x, probs, idx, 4, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1], num_aic=28
        )
        assert not is_local_moe_ffn_bf16_supported(
            x, probs, idx, 4, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1], num_aic=29
        )
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            idx,
            4,
            "bad",
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],  # type: ignore[arg-type]
        )
        assert not is_local_moe_ffn_bf16_supported(x, probs, idx, 4, wg, wu, wd)
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            idx,
            4,
            wg,
            wu,
            wd,
            x_shared=torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
        )
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            torch.empty((2, 8, 5), dtype=torch.int32),
            4,
            wg,
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
        )
        assert not is_local_moe_ffn_bf16_supported(
            x, probs, idx, 4, wg, wu, wd, x_shared=x_sh, w_shared_fc1=wsh1, w_shared_fc2=wsh2, shared_group_sizes=(5,)
        )
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            idx,
            4,
            wg.transpose(1, 2),
            wu,
            wd,
            x_shared=x_sh,
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
        )
        assert not is_local_moe_ffn_bf16_supported(
            x,
            probs,
            idx,
            4,
            wg,
            wu,
            wd,
            x_shared=torch.empty((28 * 20 * 128 + 1, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            w_shared_fc1=wsh1[:1],
            w_shared_fc2=wsh2[:1],
        )
    _ACLNN_AVAILABLE_CACHE.clear()
    _DEVICE_GROUPS_CACHE.clear()


def test_custom_op_wrapper_and_fake_tensor():
    op = _ensure_registered_bf16_op()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()

    with FakeTensorMode():
        fx = torch.empty((8, 2, D_HEAD), dtype=torch.bfloat16)
        fp = torch.empty((2, 8, 6), dtype=torch.float32)
        fi = torch.empty((2, 8, 6), dtype=torch.int32)
        fwg = torch.empty((8, D_HEAD, D_EXPERT), dtype=torch.bfloat16)
        fwu = torch.empty((8, D_HEAD, D_EXPERT), dtype=torch.bfloat16)
        fwd = torch.empty((8, D_EXPERT, D_HEAD), dtype=torch.bfloat16)
        fwg4, fwu4, fwd4 = (
            fwg.view(2, 4, D_HEAD, D_EXPERT),
            fwu.view(2, 4, D_HEAD, D_EXPERT),
            fwd.view(2, 4, D_EXPERT, D_HEAD),
        )
        fxsh = torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16)
        for n_sh, gsizes in ((1, None), (2, [6]), (3, [4, 2]), (4, [3, 2, 1])):
            fwsh1 = torch.empty((n_sh, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.bfloat16)
            fwsh2 = torch.empty((n_sh, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.bfloat16)
            out_r, out_s = op(fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1, fwsh2, gsizes, 28)
            assert tuple(out_r.shape) == (8, 2, D_HEAD) and tuple(out_s.shape) == (6, D_HIDDEN_SHARED)
            out_r4, out_s4 = op(fx, fp, fi, 4, fwg4, fwu4, fwd4, fxsh, fwsh1, fwsh2, gsizes, 28)
            assert tuple(out_r4.shape) == (8, 2, D_HEAD) and tuple(out_s4.shape) == (6, D_HIDDEN_SHARED)

        fx2, fp2, fi2 = (
            torch.empty((8, D_HEAD), dtype=torch.bfloat16),
            torch.empty((8, 6), dtype=torch.float32),
            torch.empty((8, 6), dtype=torch.int32),
        )
        fwsh1_1 = torch.empty((1, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.bfloat16)
        fwsh2_1 = torch.empty((1, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.bfloat16)
        out_r2, out_s2 = op(fx2, fp2, fi2, 4, fwg[:4], fwu[:4], fwd[:4], fxsh, fwsh1_1, fwsh2_1, None, 28)
        assert tuple(out_r2.shape) == (8, D_HEAD) and tuple(out_s2.shape) == (6, D_HIDDEN_SHARED)
        out_r2_3d, _ = op(
            fx2,
            fp2.unsqueeze(0),
            fi2.unsqueeze(0),
            4,
            fwg[:4].view(1, 4, D_HEAD, D_EXPERT),
            fwu[:4].view(1, 4, D_HEAD, D_EXPERT),
            fwd[:4].view(1, 4, D_EXPERT, D_HEAD),
            fxsh,
            fwsh1_1,
            fwsh2_1,
            None,
            28,
        )
        assert tuple(out_r2_3d.shape) == (8, D_HEAD)

        for bad_args in build_bf16_fake_tensor_negative_cases(fx, fp, fi, fwg, fwu, fwd, fxsh, fwsh1_1, fwsh2_1):
            with pytest.raises(RuntimeError):
                op(*bad_args)

    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    wsh1_n1, wsh2_n1 = wsh1[:1], wsh2[:1]
    with FakeTensorMode(shape_env=ShapeEnv()) as fake_mode:
        fx_sym = fake_mode.from_tensor(x, static_shapes=False, source=ConstantSource("x"))
        fxsh_sym = fake_mode.from_tensor(x_sh, static_shapes=False, source=ConstantSource("x_sh"))
        assert isinstance(fx_sym.shape[0], torch.SymInt) and isinstance(fxsh_sym.shape[0], torch.SymInt)
        out_rs, out_ss = op(
            fx_sym,
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.float32),
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.int32),
            4,
            fake_mode.from_tensor(wg, static_shapes=True),
            fake_mode.from_tensor(wu, static_shapes=True),
            fake_mode.from_tensor(wd, static_shapes=True),
            fxsh_sym,
            fake_mode.from_tensor(wsh1_n1, static_shapes=True),
            fake_mode.from_tensor(wsh2_n1, static_shapes=True),
            None,
            28,
        )
        assert isinstance(out_rs.shape[0], torch.SymInt) and isinstance(out_ss.shape[0], torch.SymInt)
        assert out_rs.shape[0] == fx_sym.shape[0] and out_ss.shape[0] == fxsh_sym.shape[0]

    called = {}

    def _stub(*args):
        called["n"] = len(args)
        return x, x_sh

    with patch.object(torch.ops, "mindiesd", SimpleNamespace(local_moe_ffn_bf16=_stub), create=True):
        out_r, out_s = local_moe_ffn_bf16_op(x, probs, idx, 4, wg, wu, wd, x_sh, wsh1, wsh2, [3, 2, 1])
        assert called["n"] == 12 and out_r is x and out_s is x_sh


def test_assert_close_single_point_perturbation_and_guards():
    ref = torch.ones((513, 3, D_HEAD), dtype=torch.bfloat16)
    metrics = npu_assert_close("exact_ones", ref.clone(), ref, rel_l2_tol=4e-3)
    assert metrics["matched_ratio"] == 1.0 and metrics["max_abs"] == 0.0 and metrics["norm_ratio"] == 1.0

    got_single = ref.clone()
    got_single[0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="max_abs="):
        npu_assert_close("single_point_drop", got_single, ref, rel_l2_tol=4e-3)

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

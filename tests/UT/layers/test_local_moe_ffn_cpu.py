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

"""CPU unit tests for internal Ascend 950 BF16 ``local_moe_ffn`` API."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import mindiesd
import mindiesd.layers as layers_pkg
from mindiesd.layers._custom_ops import local_moe_ffn as local_moe_ffn_op
from mindiesd.layers._local_moe_ffn import (
    D_EXPERT,
    D_HEAD,
    D_HIDDEN_SHARED,
    D_INTER_SHARED,
    _ACLNN_SYMBOL_CACHE,
    _DEVICE_GROUPS_CACHE,
    _get_device_num_groups,
    _probe_device_num_groups,
    is_local_moe_ffn_bf16_weights,
    is_local_moe_ffn_supported,
    local_moe_ffn,
    torch_dense_moe_ffn_bf16_ref,
    torch_routed_moe_ffn_bf16_ref,
)
from mindiesd.utils import ParametersInvalid
from mindiesd.utils.get_platform import NPUDevice
from tests.ops.local_moe_ffn.test_local_moe_ffn import _assert_close as npu_assert_close
from tests.UT.layers.local_moe_ffn_cpu_common import (
    build_fake_tensor_negative_cases,
    build_parameter_error_cases,
    create_mock_opapi_vendor_layout,
    ensure_registered_local_moe_ffn_op as _ensure_registered_local_moe_ffn_op,
    independent_swiglu7 as _independent_swiglu7,
    make_bf16_case as _make_bf16_case,
)

mod = importlib.import_module("mindiesd.layers._local_moe_ffn")


def test_internal_only_not_publicly_exported():
    assert not hasattr(mindiesd, "local_moe_ffn")
    assert not hasattr(mindiesd, "is_local_moe_ffn_supported")
    assert not hasattr(mindiesd, "is_local_moe_ffn_bf16_weights")
    assert not hasattr(layers_pkg, "local_moe_ffn")
    assert not hasattr(layers_pkg, "is_local_moe_ffn_supported")
    assert not hasattr(layers_pkg, "is_local_moe_ffn_bf16_weights")


def test_is_local_moe_ffn_bf16_weights_validation():
    _, _, _, wg, wu, wd, _, wsh1, wsh2 = _make_bf16_case(heads=2, num_experts=4, shared_group_sizes=(3, 2, 1))
    _, _, _, wg4, wu4, wd4, _, _, _ = _make_bf16_case(heads=2, num_experts=4, shared_group_sizes=None, routed_4d=True)

    # 3D and 4D routed weights with N=1..4 shared weights
    for n_sh in (1, 2, 3, 4):
        assert is_local_moe_ffn_bf16_weights(
            num_heads=2,
            num_experts=4,
            device="cpu",
            w_gate=wg,
            w_up=wu,
            w_down=wd,
            w_shared_fc1=wsh1[:n_sh],
            w_shared_fc2=wsh2[:n_sh],
            num_shared_experts=n_sh,
        )
    assert is_local_moe_ffn_bf16_weights(
        num_heads=2,
        num_experts=4,
        device=torch.device("cpu"),
        w_gate=wg4,
        w_up=wu4,
        w_down=wd4,
        w_shared_fc1=wsh1[:1],
        w_shared_fc2=wsh2[:1],
    )
    # Pure routed (no shared weights)
    assert is_local_moe_ffn_bf16_weights(num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd)
    assert is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg4, w_up=wu4, w_down=wd4, num_shared_experts=0
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, num_shared_experts=1
    )

    # Invalid num_heads / num_experts / num_shared_experts / bool
    assert not is_local_moe_ffn_bf16_weights(num_heads=True, num_experts=4, w_gate=wg, w_up=wu, w_down=wd)
    assert not is_local_moe_ffn_bf16_weights(num_heads=0, num_experts=4, w_gate=wg, w_up=wu, w_down=wd)
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, num_shared_experts=5
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, num_shared_experts=True
    )

    # Wrong dtype / non-contiguous / None / device mismatch / unpaired / bad N
    assert not is_local_moe_ffn_bf16_weights(num_heads=2, num_experts=4, w_gate=wg.float(), w_up=wu, w_down=wd)
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2,
        num_experts=4,
        w_gate=wg.transpose(1, 2).contiguous().transpose(1, 2),
        w_up=wu,
        w_down=wd,
    )
    assert not is_local_moe_ffn_bf16_weights(num_heads=2, num_experts=4, w_gate=None, w_up=wu, w_down=wd)
    assert not is_local_moe_ffn_bf16_weights(num_heads=2, num_experts=4, device="meta", w_gate=wg, w_up=wu, w_down=wd)
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, w_shared_fc1=wsh1
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, w_shared_fc1=wsh1[0], w_shared_fc2=wsh2[0]
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2, num_experts=4, w_gate=wg, w_up=wu, w_down=wd, w_shared_fc1=wsh1[:2], w_shared_fc2=wsh2[:3]
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2,
        num_experts=4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        w_shared_fc1=wsh1[:2],
        w_shared_fc2=wsh2[:2],
        num_shared_experts=3,
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2,
        num_experts=4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        w_shared_fc1=wsh1.float(),
        w_shared_fc2=wsh2,
    )
    assert not is_local_moe_ffn_bf16_weights(
        num_heads=2,
        num_experts=4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        w_shared_fc1="bad",
        w_shared_fc2=wsh2,
    )
    assert mod._device_matches(torch.device("meta"), None)
    assert not mod._device_matches(torch.device("cpu"), torch.device("meta"))
    assert mod._device_matches(torch.device("cuda:0"), torch.device("cuda"))
    assert not mod._device_matches(torch.device("cuda:1"), torch.device("cuda:0"))


def test_bf16_reference_and_cpu_forward_accuracy():
    group_sizes = (3, 0, 2)
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case(
        s_len=6, heads=2, num_experts=4, shared_group_sizes=group_sizes, seed=7
    )
    out_r, out_s = local_moe_ffn(
        x,
        probs.to(torch.bfloat16),
        idx.to(torch.int64),
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
        validate_indices=True,
    )
    assert out_r.shape == (6, 2, D_HEAD) and out_r.dtype == torch.bfloat16
    assert out_s is not None and out_s.shape == (5, D_HIDDEN_SHARED) and out_s.dtype == torch.bfloat16

    # Independent verification of routed output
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

    # 4D routed weights produce bit-identical output
    out_r_4d, out_s_4d = local_moe_ffn(
        x,
        probs.to(torch.bfloat16),
        idx,
        4,
        w_gate=wg.view(2, 4, D_HEAD, D_EXPERT),
        w_up=wu.view(2, 4, D_HEAD, D_EXPERT),
        w_down=wd.view(2, 4, D_EXPERT, D_HEAD),
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=group_sizes,
        fused=False,
    )
    assert torch.equal(out_r_4d, out_r) and out_s_4d is not None and torch.equal(out_s_4d, out_s)

    # N=1 (shared-only), N=2 (1 modality), N=3 (2 modalities)
    out_r_n1, out_s_n1 = local_moe_ffn(
        x,
        probs,
        idx,
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1[:1],
        w_shared_fc2=wsh2[:1],
        fused=False,
    )
    assert torch.equal(out_r_n1, torch_routed_moe_ffn_bf16_ref(x, probs, idx, 4, wg, wu, wd))
    assert out_s_n1 is not None and torch.equal(out_s_n1, torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None))

    _, out_s_n2 = local_moe_ffn(
        x,
        probs,
        idx,
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1[:2],
        w_shared_fc2=wsh2[:2],
        shared_group_sizes=(5,),
        fused=False,
    )
    _, out_s_n4_m0 = local_moe_ffn(
        x,
        probs,
        idx,
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(5, 0, 0),
        fused=False,
    )
    assert out_s_n2 is not None and out_s_n4_m0 is not None and torch.equal(out_s_n2, out_s_n4_m0)

    _, out_s_n3 = local_moe_ffn(
        x,
        probs,
        idx,
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1[:3],
        w_shared_fc2=wsh2[:3],
        shared_group_sizes=(3, 2),
        fused=False,
    )
    _, out_s_n4_m01 = local_moe_ffn(
        x,
        probs,
        idx,
        4,
        w_gate=wg,
        w_up=wu,
        w_down=wd,
        x_shared=x_sh,
        w_shared_fc1=wsh1,
        w_shared_fc2=wsh2,
        shared_group_sizes=(3, 2, 0),
        fused=False,
    )
    assert out_s_n3 is not None and out_s_n4_m01 is not None and torch.equal(out_s_n3, out_s_n4_m01)

    # Pure routed mode (x_shared=None) returns (out_routed, None)
    out_r_only, out_s_none = local_moe_ffn(x, probs, idx, 4, w_gate=wg, w_up=wu, w_down=wd)
    assert out_s_none is None
    assert torch.equal(out_r_only, out_r_n1)

    # 2D x [S, 256] (H=1) with 2D and 3D topk tensors, both with and without x_shared
    x2, p2, i2, wg1, wu1, wd1, xsh1, wsh1_1, wsh2_1 = _make_bf16_case(
        s_len=5, heads=1, num_experts=4, shared_group_sizes=(3, 2), x_2d=True, topk_2d=True, seed=19
    )
    r_2d, s_2d = local_moe_ffn(
        x2,
        p2,
        i2,
        4,
        w_gate=wg1,
        w_up=wu1,
        w_down=wd1,
        x_shared=xsh1,
        w_shared_fc1=wsh1_1,
        w_shared_fc2=wsh2_1,
        shared_group_sizes=(3, 2),
    )
    r_3d, s_3d = local_moe_ffn(
        x2.unsqueeze(1),
        p2.unsqueeze(0),
        i2.unsqueeze(0),
        4,
        w_gate=wg1,
        w_up=wu1,
        w_down=wd1,
        x_shared=xsh1,
        w_shared_fc1=wsh1_1,
        w_shared_fc2=wsh2_1,
        shared_group_sizes=(3, 2),
    )
    assert r_2d.shape == (5, D_HEAD) and torch.equal(r_2d, r_3d.squeeze(1))
    assert s_2d is not None and s_3d is not None and torch.equal(s_2d, s_3d)

    # 2D x with 3D topk [1, S, 6] and pure routed mode
    r_2d_only, s_2d_none = local_moe_ffn(
        x2,
        p2.unsqueeze(0),
        i2.unsqueeze(0),
        4,
        w_gate=wg1.view(1, 4, D_HEAD, D_EXPERT),
        w_up=wu1.view(1, 4, D_HEAD, D_EXPERT),
        w_down=wd1.view(1, 4, D_EXPERT, D_HEAD),
    )
    assert s_2d_none is None and r_2d_only.shape == (5, D_HEAD) and torch.equal(r_2d_only, r_2d)

    # Empty routed (S=0) and empty shared (M_sh=0) on reference path
    x0, p0, idx0, wg0, wu0, wd0, xsh0, wsh1_0, wsh2_0 = _make_bf16_case(
        s_len=0, heads=2, num_experts=4, shared_group_sizes=(0, 0, 0)
    )
    r0, s0 = local_moe_ffn(
        x0,
        p0,
        idx0,
        4,
        w_gate=wg0,
        w_up=wu0,
        w_down=wd0,
        x_shared=xsh0,
        w_shared_fc1=wsh1_0,
        w_shared_fc2=wsh2_0,
        shared_group_sizes=(0, 0, 0),
        fused=False,
    )
    assert r0.shape == (0, 2, D_HEAD) and s0 is not None and s0.shape == (0, D_HIDDEN_SHARED)

    x0_2d, p0_2d, i0_2d, wg0_1, wu0_1, wd0_1, _, _, _ = _make_bf16_case(
        s_len=0, heads=1, num_experts=4, with_shared=False, x_2d=True, topk_2d=True
    )
    r0_2d, s0_none = local_moe_ffn(x0_2d, p0_2d, i0_2d, 4, w_gate=wg0_1, w_up=wu0_1, w_down=wd0_1)
    assert r0_2d.shape == (0, D_HEAD) and s0_none is None


def test_parameter_validation_errors():
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    for pattern, args, kwargs in build_parameter_error_cases(x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2):
        with pytest.raises(ParametersInvalid, match=pattern):
            local_moe_ffn(*args, **kwargs)
    with pytest.raises(ParametersInvalid, match="matching expert count"):
        torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:2], wsh2[:3], (6,))
    with pytest.raises(ParametersInvalid, match="Shared expert count N"):
        mod._parse_shared_group_sizes(6, None, 0)

    # row_chunk validation on torch_dense_moe_ffn_bf16_ref (-1, 0, bool rejected; 1 matches default)
    for bad_chunk in (-1, 0, True, False):
        with pytest.raises(ParametersInvalid, match="row_chunk must be a positive int"):
            torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (3, 2, 1), row_chunk=bad_chunk)
    ref_default_n4 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (3, 2, 1))
    ref_chunk1_n4 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1, wsh2, (3, 2, 1), row_chunk=1)
    assert torch.allclose(ref_chunk1_n4.float(), ref_default_n4.float(), atol=2**-7, rtol=2**-7)
    ref_default_n1 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None)
    ref_chunk1_n1 = torch_dense_moe_ffn_bf16_ref(x_sh, wsh1[:1], wsh2[:1], None, row_chunk=1)
    assert torch.allclose(ref_chunk1_n1.float(), ref_default_n1.float(), atol=2**-7, rtol=2**-7)


def test_get_device_num_groups_and_num_aic_priority(monkeypatch):
    # Environment variable LOCAL_MOE_FFN_NUM_GROUPS is no longer honored; device topology is always used.
    _DEVICE_GROUPS_CACHE.clear()
    monkeypatch.setenv("LOCAL_MOE_FFN_NUM_GROUPS", "16")
    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        get_device_properties=lambda idx: SimpleNamespace(cube_core_num=28, vector_core_num=56),
    )
    with patch.object(torch, "npu", fake_npu, create=True):
        assert _get_device_num_groups(None) == 28
        assert _get_device_num_groups(torch.device("cpu")) == 28  # cached for dev_idx=0

    monkeypatch.delenv("LOCAL_MOE_FFN_NUM_GROUPS", raising=False)
    _DEVICE_GROUPS_CACHE.clear()
    fake_npu_capped = SimpleNamespace(
        is_available=lambda: False,
        get_device_properties=lambda idx: SimpleNamespace(cube_core_num=40, vector_core_num=80),
    )
    with patch.object(torch, "npu", fake_npu_capped, create=True):
        assert _get_device_num_groups(0) == 32

    _DEVICE_GROUPS_CACHE.clear()
    fake_npu_cube_only = SimpleNamespace(
        is_available=lambda: False,
        get_device_properties=lambda idx: SimpleNamespace(cube_core_num=24, vector_core_num=0),
    )
    with patch.object(torch, "npu", fake_npu_cube_only, create=True):
        assert _get_device_num_groups(1) == 24

    _DEVICE_GROUPS_CACHE.clear()

    def _boom(_idx):
        raise RuntimeError("no device")

    fake_npu_err = SimpleNamespace(is_available=lambda: False, get_device_properties=_boom)
    with patch.object(torch, "npu", fake_npu_err, create=True):
        assert _probe_device_num_groups(2) is None
        assert _get_device_num_groups(2) == 20
        assert 2 not in _DEVICE_GROUPS_CACHE

    _DEVICE_GROUPS_CACHE.clear()
    fake_npu_bad = SimpleNamespace(
        is_available=lambda: False,
        get_device_properties=lambda idx: SimpleNamespace(cube_core_num=20, vector_core_num=1),
    )
    with patch.object(torch, "npu", fake_npu_bad, create=True):
        with pytest.raises(ParametersInvalid, match="Unsupported NPU core topology"):
            _get_device_num_groups(3)
        assert 3 not in _DEVICE_GROUPS_CACHE
    _DEVICE_GROUPS_CACHE.clear()

    # Transient probe failure on device 0 must NOT poison cache; recovery without clearing cache allows 28 & blocks 29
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
    fake_dev = SimpleNamespace(type="npu", index=0)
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
        patch.object(mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(mod, "_is_custom_op_registered", return_value=True),
        patch.object(mod, "_is_aclnn_op_available", return_value=True),
        patch.object(mod, "_device_matches", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        patch.object(mod, "_local_moe_ffn_op", side_effect=_fake_op),
    ):
        # Probe failure: query=False, fused=True raises probe error, fused=None falls back, cache stays unpoisoned
        assert _get_device_num_groups(0) == 20
        assert 0 not in _DEVICE_GROUPS_CACHE
        assert not is_local_moe_ffn_supported(x, probs, idx, 4, num_aic=28, **common_kw)
        with pytest.raises(ParametersInvalid, match="failed to probe Ascend 950 device core topology"):
            local_moe_ffn(x, probs, idx, 4, fused=True, num_aic=28, **common_kw)
        with (
            patch.object(mod, "torch_routed_moe_ffn_bf16_ref", return_value=torch.zeros_like(x)) as m_r,
            patch.object(mod, "torch_dense_moe_ffn_bf16_ref", return_value=torch.zeros_like(x_sh)) as m_s,
        ):
            r_fb, s_fb = local_moe_ffn(x, probs, idx, 4, fused=None, num_aic=28, **common_kw)
            assert m_r.called and m_s.called
            assert r_fb.shape == x.shape and s_fb is not None and s_fb.shape == x_sh.shape
        assert 0 not in _DEVICE_GROUPS_CACHE

        # Recovery WITHOUT clearing _DEVICE_GROUPS_CACHE: 28 runs fused, 29 is still blocked
        probe_state["fail"] = False
        assert is_local_moe_ffn_supported(x, probs, idx, 4, num_aic=28, **common_kw)
        assert _DEVICE_GROUPS_CACHE[0] == 28
        local_moe_ffn(x, probs, idx, 4, fused=None, num_aic=28, **common_kw)
        local_moe_ffn(x, probs, idx, 4, fused=True, **common_kw)
        local_moe_ffn(x, probs, idx, 4, fused=True, num_aic=16, **common_kw)
        local_moe_ffn(x, probs, idx, 4, fused=True, num_aic=28, **common_kw)
        assert captured_aic == [28, 28, 16, 28]

        # Adjacent value 29 > physical limit 28: query=False, fused=True fails fast with limit, fused=None falls back.
        assert not is_local_moe_ffn_supported(x, probs, idx, 4, num_aic=29, **common_kw)
        with pytest.raises(ParametersInvalid, match=r"num_aic <= 28.*device limit=28"):
            local_moe_ffn(x, probs, idx, 4, fused=True, num_aic=29, **common_kw)
        with (
            patch.object(mod, "torch_routed_moe_ffn_bf16_ref", return_value=torch.zeros_like(x)) as m_r,
            patch.object(mod, "torch_dense_moe_ffn_bf16_ref", return_value=torch.zeros_like(x_sh)) as m_s,
        ):
            r_fb, s_fb = local_moe_ffn(x, probs, idx, 4, fused=None, num_aic=29, **common_kw)
            assert m_r.called and m_s.called
            assert r_fb.shape == x.shape and s_fb is not None and s_fb.shape == x_sh.shape
    _DEVICE_GROUPS_CACHE.clear()


def test_aclnn_symbol_availability_and_search_paths(tmp_path, monkeypatch):
    _ACLNN_SYMBOL_CACHE.clear()
    custom_dir, custom_so, pkg_vendors, pkg_so, opp_dir, opp_so = create_mock_opapi_vendor_layout(tmp_path)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", f"{custom_dir}:")
    monkeypatch.setenv("ASCEND_OPP_PATH", str(opp_dir))

    with patch.object(mod, "_get_package_vendors_dir", return_value=pkg_vendors):
        paths = mod._iter_custom_opapi_lib_paths()
        assert paths == [str(custom_so.resolve()), str(pkg_so.resolve()), str(opp_so.resolve())]

        # Only pkg_so has both exec + GetWorkspaceSize symbols; custom_so misses GetWorkspaceSize; opp_so fails dlopen.
        def _fake_cdll(path: str):
            if path == str(custom_so.resolve()):
                return SimpleNamespace(aclnnLocalMoeFfn=object())
            if path == str(pkg_so.resolve()):
                return SimpleNamespace(aclnnLocalMoeFfn=object(), aclnnLocalMoeFfnGetWorkspaceSize=object())
            raise OSError("cannot open")

        with patch.object(mod.ctypes, "CDLL", side_effect=_fake_cdll):
            _ACLNN_SYMBOL_CACHE.clear()
            assert mod._is_aclnn_op_available()

        # Schema exists, but none of the candidate libraries contain both symbols -> False / fallback / RuntimeError.
        def _fake_cdll_missing(_path: str):
            return SimpleNamespace(aclnnLocalMoeFfn=object())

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
        fake_dev = SimpleNamespace(type="npu", index=0)
        with (
            patch.object(mod.ctypes, "CDLL", side_effect=_fake_cdll_missing),
            patch.object(mod, "get_npu_device", return_value=NPUDevice.A5),
            patch.object(mod, "_is_custom_op_registered", return_value=True),
            patch.object(mod, "_probe_device_num_groups", return_value=28),
            patch.object(mod, "_device_matches", return_value=True),
            patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
        ):
            _ACLNN_SYMBOL_CACHE.clear()
            assert not mod._is_aclnn_op_available()
            assert not is_local_moe_ffn_supported(x, probs, idx, 4, **common_kw)
            with pytest.raises(RuntimeError, match="aclnnLocalMoeFfn"):
                local_moe_ffn(x, probs, idx, 4, fused=True, **common_kw)
            with (
                patch.object(mod, "torch_routed_moe_ffn_bf16_ref", return_value=torch.zeros_like(x)) as m_r,
                patch.object(mod, "torch_dense_moe_ffn_bf16_ref", return_value=torch.zeros_like(x_sh)) as m_s,
            ):
                r_fb, s_fb = local_moe_ffn(x, probs, idx, 4, fused=None, **common_kw)
                assert m_r.called and m_s.called
                assert r_fb.shape == x.shape and s_fb is not None and s_fb.shape == x_sh.shape
    _ACLNN_SYMBOL_CACHE.clear()


def test_support_check_and_mocked_a5_dispatch():
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()
    common_kw = dict(w_gate=wg, w_up=wu, w_down=wd, x_shared=x_sh, w_shared_fc1=wsh1, w_shared_fc2=wsh2)

    # Non-NPU CPU tensors -> False
    assert not is_local_moe_ffn_supported(x, probs, idx, 4, shared_group_sizes=(3, 2, 1), **common_kw)
    assert not is_local_moe_ffn_supported("not_tensor", probs, idx, 4, **common_kw)

    fake_dev = SimpleNamespace(type="npu", index=0)

    def _mock_support_call(**overrides):
        args = dict(
            x=x,
            topk_probs=probs,
            topk_indices=idx,
            num_experts=4,
            shared_group_sizes=(3, 2, 1),
            num_aic=28,
            **common_kw,
        )
        args.update(overrides)
        return is_local_moe_ffn_supported(**args)

    with (
        patch.object(mod, "get_npu_device", return_value=NPUDevice.A2),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
    ):
        assert not _mock_support_call()

    with (
        patch.object(mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(mod, "_is_custom_op_registered", return_value=True),
        patch.object(mod, "_is_aclnn_op_available", return_value=True),
        patch.object(mod, "_probe_device_num_groups", return_value=28),
        patch.object(mod, "_device_matches", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
    ):
        assert _mock_support_call()
        assert not _mock_support_call(x_shared=None, w_shared_fc1=None, w_shared_fc2=None, shared_group_sizes=None)
        assert not _mock_support_call(x=x.float())
        assert not _mock_support_call(x_shared=x_sh.float())
        assert not _mock_support_call(x_shared=torch.zeros((6, 128), dtype=torch.bfloat16))
        assert not _mock_support_call(w_shared_fc1=None)
        assert not _mock_support_call(topk_indices=idx[:, :2, :])
        assert not _mock_support_call(num_experts=0)
        assert not _mock_support_call(num_aic=True)
        assert not _mock_support_call(w_gate=wg.float())
        assert not _mock_support_call(shared_group_sizes=(1, 1, 1))
        assert not _mock_support_call(shared_group_sizes=(3, 3))
        assert not _mock_support_call(num_aic=64)

        # Support check for N=1, N=2, N=3
        assert _mock_support_call(w_shared_fc1=wsh1[:1], w_shared_fc2=wsh2[:1], shared_group_sizes=None)
        assert _mock_support_call(w_shared_fc1=wsh1[:2], w_shared_fc2=wsh2[:2], shared_group_sizes=(6,))
        assert _mock_support_call(w_shared_fc1=wsh1[:3], w_shared_fc2=wsh2[:3], shared_group_sizes=(4, 2))

        # Runtime bounds checks
        bound_cases = [
            dict(s_len=0, heads=2, num_experts=4, m_sh=6, group_sizes_3=(6, 0, 0), resolved_aic=28),
            dict(s_len=4, heads=2, num_experts=4, m_sh=0, group_sizes_3=(0, 0, 0), resolved_aic=28),
            dict(s_len=4, heads=14, num_experts=4, m_sh=6, group_sizes_3=(6, 0, 0), resolved_aic=28),
            dict(s_len=4, heads=2, num_experts=300, m_sh=6, group_sizes_3=(6, 0, 0), resolved_aic=28),
            dict(s_len=4, heads=10, num_experts=200, m_sh=6, group_sizes_3=(6, 0, 0), resolved_aic=1),
            dict(s_len=2_000_000, heads=2, num_experts=4, m_sh=6, group_sizes_3=(6, 0, 0), resolved_aic=28),
            dict(s_len=4, heads=2, num_experts=4, m_sh=4096, group_sizes_3=(4096, 0, 0), resolved_aic=1),
        ]
        for bound_kw in bound_cases:
            assert mod._check_kernel_runtime_bounds(**bound_kw) is not None

        # Kernel dispatch invocation for N=4, N=3, N=2, N=1 + zero-copy verification
        captured: dict[str, tuple] = {}

        def _fake_op(*op_args):
            captured["args"] = op_args
            return torch.zeros_like(op_args[0]), torch.zeros_like(op_args[7])

        with patch.object(mod, "_local_moe_ffn_op", side_effect=_fake_op):
            # N=4 (3 modalities)
            out_r, out_s = local_moe_ffn(
                x,
                probs.to(torch.bfloat16),
                idx.to(torch.int64),
                4,
                shared_group_sizes=(3, 2, 1),
                fused=True,
                **common_kw,
            )
            assert out_r.shape == x.shape and out_s is not None and out_s.shape == x_sh.shape
            assert captured["args"][1].dtype == torch.float32
            assert captured["args"][2].dtype == torch.int32
            assert captured["args"][8] is wsh1 and captured["args"][9] is wsh2
            assert captured["args"][10] == [3, 2, 1]
            assert captured["args"][11] == 28

            # N=3 (2 modalities)
            local_moe_ffn(
                x,
                probs,
                idx,
                4,
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                x_shared=x_sh,
                w_shared_fc1=wsh1[:3],
                w_shared_fc2=wsh2[:3],
                shared_group_sizes=(4, 2),
                fused=True,
            )
            assert captured["args"][8].shape == (3, 2 * D_INTER_SHARED, D_HIDDEN_SHARED)
            assert captured["args"][9].shape == (3, D_HIDDEN_SHARED, D_INTER_SHARED)
            assert captured["args"][10] == [4, 2]

            # N=2 (1 modality)
            local_moe_ffn(
                x,
                probs,
                idx,
                4,
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                x_shared=x_sh,
                w_shared_fc1=wsh1[:2],
                w_shared_fc2=wsh2[:2],
                shared_group_sizes=(6,),
                fused=True,
            )
            assert captured["args"][8].shape == (2, 2 * D_INTER_SHARED, D_HIDDEN_SHARED)
            assert captured["args"][9].shape == (2, D_HIDDEN_SHARED, D_INTER_SHARED)
            assert captured["args"][10] == [6]

            # N=1 (shared-only -> shared_group_sizes is None)
            local_moe_ffn(
                x,
                probs,
                idx,
                4,
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                x_shared=x_sh,
                w_shared_fc1=wsh1[:1],
                w_shared_fc2=wsh2[:1],
                shared_group_sizes=None,
                fused=True,
            )
            assert captured["args"][8].shape == (1, 2 * D_INTER_SHARED, D_HIDDEN_SHARED)
            assert captured["args"][9].shape == (1, D_HIDDEN_SHARED, D_INTER_SHARED)
            assert captured["args"][10] is None

            # 2D x [S, 256] (H=1) + 2D topk [S, 6] + 4D routed weights [1, E, ...] passed directly zero-copy
            x2, p2, i2, wg4, wu4, wd4, xsh2, wsh1_2, wsh2_2 = _make_bf16_case(
                s_len=5,
                heads=1,
                num_experts=4,
                shared_group_sizes=(6,),
                routed_4d=True,
                x_2d=True,
                topk_2d=True,
            )
            assert is_local_moe_ffn_supported(
                x2,
                p2,
                i2,
                4,
                w_gate=wg4,
                w_up=wu4,
                w_down=wd4,
                x_shared=xsh2,
                w_shared_fc1=wsh1_2,
                w_shared_fc2=wsh2_2,
                shared_group_sizes=(6,),
                num_aic=28,
            )
            r2, s2 = local_moe_ffn(
                x2,
                p2,
                i2,
                4,
                w_gate=wg4,
                w_up=wu4,
                w_down=wd4,
                x_shared=xsh2,
                w_shared_fc1=wsh1_2,
                w_shared_fc2=wsh2_2,
                shared_group_sizes=(6,),
                fused=True,
            )
            assert r2.shape == (5, D_HEAD) and s2 is not None and s2.shape == (6, D_HIDDEN_SHARED)
            assert captured["args"][0].shape == (5, D_HEAD)
            assert captured["args"][0].data_ptr() == x2.data_ptr()
            assert captured["args"][4].shape == (1, 4, D_HEAD, D_EXPERT)
            assert captured["args"][4].data_ptr() == wg4.data_ptr()

        # Bound failure with fused=True vs auto fallback with fused=None
        x_empty_sh = torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16)
        with pytest.raises(ParametersInvalid, match="M_sh > 0"):
            local_moe_ffn(
                x,
                probs,
                idx,
                4,
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                x_shared=x_empty_sh,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes=(0, 0, 0),
                fused=True,
            )
        with (
            patch.object(mod, "torch_routed_moe_ffn_bf16_ref", return_value=torch.zeros_like(x)) as m_r,
            patch.object(
                mod,
                "torch_dense_moe_ffn_bf16_ref",
                return_value=torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16),
            ) as m_s,
        ):
            r_fb, s_fb = local_moe_ffn(
                x,
                probs,
                idx,
                4,
                w_gate=wg,
                w_up=wu,
                w_down=wd,
                x_shared=x_empty_sh,
                w_shared_fc1=wsh1,
                w_shared_fc2=wsh2,
                shared_group_sizes=(0, 0, 0),
                fused=None,
            )
            assert m_r.called and m_s.called
            assert r_fb.shape == x.shape and s_fb is not None and s_fb.shape == (0, D_HIDDEN_SHARED)

    # Unregistered op check
    with (
        patch.object(mod, "get_npu_device", return_value=NPUDevice.A5),
        patch.object(mod, "_is_custom_op_registered", return_value=False),
        patch.object(mod, "_probe_device_num_groups", return_value=28),
        patch.object(mod, "_device_matches", return_value=True),
        patch.object(torch.Tensor, "device", property(lambda _self: fake_dev)),
    ):
        assert not _mock_support_call()
        with pytest.raises(RuntimeError, match="not registered"):
            local_moe_ffn(x, probs, idx, 4, shared_group_sizes=(3, 2, 1), fused=True, **common_kw)

    # Exercise real _is_custom_op_registered helper
    assert isinstance(mod._is_custom_op_registered(), bool)
    with patch.object(torch, "ops", SimpleNamespace()):
        assert not mod._is_custom_op_registered()


def test_custom_op_wrapper_and_fake_tensor():
    op = _ensure_registered_local_moe_ffn_op()
    x, probs, idx, wg, wu, wd, x_sh, wsh1, wsh2 = _make_bf16_case()

    # Positive coverage through registered torch.ops.mindiesd.local_moe_ffn + FakeTensorMode
    with FakeTensorMode():
        fx = torch.empty((8, 2, D_HEAD), dtype=torch.bfloat16)
        fp = torch.empty((2, 8, 6), dtype=torch.float32)
        fi = torch.empty((2, 8, 6), dtype=torch.int32)
        fwg = torch.empty((8, D_HEAD, D_EXPERT), dtype=torch.bfloat16)
        fwu = torch.empty((8, D_HEAD, D_EXPERT), dtype=torch.bfloat16)
        fwd = torch.empty((8, D_EXPERT, D_HEAD), dtype=torch.bfloat16)
        fwg4 = fwg.view(2, 4, D_HEAD, D_EXPERT)
        fwu4 = fwu.view(2, 4, D_HEAD, D_EXPERT)
        fwd4 = fwd.view(2, 4, D_EXPERT, D_HEAD)
        fxsh = torch.empty((6, D_HIDDEN_SHARED), dtype=torch.bfloat16)
        for n_sh, gsizes in ((1, None), (2, [6]), (3, [4, 2]), (4, [3, 2, 1])):
            fwsh1 = torch.empty((n_sh, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.bfloat16)
            fwsh2 = torch.empty((n_sh, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.bfloat16)
            out_r, out_s = op(fx, fp, fi, 4, fwg, fwu, fwd, fxsh, fwsh1, fwsh2, gsizes, 28)
            assert tuple(out_r.shape) == (8, 2, D_HEAD) and out_r.dtype == torch.bfloat16
            assert tuple(out_s.shape) == (6, D_HIDDEN_SHARED) and out_s.dtype == torch.bfloat16
            out_r4, out_s4 = op(fx, fp, fi, 4, fwg4, fwu4, fwd4, fxsh, fwsh1, fwsh2, gsizes, 28)
            assert tuple(out_r4.shape) == (8, 2, D_HEAD) and tuple(out_s4.shape) == (6, D_HIDDEN_SHARED)

        # 2D x [S, 256] with both 2D [S, 6] and 3D [1, S, 6] topk + 3D/4D routed weights
        fx2 = torch.empty((8, D_HEAD), dtype=torch.bfloat16)
        fp2 = torch.empty((8, 6), dtype=torch.float32)
        fi2 = torch.empty((8, 6), dtype=torch.int32)
        fwsh1_1 = torch.empty((1, 2 * D_INTER_SHARED, D_HIDDEN_SHARED), dtype=torch.bfloat16)
        fwsh2_1 = torch.empty((1, D_HIDDEN_SHARED, D_INTER_SHARED), dtype=torch.bfloat16)
        out_r2, out_s2 = op(fx2, fp2, fi2, 4, fwg[:4], fwu[:4], fwd[:4], fxsh, fwsh1_1, fwsh2_1, None, 28)
        assert tuple(out_r2.shape) == (8, D_HEAD) and out_r2.dtype == torch.bfloat16
        assert tuple(out_s2.shape) == (6, D_HIDDEN_SHARED) and out_s2.dtype == torch.bfloat16
        out_r2_3d_tk, _ = op(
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
        assert tuple(out_r2_3d_tk.shape) == (8, D_HEAD)

        # Negative metadata cases rejected identically to the C++ plugin
        for bad_args in build_fake_tensor_negative_cases(fx, fp, fi, fwg, fwu, fwd, fxsh, fwsh1_1, fwsh2_1):
            with pytest.raises(RuntimeError):
                op(*bad_args)

    # Symbolic shape (SymInt) support via ShapeEnv + FakeTensorMode
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    wsh1_n1 = wsh1[:1]
    wsh2_n1 = wsh2[:1]
    with FakeTensorMode(shape_env=shape_env) as fake_mode:
        fx_sym = fake_mode.from_tensor(x, static_shapes=False, source=ConstantSource("x"))
        fxsh_sym = fake_mode.from_tensor(x_sh, static_shapes=False, source=ConstantSource("x_sh"))
        assert isinstance(fx_sym.shape[0], torch.SymInt)
        assert isinstance(fxsh_sym.shape[0], torch.SymInt)
        fwg_s = fake_mode.from_tensor(wg, static_shapes=True)
        fwu_s = fake_mode.from_tensor(wu, static_shapes=True)
        fwd_s = fake_mode.from_tensor(wd, static_shapes=True)
        fwsh1_s = fake_mode.from_tensor(wsh1_n1, static_shapes=True)
        fwsh2_s = fake_mode.from_tensor(wsh2_n1, static_shapes=True)
        # Ensure dynamic S and M_sh work through registered op with SymInt dimensions matching
        out_rs, out_ss = op(
            fx_sym,
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.float32),
            torch.empty((2, fx_sym.size(0), 6), dtype=torch.int32),
            4,
            fwg_s,
            fwu_s,
            fwd_s,
            fxsh_sym,
            fwsh1_s,
            fwsh2_s,
            None,
            28,
        )
        assert isinstance(out_rs.shape[0], torch.SymInt)
        assert isinstance(out_ss.shape[0], torch.SymInt)
        assert out_rs.shape[0] == fx_sym.shape[0] and out_rs.shape[1:] == (2, D_HEAD)
        assert out_ss.shape[0] == fxsh_sym.shape[0] and out_ss.shape[1] == D_HIDDEN_SHARED

    called = {}

    def _stub(*args):
        called["n"] = len(args)
        return x, x_sh

    with patch.object(torch.ops, "mindiesd", SimpleNamespace(local_moe_ffn=_stub), create=True):
        out_r, out_s = local_moe_ffn_op(x, probs, idx, 4, wg, wu, wd, x_sh, wsh1, wsh2, [3, 2, 1])
        assert called["n"] == 12 and out_r is x and out_s is x_sh


def test_assert_close_single_point_perturbation_and_guards():
    ref = torch.ones((513, 3, D_HEAD), dtype=torch.bfloat16)
    got_exact = ref.clone()
    metrics = npu_assert_close("exact_ones", got_exact, ref, rel_l2_tol=4e-3)
    assert metrics["matched_ratio"] == 1.0 and metrics["max_abs"] == 0.0 and metrics["norm_ratio"] == 1.0

    # Single-element perturbation (1.0 -> 0.0): cos ~0.999999, rel_l2 ~0.00159, but caught by max_abs <= max(0.1, 32*ulp)
    got_single = ref.clone()
    got_single[0, 0, 0] = 0.0
    with pytest.raises(AssertionError, match="max_abs="):
        npu_assert_close("single_point_drop", got_single, ref, rel_l2_tol=4e-3)

    # Elementwise matched_ratio failure (>1% elements off by 0.05, within absolute_floor=0.1)
    got_spread = ref.clone()
    got_spread[:10] = 1.05
    with pytest.raises(AssertionError, match="matched_ratio="):
        npu_assert_close("spread_mismatch", got_spread, ref, rel_l2_tol=1e-1)

    # Norm ratio failure (scaled uniformly by 1.02 -> cos == 1.0, caught by norm_ratio)
    got_scaled = (ref.float() * 1.02).to(torch.bfloat16)
    with pytest.raises(AssertionError, match="norm_ratio="):
        npu_assert_close("norm_scaled", got_scaled, ref, rel_l2_tol=1e-1, atol=0.1, rtol=0.1)

    # Non-contiguous / NaN / shape / dtype checks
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

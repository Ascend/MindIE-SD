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

"""Test-only W4A4 (all-layer MXFP4) weight quantizer and dense reference for MH-MoE d512."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mindiesd.layers.mhmoe.mhmoe_common import is_valid_int
from mindiesd.utils import ParametersInvalid
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    MAX_SHARED_EXPERTS,
    _swiglu7_f16_to_mxfp4_deq,
    _swiglu7_f32_to_mxfp4_deq,
    dequantize_mxfp4_to_f32,
    parse_shared_group_sizes,
    quantize_mxfp4_act_clip725,
    quantize_mxfp4_tensor,
)

D512_K_SH_FP4: int = D512_HIDDEN_SHARED // 2


def quantize_local_moe_ffn_w4a4_weights(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    *,
    mode: str = "clip725",
    shared_fc1_interleaved: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Test-only helper: quantize BF16/FP32 d512 MH-MoE weights into all-layer MXFP4 weight dict."""
    if w_gate.ndim not in (3, 4) or tuple(w_gate.shape[-2:]) != (D512_HEAD, D512_EXPERT):
        raise ParametersInvalid(
            f"w_gate must have shape [H*E, {D512_HEAD}, {D512_EXPERT}] or [H, E, {D512_HEAD}, {D512_EXPERT}], "
            f"got {tuple(w_gate.shape)}"
        )
    if tuple(w_up.shape) != tuple(w_gate.shape):
        raise ParametersInvalid(f"w_up shape {tuple(w_up.shape)} must match w_gate shape {tuple(w_gate.shape)}")
    if (
        w_down.ndim != w_gate.ndim
        or tuple(w_down.shape[:-2]) != tuple(w_gate.shape[:-2])
        or tuple(w_down.shape[-2:]) != (D512_EXPERT, D512_HEAD)
    ):
        raise ParametersInvalid(
            f"w_down must have leading dims {tuple(w_gate.shape[:-2])} and trailing "
            f"({D512_EXPERT}, {D512_HEAD}), got {tuple(w_down.shape)}"
        )

    wg_q, wg_s = quantize_mxfp4_tensor(w_gate.transpose(-1, -2).contiguous(), mode=mode)
    wu_q, wu_s = quantize_mxfp4_tensor(w_up.transpose(-1, -2).contiguous(), mode=mode)
    wd_q, wd_s = quantize_mxfp4_tensor(w_down.transpose(-1, -2).contiguous(), mode=mode)

    wsh1_q = wsh1_s = wsh2_q = wsh2_s = None
    if w_shared_fc1 is not None or w_shared_fc2 is not None:
        if w_shared_fc1 is None or w_shared_fc2 is None:
            raise ParametersInvalid("w_shared_fc1 and w_shared_fc2 must both be provided or both be None")
        if (
            w_shared_fc1.ndim != 3
            or not (1 <= int(w_shared_fc1.shape[0]) <= MAX_SHARED_EXPERTS)
            or tuple(w_shared_fc1.shape[1:]) != (2 * D512_INTER_SHARED, D512_HIDDEN_SHARED)
        ):
            raise ParametersInvalid(
                f"w_shared_fc1 must have shape [N, {2 * D512_INTER_SHARED}, {D512_HIDDEN_SHARED}] with "
                f"1 <= N <= {MAX_SHARED_EXPERTS}, got {tuple(w_shared_fc1.shape)}"
            )
        n_shared = int(w_shared_fc1.shape[0])
        if tuple(w_shared_fc2.shape) != (n_shared, D512_HIDDEN_SHARED, D512_INTER_SHARED):
            raise ParametersInvalid(
                f"w_shared_fc2 must have shape {(n_shared, D512_HIDDEN_SHARED, D512_INTER_SHARED)}, "
                f"got {tuple(w_shared_fc2.shape)}"
            )
        if shared_fc1_interleaved:
            wsh1_stacked = torch.cat((w_shared_fc1[:, 0::2, :], w_shared_fc1[:, 1::2, :]), dim=1).contiguous()
        else:
            wsh1_stacked = w_shared_fc1.contiguous()
        wsh1_q, wsh1_s = quantize_mxfp4_tensor(wsh1_stacked, mode=mode)
        wsh2_q, wsh2_s = quantize_mxfp4_tensor(w_shared_fc2.contiguous(), mode=mode)

    return {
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


def torch_dense_moe_ffn_w4a4_ref(
    x_shared: torch.Tensor,
    w_shared_fc1: torch.Tensor,
    w_shared_fc1_scale: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    w_shared_fc2_scale: torch.Tensor,
    shared_group_sizes: Sequence[int] | None = None,
    *,
    swiglu_dtype: str = "f16",
    row_chunk: int = 4096,
) -> torch.Tensor:
    """Hardware-faithful W4A4 reference for unified shared + optional group experts (7.25-clip MXFP4)."""
    if swiglu_dtype not in ("f16", "f32"):
        raise ParametersInvalid(f"Unsupported swiglu_dtype={swiglu_dtype!r}; expected 'f16' or 'f32'")
    if not is_valid_int(row_chunk) or row_chunk <= 0:
        raise ParametersInvalid(f"row_chunk must be a positive int, got {row_chunk!r}")
    if (
        w_shared_fc1.ndim != 3
        or w_shared_fc1_scale.ndim != 3
        or w_shared_fc2.ndim != 3
        or w_shared_fc2_scale.ndim != 3
        or len(
            {
                w_shared_fc1.shape[0],
                w_shared_fc1_scale.shape[0],
                w_shared_fc2.shape[0],
                w_shared_fc2_scale.shape[0],
            }
        )
        != 1
    ):
        raise ParametersInvalid(
            "w_shared_fc1/scale and w_shared_fc2/scale must be 3D tensors with matching expert count N"
        )
    m_sh = int(x_shared.shape[0])
    d_hidden_sh = int(x_shared.shape[-1])
    d_inter_sh = int(w_shared_fc2.shape[-1]) * 2
    n_shared = int(w_shared_fc1.shape[0])
    group_sizes_3 = parse_shared_group_sizes(m_sh, shared_group_sizes, n_shared)
    if m_sh == 0:
        return torch.empty((0, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)

    w_sh1 = dequantize_mxfp4_to_f32(w_shared_fc1[0], w_shared_fc1_scale[0])
    w_sh2 = dequantize_mxfp4_to_f32(w_shared_fc2[0], w_shared_fc2_scale[0])
    w_sh1_g_t = w_sh1[:d_inter_sh].t().contiguous()
    w_sh1_u_t = w_sh1[d_inter_sh:].t().contiguous()
    w_sh2_t = w_sh2.t().contiguous()

    def _run_fc1_act(x_deq: torch.Tensor, wg_t: torch.Tensor, wu_t: torch.Tensor) -> torch.Tensor:
        if swiglu_dtype == "f16":
            g_f16 = (x_deq @ wg_t).clamp(-65504.0, 65504.0).to(torch.float16)
            u_f16 = (x_deq @ wu_t).clamp(-65504.0, 65504.0).to(torch.float16)
            return _swiglu7_f16_to_mxfp4_deq(g_f16, u_f16)
        return _swiglu7_f32_to_mxfp4_deq(
            (x_deq @ wg_t).to(torch.bfloat16),
            (x_deq @ wu_t).to(torch.bfloat16),
        )

    out_bf16 = torch.empty((m_sh, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)
    if n_shared > 1:
        n_groups = n_shared - 1
        cursor = 0
        for grp_id in range(n_groups):
            sz = group_sizes_3[grp_id]
            if sz == 0:
                continue
            wm1 = dequantize_mxfp4_to_f32(w_shared_fc1[1 + grp_id], w_shared_fc1_scale[1 + grp_id])
            wm2 = dequantize_mxfp4_to_f32(w_shared_fc2[1 + grp_id], w_shared_fc2_scale[1 + grp_id])
            wm1_g_t = wm1[:d_inter_sh].t().contiguous()
            wm1_u_t = wm1[d_inter_sh:].t().contiguous()
            wm2_t = wm2.t().contiguous()
            for c0 in range(0, sz, row_chunk):
                c1 = min(c0 + row_chunk, sz)
                _, _, x_deq = quantize_mxfp4_act_clip725(
                    x_shared[cursor + c0 : cursor + c1].to(torch.bfloat16), via_bf16=True
                )
                sh_h = _run_fc1_act(x_deq, w_sh1_g_t, w_sh1_u_t)
                grp_h = _run_fc1_act(x_deq, wm1_g_t, wm1_u_t)
                out_bf16[cursor + c0 : cursor + c1] = ((sh_h @ w_sh2_t) + (grp_h @ wm2_t)).to(torch.bfloat16)
            cursor += sz
    else:
        for c0 in range(0, m_sh, row_chunk):
            c1 = min(c0 + row_chunk, m_sh)
            _, _, x_deq = quantize_mxfp4_act_clip725(x_shared[c0:c1].to(torch.bfloat16), via_bf16=True)
            sh_h = _run_fc1_act(x_deq, w_sh1_g_t, w_sh1_u_t)
            out_bf16[c0:c1] = (sh_h @ w_sh2_t).to(torch.bfloat16)

    return out_bf16

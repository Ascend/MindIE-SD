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

"""Test-only W8A8 (all-layer OCP MXFP8) weight quantizer and routed reference for MH-MoE d512."""

from __future__ import annotations

import torch

from mindiesd.utils import ParametersInvalid
from tests.UT.layers.mhmoe.mhmoe_ref_common import (
    D512_EXPERT,
    D512_HEAD,
    D512_HIDDEN_SHARED,
    D512_INTER_SHARED,
    MAX_SHARED_EXPERTS,
    MX_GROUP_SIZE,
    _flatten_routed_weight,
    _swiglu7_f32_to_mxfp8_deq,
    dequantize_mxfp8_to_f32,
    normalize_routed_inputs,
    quantize_mxfp8_act_ocp,
    quantize_mxfp8_tensor,
)


def quantize_local_moe_ffn_w8a8_weights(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    *,
    shared_fc1_interleaved: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Test-only helper: quantize BF16/FP32 d512 MH-MoE weights into OCP MXFP8 weight dict."""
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

    wg_q, wg_s = quantize_mxfp8_tensor(w_gate.transpose(-1, -2).contiguous())
    wu_q, wu_s = quantize_mxfp8_tensor(w_up.transpose(-1, -2).contiguous())
    wd_q, wd_s = quantize_mxfp8_tensor(w_down.transpose(-1, -2).contiguous())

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
        wsh1_q, wsh1_s = quantize_mxfp8_tensor(wsh1_stacked)
        wsh2_q, wsh2_s = quantize_mxfp8_tensor(w_shared_fc2.contiguous())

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


def torch_routed_moe_ffn_w8a8_ref(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
) -> torch.Tensor:
    """Hardware-faithful W8A8 reference for routed local MoE FFN (OCP MXFP8)."""
    x_3d, probs_3d, idx_3d, seq_len, heads, squeeze_output = normalize_routed_inputs(x, topk_probs, topk_indices)
    d_head = int(x_3d.shape[-1])
    d_expert = int(w_gate.shape[-2])
    k_head_scale = d_head // MX_GROUP_SIZE
    k_exp_scale = d_expert // MX_GROUP_SIZE
    wg_q = _flatten_routed_weight(w_gate, heads, int(num_experts), d_expert, d_head)
    wg_s = _flatten_routed_weight(w_gate_scale, heads, int(num_experts), d_expert, k_head_scale)
    wu_q = _flatten_routed_weight(w_up, heads, int(num_experts), d_expert, d_head)
    wu_s = _flatten_routed_weight(w_up_scale, heads, int(num_experts), d_expert, k_head_scale)
    wd_q = _flatten_routed_weight(w_down, heads, int(num_experts), d_head, d_expert)
    wd_s = _flatten_routed_weight(w_down_scale, heads, int(num_experts), d_head, k_exp_scale)

    device = x_3d.device
    if seq_len == 0:
        empty = torch.empty((0, heads, d_head), device=device, dtype=torch.bfloat16)
        return empty.squeeze(1) if squeeze_output else empty

    out_f32 = torch.zeros((seq_len, heads, d_head), device=device, dtype=torch.float32)
    for h in range(heads):
        _, _, x_h_deq = quantize_mxfp8_act_ocp(x_3d[:, h, :].to(torch.bfloat16))
        idx_h = idx_3d[h].to(torch.int64)
        prob_h = probs_3d[h].to(torch.float32)

        s_grid = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand_as(idx_h)
        flat_e = idx_h.reshape(-1)
        flat_s = s_grid.reshape(-1)
        flat_p = prob_h.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_s = flat_s[order]
        sorted_p = flat_p[order]

        counts = torch.bincount(sorted_e.cpu(), minlength=num_experts).tolist()
        cursor = 0
        e_base = h * num_experts
        for local_e, m_e in enumerate(counts):
            if m_e == 0:
                continue
            stop = cursor + m_e
            tok_idx = sorted_s[cursor:stop]
            tok_prob = sorted_p[cursor:stop]
            cursor = stop

            fe = e_base + local_e
            x_deq = x_h_deq.index_select(0, tok_idx)
            wg_deq = dequantize_mxfp8_to_f32(wg_q[fe], wg_s[fe])
            wu_deq = dequantize_mxfp8_to_f32(wu_q[fe], wu_s[fe])
            wd_deq = dequantize_mxfp8_to_f32(wd_q[fe], wd_s[fe])

            gate_bf16 = (x_deq @ wg_deq.t()).to(torch.bfloat16)
            up_bf16 = (x_deq @ wu_deq.t()).to(torch.bfloat16)
            h_deq = _swiglu7_f32_to_mxfp8_deq(gate_bf16, up_bf16)
            y_e = (h_deq @ wd_deq.t()).to(torch.bfloat16)
            out_f32[:, h, :].index_add_(0, tok_idx, y_e.to(torch.float32) * tok_prob.unsqueeze(-1))

    out_bf16 = out_f32.to(torch.bfloat16)
    return out_bf16.squeeze(1) if squeeze_output else out_bf16

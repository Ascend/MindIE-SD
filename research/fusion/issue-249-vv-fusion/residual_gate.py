#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Explicit Addcmul VV fusion prototype; not a default model replacement."""

import torch


def _validate(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
    gate_dtype: torch.dtype | None = None,
) -> None:
    if residual.ndim != 3 or branch.shape != residual.shape:
        raise ValueError("residual and branch must have identical [B,S,D] shapes")
    try:
        output_shape = torch.broadcast_shapes(residual.shape, gate.shape)
    except RuntimeError as error:
        raise ValueError("gate must broadcast to the residual [B,S,D] shape") from error
    if output_shape != residual.shape:
        raise ValueError("gate must not expand the residual [B,S,D] shape")
    if residual.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("supported dtypes: float16, bfloat16, float32")
    expected_gate_dtype = residual.dtype if gate_dtype is None else gate_dtype
    if residual.dtype != branch.dtype or gate.dtype != expected_gate_dtype:
        raise ValueError("activation dtypes must match; gate dtype must match the selected contract")
    if residual.device != branch.device or residual.device != gate.device:
        raise ValueError("all input devices must match")


def reference_residual_gate(residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Eager model semantics: round multiplication before residual addition."""
    _validate(residual, branch, gate)
    return residual + branch * gate


def fused_residual_gate(residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused Addcmul. Low-precision intermediate rounding may differ from eager.

    This is an opt-in prototype. Callers must evaluate the returned differences
    before model integration. No production dispatch or compilation flag changes.
    """
    _validate(residual, branch, gate)
    return torch.addcmul(residual, branch, gate).contiguous()


def reference_wan_residual_gate(residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Wan FFN semantics: FP32 multiply/add, followed by activation dtype cast."""
    _validate(residual, branch, gate, gate_dtype=torch.float32)
    return reference_residual_gate(residual.float(), branch.float(), gate.float()).to(residual.dtype)


def wan_residual_gate(residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Opt-in Wan FP32-compute prototype with explicit output cast."""
    _validate(residual, branch, gate, gate_dtype=torch.float32)
    return fused_residual_gate(residual.float(), branch.float(), gate.float()).to(residual.dtype)

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validated Python entry point for the H3 VAE QKV RMSNorm + RoPE operator."""

import math

import torch

from ..utils import ParametersInvalid
from . import register_ops

HEADS = 32
HEAD_DIM = 64
ROTARY_DIM = 48
QKV_WIDTH = 3 * HEAD_DIM


def _validate_inputs(qkv, cos, sin, eps, copy_value):
    if not isinstance(qkv, torch.Tensor):
        raise ParametersInvalid("h3_vae_qkv_norm_rope: qkv must be a torch.Tensor")
    if qkv.dim() != 4 or qkv.shape[2] != HEADS or qkv.shape[3] != QKV_WIDTH:
        raise ParametersInvalid(f"h3_vae_qkv_norm_rope: qkv must be [B,S,{HEADS},{QKV_WIDTH}]")
    if qkv.dtype != torch.float16:
        raise ParametersInvalid("h3_vae_qkv_norm_rope: qkv must be float16")
    if not qkv.is_contiguous():
        raise ParametersInvalid("h3_vae_qkv_norm_rope: qkv must be contiguous")
    if qkv.shape[0] <= 0 or qkv.shape[1] <= 0:
        raise ParametersInvalid("h3_vae_qkv_norm_rope: qkv batch and sequence must be positive")
    for name, rope in (("cos", cos), ("sin", sin)):
        if not isinstance(rope, torch.Tensor):
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} must be a torch.Tensor")
        if rope.device != qkv.device:
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} must be on the same device as qkv")
        if rope.dtype != torch.float16:
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} must be float16")
        if not rope.is_contiguous():
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} must be contiguous")
        if rope.dim() != 4 or rope.shape[2] != 1 or rope.shape[3] != ROTARY_DIM:
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} must be [1|B,S,1,{ROTARY_DIM}]")
        if rope.shape[0] not in (1, qkv.shape[0]):
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} batch must be 1 or B")
        if rope.shape[1] != qkv.shape[1]:
            raise ParametersInvalid(f"h3_vae_qkv_norm_rope: {name} sequence must equal S")
    if not isinstance(copy_value, bool):
        raise ParametersInvalid("h3_vae_qkv_norm_rope: copy_value must be a bool")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ParametersInvalid("h3_vae_qkv_norm_rope: eps must be a finite positive number")


def _execute_h3_vae_qkv_norm_rope(qkv, cos, sin, eps, copy_value):
    """Dispatch framework-validated tensors through the checked native operator."""
    return torch.ops.mindiesd.h3_vae_qkv_norm_rope(qkv, cos, sin, eps, copy_value)


def h3_vae_qkv_norm_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
    copy_value: bool = True,
) -> torch.Tensor:
    """Fuse QKV RMSNorm and split-half RoPE for the MiniMax H3 video VAE decoder.

    Args:
        qkv (torch.Tensor): Contiguous NPU FP16 packed QKV ``[B,S,32,192]``.
        cos (torch.Tensor): Contiguous FP16 cosine table ``[1|B,S,1,48]``.
        sin (torch.Tensor): Contiguous FP16 sine table ``[1|B,S,1,48]``.
        eps (float): Positive finite RMSNorm epsilon. Default: 1e-5.
        copy_value (bool): Copy V into the output when true. When false only Q/K
            are produced and the caller keeps consuming the packed V view.

    Returns:
        torch.Tensor: FP16 ``[3,B,32,S,64]`` with V, or ``[2,B,32,S,64]`` without.

    Raises:
        ParametersInvalid: Invalid inputs. Operator execution errors propagate unchanged.
    """

    _validate_inputs(qkv, cos, sin, eps, copy_value)
    if qkv.device.type != "npu":
        raise ParametersInvalid("h3_vae_qkv_norm_rope: qkv must be an NPU tensor")
    return _execute_h3_vae_qkv_norm_rope(qkv, cos, sin, eps, copy_value)


@register_ops.register_mindie_fake_op("h3_vae_qkv_norm_rope")
def h3_vae_qkv_norm_rope_fake(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
    copy_value: bool = True,
) -> torch.Tensor:
    _validate_inputs(qkv, cos, sin, eps, copy_value)
    branches = 3 if copy_value else 2
    return qkv.new_empty((branches, qkv.shape[0], HEADS, qkv.shape[1], HEAD_DIM))


__all__ = ["h3_vae_qkv_norm_rope"]

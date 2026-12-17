# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Non-affine channel RMS normalization for video tensors."""

import math

import torch
from torch.nn import functional

from .triton_utils import _TRITON_ON_ASCEND


def _validate(x, eps, activation):
    if not isinstance(x, torch.Tensor) or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("x must be a BF16, FP16 or FP32 tensor")
    if x.ndim != 5 or x.numel() == 0:
        raise ValueError("x must be a nonempty NCTHW tensor")
    if not isinstance(eps, float) or not math.isfinite(eps) or not 2**-149 <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("eps must be a positive finite float in FP32 range")
    if activation is not None and (not isinstance(activation, str) or activation not in ("silu", "relu")):
        raise ValueError("activation must be None, 'silu' or 'relu'")


def _can_fuse(x):
    return (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.shape[1] in (64, 128, 256, 512)
        and x.numel() // x.shape[0] < 2**31
        and _TRITON_ON_ASCEND
    )


def is_channel_rms_norm_act_supported(x: torch.Tensor, eps: float = 1e-8, activation: str | None = None) -> bool:
    """Check whether the fused NPU implementation can handle this call."""
    try:
        _validate(x, eps, activation)
    except (TypeError, ValueError):
        return False
    return _can_fuse(x)


def channel_rms_norm_act(
    x: torch.Tensor,
    eps: float = 1e-8,
    activation: str | None = None,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Normalize NCTHW across C in FP32, round to the input dtype, then apply optional SiLU or ReLU.

    Set fused=True to require Triton, False for PyTorch, or None for automatic dispatch.
    """
    _validate(x, eps, activation)
    if fused is not None and not isinstance(fused, bool):
        raise TypeError("fused must be None, True or False")
    if fused is not False and _can_fuse(x):
        from ._channel_rms_norm_triton import launch_channel_rms

        return launch_channel_rms(x, eps, {None: 0, "silu": 1, "relu": 2}[activation])
    if fused:
        raise RuntimeError("Channel RMSNorm fusion requires an eligible BF16 NPU input and Triton-Ascend")

    x32 = x.float()
    y = (x32 * torch.rsqrt(x32.square().mean(dim=1, keepdim=True) + eps)).to(x.dtype)
    if activation == "silu":
        return functional.silu(y)
    if activation == "relu":
        return functional.relu(y)
    return y

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Distributed GroupNorm for spatially sharded image and video VAE inference."""

from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F


_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_LAYOUT_RANK = {"NCHW": 4, "NHWC": 4, "NCTHW": 5}


def _torch_stats(x, groups, nhwc):
    cf = x.movedim(-1, 1) if nhwc else x
    grouped = cf.float().reshape(cf.shape[0], groups, -1)
    variance, mean = torch.var_mean(grouped, dim=-1, correction=0)
    count = torch.full_like(mean, grouped.shape[-1])
    return torch.stack((mean, variance * count, count), dim=-1).reshape(-1, 3)


def _torch_merge(parts):
    means, m2, counts = parts.unbind(-1)
    count = counts.sum(0)
    mean = (means * counts).sum(0) / count
    m2 = (m2 + counts * (means - mean).square()).sum(0)
    return torch.stack((mean, m2, count), dim=-1)


def _torch_apply(x, stats, groups, weight, bias, eps, activation, nhwc, output_dtype, activation_dtype):
    cf = x.movedim(-1, 1) if nhwc else x
    grouped = cf.float().reshape(cf.shape[0], groups, -1)
    mean, m2, count = stats.reshape(cf.shape[0], groups, 3).unbind(-1)
    y = ((grouped - mean.unsqueeze(-1)) * torch.rsqrt(m2 / count + eps).unsqueeze(-1)).reshape_as(cf)
    affine_shape = (1, cf.shape[1]) + (1,) * (cf.ndim - 2)
    if weight is not None:
        y = y * weight.float().view(affine_shape)
    if bias is not None:
        y = y + bias.float().view(affine_shape)
    if activation == "swish":
        y = F.silu(y.to(activation_dtype).float())
    y = y.to(output_dtype)
    return y.movedim(1, -1).contiguous() if nhwc else y


def dist_group_norm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    activation: str = "identity",
    device_group: dist.ProcessGroup | None = None,
    local_only: bool = False,
    layout: str = "NHWC",
    output_dtype: torch.dtype | None = None,
    *,
    communication_guard=nullcontext,
    activation_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply inference GroupNorm across disjoint spatial shards of the same samples.

    Each rank owns all channels of a nonempty NCHW, NCTHW or NHWC shard. Shards
    may have different spatial sizes. Batch order, channels and group count must
    match across ranks. Exclude padding and convolution halos from the input.
    Pass the spatial process group when other forms of parallelism are active.
    An omitted group uses the default group. Set local_only for independent tiles.

    Per-group FP32 mean, centered sum of squares and element count are merged by
    one all-gather. Weight and bias are optional per-channel affine parameters.
    With activation="swish", activation_dtype optionally rounds the affine result
    before SiLU; the default keeps it in FP32. The result follows x's shape and
    dtype unless output_dtype is specified. Backward is unsupported.
    """
    if layout not in _LAYOUT_RANK or x.ndim != _LAYOUT_RANK[layout]:
        raise ValueError(f"expected NCHW, NCTHW or NHWC with matching rank, got {layout!r} and shape {tuple(x.shape)}")
    nhwc = layout == "NHWC"
    channels = x.shape[-1] if nhwc else x.shape[1]
    if num_groups < 1 or channels % num_groups or not x.numel():
        raise ValueError("expected a nonempty tensor with channels divisible by a positive num_groups")
    if activation not in ("swish", "identity"):
        raise ValueError("activation must be 'identity' or 'swish'")
    output_dtype = x.dtype if output_dtype is None else output_dtype
    activation_dtype = torch.float32 if activation_dtype is None else activation_dtype
    if x.dtype not in _DTYPES or output_dtype not in _DTYPES or activation_dtype not in _DTYPES:
        raise ValueError("input, activation and output dtypes must be float16, bfloat16 or float32")
    for parameter in (weight, bias):
        if parameter is not None and (
            parameter.shape != (channels,) or parameter.device != x.device or parameter.dtype not in _DTYPES
        ):
            raise ValueError("affine parameters must be floating-point channel vectors on the input device")

    triton_backend = None
    if x.device.type == "npu":
        from .triton_utils import _TRITON_ON_ASCEND

        if _TRITON_ON_ASCEND:
            from . import _dist_group_norm_triton as triton_backend

    x = x.contiguous()
    world = dist.get_world_size(device_group) if dist.is_initialized() and not local_only else 1
    rows = x.shape[0] * num_groups
    if triton_backend is None:
        local = _torch_stats(x, num_groups, nhwc)
    else:
        local = triton_backend.collect_stats(x, num_groups, nhwc)

    stats = local
    if world > 1:
        # Flat concatenation works with both HCCL and Gloo, even for unequal input heights.
        gathered = local.new_empty((world * rows, 3))
        with communication_guard("group norm statistics"):
            dist.all_gather_into_tensor(gathered, local, group=device_group)
        if triton_backend is None:
            stats = _torch_merge(gathered.view(world, rows, 3))
        else:
            stats = gathered

    if triton_backend is None:
        return _torch_apply(x, stats, num_groups, weight, bias, eps, activation, nhwc, output_dtype, activation_dtype)
    weight = weight.contiguous() if weight is not None else None
    bias = bias.contiguous() if bias is not None else None
    return triton_backend.apply(
        x,
        stats,
        num_groups,
        weight,
        bias,
        eps,
        activation,
        nhwc,
        output_dtype,
        activation_dtype,
        world=world,
    )

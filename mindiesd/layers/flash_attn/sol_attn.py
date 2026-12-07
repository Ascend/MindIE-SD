# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import math

import torch

from ...utils.exception import ParametersInvalid

_BLOCK_SIZE = 64
_HEAD_DIM = 128
_MAX_BLOCKS = 1 << 16


def sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    tau: float = 1.0,
    sink_tokens: int = 0,
    sink_start: int | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run single-launch noncausal Sol-Attn on Ascend 910B or 950.

    Q, K, and V are contiguous BF16 tensors of shape BSND [B, T, H, 128] on one
    NPU. The default scale is 128**-0.5. Larger tau values increase the
    threshold for exact block attention. A nonempty sink covers a contiguous
    range of exact KV blocks and defaults to the last sink_tokens input tokens.
    The optional FP32 base-2 log-sum-exp tensor has shape [B, H, T].
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ParametersInvalid("Sol-Attn requires equal Q/K/V shapes BSND [B, T, H, 128].")
    batch, tokens, heads, head_dim = q.shape
    if batch == 0 or tokens == 0 or heads == 0 or head_dim != _HEAD_DIM:
        raise ParametersInvalid("Sol-Attn requires positive B, T, H and a head dimension of 128.")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
        raise ParametersInvalid("Sol-Attn requires BF16 Q, K, and V.")
    if q.device.type != "npu" or k.device != q.device or v.device != q.device:
        raise ParametersInvalid("Sol-Attn requires Q, K, and V on the same NPU.")
    if any(not t.is_contiguous() for t in (q, k, v)):
        raise ParametersInvalid("Sol-Attn requires contiguous BSND tensors.")
    sink_args = (sink_tokens,) if sink_start is None else (sink_tokens, sink_start)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in sink_args):
        raise ParametersInvalid("Sol-Attn sink_tokens and sink_start must be integers.")
    if not 0 <= sink_tokens <= tokens:
        raise ParametersInvalid("Sol-Attn sink_tokens must be in [0, T].")
    start = tokens - sink_tokens if sink_start is None else sink_start
    if not 0 <= start <= tokens - sink_tokens:
        raise ParametersInvalid("Sol-Attn sink range must be within [0, T].")
    scale = head_dim**-0.5 if scale is None else scale
    if not math.isfinite(scale) or not math.isfinite(tau):
        raise ParametersInvalid("Sol-Attn scale and tau must be finite.")

    blocks = (tokens + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    if blocks > _MAX_BLOCKS:
        raise ParametersInvalid(f"Sol-Attn supports at most {_MAX_BLOCKS} KV blocks.")
    first = start // _BLOCK_SIZE if sink_tokens else blocks
    last = (start + sink_tokens + _BLOCK_SIZE - 1) // _BLOCK_SIZE if sink_tokens else blocks
    ops = torch.ops.mindiesd
    if not hasattr(ops, "sol_attn"):
        raise RuntimeError("Sol-Attn requires a MindIE SD wheel with the MindieSolAttn custom operator.")
    out, lse = ops.sol_attn(q, k, v, first, last, scale, tau)
    return (out, lse) if return_lse else out

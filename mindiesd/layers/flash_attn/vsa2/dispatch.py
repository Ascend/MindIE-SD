# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validated VSA2 selection and dense fallback; no hidden denoising state."""

import torch
from torch.nn import functional


def dispatch(
    q,
    k,
    v,
    *,
    model,
    enabled=True,
    input_layout="BNSD",
    text_length=0,
    step_index=None,
    num_inference_steps=50,
    attn_mask=None,
    scale=None,
    is_causal=False,
    supported_device=False,
):
    """Return attention; unsupported valid workloads use PyTorch dense SDPA.

    Device eligibility is supplied by the public MindIE entry point. Errors from
    an eligible sparse kernel propagate instead of silently masking failures.
    """
    if model not in ("wan", "qwen"):
        raise ValueError("model must be wan or qwen")
    if not isinstance(enabled, bool) or not isinstance(is_causal, bool):
        raise ValueError("enabled and is_causal must be bool")
    if input_layout not in ("BNSD", "BSND"):
        raise ValueError("input_layout must be BNSD or BSND")
    if isinstance(text_length, bool) or not isinstance(text_length, int) or text_length < 0:
        raise ValueError("text_length must be a nonnegative integer")
    if any(x.ndim != 4 for x in (q, k, v)):
        raise ValueError("q, k and v must have four dimensions")
    if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("q, k and v must have identical device and dtype")
    if not q.is_floating_point():
        raise ValueError("floating-point inputs required")
    xs = [x.transpose(1, 2) for x in (q, k, v)] if input_layout == "BSND" else [q, k, v]
    qh, kh, vh = xs
    if qh.shape[:2] != kh.shape[:2] or kh.shape != vh.shape or qh.shape[-1] != kh.shape[-1]:
        raise ValueError("incompatible batch, head, sequence or head dimensions")
    if min(qh.shape) < 1 or min(kh.shape) < 1 or text_length > min(qh.shape[2], kh.shape[2]):
        raise ValueError("invalid sequence or text length")
    if enabled:
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        if isinstance(step_index, bool) or not isinstance(step_index, int) or not 0 <= step_index < num_inference_steps:
            raise ValueError("explicit valid step_index required for VSA2")
    eligible = (
        enabled
        and supported_device
        and qh.device.type == "npu"
        and qh.dtype == torch.bfloat16
        and not any(x.requires_grad for x in xs)
        and attn_mask is None
        and not is_causal
        and scale in (None, 128**-0.5)
    )
    wan_shape = tuple(qh.shape) == (1, 12, 10120, 128) and qh.shape == kh.shape
    qwen_shape = tuple(qh.shape[1:]) == (24, 2304 + text_length, 128) and qh.shape == kh.shape
    if eligible and model == "wan" and wan_shape and text_length == 0 and num_inference_steps == 50:
        from .wan import scheduled_chain

        out = scheduled_chain(*xs, step_index=step_index)
    elif (
        eligible
        and model == "qwen"
        and qwen_shape
        and num_inference_steps == 50
        and _qwen_budget_available(text_length)
    ):
        from .qwen import scheduled_chain

        out = scheduled_chain(*xs, text_length=text_length, step_index=step_index)
    else:
        out = functional.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
        )
    return out.transpose(1, 2).contiguous() if input_layout == "BSND" else out


def _qwen_budget_available(text_length):
    from .qwen import image_budget

    return image_budget(text_length) > 0

#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# pylint: disable=duplicate-code

import torch
from .attention_operate import AttentionOperateBase, register_op_800
from ...utils.exception import ParametersInvalid
from ...utils.get_platform import is_a5_device
from .. import _custom_ops as ops
from .common import AttentionParam
from .fused_attn_score import FlashAttentionScore

SEQ_LEN_PAD_BASE = 256
MAX_TOKEN = 2**31 - 1
MAX_DIM = 128
MIN_SEQLEN_SELF = 4000
MIN_SEQLEN_CROSS = 118404
MAX_SEQLEN_CROSS = 119056
SEQLEN_BASE = 256
DIM_BASE = 128
SEQLEN_INDEX = -2
DIM_INDEX = -1

_A5_LA_UNSUPPORTED_MSG = (
    "ascend_laser_attention is not supported on A5 devices. "
    "Please use the public API 'mindiesd.layers.flash_attn.attention_forward' (which routes to "
    "'fused_attn_score' automatically on A5), or pick the higher-performance 'fused_attn_score' "
    "operator directly under mindiesd.layers.flash_attn."
)


@register_op_800("ascend_laser_attention")
class AscendLaserAttention(AttentionOperateBase):
    supported_layout = ["BNSD"]
    supported_dtype = [torch.float16, torch.bfloat16]

    @staticmethod
    def pad(input_tensor, base=256, dim=-2):
        shape_value = input_tensor.size(dim)
        if shape_value % base != 0:
            pad_size = ((shape_value // base) + 1) * base - shape_value
            padding_shape = list(input_tensor.shape)
            padding_shape[dim] = pad_size
            padding = torch.zeros(padding_shape, dtype=input_tensor.dtype, device=input_tensor.device)
            return torch.cat([input_tensor, padding], dim=dim)
        return input_tensor

    @staticmethod
    def la_preprocess_input(query, key, value):
        if value.dtype != torch.float16:
            value = value.to(torch.float16)

        query = AscendLaserAttention.pad(query, SEQLEN_BASE, SEQLEN_INDEX)
        query = AscendLaserAttention.pad(query, DIM_BASE, DIM_INDEX)

        key = AscendLaserAttention.pad(key, SEQLEN_BASE, SEQLEN_INDEX)
        key = AscendLaserAttention.pad(key, DIM_BASE, DIM_INDEX)

        value = AscendLaserAttention.pad(value, SEQLEN_BASE, SEQLEN_INDEX)
        value = AscendLaserAttention.pad(value, DIM_BASE, DIM_INDEX)
        return query.contiguous(), key.contiguous(), value.contiguous()

    @staticmethod
    def _try_fused_preprocess(query, key, value, head_first, mask):
        """Fuse eligible FP16 BSND inputs without changing BF16 Q/K semantics."""
        if head_first or mask is not None or torch.compiler.is_compiling():
            return None
        tensors = (query, key, value)
        if any(t.dim() != 4 or t.dtype != torch.float16 for t in tensors):
            return None
        if any(t.device.type not in ("npu", "privateuseone") for t in tensors):
            return None
        if any(t.device != query.device or t.requires_grad for t in tensors):
            return None
        # The native kernel hardcodes D=128 and reads contiguous BSND storage.
        batch, _, heads, width = query.shape
        if batch <= 0 or not 0 < heads <= 128 or width != MAX_DIM:
            return None
        if any(t.shape[0] != batch or t.shape[2:] != (heads, width) for t in tensors):
            return None
        if any(not 0 < t.shape[1] <= 131072 for t in tensors) or key.shape[1] != value.shape[1]:
            return None
        # The kernel computes flattened batch offsets using uint32_t.
        if any(
            batch * heads * ((t.shape[1] + SEQLEN_BASE - 1) // SEQLEN_BASE * SEQLEN_BASE) * width >= 2**32
            for t in tensors
        ):
            return None
        if any(not t.is_contiguous() or t.storage_offset() != 0 for t in tensors):
            return None
        if not hasattr(torch.ops.mindiesd, "la_preprocess"):
            return None
        # Keep this opt-in eager-only, matching the existing attention paths.
        if torch.npu.is_current_stream_capturing():
            return None
        import torch_npu

        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
            return None
        # Do not retry a failed asynchronous native operation on another path.
        return ops.laser_attention_preprocess(query, key, value, SEQLEN_BASE)

    @staticmethod
    def la_postprocess_output(attention_out, dtype, qseqlen, head_dim):
        if dtype != attention_out.dtype:
            attention_out = attention_out.to(torch.float16).to(dtype)
        attention_out = attention_out[:, :, :qseqlen, :head_dim]
        return attention_out

    @classmethod
    def is_supported_shape(cls, attn_param: AttentionParam) -> bool:
        if attn_param.has_mask:
            return False
        if attn_param.head_dim > MAX_DIM and attn_param.head_dim != 256:
            return False
        if attn_param.q_seqlen == attn_param.kv_seqlen:
            return attn_param.q_seqlen >= MIN_SEQLEN_SELF
        else:
            return (MIN_SEQLEN_CROSS <= attn_param.q_seqlen <= MAX_SEQLEN_CROSS) and (
                MIN_SEQLEN_CROSS <= attn_param.kv_seqlen <= MAX_SEQLEN_CROSS
            )

    @classmethod
    def forward_attn_bnsd(
        cls,
        attn_param: AttentionParam,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
        scale: torch.Tensor = None,
    ) -> torch.Tensor:
        if is_a5_device():
            raise ParametersInvalid(_A5_LA_UNSUPPORTED_MSG)
        if mask is not None:
            # LA supports padding the KV suffix only. Static and manual dispatch can still select it.
            return FlashAttentionScore.forward_attn_bnsd(attn_param, query, key, value, mask, scale)
        head_first = attn_param.head_first
        input_dtype = query.dtype
        fused_inputs = None
        if attn_param.fused_preprocess:
            fused_inputs = cls._try_fused_preprocess(query, key, value, head_first, mask)
        if fused_inputs is None:
            if not head_first:
                # input layout is bsnd
                query = query.transpose(1, 2)
                key = key.transpose(1, 2)
                value = value.transpose(1, 2)
            new_query, new_key, new_value = cls.la_preprocess_input(query, key, value)
        else:
            new_query, new_key, new_value = fused_inputs

        pre_tokens = MAX_TOKEN
        if attn_param.kv_seqlen % SEQ_LEN_PAD_BASE != 0:
            pre_tokens = (attn_param.kv_seqlen // SEQ_LEN_PAD_BASE + 1) * SEQ_LEN_PAD_BASE - attn_param.kv_seqlen

        _, output1 = ops.laser_attention(
            new_query,
            new_key,
            new_value,
            None,
            None,
            None,
            scale,
            attn_param.head_num,
            "BNSD",
            1.0,
            pre_tokens,
            1,
            True,
        )
        out = AscendLaserAttention.la_postprocess_output(output1, input_dtype, attn_param.q_seqlen, attn_param.head_dim)

        if not head_first:
            out = out.transpose(1, 2)
        return out

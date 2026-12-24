#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# pylint: disable=duplicate-code

from contextlib import nullcontext
import inspect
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
MIN_SEQLEN = 4000
SEQLEN_BASE = 256
DIM_BASE = 128
SEQLEN_INDEX = -2
DIM_INDEX = -1
_LA_PREPROCESS_SUPPORTED_DIMS = (128, 256)
_LA_PREPROCESS_MAX_UB_BYTES = 192 * 1024 - 256 - 8 * 1024
_LA_PREPROCESS_EXPLICIT_DTYPE_ARGS = ("q_dtype", "k_dtype", "v_dtype")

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
    def _supports_native_explicit_dtypes() -> bool:
        """Return True when the installed native la_preprocess supports explicit output dtypes and D=256."""
        native = getattr(torch.ops.mindiesd, "la_preprocess", None)
        if native is None:
            return False
        default_overload = getattr(native, "default", native)
        schema = getattr(default_overload, "_schema", None)
        if schema is None:
            return False
        schema_args = {arg.name for arg in getattr(schema, "arguments", ())}
        if not all(name in schema_args for name in _LA_PREPROCESS_EXPLICIT_DTYPE_ARGS):
            return False
        try:
            wrapper_params = inspect.signature(ops.laser_attention_preprocess).parameters
        except (TypeError, ValueError):
            return False
        if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in wrapper_params.values()):
            return True
        return all(name in wrapper_params for name in _LA_PREPROCESS_EXPLICIT_DTYPE_ARGS)

    @staticmethod
    def _input_device_context(device: torch.device):
        if (
            device.type in ("npu", "privateuseone")
            and device.index is not None
            and device.index != torch.npu.current_device()
        ):
            return torch.npu.device(device)
        return nullcontext()

    @classmethod
    def _try_fused_preprocess(cls, query, key, value, head_first, mask):
        """Fuse eligible FP16/BF16 BSND inputs via native la_preprocess without downcasting BF16 Q/K."""
        if head_first or mask is not None or torch.compiler.is_compiling():
            return None
        tensors = (query, key, value)
        dtype = query.dtype
        if dtype not in (torch.float16, torch.bfloat16) or any(t.dim() != 4 or t.dtype != dtype for t in tensors):
            return None
        if any(t.device.type not in ("npu", "privateuseone") for t in tensors):
            return None
        if any(t.device != query.device or t.requires_grad for t in tensors):
            return None
        batch, _, heads, width = query.shape
        if batch <= 0 or not 0 < heads <= 128 or width not in _LA_PREPROCESS_SUPPORTED_DIMS:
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
        # ACL receives the storage base and offset separately. A contiguous BSND
        # suffix starting at a token boundary preserves the native row alignment.
        token_elements = heads * width
        if any(not t.is_contiguous() or t.storage_offset() % token_elements != 0 for t in tensors):
            return None
        if not hasattr(torch.ops.mindiesd, "la_preprocess"):
            return None
        needs_explicit_api = dtype == torch.bfloat16 or width != MAX_DIM
        if needs_explicit_api and not cls._supports_native_explicit_dtypes():
            return None
        # Match native la_preprocess UB single-token budget before launching.
        bytes_per_elem = 6 if dtype == torch.bfloat16 else 2
        if width * 2 + heads * width * bytes_per_elem > _LA_PREPROCESS_MAX_UB_BYTES:
            return None
        # Check stream capture, NPU format, and launch on the input tensor's device.
        with cls._input_device_context(query.device):
            if torch.npu.is_current_stream_capturing():
                return None
            import torch_npu

            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in tensors):
                return None
            # Do not retry a failed asynchronous native operation on another path.
            if dtype == torch.bfloat16:
                return ops.laser_attention_preprocess(  # pylint: disable=unexpected-keyword-arg
                    query,
                    key,
                    value,
                    SEQLEN_BASE,
                    q_dtype=torch.bfloat16,
                    k_dtype=torch.bfloat16,
                    v_dtype=torch.float16,
                )
            return ops.laser_attention_preprocess(query, key, value, SEQLEN_BASE)

    @staticmethod
    def la_postprocess_output(attention_out, dtype, qseqlen, head_dim):
        if dtype != attention_out.dtype:
            attention_out = attention_out.to(dtype)
        return attention_out[:, :, :qseqlen, :head_dim]

    @classmethod
    def is_supported_shape(cls, attn_param: AttentionParam) -> bool:
        if attn_param.has_mask:
            return False
        if attn_param.head_dim > MAX_DIM and attn_param.head_dim != 256:
            return False
        return attn_param.q_seqlen >= MIN_SEQLEN and attn_param.kv_seqlen >= MIN_SEQLEN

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

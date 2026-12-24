# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""NPU sparse attention and quantization adapters."""

from functools import lru_cache

import torch

from .config import QUANTIZATION_FORMATS, QuantizationFormat


def eqbsa(q, kv, mask, *, scale, inner_precise, fmt: QuantizationFormat):
    """Submit one KV window using the format bound at chain construction."""
    k, v = kv
    if fmt == QUANTIZATION_FORMATS["mix"]:
        # Mix passes V as raw INT8 storage. The NPU dtype tag preserves its E4M3 meaning.
        import torch_npu

        value = v.payload.view(torch.int8)
        qk_dtype = fmt.qk_payload_dtype
        input_dtypes = dict(query_dtype=qk_dtype, key_dtype=qk_dtype, value_dtype=torch_npu.float8_e4m3fn)
    elif fmt == QUANTIZATION_FORMATS["mxfp8"]:
        # MXFP8 accepts native E4M3 tensors and E8M0 scales without dtype overrides.
        value = v.payload
        input_dtypes = {}
    else:
        raise ValueError("unsupported EQBSA format")

    return torch.ops.mindiesd.eagle_quant_block_sparse_attention(
        query=q.payload.contiguous(),
        key=k.payload.contiguous(),
        value=value.contiguous(),
        block_sparse_mask=mask,
        block_shape=[128, 128],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=1,
        scale_value=scale,
        inner_precise=inner_precise,
        actual_seq_lengths=[q.payload.size(2)],
        actual_seq_lengths_kv=[k.payload.size(2)],
        query_scale=q.scale,
        key_scale=k.scale,
        value_scale=v.scale,
        output_dtype=torch.bfloat16,
        softmax_lse_flag=1,
        **input_dtypes,
    )


def _has_a5_triton(device):
    if device.type != "npu":
        return False

    from mindiesd.layers.triton_utils import _TRITON_ON_ASCEND
    from mindiesd.utils.get_platform import is_a5_device

    return _TRITON_ON_ASCEND and is_a5_device()


@lru_cache(maxsize=8)
def resolve_mix_encoding(device):
    """Use fused BSND encoders only on A5. Other devices use the PyTorch reference."""
    if not _has_a5_triton(device):
        return None

    from mindiesd.layers import _distributed_mix_quant_triton

    return _distributed_mix_quant_triton


@lru_cache(maxsize=8)
def resolve_mxfp8_v(device):
    """Keep the native MXFP8 path available on devices without A5 Triton."""
    if not _has_a5_triton(device):
        return None

    from mindiesd.layers import _distributed_mxfp8_quant_triton

    return _distributed_mxfp8_quant_triton


def resolve_ring_merge(device):
    """Return the optional A5 backend for the D=128 contract checked at the DSA entry."""
    if not _has_a5_triton(device):
        return None

    from mindiesd.layers._attention_merge_triton import merge_attention_partials

    return merge_attention_partials


@lru_cache(maxsize=8)
def hadamard_rotation(device, dtype, dim):
    """Return the shared Q/K rotation for this device, input dtype and head width."""
    # The generator uses the same CPU seed for Q/K and for every rank.
    from mindiesd.quantization.utils import create_online_hadamard_rot

    return create_online_hadamard_rot(dim, dtype=dtype, seed=1234, device=device)


def quantize_mxfp8(value, *, axis, payload_dtype, scale_dtype):
    import torch_npu

    payload, scales = torch_npu.npu_dynamic_mx_quant(value.contiguous(), dst_type=payload_dtype, axis=axis)
    return payload, scales.view(scale_dtype)


def encode_mxfp8_scales(maxima, *, scale_dtype):
    # Same E8M0 rule as SD's native BF16-to-MXFP8 quantizer. A zero group maps
    # to byte zero. Preserve the reserved byte for non-finite inputs.
    exponent = (maxima.view(torch.int16).int() & 0x7FFF) >> 7
    return torch.where(exponent == 255, 255, (exponent - 8).clamp_min(0)).to(scale_dtype)

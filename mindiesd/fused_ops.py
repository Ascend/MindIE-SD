# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# SPDX-License-Identifier: Apache-2.0
"""Stable keyword facades for the existing fused and indexed SDK operators.

All validation, arithmetic, allocation and execution remain with the original
implementations. These wrappers only translate public keyword names.
"""

from typing import List, Optional

import torch

_QKV_KEYWORDS = {
    "q_weight": "norm_query_weight",
    "k_weight": "norm_key_weight",
    "split_sizes": "head_counts",
    "rope_mode": "rope_type",
    "epsilon": "eps",
}
_MODULATION_KEYWORDS = {"epsilon": "eps", "out_dtype": "output_dtype"}
_SWIGLU_KEYWORDS = {"x": "x1", "weight": "x2", "transpose_x": "transpose_x1", "transpose_weight": "transpose_x2"}


def _call_native(name, arguments, aliases=None):
    """Load only the requested native symbol and rename its bound keywords.

    Explicit imports retain the original missing-symbol ImportError behavior.
    Iterating the bound argument dictionary preserves keyword order and objects.
    """
    if name == "eagle_split_norm_rope_concat":
        from .layers._custom_ops import eagle_split_norm_rope_concat as native
    elif name == "eagle_split_norm_rope_concat_v2":
        from .layers._custom_ops import eagle_split_norm_rope_concat_v2 as native
    elif name == "eagle_split_norm_rope_concat_mx_quant":
        from .layers._custom_ops import eagle_split_norm_rope_concat_mx_quant as native
    elif name == "eagle_indexed_gate_norm_modulate":
        from .layers._custom_ops import eagle_indexed_gate_norm_modulate as native
    elif name == "eagle_quant_batch_matmul_swiglu":
        from .layers._custom_ops import eagle_quant_batch_matmul_swiglu as native
    elif name == "rms_norm_indexed_scale_shift":
        from .layers.index_modulation import rms_norm_indexed_scale_shift as native
    else:
        from .layers.index_modulation import indexed_gate as native
    aliases = aliases or {}
    return native(**{aliases.get(key, key): value for key, value in arguments.items()})


def eagle_split_norm_rope_concat(
    qkv,
    q_weight,
    k_weight,
    rope_cos,
    rope_sin,
    split_sizes,
    norm_type,
    rope_mode,
    rotary_dim=None,
    epsilon=1e-5,
    output_bnsd=True,
    *,
    norm_out_fp32=False,
    num_head_partitions=1,
):
    """Split and transform Q/K/V. With P=num_head_partitions > 1, return contiguous
    [P, S, N_i/P, D] on Ascend 950 (batch one, output_bnsd=False). Each head count N_i must be divisible by P.
    """
    return _call_native("eagle_split_norm_rope_concat", locals(), _QKV_KEYWORDS)


def eagle_split_norm_rope_concat_v2(
    qkv,
    q_weight,
    k_weight,
    rope_cos,
    rope_sin,
    split_sizes: Optional[List[int]],
    norm_type,
    rope_mode,
    rotary_dim: Optional[List[int]] = None,
    epsilon=1e-5,
    output_bnsd=True,
    *,
    norm_out_fp32=False,
    rope_fused: bool = False,
    norm_bf16_gain: bool = False,
    k_cache_mode: Optional[int] = None,
    token_indices: Optional[torch.Tensor] = None,
    weight_indices: Optional[torch.Tensor] = None,
    validate_indices: bool = True,
):
    """Normalize each full Q/K head, then rotate sections of its prefix in order.

    For contiguous [S,Htotal,D] or [B,S,Htotal,D], pass split_sizes=[Hq,Hk,Hv].
    Pass split_sizes=None for contiguous [S,H,3,D] or [B,H,S,3,D], with Q, K, V in that order.
    output_bnsd=False returns [S,H,D] or [B,S,H,D] respectively for interleaved inputs.
    All sections share rope_mode (0 pairs neighbors, 1 pairs the halves within each section).
    rotary_dim lists 1 to 64 positive even section widths, e.g. [96] or [32, 48, 48].
    Their sum R sets the rotated prefix. The phase tables have width R or R/2.
    For D=128, R must be 32, 64, 96 or 128, and None is equivalent to [128].
    For D=64, specify widths totaling 48. Multiple sections at D=64 require mode 0.
    On Ascend 950, rope_fused=True rounds the signed sine product to FP32 first,
    then fuses the cosine product and addition. This is independent of norm_out_fp32.
    Both phase tables must match the QKV dtype, or both may be FP32 for BF16 QKV.
    Outputs retain the QKV dtype. Ordinary norm weights match QKV by default.
    Packed BF16 QKV with D=128 and FP32 phases also accepts two FP32 weights [128]
    when norm_type=3, norm_out_fp32=True and norm_bf16_gain=False.
    For weighted BF16 RMSNorm (norm_type=3), norm_bf16_gain=True rounds to BF16 both
    before and after multiplying by the weight, taking precedence over norm_out_fp32.
    Omitting k_cache_mode returns (q, k, v). Explicit 0, 1 and 2 append None, raw K
    or normalized K before RoPE. These modes require BF16 [S,H,3,128], FP32 half-width
    tables, norm_bf16_gain=True, rope_mode=1, rotary_dim=[32] or [32,48,48],
    and output_bnsd=False. Set epsilon=1e-6 for Vidu-S3 Pro.

    On Ascend 950, token_indices[t] selects the source row for output t from BF16
    [T,72,128]. Use split_sizes=[24,24,24], norm_type=3, rope_mode=1, rotary_dim=[96],
    norm_out_fp32=True and output_bnsd=False. Leave gain rounding, fused RoPE and
    K cache disabled. Each output is [T,24,128]. FP32 cos/sin [T,48] and optional
    weight_indices[t] follow output order. Supply actual FP32 multipliers [128]
    or [3,128] for both weights (convert deltas to 1 + delta once before use).
    The latter require weight_indices in [0,2]. Indices are contiguous int32 or
    int64 [T] on the same device. The default validates the permutation and group
    range on CPU. Set validate_indices=False only for previously validated mappings.
    """
    # Dynamo cannot trace locals() in a full graph. Keep the shared V1 keyword mapping.
    arguments = dict(
        qkv=qkv,
        q_weight=q_weight,
        k_weight=k_weight,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        split_sizes=split_sizes,
        norm_type=norm_type,
        rope_mode=rope_mode,
        rotary_dim=rotary_dim,
        epsilon=epsilon,
        output_bnsd=output_bnsd,
        norm_out_fp32=norm_out_fp32,
        rope_fused=rope_fused,
        norm_bf16_gain=norm_bf16_gain,
        k_cache_mode=k_cache_mode,
    )
    if token_indices is not None or weight_indices is not None:
        arguments.update(token_indices=token_indices, weight_indices=weight_indices, validate_indices=validate_indices)
    return _call_native("eagle_split_norm_rope_concat_v2", arguments, _QKV_KEYWORDS)


def eagle_split_norm_rope_concat_mx_quant(
    qkv,
    q_weight,
    k_weight,
    rope_cos,
    rope_sin,
    split_sizes,
    norm_type,
    rope_mode,
    rotary_dim=None,
    epsilon=1e-5,
    output_bnsd=True,
    *,
    norm_out_fp32=False,
    is_q_quant=False,
    is_k_quant=False,
    is_v_quant=False,
    dst_type="mxfp4",
):
    """Split BF16 QKV on Ascend 950 and optionally quantize after RoPE.

    Returns (q, k, v, q_scale, k_scale, v_scale). Disabled branches keep BF16
    and return None for their scales. All three switches share dst_type. MXFP4
    packs two E2M1 values per uint8 (even index low), MXFP8 uses E4M3FN.
    Q/K use one E8M0 byte per 32 channels, shaped [..., D // 64, 2].
    V groups 32 tokens per channel. Its scale replaces S with ceil(S / 64)
    and appends a pair axis. An absent second group has scale byte zero.
    norm_out_fp32 only controls rounding between normalization and RoPE.
    """
    return _call_native("eagle_split_norm_rope_concat_mx_quant", locals(), _QKV_KEYWORDS)


def eagle_indexed_gate_norm_modulate(
    residual,
    gate,
    branch,
    shift,
    scale,
    indices,
    weight=None,
    bias=None,
    norm_type=0,
    epsilon=1e-6,
    out_dtype=None,
    *,
    norm_in_fp32=False,
    norm_out_fp32=True,
):
    """Forward the existing fused gate, RMSNorm and indexed modulation operator."""
    return _call_native("eagle_indexed_gate_norm_modulate", locals(), _MODULATION_KEYWORDS)


def eagle_quant_batch_matmul_swiglu(
    x,
    weight,
    scale,
    offset=None,
    bias=None,
    pertoken_scale=None,
    output_dtype=torch.bfloat16,
    transpose_x=False,
    transpose_weight=False,
    group_size=0,
):
    """Forward the existing INT8 QBMM/SwiGLU without extra casts or arithmetic."""
    return _call_native("eagle_quant_batch_matmul_swiglu", locals(), _SWIGLU_KEYWORDS)


def rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps):
    """Forward the original indexed RMSNorm, including its final BF16 store."""
    return _call_native("rms_norm_indexed_scale_shift", locals())


def indexed_gate(x, gate, other, indices):
    """Return a new contiguous tensor containing x + gate[indices] * other."""
    return _call_native("indexed_gate", locals())


eagleSplitNormRopeConcatMxQuant = eagle_split_norm_rope_concat_mx_quant


__all__ = [
    "eagleSplitNormRopeConcatMxQuant",
    "eagle_split_norm_rope_concat",
    "eagle_split_norm_rope_concat_v2",
    "eagle_split_norm_rope_concat_mx_quant",
    "eagle_indexed_gate_norm_modulate",
    "eagle_quant_batch_matmul_swiglu",
    "rms_norm_indexed_scale_shift",
    "indexed_gate",
]

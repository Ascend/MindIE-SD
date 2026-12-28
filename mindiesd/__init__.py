#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

__all__ = [
    'CacheAgent',
    'CacheConfig',
    'FP8FAMode',
    'OnlineQuantConfig',
    'QuantConfig',
    'RMSNorm',
    'TimestepManager',
    'TimestepPolicyConfig',
    'add_layer_norm',
    'add_rms_norm',
    'apply_rotary_pos_emb',
    'attention_forward',
    'block_causal_attention',
    'attention_forward_varlen',
    'dist_group_norm',
    'fast_layernorm',
    'frequency_regulator',
    'fir_resample1d',
    'fused_moe',
    'fused_mhmoe',
    'MHMoEWeights',
    'prepare_mhmoe_weights',
    'get_activation_layer',
    'glm_ar_decode',
    'group_norm_silu',
    'channel_rms_norm_act',
    'is_channel_rms_norm_act_supported',
    'indexed_gate_rms_norm_scale_shift',
    'indexed_gate_rms_norm_scale_shift_dynamic_mx_quant',
    'indexed_gate_rms_norm_scale_shift_packed',
    'is_fir_resample1d_supported',
    'layernorm_scale_shift',
    'layernorm_scale_shift_indexed',
    'norm_rope_concat',
    'qbmm_swiglu_mxquant',
    'prepare_mxfp4_attention_metadata',
    'quant_attention',
    'hif4_attention',
    'quantize',
    'rotary_position_embedding',
    'rms_norm_indexed_scale_shift',
    'rms_norm_indexed_scale_shift_dynamic_mx_quant',
    'sparse_attention',
    'quantized_vsa_tile_attention',
    'vsa_attention',
    'vsa_region_attention',
    'fasth3_ref2va_attention',
    'sol_attn',
    'split_qkv_norm_rope_concat',
    'triton_split_qkv_norm_rope_concat',
    'validate_split_qkv_norm_rope_concat_inputs',
    'RFMultiSpanPlan',
    'build_rf_attention_plan',
    'rf_multi_span_permutation',
    'transpose_dynamic_quant',
]


from .env import set_environment_variables

set_environment_variables()

from .cache_agent import CacheAgent, CacheConfig  # noqa: E402
from .layers import (  # noqa: E402
    RMSNorm,
    add_layer_norm,
    add_rms_norm,
    apply_rotary_pos_emb,
    attention_forward,
    block_causal_attention,
    attention_forward_varlen,
    dist_group_norm,
    fast_layernorm,
    frequency_regulator,
    fir_resample1d,
    fused_moe,
    fused_mhmoe,
    MHMoEWeights,
    prepare_mhmoe_weights,
    get_activation_layer,
    glm_ar_decode,
    group_norm_silu,
    channel_rms_norm_act,
    is_channel_rms_norm_act_supported,
    indexed_gate_rms_norm_scale_shift,
    indexed_gate_rms_norm_scale_shift_dynamic_mx_quant,
    indexed_gate_rms_norm_scale_shift_packed,
    is_fir_resample1d_supported,
    layernorm_scale_shift,
    layernorm_scale_shift_indexed,
    qbmm_swiglu_mxquant,
    quant_attention,
    hif4_attention,
    rms_norm_indexed_scale_shift_dynamic_mx_quant,
    rotary_position_embedding,
    sparse_attention,
    sol_attn,
    split_qkv_norm_rope_concat,
    triton_split_qkv_norm_rope_concat,
    validate_split_qkv_norm_rope_concat_inputs,
    transpose_dynamic_quant,
)
from .layers.flash_attn.quant_flash_attn import prepare_mxfp4_attention_metadata  # noqa: E402
from .layers.flash_attn.vsa_tile_attention import (  # noqa: E402
    fasth3_ref2va_attention,
    quantized_vsa_tile_attention,
    vsa_attention,
    vsa_region_attention,
)
from .layers.norm_rope_concat import norm_rope_concat  # noqa: E402
from .layers.index_modulation import rms_norm_indexed_scale_shift  # noqa: E402
from .rf_attention import RFMultiSpanPlan, build_rf_attention_plan, rf_multi_span_permutation  # noqa: E402
from .quantization import (  # noqa: E402
    FP8FAMode,
    OnlineQuantConfig,
    QuantConfig,
    TimestepManager,
    TimestepPolicyConfig,
    quantize,
)

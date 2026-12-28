#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from .flash_attn.attention_forward import attention_forward
from .flash_attn._block_causal import block_causal_attention
from .flash_attn.quant_flash_attn import quant_attention
from .flash_attn.hif4_attention import hif4_attention
from .flash_attn.attention_forward_varlen import attention_forward_varlen
from .flash_attn.sparse_flash_attn import sparse_attention
from .flash_attn.sol_attn import sol_attn
from ._custom_ops import apply_rotary_pos_emb, frequency_regulator
from .activation import get_activation_layer
from .fir_resample1d import fir_resample1d, is_fir_resample1d_supported
from . import glm_ar_decode
from .channel_rms_norm_act import channel_rms_norm_act, is_channel_rms_norm_act_supported
from .norm import RMSNorm, add_layer_norm, add_rms_norm, fast_layernorm, group_norm_silu
from .dist_group_norm import dist_group_norm
from .adalayernorm import layernorm_scale_shift
from .indexed_adaln import layernorm_scale_shift_indexed
from .index_modulation import indexed_gate_rms_norm_scale_shift, indexed_gate_rms_norm_scale_shift_packed
from .muls_add import muls_add
from .residual_gate_add import qwen_residual_gate_add, residual_gate_add
from .rms_norm_indexed_scale_shift_dynamic_mx_quant import (
    rms_norm_indexed_scale_shift_dynamic_mx_quant,
)
from .rope import rotary_position_embedding
from .split_qkv_norm_rope_concat import (
    split_qkv_norm_rope_concat,
    triton_split_qkv_norm_rope_concat,
    validate_split_qkv_norm_rope_concat_inputs,
)
from .fused_moe import fused_moe
from .fused_mhmoe import fused_mhmoe, prepare_mhmoe_weights
from .mhmoe import MHMoEWeights
from .eagle_ffn_linear import eagle_ffn_linear
from .quant.transpose_dynamic_quant import transpose_dynamic_quant
from .flash_attn import SparseLinearAttention
from .indexed_gate_rms_norm_scale_shift_dynamic_mx_quant import (
    indexed_gate_rms_norm_scale_shift_dynamic_mx_quant,
)
from .qbmm_swiglu_mxquant import run as qbmm_swiglu_mxquant

__all__ = [
    "RMSNorm",
    "add_layer_norm",
    "add_rms_norm",
    "apply_rotary_pos_emb",
    "attention_forward",
    "block_causal_attention",
    "quant_attention",
    "hif4_attention",
    "attention_forward_varlen",
    "dist_group_norm",
    "fast_layernorm",
    "eagle_ffn_linear",
    "frequency_regulator",
    "fir_resample1d",
    "fused_moe",
    "fused_mhmoe",
    "prepare_mhmoe_weights",
    "MHMoEWeights",
    "get_activation_layer",
    "glm_ar_decode",
    "group_norm_silu",
    "channel_rms_norm_act",
    "is_channel_rms_norm_act_supported",
    "indexed_gate_rms_norm_scale_shift",
    "indexed_gate_rms_norm_scale_shift_packed",
    "indexed_gate_rms_norm_scale_shift_dynamic_mx_quant",
    "is_fir_resample1d_supported",
    "layernorm_scale_shift",
    "layernorm_scale_shift_indexed",
    "muls_add",
    "qbmm_swiglu_mxquant",
    "qwen_residual_gate_add",
    "residual_gate_add",
    "rms_norm_indexed_scale_shift_dynamic_mx_quant",
    "rotary_position_embedding",
    "sparse_attention",
    "sol_attn",
    "split_qkv_norm_rope_concat",
    "SparseLinearAttention",
    "triton_split_qkv_norm_rope_concat",
    "validate_split_qkv_norm_rope_concat_inputs",
    "transpose_dynamic_quant",
]

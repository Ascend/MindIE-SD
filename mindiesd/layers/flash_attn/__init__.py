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

from ...utils.logs.logging import logger
from .attention_forward import attention_forward
from ._block_causal import block_causal_attention
from .quant_flash_attn import quant_attention
from .hif4_attention import hif4_attention
from .attention_forward_varlen import attention_forward_varlen
from .sparse_flash_attn import sparse_attention
from .vsa_tile_attention import (
    fasth3_ref2va_attention,
    quantized_vsa_tile_attention,
    vsa_attention,
    vsa_region_attention,
)
from ..triton_utils import _HAS_TRITON, _extension_module

if _HAS_TRITON and _extension_module is not None:
    from .sparse_linear_attn import SparseLinearAttention
else:

    def SparseLinearAttention(*args, **kwargs):
        raise RuntimeError("SparseLinearAttention requires Triton-Ascend >= 3.2.1 but it is not available.")

    logger.warning(
        "[MindIE-SD/flash_attn] Triton-Ascend is not available or is below 3.2.1. "
        "SparseLinearAttention is disabled. Install required dependencies to use it."
    )

__all__ = [
    "attention_forward",
    "block_causal_attention",
    "quant_attention",
    "hif4_attention",
    "attention_forward_varlen",
    "sparse_attention",
    "quantized_vsa_tile_attention",
    "vsa_attention",
    "vsa_region_attention",
    "fasth3_ref2va_attention",
    "SparseLinearAttention",
]

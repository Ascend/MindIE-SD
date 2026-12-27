#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Internal Ascend 950 multi-head MoE (MH-MoE) operators."""

from .local_moe_ffn import (
    is_local_moe_ffn_bf16_supported,
    is_local_moe_ffn_mixed_w4a4_w8a8_supported,
    is_local_moe_ffn_w4a4_supported,
    is_local_moe_ffn_w8a8_supported,
    local_moe_ffn_bf16,
    local_moe_ffn_mixed_w4a4_w8a8,
    local_moe_ffn_w4a4,
    local_moe_ffn_w8a8,
)
from .moe_gating_top_k import is_moe_gating_top_k_supported, moe_gating_top_k

__all__ = [
    "is_local_moe_ffn_bf16_supported",
    "is_local_moe_ffn_mixed_w4a4_w8a8_supported",
    "is_local_moe_ffn_w4a4_supported",
    "is_local_moe_ffn_w8a8_supported",
    "is_moe_gating_top_k_supported",
    "local_moe_ffn_bf16",
    "local_moe_ffn_mixed_w4a4_w8a8",
    "local_moe_ffn_w4a4",
    "local_moe_ffn_w8a8",
    "moe_gating_top_k",
]

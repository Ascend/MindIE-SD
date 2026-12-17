# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable validated VSA2 model policies; not arbitrary tuning parameters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WanPolicy:
    shape: tuple = (1, 12, 10120, 128)
    query_block: int = 128
    key_block: int = 128
    sparsity: float = 0.97
    fine_weight: float = 0.5
    steps: int = 50


@dataclass(frozen=True)
class QwenPolicy:
    heads: int = 24
    head_dim: int = 128
    image_tokens: int = 2304
    grid_width: int = 48
    spatial_tile: int = 4
    query_block: int = 32
    key_block: int = 16
    retained_pair_divisor: int = 20
    mean_weight: float = 0.05
    steps: int = 50


WAN = WanPolicy()
QWEN = QwenPolicy()

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Static placement shared across rounds. No payload values or algorithm decisions."""

from dataclasses import dataclass

from .config import ParallelConfig
from .topology import get_owned_head_ids


@dataclass(frozen=True)
class ParallelPlan:
    config: ParallelConfig
    owned_head_ids: tuple[int, ...]
    quant_blocks: int | None

    @property
    def round_ids(self):
        return range(self.config.num_rounds)


def derive_plan(config, *, quant_block_size=None):
    heads = get_owned_head_ids(config.ulysses_rank, config.ulysses_size, config.num_rounds)
    blocks = None
    if quant_block_size is not None:
        blocks = (config.valid_seq_len + quant_block_size - 1) // quant_block_size
    return ParallelPlan(config, heads, blocks)

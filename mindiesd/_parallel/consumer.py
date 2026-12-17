# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Sparse algorithm operations. CP strategies supply key coverage, not RF rules."""

from math import prod
from typing import Protocol


class Consumer(Protocol):
    mask_type: str | None

    @staticmethod
    def validate_layout(config): ...

    def compute_local_pool_sums(self, q, k): ...

    def reconstruct_pool_means(self, q_sum, k_sum): ...

    def build_mask(self, q_summary, full_k_summary, *, sparsity): ...

    def attention(self, q, window, mask, *, scale, inner_precise): ...


class RainFusionConsumer:
    mask_type = "rf_v3"

    @staticmethod
    def validate_layout(config):
        """Validate the static RF contract once per cached layout."""
        if config.block_size_kv != 128 or not config.spans:
            raise ValueError("RF requires nonempty spans and 128-row KV blocks")
        previous_end = 0
        for start, shape in config.spans:
            if len(shape) != 3 or min(shape) < 1 or start < previous_end:
                raise ValueError("invalid or overlapping RF span")
            previous_end = start + prod(shape)
            if previous_end > config.valid_seq_len:
                raise ValueError("RF span exceeds valid_seq_len")
        if len(config.spans) == 1 and previous_end != config.valid_seq_len:
            raise ValueError("single RF span must end at valid_seq_len")


class PlaceholderConsumer:
    mask_type = None
    validate_layout = staticmethod(RainFusionConsumer.validate_layout)

    def compute_local_pool_sums(self, q, k):
        return None, None

    def reconstruct_pool_means(self, q_sum, k_sum):
        return None, None

    def build_mask(self, q_summary, full_k_summary, *, sparsity):
        return None

    def attention(self, q, window, mask, *, scale, inner_precise):
        # The head ID makes an incorrect U destination visible after the return A2A.
        return q.payload + 2 * window.k.payload + window.v.payload + window.head_id

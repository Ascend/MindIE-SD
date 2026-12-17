# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Quantization only. Strategy owns synchronization and Consumer owns pooling."""

from dataclasses import dataclass
from typing import Any, Protocol

from torch import Tensor


@dataclass(frozen=True)
class LocalQuantizationResult:
    # Intermediate storage is private to a single quantizer.
    intermediate: Any
    stats: Any


@dataclass(frozen=True)
class LayerQKV:
    """All heads in the local input shard, before per-destination selection."""

    q: Tensor
    k: Tensor
    v: Tensor


@dataclass(frozen=True)
class QKVScales:
    """Absent fields are None. A2A sends mixed Q/K scales. V scales remain local."""

    q: Tensor | None = None
    k: Tensor | None = None
    v: Tensor | None = None


@dataclass(frozen=True)
class QuantizedQKV:
    format: str
    payload: LayerQKV
    scales_to_send: QKVScales
    retained_scales: QKVScales


class DistributedQuantizer(Protocol):
    quant_block_size: int | None

    def prepare_local_quantization(self, q, k, v) -> LocalQuantizationResult:
        """Prepare local blocks and statistics for any split quantization boundaries."""

    def finalize_quantization(self, local: LocalQuantizationResult, aligned_stats) -> QuantizedQKV:
        """Use aligned statistics to finalize payloads and repair split blocks."""

    def restore_quant_scales(self, received_scales, retained_scales, head_id) -> QKVScales: ...


class PlaceholderQuantizer:
    """Pass BF16 inputs through unchanged; no cross-rank statistics."""

    quant_block_size = None

    def prepare_local_quantization(self, q, k, v):
        return LocalQuantizationResult(LayerQKV(q, k, v), None)

    def finalize_quantization(self, local, aligned_stats):
        return QuantizedQKV("placeholder", local.intermediate, QKVScales(), QKVScales())

    def restore_quant_scales(self, received_scales, retained_scales, head_id):
        return QKVScales()

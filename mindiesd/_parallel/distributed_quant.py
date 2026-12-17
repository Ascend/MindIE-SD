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

import torch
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


class MixScaleRestorer:
    """Receive side only. No production MIX encoder is registered yet."""

    quant_block_size = 64

    def __init__(self, plan):
        self.config = plan.config

    def restore_quant_scales(self, received_scales, retained_scales, head_id):
        """Take per-block maxima across U sources and slice the local V table by head."""
        qs, ks = received_scales.q, received_scales.k
        v = retained_scales.v
        if v is None or v.dtype != torch.float32 or v.shape != (1, self.config.heads, self.config.dim):
            raise ValueError("mixed V requires layer-local FP32 [1,H,D] scales")
        scales = torch.stack((qs, ks)).amax(1)
        return QKVScales(scales[0], scales[1], v[:, head_id : head_id + 1])


class PlaceholderQuantizer:
    """Pass BF16 inputs through unchanged; no cross-rank statistics."""

    quant_block_size = None

    def prepare_local_quantization(self, q, k, v):
        return LocalQuantizationResult(LayerQKV(q, k, v), None)

    def finalize_quantization(self, local, aligned_stats):
        return QuantizedQKV("placeholder", local.intermediate, QKVScales(), QKVScales())

    def restore_quant_scales(self, received_scales, retained_scales, head_id):
        return QKVScales()


class PlaceholderMixQuantizer(MixScaleRestorer):
    """Diagnostic casts with unit scales. No max calibration or cross-rank reduction."""

    def __init__(self, plan):
        super().__init__(plan)
        self.num_blocks = plan.quant_blocks

    def prepare_local_quantization(self, q, k, v):
        return LocalQuantizationResult(LayerQKV(q, k, v), None)

    def finalize_quantization(self, local, aligned_stats):
        x = local.intermediate
        qk_scale = x.q.new_ones((self.config.heads, self.num_blocks), dtype=torch.float32)
        v_scale = x.v.new_ones((1, self.config.heads, self.config.dim), dtype=torch.float32)
        return QuantizedQKV(
            format="placeholder_mix",
            payload=LayerQKV(
                x.q.round().clamp(-128, 127).to(torch.int8),
                x.k.round().clamp(-128, 127).to(torch.int8),
                x.v.clamp(-448, 448).to(torch.float8_e4m3fn),
            ),
            scales_to_send=QKVScales(q=qk_scale, k=qk_scale),
            retained_scales=QKVScales(v=v_scale),
        )

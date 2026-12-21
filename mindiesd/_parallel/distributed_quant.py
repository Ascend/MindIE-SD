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


@dataclass(frozen=True)
class AttentionTensor:
    payload: Tensor
    scale: Tensor | None


class MixScaleRestorer:
    """Restore block scales after the U exchange."""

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


class MixQuantizer(MixScaleRestorer):
    """Encode RF-ordered inputs before U exchange. Communicate only boundary maxima and V maxima."""

    quant_block_size = 64

    def __init__(self, plan):
        super().__init__(plan)
        self.plan = plan

    @staticmethod
    def _encode(rows, scales, lead):
        steps = scales.repeat_interleave(64, dim=0)[lead : lead + len(rows)]
        divisor = steps.masked_fill(steps == 0, 1).unsqueeze(-1)
        return torch.round(rows.float() / divisor).to(torch.int8)

    @staticmethod
    def _encode_v(value, scales, valid):
        """Scale each head/channel across valid tokens and keep the BSND padding zero."""
        divisor = scales.masked_fill(scales == 0, 1)
        normalized = value[:, :valid].float() / divisor
        encoded = normalized.clamp(-448, 448).to(torch.float8_e4m3fn)

        # Copy as bytes so padding and non-contiguous inputs work without FP8 arithmetic.
        payload = torch.zeros_like(value, dtype=torch.uint8, memory_format=torch.contiguous_format)
        payload[:, :valid].copy_(encoded.view(torch.uint8))
        return payload.view(torch.float8_e4m3fn)

    def prepare_local_quantization(self, q, k, v):
        geometry = self.plan
        cfg = self.config
        row = geometry.pool_mapping.rows[cfg.ulysses_rank]
        valid = row.stop - row.start
        first, lead = divmod(row.start, 64)
        maxima = q.new_zeros((len(geometry.boundary_blocks), 2, cfg.heads), dtype=torch.float32)
        provisional = []
        for index, x in enumerate((q, k)):
            rows = x[0, :valid]
            scales = x.new_zeros((geometry.quant_blocks, cfg.heads), dtype=torch.float32)
            payload = torch.zeros_like(x, dtype=torch.int8, memory_format=torch.contiguous_format)
            if valid:
                amax = rows.abs().amax(-1)
                padded = torch.nn.functional.pad(amax, (0, 0, lead, -(lead + valid) % 64))
                blocks = padded.view(-1, 64, cfg.heads).amax(1).float()
                for slot, block in enumerate(geometry.boundary_blocks):
                    if first <= block < first + len(blocks):
                        maxima[slot, index].copy_(blocks[block - first])
                steps = blocks * (1 / 127)
                scales[first : first + len(blocks)].copy_(steps)
                payload[0, :valid].copy_(self._encode(rows, steps, lead))
            provisional.append((rows, payload, scales))
        vmax = (
            v[:, :valid].abs().amax(1).float() if valid else v.new_zeros((1, cfg.heads, cfg.dim), dtype=torch.float32)
        )
        stats = torch.cat((maxima.flatten(), vmax.flatten()))
        return LocalQuantizationResult((provisional, v), stats)

    def finalize_quantization(self, local, aligned_stats):
        aligned = aligned_stats
        plan, cfg = self.plan, self.config
        row = plan.pool_mapping.rows[cfg.ulysses_rank]
        provisional, v = local.intermediate
        split = len(plan.boundary_blocks) * 2 * cfg.heads
        edges = aligned[:split].reshape(len(plan.boundary_blocks), 2, cfg.heads)
        for slot, block in enumerate(plan.boundary_blocks):
            begin = max(row.start, block * 64) - row.start
            end = min(row.stop, (block + 1) * 64) - row.start
            if end <= begin:
                continue
            for index, (rows, payload, scales) in enumerate(provisional):
                step = edges[slot, index] * (1 / 127)
                scales[block].copy_(step)
                divisor = step.masked_fill(step == 0, 1)
                fixed = torch.round(rows[begin:end].float() / divisor[:, None])
                payload[0, begin:end].copy_(fixed.to(torch.int8))

        vscale = aligned[split:].view(1, cfg.heads, cfg.dim) / 448.0
        valid = row.stop - row.start
        v8 = self._encode_v(v, vscale, valid)
        (_, query, qs), (_, key, ks) = provisional
        return QuantizedQKV("mix", LayerQKV(query, key, v8), QKVScales(qs.T, ks.T), QKVScales(v=vscale))

    @staticmethod
    def select_key_scales_for_exchange(scales, window):
        """Send this CP segment only. Pad the last scale vector to equal collective lengths."""
        first = window.start // 64
        steps = scales[first : (window.stop + 63) // 64]
        return torch.nn.functional.pad(steps, (0, (window.physical_stop - window.start) // 64 - steps.numel()))

    def prepare_query_input(self, query, window):
        first, stop = window.start // 64, (window.stop + 63) // 64
        return AttentionTensor(_valid_payload(query.payload, window), query.scale[first:stop].reshape(1, 1, -1))

    def prepare_kv_inputs(self, key, value, window):
        length = (window.valid_rows + 63) // 64
        k = AttentionTensor(_valid_payload(key.payload.view(torch.int8), window), key.scale[:length].reshape(1, 1, -1))
        v = AttentionTensor(
            _valid_payload(value.payload.view(torch.float8_e4m3fn), window), value.scale.reshape(1, 1, -1)
        )
        return k, v


def _valid_payload(payload, window):
    return payload.reshape(1, 1, window.physical_stop - window.start, -1)[:, :, : window.valid_rows]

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

from . import _layers
from .config import MXFP8_FEATURE_GROUP_SIZE, QUANTIZATION_FORMATS


@dataclass(frozen=True)
class LocalQuantizationResult:
    # Intermediate storage is private to a single quantizer.
    intermediate: Any
    stats: Tensor


@dataclass(frozen=True)
class LayerQKV:
    """All heads in the local input shard, before per-destination selection."""

    q: Tensor
    k: Tensor
    v: Tensor


@dataclass(frozen=True)
class QKVScales:
    """Mix and MXFP8 send Q/K scales via A2A and retain V scales locally."""

    q: Tensor | None = None
    k: Tensor | None = None
    v: Tensor | None = None


@dataclass(frozen=True)
class QuantizedQKV:
    precision: str
    payload: LayerQKV
    scales_to_send: QKVScales
    retained_scales: QKVScales


class DistributedQuantizer(Protocol):
    def prepare_local_quantization(self, q, k, v) -> LocalQuantizationResult:
        """Prepare local blocks and statistics for any split quantization boundaries."""

    def finalize_quantization(self, local: LocalQuantizationResult, aligned_stats) -> QuantizedQKV:
        """Use aligned statistics to finalize payloads and repair split blocks."""

    def restore_quant_scales(self, received_scales, retained_scales, head_id) -> QKVScales: ...


@dataclass(frozen=True)
class AttentionTensor:
    payload: Tensor
    scale: Tensor


class MixQuantizer:
    """Encode RF-ordered inputs before U exchange. Communicate only boundary maxima and V maxima."""

    precision = "mix"
    fmt = QUANTIZATION_FORMATS[precision]

    def __init__(self, plan):
        self.config = plan.config
        self.plan = plan
        row = plan.pool_mapping.rows[self.config.ulysses_rank]
        size = self.fmt.token_group_size
        # Keep the global reduction slot even if this rank owns only a fragment.
        lookup = {block: slot for slot, block in enumerate(plan.boundary_blocks)}
        left = lookup.get(row.start // size, -1)
        right = lookup.get((row.stop - 1) // size, -1)
        self._slots = (left, right) if row.valid_rows and max(left, right) >= 0 else ()

    def restore_quant_scales(self, received_scales, retained_scales, head_id):
        """Take per-block maxima across U sources and slice the local V table by head."""
        qs, ks = received_scales.q, received_scales.k
        v = retained_scales.v
        if v is None or v.dtype != self.fmt.v_scale_dtype or v.shape != (1, self.config.heads, self.config.dim):
            raise ValueError("Mix V requires layer-local FP32 [1,H,D] scales")
        scales = torch.stack((qs, ks)).amax(1)
        return QKVScales(scales[0], scales[1], v[:, head_id : head_id + 1])

    def _encode_qk(self, rows, scales, lead):
        steps = scales.repeat_interleave(self.fmt.token_group_size, dim=0)[lead : lead + len(rows)]
        divisor = steps.masked_fill(steps == 0, 1).unsqueeze(-1)
        return torch.round(rows.float() / divisor).to(self.fmt.qk_payload_dtype)

    def _encode_v(self, value, scales, valid):
        """Scale each head/channel across valid tokens and keep the BSND padding zero."""
        divisor = scales.masked_fill(scales == 0, 1)
        normalized = value[:, :valid].float() / divisor
        encoded = normalized.clamp(-448, 448).to(self.fmt.v_payload_dtype)

        # Copy as bytes so padding and non-contiguous inputs work without FP8 arithmetic.
        payload = torch.zeros_like(value, dtype=torch.uint8, memory_format=torch.contiguous_format)
        payload[:, :valid].copy_(encoded.view(torch.uint8))
        return payload.view(self.fmt.v_payload_dtype)

    def prepare_local_quantization(self, q, k, v):
        geometry = self.plan
        cfg = self.config
        row = geometry.pool_mapping.rows[cfg.ulysses_rank]
        valid = row.stop - row.start
        group_size = self.fmt.token_group_size
        first, lead = divmod(row.start, group_size)
        maxima = q.new_zeros((len(geometry.boundary_blocks), 2, cfg.heads), dtype=torch.float32)
        provisional = []
        encoders = _layers.resolve_mix_encoding(q.device)
        for index, x in enumerate((q, k)):
            scales = x.new_zeros((geometry.quant_blocks, cfg.heads), dtype=self.fmt.qk_scale_dtype)
            if encoders is not None and valid:
                payload = encoders.encode_mix_qk(x, scales, maxima, index, row.start, valid, self._slots)
            else:
                payload = torch.zeros_like(x, dtype=self.fmt.qk_payload_dtype, memory_format=torch.contiguous_format)
                if valid:
                    rows = x[0, :valid]
                    amax = rows.abs().amax(-1)
                    padded = torch.nn.functional.pad(amax, (0, 0, lead, -(lead + valid) % group_size))
                    blocks = padded.view(-1, group_size, cfg.heads).amax(1).float()
                    for slot, block in enumerate(geometry.boundary_blocks):
                        if first <= block < first + len(blocks):
                            maxima[slot, index].copy_(blocks[block - first])
                    steps = blocks * (1 / 127)
                    scales[first : first + len(blocks)].copy_(steps)
                    payload[0, :valid].copy_(self._encode_qk(rows, steps, lead))
            provisional.append((x, payload, scales))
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
        encoders = _layers.resolve_mix_encoding(v.device)
        (q, query, qs), (k, key, ks) = provisional
        if encoders is not None and self._slots:
            encoders.encode_mix_qk_boundary(q, k, query, key, qs, ks, edges, row.start, row.valid_rows, self._slots)
        elif self._slots:
            self._repair_edges(provisional, edges)

        # The MAX reduction already yields FP32, the Mix V scale dtype.
        vscale = aligned[split:].view(1, cfg.heads, cfg.dim) / 448.0
        valid = row.stop - row.start
        encode_v = encoders.encode_mix_v if encoders is not None else self._encode_v
        v8 = encode_v(v, vscale, valid)
        return QuantizedQKV(self.precision, LayerQKV(query, key, v8), QKVScales(qs.T, ks.T), QKVScales(v=vscale))

    def _repair_edges(self, provisional, edges):
        row = self.plan.pool_mapping.rows[self.config.ulysses_rank]
        group_size = self.fmt.token_group_size
        for slot, block in enumerate(self.plan.boundary_blocks):
            begin = max(row.start, block * group_size) - row.start
            end = min(row.stop, (block + 1) * group_size) - row.start
            if end <= begin:
                continue
            for index, (rows, payload, scales) in enumerate(provisional):
                step = edges[slot, index] * (1 / 127)
                scales[block].copy_(step)
                divisor = step.masked_fill(step == 0, 1)
                fixed = torch.round(rows[0, begin:end].float() / divisor[:, None])
                payload[0, begin:end].copy_(fixed.to(self.fmt.qk_payload_dtype))

    @classmethod
    def select_key_scales_for_exchange(cls, scales, window):
        """Send this CP segment only. Pad the last scale vector to equal collective lengths."""
        size = cls.fmt.token_group_size
        first = window.start // size
        steps = scales[first : (window.stop + size - 1) // size]
        return torch.nn.functional.pad(steps, (0, (window.physical_stop - window.start) // size - steps.numel()))

    def prepare_query_input(self, query, window):
        size = self.fmt.token_group_size
        first, stop = window.start // size, (window.stop + size - 1) // size
        return AttentionTensor(_valid_payload(query.payload, window), query.scale[first:stop].reshape(1, 1, -1))

    def prepare_kv_inputs(self, key, value, window):
        size = self.fmt.token_group_size
        length = (window.valid_rows + size - 1) // size
        k = _valid_payload(key.payload.view(self.fmt.qk_payload_dtype), window)
        v = _valid_payload(value.payload.view(self.fmt.v_payload_dtype), window)
        ks = key.scale[:length].reshape(1, 1, -1)
        return AttentionTensor(k, ks), AttentionTensor(v, value.scale.reshape(1, 1, -1))


def _valid_payload(payload, window):
    return payload.reshape(1, 1, window.physical_stop - window.start, -1)[:, :, : window.valid_rows]


class Mxfp8Quantizer:
    """Rotate Q/K before MXFP8 encoding. V groups follow global RF row numbers."""

    precision = "mxfp8"
    fmt = QUANTIZATION_FORMATS[precision]

    def __init__(self, plan):
        self.plan = plan
        self.config = plan.config

    def _encode_qk(self, value, rotation):
        """Rotate a copy so RainFusion can still pool the original BF16 inputs."""
        fmt = self.fmt
        return _layers.quantize_mxfp8(
            value @ rotation, axis=-1, payload_dtype=fmt.qk_payload_dtype, scale_dtype=fmt.qk_scale_dtype
        )

    def _encode_v(self, tiles, aligned_maxima, first, lead, valid):
        """Use missing rows to carry the shared maximum, then return only owned rows."""
        if lead:
            tiles[0, 0].copy_(aligned_maxima[first])
        if (lead + valid) % self.fmt.token_group_size:
            tiles[-1, -1].copy_(aligned_maxima[first + len(tiles) - 1])
        fmt = self.fmt
        encoded, _ = _layers.quantize_mxfp8(
            tiles.transpose(1, 2), axis=2, payload_dtype=fmt.v_payload_dtype, scale_dtype=fmt.v_scale_dtype
        )
        rows = encoded.view(torch.uint8).transpose(1, 2).flatten(0, 1)
        return rows[lead : lead + valid]

    def prepare_local_quantization(self, q, k, v):
        geometry, cfg = self.plan, self.config
        rotation = _layers.hadamard_rotation(q.device, q.dtype, cfg.dim)

        q8, qs = self._encode_qk(q, rotation)
        k8, ks = self._encode_qk(k, rotation)

        row = geometry.pool_mapping.rows[cfg.ulysses_rank]
        valid = row.stop - row.start
        backend = _layers.resolve_mxfp8_v(v.device)
        if backend is not None:
            maxima = backend.reduce_mxfp8_v(v, row.start, valid, geometry.quant_blocks)
            return LocalQuantizationResult((q8, k8, qs, ks, v, row), maxima)

        size = self.fmt.token_group_size
        first, lead = divmod(row.start, size)
        count = (lead + valid + size - 1) // size if valid else 0
        tiles = v.new_zeros((count, size, cfg.heads, cfg.dim))
        # One WORLD (Ring) or U-group (USP) MAX aligns split groups and replicates all
        # V scales. This reduces a full FP32 table so rotating KV needs no V scale packet.
        maxima = v.new_zeros((geometry.quant_blocks, cfg.heads, cfg.dim), dtype=torch.float32)
        if valid:
            tiles.flatten(0, 1)[lead : lead + valid].copy_(v[0, :valid])
            maxima[first : first + count].copy_(tiles.abs().amax(dim=1))
        return LocalQuantizationResult((q8, k8, qs, ks, tiles, first, lead, valid), maxima)

    def _finalize_native_v(self, q8, state, aligned_stats):
        tiles, first, lead, valid = state
        v8 = torch.zeros_like(q8, dtype=torch.uint8)
        if valid:
            v8[0, :valid].copy_(self._encode_v(tiles, aligned_stats, first, lead, valid))

        # Each head keeps its global V table. Pair adjacent 32-row groups only
        # after the reduction, including a spare group for an odd global count.
        maxima = aligned_stats.to(torch.bfloat16)
        if len(maxima) % 2:
            maxima = torch.cat((maxima, torch.zeros_like(maxima[:1])))
        vs = _layers.encode_mxfp8_scales(maxima, scale_dtype=self.fmt.v_scale_dtype)
        vs = vs.unflatten(0, (-1, 2)).permute(2, 0, 3, 1).contiguous()

        return v8.view(self.fmt.v_payload_dtype), vs

    def finalize_quantization(self, local, aligned_stats):
        q8, k8, qs, ks, *state = local.intermediate
        backend = _layers.resolve_mxfp8_v(q8.device)
        if backend is None:
            v8, vs = self._finalize_native_v(q8, state, aligned_stats)
        else:
            v, row = state
            vs = backend.encode_mxfp8_v_scales(aligned_stats)
            v8 = backend.encode_mxfp8_v(v, vs, row.start, row.valid_rows)

        def per_head(scales):
            return scales[0].transpose(0, 1).reshape(self.config.heads, -1)

        return QuantizedQKV(
            self.precision,
            LayerQKV(q8, k8, v8),
            QKVScales(per_head(qs), per_head(ks)),
            QKVScales(v=vs),
        )

    def restore_quant_scales(self, received_scales, retained_scales, head_id):
        qs, ks = received_scales.q, received_scales.k
        width = self.config.dim // (2 * MXFP8_FEATURE_GROUP_SIZE)
        return QKVScales(qs.reshape(-1, width, 2), ks.reshape(-1, width, 2), retained_scales.v[head_id])

    @staticmethod
    def select_key_scales_for_exchange(scales, window):
        # Q/K groups are per token. A2A already restored this CP segment in row order.
        return scales

    @staticmethod
    def prepare_query_input(query, window):
        scale = query.scale[: window.valid_rows].contiguous()[None, None]
        return AttentionTensor(_valid_payload(query.payload, window), scale)

    def prepare_kv_inputs(self, key, value, window):
        key = AttentionTensor(key.payload.view(self.fmt.qk_payload_dtype), key.scale)
        # Two adjacent token groups share one pair of E8M0 bytes.
        pair_size = 2 * self.fmt.token_group_size
        first = window.start // pair_size
        vs = value.scale[first : first + (window.valid_rows + pair_size - 1) // pair_size]
        v = _valid_payload(value.payload.view(self.fmt.v_payload_dtype), window)
        return self.prepare_query_input(key, window), AttentionTensor(v, vs.contiguous()[None, None])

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

"""Test-only PyTorch reference implementations and offline MXFP4/MXFP8 quantizers for MH-MoE."""

from __future__ import annotations

from collections.abc import Sequence
import struct

import torch

from mindiesd.layers.mhmoe.mhmoe_common import is_valid_int
from mindiesd.utils import ParametersInvalid

D_HEAD: int = 256
D_EXPERT: int = 1280
D_HIDDEN_SHARED: int = 3072
D_INTER_SHARED: int = 1280
D512_HEAD: int = 512
D512_EXPERT: int = 2048
D512_TOP_K: int = 8
D512_HIDDEN_SHARED: int = 6144
D512_INTER_SHARED: int = 2048
MAX_SHARED_GROUPS: int = 3
MAX_SHARED_EXPERTS: int = 1 + MAX_SHARED_GROUPS
MX_GROUP_SIZE: int = 32
K_HEAD_FP4: int = D_HEAD // 2
K_HEAD_SCALE: int = D_HEAD // MX_GROUP_SIZE
K_EXP_FP4: int = D_EXPERT // 2
K_EXP_SCALE: int = D_EXPERT // MX_GROUP_SIZE
K_SH_SCALE: int = D_HIDDEN_SHARED // MX_GROUP_SIZE
D512_K_HEAD_FP4: int = D512_HEAD // 2
D512_K_HEAD_FP8: int = D512_HEAD
D512_K_HEAD_SCALE: int = D512_HEAD // MX_GROUP_SIZE
D512_K_EXP_FP4: int = D512_EXPERT // 2
D512_K_EXP_FP8: int = D512_EXPERT
D512_K_EXP_SCALE: int = D512_EXPERT // MX_GROUP_SIZE
D512_K_SH_SCALE: int = D512_HIDDEN_SHARED // MX_GROUP_SIZE
_TOP_K: int = 6
MIXED_REF_PROFILES: dict[int, tuple[int, int, int, int]] = {
    # d_head: (d_expert, top_k, d_hidden_shared, d_inter_shared)
    D_HEAD: (D_EXPERT, _TOP_K, D_HIDDEN_SHARED, D_INTER_SHARED),
    D512_HEAD: (D512_EXPERT, D512_TOP_K, D512_HIDDEN_SHARED, D512_INTER_SHARED),
}


def normalize_routed_inputs(
    x: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool]:
    squeeze_output = x.ndim == 2
    x_3d = x.unsqueeze(1) if squeeze_output else x
    s_len, heads = int(x_3d.shape[0]), int(x_3d.shape[1])
    idx_3d = topk_indices.unsqueeze(0) if squeeze_output and topk_indices.ndim == 2 else topk_indices
    probs_3d = topk_probs.unsqueeze(0) if squeeze_output and topk_probs.ndim == 2 else topk_probs
    return x_3d, probs_3d, idx_3d, s_len, heads, squeeze_output


def parse_shared_group_sizes(
    m_sh: int, shared_group_sizes: Sequence[int] | None, num_shared_experts: int
) -> tuple[int, int, int]:
    if not is_valid_int(num_shared_experts) or not (1 <= num_shared_experts <= MAX_SHARED_EXPERTS):
        raise ParametersInvalid(
            f"Shared expert count N must be in [1, {MAX_SHARED_EXPERTS}], got {num_shared_experts!r}"
        )
    if shared_group_sizes is None:
        if num_shared_experts != 1:
            raise ParametersInvalid(f"shared_group_sizes is required for N={num_shared_experts}")
        return (m_sh, 0, 0)
    n_groups = len(shared_group_sizes)
    if not (1 <= n_groups <= MAX_SHARED_GROUPS) or num_shared_experts != 1 + n_groups:
        raise ParametersInvalid(f"Invalid shared_group_sizes={shared_group_sizes!r} for N={num_shared_experts}")
    parsed = [int(v) for v in shared_group_sizes]
    if any(v < 0 for v in parsed) or sum(parsed) != m_sh:
        raise ParametersInvalid(f"shared_group_sizes={tuple(parsed)} must be nonnegative ints summing to M_sh={m_sh}")
    return (parsed[0], parsed[1] if n_groups > 1 else 0, parsed[2] if n_groups > 2 else 0)


SWIGLU_ALPHA: float = 1.702
SWIGLU_LIMIT: float = 7.0
SWIGLU_GATE_MIN_F16: float = -6.25  # exp(1.702 * 6.25) = 41,668 < 65,504 (zero FP16 vexp overflow)
EXP_ARG_CAP: float = 80.0

# IEEE-754 FP32 constants matching Ascend 950 device kernel bit-for-bit:
INV_FP4_7_25_F32: float = struct.unpack("<f", struct.pack("<I", 0x3E0D3DCB))[0]
INV_E4M3_MAX_F32: float = struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]
INV_FP4_6_0_F32: float = struct.unpack("<f", struct.pack("<I", 0x3E2AAAAB))[0]

_FP4_SIGNED_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _build_e4m3fn_lut() -> tuple[float, ...]:
    """Build exact 256-entry OCP FP8 E4M3FN -> FP32 lookup table (bias=7, no Inf, 0x7F/0xFF=NaN)."""
    lut: list[float] = []
    for byte_val in range(256):
        sign = -1.0 if (byte_val & 0x80) else 1.0
        exp = (byte_val >> 3) & 0x0F
        man = byte_val & 0x07
        if exp == 0:
            val = sign * (man / 512.0)
        elif exp == 15 and man == 7:
            val = float("nan")
        else:
            val = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut.append(val)
    return tuple(lut)


_E4M3FN_LUT: tuple[float, ...] = _build_e4m3fn_lut()


def _flatten_routed_weight(tensor: torch.Tensor, heads: int, num_experts: int, d0: int, d1: int) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.view(heads * num_experts, d0, d1)
    return tensor


def _e8m0_to_f32(e_i32: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX E8M0 biased exponents (``0..255``) to exact IEEE-754 FP32 values.

    Follows OCP MX v1.0 Table 7:
    - ``0x01..0xfe`` -> ``2^(e - 127)`` via fast bitshift ``e << 23``
    - ``0x00`` -> ``2^-127`` (FP32 subnormal bit pattern ``0x00400000``)
    - ``0xff`` -> ``NaN`` (FP32 quiet NaN bit pattern ``0x7fc00000``)
    """
    e = e_i32.to(torch.int32)
    bits = torch.bitwise_left_shift(e, 23)
    zero_bits = torch.tensor(0x00400000, dtype=torch.int32, device=e.device)
    nan_bits = torch.tensor(0x7FC00000, dtype=torch.int32, device=e.device)
    bits = torch.where(e == 0, zero_bits, bits)
    bits = torch.where(e == 0xFF, nan_bits, bits)
    return bits.view(torch.float32)


def _compute_e8m0_ceil(amax_f32: torch.Tensor, inv_max_f32: float) -> torch.Tensor:
    """Compute exact IEEE-754 ``clamp((bits(amax * inv_max) + 0x007FFFFF) >> 23, 1, 253)``."""
    inv_t = torch.tensor(inv_max_f32, dtype=torch.float32, device=amax_f32.device)
    scaled = (amax_f32.to(torch.float32) * inv_t).contiguous()
    bits = scaled.view(torch.int32) & 0x7FFFFFFF
    return torch.clamp(torch.bitwise_right_shift(bits + 0x007FFFFF, 23), 1, 253)


def _quantize_fp4_e2m1_codes_rne_i32(x_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit OCP FP4 E2M1 codes (``0..15``) using exact RNE ties-to-even."""
    x_c = x_f32.contiguous()
    sign = (x_c.view(torch.int32) < 0).to(torch.int32) << 3
    ax = x_c.abs()
    mag = (
        (ax > 0.25).to(torch.int32)
        + (ax >= 0.75).to(torch.int32)
        + (ax > 1.25).to(torch.int32)
        + (ax >= 1.75).to(torch.int32)
        + (ax > 2.50).to(torch.int32)
        + (ax >= 3.50).to(torch.int32)
        + (ax > 5.00).to(torch.int32)
    )
    return mag | sign


def pack_fp4_e2m1(x_f32: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 ``[..., K]`` (even K) -> packed ``uint8`` ``[..., K // 2]`` (lo=even, hi=odd)."""
    if x_f32.shape[-1] % 2 != 0:
        raise ParametersInvalid(f"Last dimension must be even for FP4 packing, got {tuple(x_f32.shape)}")
    codes = _quantize_fp4_e2m1_codes_rne_i32(x_f32)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.to(torch.uint8).contiguous()


def unpack_fp4_e2m1_to_f32(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack packed FP4 E2M1 ``uint8`` ``[..., K // 2]`` -> exact FP32 ``[..., K]``."""
    lut = torch.tensor(_FP4_SIGNED_LUT, dtype=torch.float32, device=packed_u8.device)
    raw = packed_u8.to(torch.int32)
    lo = (raw & 0x0F).to(torch.int64)
    hi = ((raw >> 4) & 0x0F).to(torch.int64)
    out = torch.stack((lut[lo], lut[hi]), dim=-1)
    return out.reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)


def dequantize_mxfp4_to_f32(q_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 ``(q_u8 [..., K // 2], s_u8 [..., K // 32])`` -> exact FP32 ``[..., K]``."""
    vals = unpack_fp4_e2m1_to_f32(q_u8)
    k = vals.shape[-1]
    scale = _e8m0_to_f32(s_u8.to(torch.int32))
    return (vals.reshape(*vals.shape[:-1], k // MX_GROUP_SIZE, MX_GROUP_SIZE) * scale.unsqueeze(-1)).reshape(
        *vals.shape[:-1], k
    )


def encode_f32_to_e4m3fn_u8(val_f32: torch.Tensor) -> torch.Tensor:
    """Encode FP32 tensor to OCP FP8 E4M3FN ``uint8`` using exact RNE (saturates to +/-448)."""
    x = val_f32.to(torch.float32).contiguous()
    sign = (x.view(torch.int32) < 0).to(torch.int32) << 7
    ax = x.abs().clamp(max=448.0).contiguous()
    ax_i32 = ax.view(torch.int32)

    e32 = torch.bitwise_right_shift(ax_i32, 23) & 0xFF
    m32 = ax_i32 & 0x7FFFFF
    m3 = torch.bitwise_right_shift(m32, 20)
    rem = m32 & 0xFFFFF
    inc = ((rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))).to(torch.int32)
    code_norm = (torch.bitwise_left_shift(e32 - 120, 3) | m3) + inc
    code_sub = torch.round(ax * 512.0).to(torch.int32)

    mag = torch.where(ax_i32 < 0x3C800000, code_sub, code_norm)
    return (sign | mag).to(torch.uint8).contiguous()


def unpack_e4m3fn_u8_to_f32(q_u8: torch.Tensor) -> torch.Tensor:
    """Decode OCP FP8 E4M3FN ``uint8`` -> exact FP32 via 256-entry LUT."""
    lut = torch.tensor(_E4M3FN_LUT, dtype=torch.float32, device=q_u8.device)
    return lut[q_u8.to(torch.int64)]


def dequantize_mxfp8_to_f32(q_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize OCP MXFP8 ``(q_u8 [..., K], s_u8 [..., K // 32])`` -> exact FP32 ``[..., K]``."""
    vals = unpack_e4m3fn_u8_to_f32(q_u8)
    k = vals.shape[-1]
    scale = _e8m0_to_f32(s_u8.to(torch.int32))
    return (vals.reshape(*vals.shape[:-1], k // MX_GROUP_SIZE, MX_GROUP_SIZE) * scale.unsqueeze(-1)).reshape(
        *vals.shape[:-1], k
    )


def quantize_mxfp4_tensor(
    w: torch.Tensor,
    *,
    mode: str = "clip725",
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test-only offline weight quantizer along last dim K (multiple of 32) -> MXFP4."""
    if not is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ParametersInvalid(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if mode not in ("clip725", "mse", "ocp"):
        raise ParametersInvalid(f"Unsupported MXFP4 mode {mode!r}; expected 'clip725', 'mse', or 'ocp'")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ParametersInvalid(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    lut = torch.tensor(_FP4_SIGNED_LUT, dtype=torch.float32, device=dev) if mode == "mse" else None

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)

        if mode == "clip725":
            e_best = _compute_e8m0_ceil(amax, INV_FP4_7_25_F32)
        elif mode == "ocp":
            e_best = _compute_e8m0_ceil(amax, INV_FP4_6_0_F32)
        else:
            assert lut is not None
            e_ceil = _compute_e8m0_ceil(amax, INV_FP4_6_0_F32)
            best_err = None
            e_best = e_ceil
            for delta in (0, -1, -2):
                e_cand = torch.clamp(e_ceil + delta, 1, 253)
                inv_s = _e8m0_to_f32(254 - e_cand).unsqueeze(-1)
                s = _e8m0_to_f32(e_cand).unsqueeze(-1)
                codes = _quantize_fp4_e2m1_codes_rne_i32(g * inv_s)
                deq = lut[codes.to(torch.int64)] * s
                err = (g - deq).square().sum(dim=-1)
                if best_err is None:
                    best_err = err
                    e_best = e_cand
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    e_best = torch.where(better, e_cand, e_best)

        inv_scale = _e8m0_to_f32(254 - e_best).unsqueeze(-1)
        q_out[r0:r1] = pack_fp4_e2m1((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_best.to(torch.uint8)

    return (
        q_out.reshape(*lead, k // 2).contiguous(),
        s_out.reshape(*lead, n_groups).contiguous(),
    )


def quantize_mxfp8_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Test-only offline weight quantizer along last dim K (multiple of 32) -> OCP MXFP8."""
    if not is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ParametersInvalid(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ParametersInvalid(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)

    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_code = _compute_e8m0_ceil(amax, INV_E4M3_MAX_F32)
        inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
        q_out[r0:r1] = encode_f32_to_e4m3fn_u8((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_code.to(torch.uint8)

    return q_out.reshape(*lead, k).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


def quantize_mxfp4_act_clip725(
    x: torch.Tensor,
    *,
    via_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact replica of device online MXFP4 (``7.25``-clip) activation quantizer."""
    if x.shape[-1] % MX_GROUP_SIZE != 0:
        raise ParametersInvalid(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(x.shape)}")
    lead = x.shape[:-1]
    k = int(x.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    g = x.to(torch.float32).contiguous().reshape(-1, n_groups, MX_GROUP_SIZE)

    amax = g.abs().amax(dim=-1)
    e_code = _compute_e8m0_ceil(amax, INV_FP4_7_25_F32)
    inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
    scale = _e8m0_to_f32(e_code).unsqueeze(-1)

    v_scaled = g * inv_scale
    if via_bf16:
        v_scaled = v_scaled.to(torch.bfloat16).to(torch.float32)
    q_u8 = pack_fp4_e2m1(v_scaled.reshape(-1, k)).reshape(*lead, k // 2).contiguous()
    s_u8 = e_code.to(torch.uint8).reshape(*lead, n_groups).contiguous()
    deq = (unpack_fp4_e2m1_to_f32(q_u8).reshape(-1, n_groups, MX_GROUP_SIZE) * scale).reshape(*lead, k)
    return q_u8, s_u8, deq


def quantize_mxfp8_act_ocp(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact replica of device online OCP MXFP8 (``448.0``) activation quantizer."""
    if x.shape[-1] % MX_GROUP_SIZE != 0:
        raise ParametersInvalid(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(x.shape)}")
    lead = x.shape[:-1]
    k = int(x.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    g = x.to(torch.float32).contiguous().reshape(-1, n_groups, MX_GROUP_SIZE)

    amax = g.abs().amax(dim=-1)
    e_code = _compute_e8m0_ceil(amax, INV_E4M3_MAX_F32)
    inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
    scale = _e8m0_to_f32(e_code).unsqueeze(-1)

    q_u8 = encode_f32_to_e4m3fn_u8((g * inv_scale).reshape(-1, k)).reshape(*lead, k).contiguous()
    s_u8 = e_code.to(torch.uint8).reshape(*lead, n_groups).contiguous()
    deq = (unpack_e4m3fn_u8_to_f32(q_u8).reshape(-1, n_groups, MX_GROUP_SIZE) * scale).reshape(*lead, k)
    return q_u8, s_u8, deq


def quantize_local_moe_ffn_mixed_w4a4_w8a8_weights(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    *,
    routed_mode: str = "clip725",
    shared_fc1_interleaved: bool = True,
) -> dict[str, torch.Tensor | None]:
    """Test-only helper: quantize BF16/FP32 MH-MoE weights into a keyword-argument weight dict."""
    if w_gate.ndim not in (3, 4) or int(w_gate.shape[-2]) not in MIXED_REF_PROFILES:
        raise ParametersInvalid(
            f"w_gate must have trailing shape (256, 1280) or (512, 2048), got {tuple(w_gate.shape)}"
        )
    d_head = int(w_gate.shape[-2])
    d_expert, _, d_hidden_sh, d_inter_sh = MIXED_REF_PROFILES[d_head]
    if tuple(w_gate.shape[-2:]) != (d_head, d_expert):
        raise ParametersInvalid(
            f"w_gate must have shape [H*E, {d_head}, {d_expert}] or [H, E, {d_head}, {d_expert}], "
            f"got {tuple(w_gate.shape)}"
        )
    if tuple(w_up.shape) != tuple(w_gate.shape):
        raise ParametersInvalid(f"w_up shape {tuple(w_up.shape)} must match w_gate shape {tuple(w_gate.shape)}")
    if (
        w_down.ndim != w_gate.ndim
        or tuple(w_down.shape[:-2]) != tuple(w_gate.shape[:-2])
        or tuple(w_down.shape[-2:]) != (d_expert, d_head)
    ):
        raise ParametersInvalid(
            f"w_down must have leading dims {tuple(w_gate.shape[:-2])} and trailing "
            f"({d_expert}, {d_head}), got {tuple(w_down.shape)}"
        )

    wg_q, wg_s = quantize_mxfp4_tensor(w_gate.transpose(-1, -2).contiguous(), mode=routed_mode)
    wu_q, wu_s = quantize_mxfp4_tensor(w_up.transpose(-1, -2).contiguous(), mode=routed_mode)
    wd_q, wd_s = quantize_mxfp4_tensor(w_down.transpose(-1, -2).contiguous(), mode=routed_mode)

    wsh1_q = wsh1_s = wsh2_q = wsh2_s = None
    if w_shared_fc1 is not None or w_shared_fc2 is not None:
        if w_shared_fc1 is None or w_shared_fc2 is None:
            raise ParametersInvalid("w_shared_fc1 and w_shared_fc2 must both be provided or both be None")
        if (
            w_shared_fc1.ndim != 3
            or not (1 <= int(w_shared_fc1.shape[0]) <= MAX_SHARED_EXPERTS)
            or tuple(w_shared_fc1.shape[1:]) != (2 * d_inter_sh, d_hidden_sh)
        ):
            raise ParametersInvalid(
                f"w_shared_fc1 must have shape [N, {2 * d_inter_sh}, {d_hidden_sh}] with "
                f"1 <= N <= {MAX_SHARED_EXPERTS}, got {tuple(w_shared_fc1.shape)}"
            )
        n_shared = int(w_shared_fc1.shape[0])
        if tuple(w_shared_fc2.shape) != (n_shared, d_hidden_sh, d_inter_sh):
            raise ParametersInvalid(
                f"w_shared_fc2 must have shape {(n_shared, d_hidden_sh, d_inter_sh)}, got {tuple(w_shared_fc2.shape)}"
            )
        if shared_fc1_interleaved:
            wsh1_stacked = torch.cat((w_shared_fc1[:, 0::2, :], w_shared_fc1[:, 1::2, :]), dim=1).contiguous()
        else:
            wsh1_stacked = w_shared_fc1.contiguous()
        wsh1_q, wsh1_s = quantize_mxfp8_tensor(wsh1_stacked)
        wsh2_q, wsh2_s = quantize_mxfp8_tensor(w_shared_fc2.contiguous())

    return {
        "w_gate": wg_q,
        "w_gate_scale": wg_s,
        "w_up": wu_q,
        "w_up_scale": wu_s,
        "w_down": wd_q,
        "w_down_scale": wd_s,
        "w_shared_fc1": wsh1_q,
        "w_shared_fc1_scale": wsh1_s,
        "w_shared_fc2": wsh2_q,
        "w_shared_fc2_scale": wsh2_s,
    }


def routed_weight_args(qw: dict[str, torch.Tensor | None]) -> tuple[torch.Tensor, ...]:
    """Return the 6 routed weight/scale tensors from ``qw`` in positional order."""
    tensors = (
        qw["w_gate"],
        qw["w_gate_scale"],
        qw["w_up"],
        qw["w_up_scale"],
        qw["w_down"],
        qw["w_down_scale"],
    )
    assert all(t is not None for t in tensors)
    return tensors  # type: ignore[return-value]


def shared_weight_args(qw: dict[str, torch.Tensor | None]) -> tuple[torch.Tensor, ...]:
    """Return the 4 shared weight/scale tensors from ``qw`` in positional order."""
    tensors = (
        qw["w_shared_fc1"],
        qw["w_shared_fc1_scale"],
        qw["w_shared_fc2"],
        qw["w_shared_fc2_scale"],
    )
    assert all(t is not None for t in tensors)
    return tensors  # type: ignore[return-value]


def weights_to_device(qw: dict[str, torch.Tensor | None], device: torch.device | str) -> dict[str, torch.Tensor | None]:
    """Return a contiguous copy of all populated tensors in ``qw`` on ``device``."""
    return {k: None if v is None else v.to(device=device).contiguous() for k, v in qw.items()}


def weights_nbytes(qw: dict[str, torch.Tensor | None]) -> int:
    """Return total byte size of all populated tensors in ``qw``."""
    return sum(v.numel() * v.element_size() for v in qw.values() if v is not None)


def _swiglu7_f32(gate_bf16: torch.Tensor, up_bf16: torch.Tensor) -> torch.Tensor:
    g = gate_bf16.clamp(max=SWIGLU_LIMIT).to(torch.float32)
    u = up_bf16.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT).to(torch.float32)
    neg_arg = (-SWIGLU_ALPHA * g).clamp(max=EXP_ARG_CAP)
    return (g * (u + 1.0)) / (1.0 + torch.exp(neg_arg))


def _swiglu7_f32_to_mxfp4_deq(gate_bf16: torch.Tensor, up_bf16: torch.Tensor) -> torch.Tensor:
    h_f32 = _swiglu7_f32(gate_bf16, up_bf16)
    _, _, h_deq = quantize_mxfp4_act_clip725(h_f32, via_bf16=True)
    return h_deq


def _swiglu7_f16(gate_f16: torch.Tensor, up_f16: torch.Tensor) -> torch.Tensor:
    g = gate_f16.clamp(min=SWIGLU_GATE_MIN_F16, max=SWIGLU_LIMIT)
    u = up_f16.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    g_f32 = g.to(torch.float32)
    u_f32 = u.to(torch.float32)
    num = (u_f32 * g_f32 + g_f32).to(torch.float16)
    alpha_h = torch.tensor(-SWIGLU_ALPHA, dtype=torch.float16, device=gate_f16.device)
    exp_arg = (g_f32 * alpha_h.to(torch.float32)).to(torch.float16)
    e = torch.exp(exp_arg.to(torch.float32)).to(torch.float16)
    den = (e.to(torch.float32) + 1.0).to(torch.float16)
    return (num.to(torch.float32) / den.to(torch.float32)).to(torch.float16)


def _swiglu7_f16_to_mxfp4_deq(gate_f16: torch.Tensor, up_f16: torch.Tensor) -> torch.Tensor:
    r_f16 = _swiglu7_f16(gate_f16, up_f16)
    lead = r_f16.shape[:-1]
    k = int(r_f16.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    amax = r_f16.to(torch.float32).contiguous().reshape(-1, n_groups, MX_GROUP_SIZE).abs().amax(dim=-1)
    e_code = _compute_e8m0_ceil(amax, INV_FP4_7_25_F32)
    inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
    scale = _e8m0_to_f32(e_code).unsqueeze(-1)
    h_bf16 = r_f16.to(torch.bfloat16).to(torch.float32).contiguous().reshape(-1, n_groups, MX_GROUP_SIZE)
    v_scaled = (h_bf16 * inv_scale).to(torch.bfloat16).to(torch.float32)
    q_u8 = pack_fp4_e2m1(v_scaled.reshape(-1, k))
    return (unpack_fp4_e2m1_to_f32(q_u8).reshape(-1, n_groups, MX_GROUP_SIZE) * scale).reshape(*lead, k)


def _swiglu7_f32_to_mxfp8_deq(gate_bf16: torch.Tensor, up_bf16: torch.Tensor) -> torch.Tensor:
    h_f32 = _swiglu7_f32(gate_bf16, up_bf16)
    _, _, h_deq = quantize_mxfp8_act_ocp(h_f32)
    return h_deq


def torch_routed_moe_ffn_bf16_ref(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16 PyTorch reference for routed local MoE FFN (ClippedSwiGLU7)."""
    x_3d, probs_3d, idx_3d, seq_len, heads, squeeze_output = normalize_routed_inputs(x, topk_probs, topk_indices)
    d_head = int(x_3d.shape[-1])
    d_expert = int(w_gate.shape[-1])
    wg = _flatten_routed_weight(w_gate, heads, int(num_experts), d_head, d_expert)
    wu = _flatten_routed_weight(w_up, heads, int(num_experts), d_head, d_expert)
    wd = _flatten_routed_weight(w_down, heads, int(num_experts), d_expert, d_head)

    device = x_3d.device
    if seq_len == 0:
        empty = torch.empty((0, heads, d_head), device=device, dtype=torch.bfloat16)
        return empty.squeeze(1) if squeeze_output else empty

    out_f32 = torch.zeros((seq_len, heads, d_head), device=device, dtype=torch.float32)
    for h in range(heads):
        x_h = x_3d[:, h, :].to(torch.bfloat16)
        idx_h = idx_3d[h].to(torch.int64)
        prob_h = probs_3d[h].to(torch.float32)

        s_grid = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand_as(idx_h)
        flat_e = idx_h.reshape(-1)
        flat_s = s_grid.reshape(-1)
        flat_p = prob_h.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_s = flat_s[order]
        sorted_p = flat_p[order]

        counts = torch.bincount(sorted_e.cpu(), minlength=num_experts).tolist()
        cursor = 0
        e_base = h * num_experts
        for local_e, m_e in enumerate(counts):
            if m_e == 0:
                continue
            stop = cursor + m_e
            tok_idx = sorted_s[cursor:stop]
            tok_prob = sorted_p[cursor:stop]
            cursor = stop

            fe = e_base + local_e
            x_e = x_h.index_select(0, tok_idx).to(torch.float32)
            gate_bf16 = (x_e @ wg[fe].to(torch.float32)).to(torch.bfloat16)
            up_bf16 = (x_e @ wu[fe].to(torch.float32)).to(torch.bfloat16)
            hidden_bf16 = _swiglu7_f32(gate_bf16, up_bf16).to(torch.bfloat16)
            y_e = (hidden_bf16.to(torch.float32) @ wd[fe].to(torch.float32)).to(torch.bfloat16)
            out_f32[:, h, :].index_add_(0, tok_idx, y_e.to(torch.float32) * tok_prob.unsqueeze(-1))

    out_bf16 = out_f32.to(torch.bfloat16)
    return out_bf16.squeeze(1) if squeeze_output else out_bf16


def torch_dense_moe_ffn_bf16_ref(
    x_shared: torch.Tensor,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    shared_group_sizes: Sequence[int] | None = None,
    *,
    row_chunk: int = 4096,
    interleaved: bool = True,
) -> torch.Tensor:
    """Exact BF16 PyTorch reference for unified shared + optional group experts.

    When ``interleaved=True`` (``d256`` profile), ``w_shared_fc1`` uses row-interleaved
    ``[g0, u0, g1, u1, ...]`` along axis 1. When ``interleaved=False`` (``d512`` profile),
    ``w_shared_fc1`` uses stacked ``[gate; up]`` along axis 1.
    """
    if not is_valid_int(row_chunk) or row_chunk <= 0:
        raise ParametersInvalid(f"row_chunk must be a positive int, got {row_chunk!r}")
    if w_shared_fc1.ndim != 3 or w_shared_fc2.ndim != 3 or w_shared_fc1.shape[0] != w_shared_fc2.shape[0]:
        raise ParametersInvalid(
            f"w_shared_fc1 and w_shared_fc2 must be 3D tensors with matching expert count N, "
            f"got {tuple(w_shared_fc1.shape)} and {tuple(w_shared_fc2.shape)}"
        )
    m_sh = int(x_shared.shape[0])
    d_hidden_sh = int(x_shared.shape[-1])
    d_inter_sh = int(w_shared_fc2.shape[-1])
    n_shared = int(w_shared_fc1.shape[0])
    group_sizes_3 = parse_shared_group_sizes(m_sh, shared_group_sizes, n_shared)
    if m_sh == 0:
        return torch.empty((0, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)

    def _split_fc1(w_fc1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if interleaved:
            return w_fc1[0::2], w_fc1[1::2]
        return w_fc1[:d_inter_sh], w_fc1[d_inter_sh:]

    w_base_g, w_base_u = _split_fc1(w_shared_fc1[0])
    w_base_fc2 = w_shared_fc2[0]
    w_sh1_g_t = w_base_g.to(torch.float32).t().contiguous()
    w_sh1_u_t = w_base_u.to(torch.float32).t().contiguous()
    w_sh2_t = w_base_fc2.to(torch.float32).t().contiguous()

    out_bf16 = torch.empty((m_sh, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)
    if n_shared > 1:
        n_groups = n_shared - 1
        cursor = 0
        for mod_id in range(n_groups):
            sz = group_sizes_3[mod_id]
            if sz == 0:
                continue
            wm1_g, wm1_u = _split_fc1(w_shared_fc1[1 + mod_id])
            wm2 = w_shared_fc2[1 + mod_id]
            wm1_g_t = wm1_g.to(torch.float32).t().contiguous()
            wm1_u_t = wm1_u.to(torch.float32).t().contiguous()
            wm2_t = wm2.to(torch.float32).t().contiguous()
            for c0 in range(0, sz, row_chunk):
                c1 = min(c0 + row_chunk, sz)
                part = x_shared[cursor + c0 : cursor + c1].to(torch.bfloat16).to(torch.float32)
                sh_h = _swiglu7_f32((part @ w_sh1_g_t).to(torch.bfloat16), (part @ w_sh1_u_t).to(torch.bfloat16)).to(
                    torch.bfloat16
                )
                mod_h = _swiglu7_f32((part @ wm1_g_t).to(torch.bfloat16), (part @ wm1_u_t).to(torch.bfloat16)).to(
                    torch.bfloat16
                )
                out_f32 = (sh_h.to(torch.float32) @ w_sh2_t) + (mod_h.to(torch.float32) @ wm2_t)
                out_bf16[cursor + c0 : cursor + c1] = out_f32.to(torch.bfloat16)
            cursor += sz
    else:
        for c0 in range(0, m_sh, row_chunk):
            c1 = min(c0 + row_chunk, m_sh)
            part = x_shared[c0:c1].to(torch.bfloat16).to(torch.float32)
            sh_h = _swiglu7_f32((part @ w_sh1_g_t).to(torch.bfloat16), (part @ w_sh1_u_t).to(torch.bfloat16)).to(
                torch.bfloat16
            )
            out_bf16[c0:c1] = (sh_h.to(torch.float32) @ w_sh2_t).to(torch.bfloat16)
    return out_bf16


def torch_routed_moe_ffn_w4a4_ref(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    *,
    swiglu_dtype: str = "f16",
) -> torch.Tensor:
    """Hardware-faithful W4A4 reference for routed local MoE FFN (``7.25``-clip MXFP4)."""
    if swiglu_dtype not in ("f16", "f32"):
        raise ParametersInvalid(f"Unsupported swiglu_dtype={swiglu_dtype!r}; expected 'f16' or 'f32'")
    x_3d, probs_3d, idx_3d, seq_len, heads, squeeze_output = normalize_routed_inputs(x, topk_probs, topk_indices)
    d_head = int(x_3d.shape[-1])
    d_expert = int(w_gate.shape[-2])
    k_head_fp4 = d_head // 2
    k_head_scale = d_head // MX_GROUP_SIZE
    k_exp_fp4 = d_expert // 2
    k_exp_scale = d_expert // MX_GROUP_SIZE
    wg_q = _flatten_routed_weight(w_gate, heads, int(num_experts), d_expert, k_head_fp4)
    wg_s = _flatten_routed_weight(w_gate_scale, heads, int(num_experts), d_expert, k_head_scale)
    wu_q = _flatten_routed_weight(w_up, heads, int(num_experts), d_expert, k_head_fp4)
    wu_s = _flatten_routed_weight(w_up_scale, heads, int(num_experts), d_expert, k_head_scale)
    wd_q = _flatten_routed_weight(w_down, heads, int(num_experts), d_head, k_exp_fp4)
    wd_s = _flatten_routed_weight(w_down_scale, heads, int(num_experts), d_head, k_exp_scale)

    device = x_3d.device
    if seq_len == 0:
        empty = torch.empty((0, heads, d_head), device=device, dtype=torch.bfloat16)
        return empty.squeeze(1) if squeeze_output else empty

    out_f32 = torch.zeros((seq_len, heads, d_head), device=device, dtype=torch.float32)
    for h in range(heads):
        _, _, x_h_deq = quantize_mxfp4_act_clip725(x_3d[:, h, :].to(torch.bfloat16), via_bf16=True)
        idx_h = idx_3d[h].to(torch.int64)
        prob_h = probs_3d[h].to(torch.float32)

        s_grid = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand_as(idx_h)
        flat_e = idx_h.reshape(-1)
        flat_s = s_grid.reshape(-1)
        flat_p = prob_h.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_s = flat_s[order]
        sorted_p = flat_p[order]

        counts = torch.bincount(sorted_e.cpu(), minlength=num_experts).tolist()
        cursor = 0
        e_base = h * num_experts
        for local_e, m_e in enumerate(counts):
            if m_e == 0:
                continue
            stop = cursor + m_e
            tok_idx = sorted_s[cursor:stop]
            tok_prob = sorted_p[cursor:stop]
            cursor = stop

            fe = e_base + local_e
            x_deq = x_h_deq.index_select(0, tok_idx)
            wg_deq = dequantize_mxfp4_to_f32(wg_q[fe], wg_s[fe])
            wu_deq = dequantize_mxfp4_to_f32(wu_q[fe], wu_s[fe])
            wd_deq = dequantize_mxfp4_to_f32(wd_q[fe], wd_s[fe])

            if swiglu_dtype == "f16":
                gate_f16 = (x_deq @ wg_deq.t()).clamp(-65504.0, 65504.0).to(torch.float16)
                up_f16 = (x_deq @ wu_deq.t()).clamp(-65504.0, 65504.0).to(torch.float16)
                h_deq = _swiglu7_f16_to_mxfp4_deq(gate_f16, up_f16)
            else:
                gate_bf16 = (x_deq @ wg_deq.t()).to(torch.bfloat16)
                up_bf16 = (x_deq @ wu_deq.t()).to(torch.bfloat16)
                h_deq = _swiglu7_f32_to_mxfp4_deq(gate_bf16, up_bf16)
            y_e = (h_deq @ wd_deq.t()).to(torch.bfloat16)
            out_f32[:, h, :].index_add_(0, tok_idx, y_e.to(torch.float32) * tok_prob.unsqueeze(-1))

    out_bf16 = out_f32.to(torch.bfloat16)
    return out_bf16.squeeze(1) if squeeze_output else out_bf16


def torch_dense_moe_ffn_w8a8_ref(
    x_shared: torch.Tensor,
    w_shared_fc1: torch.Tensor,
    w_shared_fc1_scale: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    w_shared_fc2_scale: torch.Tensor,
    shared_group_sizes: Sequence[int] | None = None,
    *,
    row_chunk: int = 4096,
) -> torch.Tensor:
    """Hardware-faithful W8A8 reference for unified shared + optional group experts (OCP MXFP8)."""
    if not is_valid_int(row_chunk) or row_chunk <= 0:
        raise ParametersInvalid(f"row_chunk must be a positive int, got {row_chunk!r}")
    if (
        w_shared_fc1.ndim != 3
        or w_shared_fc1_scale.ndim != 3
        or w_shared_fc2.ndim != 3
        or w_shared_fc2_scale.ndim != 3
        or len(
            {
                w_shared_fc1.shape[0],
                w_shared_fc1_scale.shape[0],
                w_shared_fc2.shape[0],
                w_shared_fc2_scale.shape[0],
            }
        )
        != 1
    ):
        raise ParametersInvalid(
            "w_shared_fc1/scale and w_shared_fc2/scale must be 3D tensors with matching expert count N"
        )
    m_sh = int(x_shared.shape[0])
    d_hidden_sh = int(x_shared.shape[-1])
    d_inter_sh = int(w_shared_fc2.shape[-1])
    n_shared = int(w_shared_fc1.shape[0])
    group_sizes_3 = parse_shared_group_sizes(m_sh, shared_group_sizes, n_shared)
    if m_sh == 0:
        return torch.empty((0, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)

    w_sh1 = dequantize_mxfp8_to_f32(w_shared_fc1[0], w_shared_fc1_scale[0])
    w_sh2 = dequantize_mxfp8_to_f32(w_shared_fc2[0], w_shared_fc2_scale[0])
    w_sh1_g_t = w_sh1[:d_inter_sh].t().contiguous()
    w_sh1_u_t = w_sh1[d_inter_sh:].t().contiguous()
    w_sh2_t = w_sh2.t().contiguous()

    out_bf16 = torch.empty((m_sh, d_hidden_sh), dtype=torch.bfloat16, device=x_shared.device)
    if n_shared > 1:
        n_groups = n_shared - 1
        cursor = 0
        for mod_id in range(n_groups):
            sz = group_sizes_3[mod_id]
            if sz == 0:
                continue
            wm1 = dequantize_mxfp8_to_f32(w_shared_fc1[1 + mod_id], w_shared_fc1_scale[1 + mod_id])
            wm2 = dequantize_mxfp8_to_f32(w_shared_fc2[1 + mod_id], w_shared_fc2_scale[1 + mod_id])
            wm1_g_t = wm1[:d_inter_sh].t().contiguous()
            wm1_u_t = wm1[d_inter_sh:].t().contiguous()
            wm2_t = wm2.t().contiguous()
            for c0 in range(0, sz, row_chunk):
                c1 = min(c0 + row_chunk, sz)
                _, _, x_deq = quantize_mxfp8_act_ocp(x_shared[cursor + c0 : cursor + c1].to(torch.bfloat16))
                sh_h = _swiglu7_f32_to_mxfp8_deq(
                    (x_deq @ w_sh1_g_t).to(torch.bfloat16),
                    (x_deq @ w_sh1_u_t).to(torch.bfloat16),
                )
                mod_h = _swiglu7_f32_to_mxfp8_deq(
                    (x_deq @ wm1_g_t).to(torch.bfloat16),
                    (x_deq @ wm1_u_t).to(torch.bfloat16),
                )
                out_bf16[cursor + c0 : cursor + c1] = ((sh_h @ w_sh2_t) + (mod_h @ wm2_t)).to(torch.bfloat16)
            cursor += sz
    else:
        for c0 in range(0, m_sh, row_chunk):
            c1 = min(c0 + row_chunk, m_sh)
            _, _, x_deq = quantize_mxfp8_act_ocp(x_shared[c0:c1].to(torch.bfloat16))
            sh_h = _swiglu7_f32_to_mxfp8_deq(
                (x_deq @ w_sh1_g_t).to(torch.bfloat16),
                (x_deq @ w_sh1_u_t).to(torch.bfloat16),
            )
            out_bf16[c0:c1] = (sh_h @ w_sh2_t).to(torch.bfloat16)

    return out_bf16


DEFAULT_ROUTE_SCALE: float = 4.9
DEFAULT_NORM_EPS: float = 1e-12
MAX_ROUTER_TOP_K: int = 64


def split_gate_dual_bf16(
    gate: torch.Tensor,
    *,
    use_dual_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split an FP32 router weight ``[H*E, D]`` or ``[H, E, D]`` into ``(gate_hi, gate_lo)``."""
    gate_f32 = gate.to(torch.float32)
    gate_hi = gate_f32.to(torch.bfloat16).contiguous()
    gate_lo = (gate_f32 - gate_hi.to(torch.float32)).to(torch.bfloat16).contiguous() if use_dual_bf16 else None
    return gate_hi, gate_lo


def _resolve_router_gate(
    gate: torch.Tensor, heads: int, d_head: int, num_experts: int | None
) -> tuple[torch.Tensor, int]:
    if gate.dim() == 3:
        if gate.shape[0] != heads or gate.shape[2] != d_head:
            raise ValueError(f"3D gate must be [{heads}, E, {d_head}], got {tuple(gate.shape)}")
        resolved_e = int(gate.shape[1])
        if num_experts is not None and resolved_e != int(num_experts):
            raise ValueError(f"gate E={resolved_e} != num_experts={num_experts}")
        return gate, resolved_e
    if gate.dim() == 2:
        if gate.shape[1] != d_head or gate.shape[0] % heads != 0:
            raise ValueError(f"2D gate must be [H*E, {d_head}] with H={heads}, got {tuple(gate.shape)}")
        resolved_e = int(gate.shape[0] // heads)
        if num_experts is not None and resolved_e != int(num_experts):
            raise ValueError(f"inferred E={resolved_e} != num_experts={num_experts}")
        return gate.reshape(heads, resolved_e, d_head), resolved_e
    raise ValueError(f"gate must be 2D or 3D, got shape={tuple(gate.shape)}")


def _router_post_logits_ref(
    logits: torch.Tensor,
    expert_bias: torch.Tensor | None,
    *,
    heads: int,
    num_experts: int,
    top_k: int,
    route_norm: bool,
    route_scale: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not (1 <= int(top_k) <= min(num_experts, MAX_ROUTER_TOP_K)):
        raise ValueError(f"top_k must satisfy 1 <= top_k <= min(E={num_experts}, {MAX_ROUTER_TOP_K}), got {top_k}")
    scores = torch.sigmoid(logits)
    if expert_bias is not None:
        if expert_bias.dim() == 2:
            if tuple(expert_bias.shape) != (heads, num_experts):
                raise ValueError(f"2D expert_bias must be [{heads}, {num_experts}], got {tuple(expert_bias.shape)}")
            bias_3d = expert_bias.to(torch.float32).unsqueeze(1)
        elif expert_bias.dim() == 1:
            if expert_bias.shape[0] != heads * num_experts:
                raise ValueError(f"1D expert_bias must have length {heads * num_experts}, got {expert_bias.shape[0]}")
            bias_3d = expert_bias.to(torch.float32).reshape(heads, 1, num_experts)
        else:
            raise ValueError(f"expert_bias must be 1D or 2D, got shape={tuple(expert_bias.shape)}")
        selection = scores + bias_3d
    else:
        selection = scores

    # Stable descending sort guarantees strict smallest-expert-id tie-breaking.
    sorted_indices = torch.argsort(selection, dim=-1, descending=True, stable=True)
    topk_indices = sorted_indices[..., :top_k].contiguous()
    topk_probs = scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = torch.nn.functional.normalize(topk_probs, p=1, dim=-1, eps=float(norm_eps))
    topk_probs = (topk_probs * float(route_scale)).to(torch.float32).contiguous()
    return topk_probs, topk_indices.to(torch.int32).contiguous()


def torch_moe_gating_top_k_ref(
    x_heads: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor | None = None,
    *,
    num_experts: int | None = None,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference for ``moe_gating_top_k`` (strict smallest-id tie-breaking)."""
    if x_heads.dim() != 3:
        raise ValueError(f"x_heads must be 3D [S, H, D], got shape={tuple(x_heads.shape)}")
    _, heads, d_head = x_heads.shape
    gate_3d, resolved_e = _resolve_router_gate(gate, heads, d_head, num_experts)
    x_f32 = x_heads.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
    logits = torch.einsum("hsd,hed->hse", x_f32, gate_3d.to(torch.float32))
    return _router_post_logits_ref(
        logits,
        expert_bias,
        heads=heads,
        num_experts=resolved_e,
        top_k=top_k,
        route_norm=route_norm,
        route_scale=route_scale,
        norm_eps=norm_eps,
    )


def torch_moe_gating_top_k_dual_bf16_ref(
    x_heads: torch.Tensor,
    gate_hi: torch.Tensor,
    gate_lo: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
    *,
    num_experts: int | None = None,
    top_k: int = 6,
    route_norm: bool = True,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hardware-faithful Dual-BF16 / Single-BF16 reference with FP32 L0C accumulation."""
    if x_heads.dim() != 3:
        raise ValueError(f"x_heads must be 3D [S, H, D], got shape={tuple(x_heads.shape)}")
    _, heads, d_head = x_heads.shape
    hi_3d, resolved_e = _resolve_router_gate(gate_hi, heads, d_head, num_experts)
    x_bf16_f32 = x_heads.transpose(0, 1).to(torch.bfloat16).to(torch.float32).contiguous()
    logits = torch.einsum("hsd,hed->hse", x_bf16_f32, hi_3d.to(torch.bfloat16).to(torch.float32))
    if gate_lo is not None:
        lo_3d, _ = _resolve_router_gate(gate_lo, heads, d_head, resolved_e)
        logits = logits + torch.einsum("hsd,hed->hse", x_bf16_f32, lo_3d.to(torch.bfloat16).to(torch.float32))
    return _router_post_logits_ref(
        logits,
        expert_bias,
        heads=heads,
        num_experts=resolved_e,
        top_k=top_k,
        route_norm=route_norm,
        route_scale=route_scale,
        norm_eps=norm_eps,
    )

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# SPDX-License-Identifier: Apache-2.0
# Adapted from the GLM-Image-2 decoder kernels in vllm-omni-hygen (PR #26).
# Upstream adapted glm_image2_npu_triton.py at f147fe83322a70b747d17c8a9c8fa5351a3e4975.
# MindIE-SD changes include device and shape validation, masked tails, and safe cache writes.
"""Single-token GLM-Image-2 router, MoE, and MLA operations for Ascend 950.

Inputs may use BF16, FP16, or FP32; the rotary and reduction arithmetic uses FP32.
One program handles one vector tile, with up to 8192 channels, 512 routing experts,
16 selected experts, 256 attention heads and 16384 positions per softmax row.
"""

from __future__ import annotations

import math

import torch

from ..utils.get_platform import is_a5_device
from .triton_utils import _HAS_TRITON, _TRITON_ON_ASCEND

_FLOAT = (torch.bfloat16, torch.float16, torch.float32)
# A program reduces one hidden/sequence tile or statically unrolls all selected experts.
_MAX_WIDTH = 8192
_MAX_EXPERTS = 512
_MAX_TOP_K = 16
_MAX_HEADS = 256
_MAX_BUCKET = 16384


def is_npu_triton_ar_available() -> bool:
    """Return whether MindIE-SD detected Triton-Ascend and an A5 device."""
    return _TRITON_ON_ASCEND and is_a5_device()


def _check_tensors(first, *others):
    if not all(isinstance(t, torch.Tensor) for t in (first, *others)):
        raise TypeError("All tensor arguments must be torch.Tensor instances.")
    if first.device.type != "npu" or any(t.device != first.device for t in others):
        raise ValueError("All tensors must be on the same NPU.")
    if not is_npu_triton_ar_available():
        raise RuntimeError("GLM AR decode requires Triton-Ascend on an Ascend 950 device.")
    if any(t.layout != torch.strided for t in (first, *others)):
        raise ValueError("GLM AR decode requires strided (dense) tensors.")


def _float_tensors(*tensors):
    if any(t.dtype not in _FLOAT for t in tensors):
        raise ValueError("Floating tensors must have bfloat16, float16, or float32 dtype.")


def _dimension(name, value, limit):
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= limit:
        raise ValueError(f"{name} must be an integer in [1, {limit}], got {value!r}.")


def _one_row(tensor, width):
    return tensor.ndim >= 1 and tensor.shape[-1] == width and tensor.numel() == width


def _check_scalar(name, value, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}scalar.")


def _check_rope(cos, sin, width):
    _dimension("qk_rope_head_dim", width, _MAX_WIDTH)
    if width % 2 or not _one_row(cos, width) or sin.shape != cos.shape:
        raise ValueError("RoPE requires matching single-row cos and sin with an even width.")


if _HAS_TRITON:
    from .triton_utils import tl, triton

    @triton.jit
    def _router_m1_gemv_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        hidden_size: tl.constexpr,
        num_experts: tl.constexpr,
        block_e: tl.constexpr,
        block_h: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e_offs = pid * block_e + tl.arange(0, block_e)
        e_mask = e_offs < num_experts
        h_offs = tl.arange(0, block_h)
        h_mask = h_offs < hidden_size
        x = tl.load(x_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        w = tl.load(
            w_ptr + e_offs[:, None] * hidden_size + h_offs[None, :],
            mask=e_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(w * x[None, :], axis=1)
        tl.store(out_ptr + e_offs, acc, mask=e_mask)

    @triton.jit
    def _moe_m1_route_kernel(
        logits_ptr,
        bias_ptr,
        x_ptr,
        exp_x_ptr,
        group_list_ptr,
        sorted_w_ptr,
        scaling_factor,
        renorm_eps,
        hidden_size: tl.constexpr,
        num_experts: tl.constexpr,
        top_k: tl.constexpr,
        block_e: tl.constexpr,
        block_h: tl.constexpr,
    ):
        e_offs = tl.arange(0, block_e)
        e_mask = e_offs < num_experts
        neg_inf = -float("inf")
        logits = tl.load(logits_ptr + e_offs, mask=e_mask, other=neg_inf).to(tl.float32)
        bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
        scores = tl.where(e_mask, tl.sigmoid(logits), 0.0)
        choice = scores + bias
        # A NaN never wins a comparison. Use an ordered comparison supported by Triton-Ascend.
        choice = tl.where(choice == choice, choice, neg_inf)  # pylint: disable=comparison-with-itself
        if top_k == 1:
            best = tl.max(tl.where(e_mask, choice, neg_inf), axis=0)
            winner = tl.min(tl.where(e_mask & (choice == best), e_offs, num_experts), axis=0)
            score = tl.sigmoid(tl.load(logits_ptr + winner).to(tl.float32))
            tl.store(sorted_w_ptr, score / (score + renorm_eps) * scaling_factor)
            # Keep the expert ID comparison in the value path, independently of the store mask.
            count = (e_offs.to(tl.float32) == winner.to(tl.float32)).to(tl.int64)
            tl.store(group_list_ptr + e_offs, count, mask=e_mask)
        else:
            eligible = e_mask

            sel_mask = tl.zeros((block_e,), dtype=tl.int32)
            for _ in tl.static_range(top_k):
                best = tl.max(tl.where(eligible, choice, neg_inf), axis=0)
                idx = tl.min(tl.where(eligible & (choice == best), e_offs, num_experts), axis=0)
                one_hot = e_offs == idx
                sel_mask = tl.where(one_hot, 1, sel_mask)
                eligible = eligible & (e_offs != idx)

            tl.store(group_list_ptr + e_offs, sel_mask.to(tl.int64), mask=e_mask)

            # Selected experts in ascending expert-ID order match GroupedMatmul output order.
            sel_scores = tl.where(sel_mask == 1, scores, 0.0)
            denom = tl.sum(sel_scores, axis=0) + renorm_eps
            norm_w = (sel_scores / denom) * scaling_factor
            pos = tl.cumsum(sel_mask, axis=0) - 1
            tl.store(sorted_w_ptr + pos, norm_w, mask=(sel_mask == 1))

        h_offs = tl.arange(0, block_h)
        h_mask = h_offs < hidden_size
        xv = tl.load(x_ptr + h_offs, mask=h_mask)
        for k in tl.static_range(top_k):
            tl.store(exp_x_ptr + k * hidden_size + h_offs, xv, mask=h_mask)

    @triton.jit
    def _moe_m1_finalize_kernel(
        eout_ptr,
        w_ptr,
        shared_ptr,
        out_ptr,
        hidden_size: tl.constexpr,
        top_k: tl.constexpr,
        block_h: tl.constexpr,
    ):
        h_offs = tl.arange(0, block_h)
        h_mask = h_offs < hidden_size
        acc = tl.load(shared_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        for k in tl.static_range(top_k):
            wk = tl.load(w_ptr + k).to(tl.float32)
            ek = tl.load(eout_ptr + k * hidden_size + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            acc = acc + wk * ek
        tl.store(out_ptr + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)

    @triton.jit
    def _masked_softmax_kernel(
        scores_ptr,
        mask_ptr,
        probs_ptr,
        seq_len: tl.constexpr,
        block_l: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, block_l)
        in_bounds = offs < seq_len
        neg_inf = -float("inf")
        s = tl.load(scores_ptr + pid * seq_len + offs, mask=in_bounds, other=0.0).to(tl.float32)
        m = tl.load(mask_ptr + offs, mask=in_bounds, other=neg_inf).to(tl.float32)
        x = tl.where(in_bounds, s + m, neg_inf)
        x_max = tl.max(x, axis=0)
        ex = tl.where(in_bounds, tl.exp(x - x_max), 0.0)
        p = ex / tl.sum(ex, axis=0)
        tl.store(
            probs_ptr + pid * seq_len + offs,
            p.to(probs_ptr.dtype.element_ty),
            mask=in_bounds,
        )

    @triton.jit
    def _mla_m1_qkv_norm_krope_scatter_kernel(
        qkv_ptr,
        wq_ptr,
        wk_ptr,
        cos_ptr,
        sin_ptr,
        slot_idx_ptr,
        q_out_ptr,
        ckv_cache_ptr,
        q_eps,
        kv_eps,
        q_rank: tl.constexpr,
        kv_rank: tl.constexpr,
        rope_dim: tl.constexpr,
        cache_rows: tl.constexpr,
        block_rope: tl.constexpr,
        block: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid == 0:
            offs = tl.arange(0, block)
            mask = offs < q_rank
            x = tl.load(qkv_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(wq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) / q_rank + q_eps)
            tl.store(
                q_out_ptr + offs,
                (x * inv * w).to(q_out_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            slot = tl.load(slot_idx_ptr).to(tl.int64)
            valid_slot = (slot >= 0) & (slot < cache_rows)
            if valid_slot:
                cache_row = ckv_cache_ptr + slot * (kv_rank + rope_dim)
                offs = tl.arange(0, block)
                mask_kv = offs < kv_rank
                x_kv = tl.load(qkv_ptr + q_rank + offs, mask=mask_kv, other=0.0).to(tl.float32)
                w_kv = tl.load(wk_ptr + offs, mask=mask_kv, other=0.0).to(tl.float32)
                inv_kv = tl.rsqrt(tl.sum(x_kv * x_kv, axis=0) / kv_rank + kv_eps)
                tl.store(
                    cache_row + offs,
                    (x_kv * inv_kv * w_kv).to(ckv_cache_ptr.dtype.element_ty),
                    mask=mask_kv,
                )
                # Interleave RoPE via xor-1 pair index (avoids strided 2*p deinterleave).
                r = tl.arange(0, block_rope)
                r_mask = r < rope_dim
                k_base = qkv_ptr + (q_rank + kv_rank)
                xk = tl.load(k_base + r, mask=r_mask, other=0.0).to(tl.float32)
                xk_pair = tl.load(k_base + (r ^ 1), mask=r_mask, other=0.0).to(tl.float32)
                c = tl.load(cos_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
                s = tl.load(sin_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
                sign = tl.where((r & 1) == 0, -1.0, 1.0)
                yk = xk * c + sign * xk_pair * s
                tl.store(
                    cache_row + kv_rank + r,
                    yk.to(ckv_cache_ptr.dtype.element_ty),
                    mask=r_mask,
                )

    @triton.jit
    def _mla_m1_extract_qnope_kernel(
        q_proj_ptr,
        q_nope_ptr,
        qk_dim: tl.constexpr,
        nope_dim: tl.constexpr,
        block: tl.constexpr,
    ):
        h = tl.program_id(0)
        offs = tl.arange(0, block)
        mask = offs < nope_dim
        x = tl.load(q_proj_ptr + h * qk_dim + offs, mask=mask)
        tl.store(q_nope_ptr + h * nope_dim + offs, x, mask=mask)

    @triton.jit
    def _mla_m1_pack_qfull_rope_kernel(
        q_abs_ptr,
        q_proj_ptr,
        cos_ptr,
        sin_ptr,
        q_full_ptr,
        latent_rank: tl.constexpr,
        qk_dim: tl.constexpr,
        nope_dim: tl.constexpr,
        rope_dim: tl.constexpr,
        block_r: tl.constexpr,
        block_rope: tl.constexpr,
    ):
        h = tl.program_id(0)
        r_offs = tl.arange(0, block_r)
        r_mask = r_offs < latent_rank
        qa = tl.load(q_abs_ptr + h * latent_rank + r_offs, mask=r_mask)
        tl.store(q_full_ptr + h * (latent_rank + rope_dim) + r_offs, qa, mask=r_mask)

        r = tl.arange(0, block_rope)
        r_mask = r < rope_dim
        base = q_proj_ptr + h * qk_dim + nope_dim
        xq = tl.load(base + r, mask=r_mask, other=0.0).to(tl.float32)
        xq_pair = tl.load(base + (r ^ 1), mask=r_mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
        sign = tl.where((r & 1) == 0, -1.0, 1.0)
        yq = xq * c + sign * xq_pair * s
        tl.store(
            q_full_ptr + h * (latent_rank + rope_dim) + latent_rank + r,
            yq.to(q_full_ptr.dtype.element_ty),
            mask=r_mask,
        )


else:
    # The public entry points check availability before launching these optional kernels.
    _router_m1_gemv_kernel = _moe_m1_route_kernel = _moe_m1_finalize_kernel = None
    _masked_softmax_kernel = _mla_m1_qkv_norm_krope_scatter_kernel = None
    _mla_m1_extract_qnope_kernel = _mla_m1_pack_qfull_rope_kernel = None


def npu_triton_router_m1_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute FP32 router logits ``[1, E]`` from ``x [1, H]`` and ``weight [E, H]``."""
    _check_tensors(x, weight)
    _float_tensors(x, weight)
    if weight.ndim != 2 or x.shape != (1, weight.shape[1]):
        raise ValueError("Expected x [1, H] and weight [E, H].")
    e_dim, h_dim = weight.shape
    _dimension("experts", e_dim, _MAX_EXPERTS)
    _dimension("hidden size", h_dim, _MAX_WIDTH)
    out = torch.empty((1, e_dim), dtype=torch.float32, device=x.device)
    block_e = 4 if e_dim >= 16 else 1
    block_h = triton.next_power_of_2(h_dim)
    grid = ((e_dim + block_e - 1) // block_e,)
    with torch.npu.device(x.device):
        _router_m1_gemv_kernel[grid](
            x.contiguous(),
            weight.contiguous(),
            out,
            hidden_size=h_dim,
            num_experts=e_dim,
            block_e=block_e,
            block_h=block_h,
        )
    return out


def npu_triton_moe_m1_route(
    router_logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    *,
    top_k: int,
    scaling_factor: float,
    renorm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused M=1 Sigmoid+Bias+TopK + group_list + expanded_x copy.

    Returns ``(expanded_x [K, H], group_list [E] int64, sorted_weights [K] fp32)``.
    """
    _check_tensors(x, router_logits, bias)
    _float_tensors(x, router_logits, bias)
    if router_logits.ndim != 2 or router_logits.shape[:1] != (1,) or bias.shape != router_logits.shape[1:]:
        raise ValueError("Expected router_logits [1, E] and bias [E].")
    if x.ndim != 2 or x.shape[0] != 1:
        raise ValueError("Expected x [1, H].")
    e_dim = router_logits.shape[-1]
    _dimension("experts", e_dim, _MAX_EXPERTS)
    _dimension("hidden size", x.shape[1], _MAX_WIDTH)
    _dimension("top_k", top_k, min(e_dim, _MAX_TOP_K))
    _check_scalar("scaling_factor", scaling_factor)
    _check_scalar("renorm_eps", renorm_eps, positive=True)
    h_dim = x.shape[-1]
    expanded_x = torch.empty((top_k, h_dim), dtype=x.dtype, device=x.device)
    group_list = torch.empty((e_dim,), dtype=torch.int64, device=x.device)
    sorted_weights = torch.empty((top_k,), dtype=torch.float32, device=x.device)
    with torch.npu.device(x.device):
        _moe_m1_route_kernel[(1,)](
            router_logits.contiguous(),
            bias.contiguous(),
            x.contiguous(),
            expanded_x,
            group_list,
            sorted_weights,
            float(scaling_factor),
            float(renorm_eps),
            hidden_size=h_dim,
            num_experts=e_dim,
            top_k=top_k,
            block_e=triton.next_power_of_2(e_dim),
            block_h=triton.next_power_of_2(h_dim),
        )
    return expanded_x, group_list, sorted_weights


def npu_triton_moe_m1_finalize(
    expert_out: torch.Tensor,
    sorted_weights: torch.Tensor,
    shared_out: torch.Tensor,
) -> torch.Tensor:
    """Fused M=1 FP32 weighted sum of expert outputs + shared expert residual."""
    _check_tensors(expert_out, sorted_weights, shared_out)
    _float_tensors(expert_out, sorted_weights, shared_out)
    if expert_out.ndim != 2:
        raise ValueError("Expected expert_out [K, H].")
    top_k, h_dim = expert_out.shape
    _dimension("top_k", top_k, _MAX_TOP_K)
    _dimension("hidden size", h_dim, _MAX_WIDTH)
    if sorted_weights.shape != (top_k,) or shared_out.shape != (1, h_dim):
        raise ValueError("Expected sorted_weights [K] and shared_out [1, H].")
    out = torch.empty((1, h_dim), dtype=expert_out.dtype, device=expert_out.device)
    with torch.npu.device(expert_out.device):
        _moe_m1_finalize_kernel[(1,)](
            expert_out.contiguous(),
            sorted_weights.contiguous(),
            shared_out.contiguous(),
            out,
            hidden_size=h_dim,
            top_k=top_k,
            block_h=triton.next_power_of_2(h_dim),
        )
    return out


def npu_triton_masked_softmax(
    scores: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Fused ``softmax(scores + attn_mask, dim=-1)`` in FP32 for ``[H, L]``."""
    _check_tensors(scores, attn_mask)
    _float_tensors(scores, attn_mask)
    if scores.ndim != 2 or not _one_row(attn_mask, scores.shape[-1]):
        raise ValueError("Expected scores [H, L] and one additive mask of width L.")
    num_heads, seq_len = scores.shape
    _dimension("heads", num_heads, _MAX_HEADS)
    _dimension("sequence bucket", seq_len, _MAX_BUCKET)
    probs = torch.empty_like(scores, memory_format=torch.contiguous_format)
    with torch.npu.device(scores.device):
        _masked_softmax_kernel[(num_heads,)](
            scores.contiguous(),
            attn_mask.contiguous(),
            probs,
            seq_len=seq_len,
            block_l=triton.next_power_of_2(seq_len),
        )
    return probs


def npu_triton_mla_m1_qkv_norm_krope_scatter(
    qkv_a: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_step: torch.Tensor,
    sin_step: torch.Tensor,
    slot_idx: torch.Tensor,
    ckv_cache_layer: torch.Tensor,
    *,
    q_lora_rank: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    q_eps: float,
    kv_eps: float,
) -> torch.Tensor:
    """Fused M=1 ``q_a_norm`` + ``kv_a_norm`` + interleave ``k_rot`` RoPE + cache write.

    Writes normalized ``kv_nope`` and rotated ``k_rot`` directly into
    ``ckv_cache_layer[slot_idx]`` and returns ``q_a_normed`` of shape ``[1, 1, q_lora_rank]``.
    A slot outside [0, capacity) leaves the cache unchanged and still returns the normalized query.
    """
    _check_tensors(qkv_a, wq, wk, cos_step, sin_step, slot_idx, ckv_cache_layer)
    _float_tensors(qkv_a, wq, wk, cos_step, sin_step, ckv_cache_layer)
    _dimension("q_lora_rank", q_lora_rank, _MAX_WIDTH)
    _dimension("kv_lora_rank", kv_lora_rank, _MAX_WIDTH)
    _check_rope(cos_step, sin_step, qk_rope_head_dim)
    _check_scalar("q_eps", q_eps, positive=True)
    _check_scalar("kv_eps", kv_eps, positive=True)
    cache_width = kv_lora_rank + qk_rope_head_dim
    if not _one_row(qkv_a, q_lora_rank + cache_width) or wq.shape != (q_lora_rank,) or wk.shape != (kv_lora_rank,):
        raise ValueError("Packed QKV or RMSNorm weight shapes are inconsistent with the ranks.")
    if slot_idx.numel() != 1 or slot_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("slot_idx must contain one int32 or int64 index.")
    if (
        ckv_cache_layer.ndim != 2
        or ckv_cache_layer.shape[0] == 0
        or ckv_cache_layer.shape[1] != cache_width
        or not ckv_cache_layer.is_contiguous()
        or ckv_cache_layer.dtype != qkv_a.dtype
    ):
        raise ValueError("Cache must be contiguous [capacity, kv_lora_rank + rope_dim] with the QKV dtype.")
    q_out = torch.empty((1, 1, q_lora_rank), dtype=qkv_a.dtype, device=qkv_a.device)
    block = triton.next_power_of_2(max(q_lora_rank, kv_lora_rank))
    with torch.npu.device(qkv_a.device):
        _mla_m1_qkv_norm_krope_scatter_kernel[(2,)](
            qkv_a.contiguous(),
            wq.contiguous(),
            wk.contiguous(),
            cos_step.contiguous(),
            sin_step.contiguous(),
            slot_idx,
            q_out,
            ckv_cache_layer,
            float(q_eps),
            float(kv_eps),
            q_rank=q_lora_rank,
            kv_rank=kv_lora_rank,
            rope_dim=qk_rope_head_dim,
            block=block,
            cache_rows=ckv_cache_layer.shape[0],
            block_rope=triton.next_power_of_2(qk_rope_head_dim),
        )
    return q_out


def npu_triton_mla_m1_extract_qnope(
    q_proj_out: torch.Tensor,
    *,
    num_heads: int,
    qk_head_dim: int,
    qk_nope_head_dim: int,
) -> torch.Tensor:
    """Extract contiguous ``q_nope [1, H, D_nope]`` from ``q_proj_out [1, 1, H * D_qk]``."""
    _check_tensors(q_proj_out)
    _float_tensors(q_proj_out)
    _dimension("heads", num_heads, _MAX_HEADS)
    _dimension("qk_head_dim", qk_head_dim, _MAX_WIDTH)
    _dimension("qk_nope_head_dim", qk_nope_head_dim, qk_head_dim)
    if not _one_row(q_proj_out, num_heads * qk_head_dim):
        raise ValueError("Expected one packed row with num_heads * qk_head_dim elements.")
    q_nope = torch.empty(
        (1, num_heads, qk_nope_head_dim),
        dtype=q_proj_out.dtype,
        device=q_proj_out.device,
    )
    with torch.npu.device(q_proj_out.device):
        _mla_m1_extract_qnope_kernel[(num_heads,)](
            q_proj_out.contiguous(),
            q_nope,
            qk_dim=qk_head_dim,
            nope_dim=qk_nope_head_dim,
            block=triton.next_power_of_2(qk_nope_head_dim),
        )
    return q_nope


def npu_triton_mla_m1_pack_qfull_rope(
    q_abs: torch.Tensor,
    q_proj_out: torch.Tensor,
    cos_step: torch.Tensor,
    sin_step: torch.Tensor,
    *,
    num_heads: int,
    kv_lora_rank: int,
    qk_head_dim: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
) -> torch.Tensor:
    """Pack absorbed queries and the interleave-rotated suffix into ``[H, R + D_rope]``."""
    _check_tensors(q_abs, q_proj_out, cos_step, sin_step)
    _float_tensors(q_abs, q_proj_out, cos_step, sin_step)
    _dimension("heads", num_heads, _MAX_HEADS)
    _dimension("kv_lora_rank", kv_lora_rank, _MAX_WIDTH)
    _dimension("qk_head_dim", qk_head_dim, _MAX_WIDTH)
    _dimension("qk_nope_head_dim", qk_nope_head_dim, _MAX_WIDTH)
    _check_rope(cos_step, sin_step, qk_rope_head_dim)
    if qk_head_dim != qk_nope_head_dim + qk_rope_head_dim:
        raise ValueError("qk_head_dim must equal the sum of its non-rotary and rotary widths.")
    if q_abs.shape != (num_heads, kv_lora_rank) or not _one_row(q_proj_out, num_heads * qk_head_dim):
        raise ValueError("Expected q_abs [heads, kv_lora_rank] and one packed query row.")
    q_full = torch.empty(
        (num_heads, kv_lora_rank + qk_rope_head_dim),
        dtype=q_abs.dtype,
        device=q_abs.device,
    )
    with torch.npu.device(q_abs.device):
        _mla_m1_pack_qfull_rope_kernel[(num_heads,)](
            q_abs.contiguous(),
            q_proj_out.contiguous(),
            cos_step.contiguous(),
            sin_step.contiguous(),
            q_full,
            latent_rank=kv_lora_rank,
            qk_dim=qk_head_dim,
            nope_dim=qk_nope_head_dim,
            rope_dim=qk_rope_head_dim,
            block_r=triton.next_power_of_2(kv_lora_rank),
            block_rope=triton.next_power_of_2(qk_rope_head_dim),
        )
    return q_full

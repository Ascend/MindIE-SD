# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fixed inputs and composed PyTorch counterparts of the seven M=1 kernels."""

import torch
from torch.nn import functional


def router(x, weight):
    return functional.linear(x.float(), weight)


def route(logits, bias, x, *, top_k, scaling_factor, renorm_eps=1e-20):
    scores = logits.float().reshape(-1).sigmoid()
    choices = scores + bias
    # Stable descending sort picks the smaller expert ID at ties.
    selected = torch.argsort(choices, descending=True, stable=True)[:top_k].sort().values
    weights = scores.index_select(0, selected)
    weights = weights / (weights.sum() + renorm_eps) * scaling_factor
    counts = torch.zeros_like(scores, dtype=torch.int64)
    counts.scatter_(0, selected, 1)
    return x.repeat(top_k, 1), counts, weights


def finalize(expert_out, sorted_weights, shared_out):
    combined = (expert_out.float() * sorted_weights[:, None]).sum(dim=0)
    return (combined + shared_out.float()).to(expert_out.dtype)


def softmax(scores, attn_mask):
    return torch.softmax(scores.float() + attn_mask.float(), dim=-1).to(scores.dtype)


def rotate(x, cos, sin):
    x = x.float()
    adjacent = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return x * cos.float() + adjacent * sin.float()


def rms(x, weight, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()


def scatter(
    qkv,
    wq,
    wk,
    cos,
    sin,
    slot,
    cache,
    *,
    q_lora_rank,
    kv_lora_rank,
    qk_rope_head_dim,
    q_eps,
    kv_eps,
):
    q, kv, k = qkv.reshape(1, -1).split((q_lora_rank, kv_lora_rank, qk_rope_head_dim), dim=-1)
    cache_value = torch.cat((rms(kv, wk, kv_eps), rotate(k, cos, sin)), dim=-1)
    cache.index_copy_(0, slot.long(), cache_value.to(cache.dtype))
    return rms(q, wq, q_eps).to(qkv.dtype).reshape(1, 1, q_lora_rank)


def extract(q_proj, *, num_heads, qk_head_dim, qk_nope_head_dim):
    q = q_proj.reshape(1, num_heads, qk_head_dim)
    return q[..., :qk_nope_head_dim].contiguous()


def pack(
    q_abs,
    q_proj,
    cos,
    sin,
    *,
    num_heads,
    kv_lora_rank,
    qk_head_dim,
    qk_nope_head_dim,
    qk_rope_head_dim,
):
    q = q_proj.reshape(num_heads, qk_head_dim)
    q_rot = q.narrow(-1, qk_nope_head_dim, qk_rope_head_dim)
    return torch.cat((q_abs.reshape(num_heads, kv_lora_rank), rotate(q_rot, cos, sin).to(q.dtype)), dim=-1)


CASES = {
    "npu_triton_router_m1_gemv": router,
    "npu_triton_moe_m1_route": route,
    "npu_triton_moe_m1_finalize": finalize,
    "npu_triton_masked_softmax": softmax,
    "npu_triton_mla_m1_qkv_norm_krope_scatter": scatter,
    "npu_triton_mla_m1_extract_qnope": extract,
    "npu_triton_mla_m1_pack_qfull_rope": pack,
}


def reference(name, args, kwargs):
    if CASES[name] is router:
        # The CPU oracle uses a high-precision dot product to avoid measuring the
        # error of a second FP32 accumulation order against the device reduction.
        x, weight = args
        return functional.linear(x.double(), weight.double()).float()
    return CASES[name](*args, **kwargs)


def to_device(args):
    return tuple(t.npu() for t in args)


def make_case(name, shape, dtype, seed=26):
    """Create CPU inputs so golden values and both device paths share the same data."""
    if shape == "model":
        hidden, experts, k = 2048, 64, 4
        heads, q_rank, kv_rank, nope, rope, seq = 20, 768, 512, 192, 64, 1024
    elif shape == "tail":
        hidden, experts, k = 257, 17, 3
        heads, q_rank, kv_rank, nope, rope, seq = 3, 73, 41, 25, 12, 129
    else:
        raise ValueError(f"Unknown geometry: {shape}")
    generator = torch.Generator().manual_seed(seed)

    def rand(*dims, fp=None):
        return torch.randn(dims, generator=generator).to(fp or dtype)

    fn = CASES[name]
    if fn is router:
        return (rand(1, hidden), rand(experts, hidden, fp=torch.float32)), {}
    if fn is route:
        return (
            rand(1, experts, fp=torch.float32),
            rand(experts, fp=torch.float32),
            rand(1, hidden),
        ), {"top_k": k, "scaling_factor": 2.5}
    if fn is finalize:
        return (rand(k, hidden), rand(k, fp=torch.float32), rand(1, hidden)), {}
    if fn is softmax:
        mask = torch.zeros(seq, dtype=torch.float32)
        mask[2::3] = -torch.inf
        return (rand(heads, seq), mask), {}
    phase = rand(rope // 2, fp=torch.float32).repeat_interleave(2)
    cos, sin = phase.cos(), phase.sin()
    if fn is scatter:
        args = (
            rand(1, 1, q_rank + kv_rank + rope),
            rand(q_rank),
            rand(kv_rank),
            cos,
            sin,
            torch.tensor([2]),
            rand(5, kv_rank + rope),
        )
        return args, {
            "q_lora_rank": q_rank,
            "kv_lora_rank": kv_rank,
            "qk_rope_head_dim": rope,
            "q_eps": 1e-5,
            "kv_eps": 1e-4,
        }
    q_proj = rand(1, 1, heads * (nope + rope))
    kwargs = {"num_heads": heads, "qk_head_dim": nope + rope, "qk_nope_head_dim": nope}
    if fn is extract:
        return (q_proj,), kwargs
    return (rand(heads, kv_rank), q_proj, cos, sin), dict(**kwargs, kv_lora_rank=kv_rank, qk_rope_head_dim=rope)

# SPDX-License-Identifier: Apache-2.0
"""Eager two-rank non-absorb MLA prolog with device-side latent AllGather."""

import torch


def is_available() -> bool:
    """Only packages built with the optional device operator register this schema."""
    return hasattr(torch.ops.mindiesd, "mla_prolog_no_absorb_mc2")


def _nd(tensor):
    import torch_npu

    tensor = tensor.contiguous()
    return tensor if torch_npu.get_npu_format(tensor) == 2 else torch_npu.npu_format_cast(tensor, 2)


def mla_prolog_no_absorb_mc2(
    hidden,
    cos,
    sin,
    weight_kv_a,
    gamma_kv,
    weight_kv_b,
    weight_q_a,
    weight_q_b,
    gamma_q,
    *,
    group,
    prefix_len,
    prefix_k=None,
    prefix_v=None,
):
    """Prepare local Q and global K/V for two-rank non-absorb MLA inference.

    Fuses Q-A/Q-B and KV-A/KV-B projections, Q and KV RMSNorm, interleaved
    RoPE, packed latent AllGather and prefix assembly. The caller handles
    input normalization, attention and cache lifetime.

    Let P be the global prefix length and T the new tokens per rank (1..8192).
    In joint mode, each rank supplies ceil(P/2) prefix rows followed by T new
    rows. Pad the last prefix row on rank 1 for odd P. In cached mode, each
    rank supplies only T new rows. R denotes the resulting local row count.
    Both ranks must agree on P, T, mode and collective order. All tensors
    reside on the same local NPU and use BF16 except the FP32 RoPE tables.

    Args:
        hidden: Local input states [R, 2048] after input normalization.
        cos: FP32 cosines [R, 32] for the 32 rotary pairs in each row.
        sin: FP32 sines [R, 32] in the same row order as hidden.
        weight_kv_a: KV down projection [576, 2048] for 512 latent and 64 rotary channels.
        gamma_kv: RMSNorm scale [512] for the latent channels only.
        weight_kv_b: KV up projection [8960, 512] for 192 key and 256 value channels per head.
        weight_q_a: Query down projection [768, 2048].
        weight_q_b: Query up projection [5120, 768] for 20 heads of width 256.
        gamma_q: RMSNorm scale [768] between the query projections.
        group: Two-rank HCCL process group. Both ranks must call this function.
        prefix_len: Global prefix length P (1..1024), excluding padding.
        prefix_k: Dense global prefix keys [P, 20, 256], or None for joint mode.
        prefix_v: Dense global prefix values [P, 20, 256]. Supply both caches or neither.

    Returns:
        BF16 BSND tuple (Q, K, V). Q has shape [1, R, 20, 256] and retains
        any local padding. K and V each have shape [1, P + 2*T, 20, 256],
        with the unpadded prefix followed by new rows in rank order.

    See docs/zh/features/core_layers.md#mla_prolog_no_absorb_mc2 for the
    computation flow and examples of both modes.
    """
    if group.size() != 2 or group.rank() not in (0, 1):
        raise ValueError("Expected a two-rank HCCL process group")
    if not 0 < prefix_len <= 1024:
        raise ValueError("prefix_len must be in [1, 1024]")
    if (prefix_k is None) != (prefix_v is None):
        raise ValueError("Provide both prefix tensors or neither")
    joint = prefix_k is None
    shape = (prefix_len, 20, 256)
    if joint:
        # Only the placeholder shape is used by the joint tiling contract.
        prefix_k = prefix_v = hidden.new_empty(shape)
    elif prefix_k.shape != shape or prefix_v.shape != shape:
        raise ValueError("Expected prefix K/V of shape (prefix_len, 20, 256)")
    name = group._get_backend(hidden.device).get_hccl_comm_name(group.rank())
    return torch.ops.mindiesd.mla_prolog_no_absorb_mc2(
        _nd(hidden),
        _nd(weight_kv_a),
        _nd(cos),
        _nd(sin),
        _nd(gamma_kv),
        _nd(weight_kv_b),
        _nd(prefix_k),
        _nd(prefix_v),
        _nd(weight_q_a),
        _nd(weight_q_b),
        _nd(gamma_q),
        name,
        group.rank(),
        joint,
    )


def supports_weights(*weights, num_heads, nope_dim, rope_dim, value_dim):
    """Check the fixed projection geometry once after loading the weights."""
    if (num_heads, nope_dim, rope_dim, value_dim) != (20, 192, 64, 256):
        return False
    shapes = ((576, 2048), (512,), (8960, 512), (768, 2048), (5120, 768), (768,))
    if len(weights) != len(shapes) or weights[0].device.type != "npu":
        return False
    return all(
        w.shape == shape and w.dtype == torch.bfloat16 and w.device == weights[0].device
        for w, shape in zip(weights, shapes, strict=True)
    )


def try_mla_prolog_no_absorb_mc2(
    hidden, cos, sin, *weights, group, prefix_len, local_tokens, prefix_k=None, prefix_v=None
):
    """Return None before dispatch for unsupported inputs. Never retry a submitted collective.

    Inputs and outputs follow mla_prolog_no_absorb_mc2. Pass the six weights in
    the same order and set local_tokens to T, excluding prefix and padding rows.
    Check supports_weights after checkpoint loading. Both ranks must make the
    same dispatch decision. See docs/zh/features/core_layers.md#mla_prolog_no_absorb_mc2.
    """
    if not is_available() or group.size() != 2 or group.rank() not in (0, 1):
        return None
    if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16 or torch.is_grad_enabled():
        return None
    if not 0 < prefix_len <= 1024 or not 0 < local_tokens <= 8192 or torch.npu.is_current_stream_capturing():
        return None
    rows = local_tokens + ((prefix_len + 1) // 2 if prefix_k is None else 0)
    if hidden.shape != (rows, 2048) or hidden.device != weights[0].device:
        return None
    if any(t.shape != (rows, 32) or t.dtype != torch.float32 or t.device != hidden.device for t in (cos, sin)):
        return None
    if (prefix_k is None) != (prefix_v is None):
        return None
    if prefix_k is not None and any(
        t.shape != (prefix_len, 20, 256) or t.dtype != hidden.dtype or t.device != hidden.device
        for t in (prefix_k, prefix_v)
    ):
        return None
    return mla_prolog_no_absorb_mc2(
        hidden,
        cos,
        sin,
        *weights,
        group=group,
        prefix_len=prefix_len,
        prefix_k=prefix_k,
        prefix_v=prefix_v,
    )

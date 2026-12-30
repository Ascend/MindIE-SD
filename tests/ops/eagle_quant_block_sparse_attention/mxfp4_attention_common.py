# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""BNSD MXFP4 cases and joint O/LSE checks shared by small and production tests."""

import math

import torch
import torch.nn.functional as F

from tests.ops.eagle_quant_block_sparse_attention.eagle_quant_block_sparse_attention_accuracy_common import (
    make_source_inputs,
    scenario,
)
from tests.ops.eagle_quant_block_sparse_attention.mxfp4_fa_npu_input_align import (
    prepare_quantized_qkv,
    simulate_mxfp4_flash_attention,
)


def make_case(batch, heads, kv_heads, sq, sk, kind, head_dim=128):
    spec = scenario(
        batch_size=batch,
        num_query_heads=heads,
        num_kv_heads=kv_heads,
        query_seq_len=sq,
        kv_seq_len=sk,
        head_dim=head_dim,
        layout="BNSD",
        seed=42,
        distribution="uniform" if kind == "uniform" else "normal",
    )
    source, mask, _ = make_source_inputs(spec)
    q, k, v = (source[name] for name in ("query", "key", "value"))
    mask = mask.bool()
    if kind == "rounding":
        q.fill_(1)
        k.zero_()
        k[..., :103] = -4
        v.fill_(1)
    if kind == "dense":
        mask.fill_(True)
    if kind == "scales":
        factors = torch.tensor([0.25, 1, 2, 4]).repeat_interleave(32)
        q.mul_(factors)
        k.mul_(factors)
        v.mul_(factors[(torch.arange(sk) // 32 % 4) * 32, None])
    if kind == "zero":
        q.zero_()
        v.copy_((1 - 2 * (torch.arange(128) % 2)).expand_as(v))
        mask.zero_()
        mask[:, 0, :, -1] = True
        mask[:, 1, :, ::2] = True
        mask[:, 2] = True
    if kind == "empty":
        v.copy_(2.0 ** torch.arange(kv_heads).view(1, -1, 1, 1))
        mask[:, -1, -1] = False
    if kind in ("steady", "update"):
        direction = 1 - 2 * (torch.arange(128) % 2)
        q.copy_(direction)
        k.copy_(direction)
        if kind == "update":
            k[:, :, 512:] *= 16
        for tile, value in enumerate((1, 2, 4)):
            v[:, :, tile * 256 : (tile + 1) * 256] = value
        mask.fill_(True)
    if kind == "table":
        mask.zero_()
        mask[:, 0, :, ::2] = True
        mask[:, 1, :, 1] = True
        mask[:, 3, :, -1] = True
    if kind == "scan":
        mask.fill_(True)
        mask[:, 1, :, 1:] = False
    packed = prepare_quantized_qkv(q.float(), k.float(), v.float())
    return packed, mask


def make_one_sided_rescale_case(sk, updating_aiv):
    """Tile 5 reuses slot 0. Only the AIV with nonzero Q sees the jump in K."""
    rows = (slice(0, 64), slice(64, 65))
    q = torch.zeros(1, 1, 65, 128)
    q[:, :, rows[updating_aiv]] = 1
    k = torch.zeros(1, 1, sk, 128)
    k[:, :, 1024:] = 16
    v = torch.ones_like(k)
    v[:, :, 1024:] = 2
    mask = torch.ones(1, 1, 1, sk // 128, dtype=torch.bool)
    return prepare_quantized_qkv(q, k, v), mask, rows[1 - updating_aiv]


def pack_v_scales(scales):
    padded = F.pad(scales, (0, 0, 0, scales.size(-2) % 2), value=127)
    return padded.unflatten(-2, (-1, 2)).transpose(-1, -2).contiguous()


def packed_inputs(packed, mask):
    q, qs, k, ks, v, vs, vmax = packed
    return dict(
        query=q,
        key=k,
        value=v,
        query_dtype_scale=qs,
        key_dtype_scale=ks,
        value_dtype_scale=pack_v_scales(vs),
        value_scale=vmax.squeeze(-2),
        block_sparse_mask=mask.to(torch.int8),
    )


def device_inputs(packed, mask, dtype):
    import torch_npu

    tensors = packed_inputs(packed, mask)
    q = tensors["query"]
    _, h, sk, _ = tensors["key"].shape
    return dict(
        **{name: x.contiguous().npu() for name, x in tensors.items()},
        block_shape=[128, 128],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        actual_seq_lengths=[q.size(2)] * q.size(0),
        actual_seq_lengths_kv=[sk] * q.size(0),
        query_dtype=torch_npu.float4_e2m1fn_x2,
        key_dtype=torch_npu.float4_e2m1fn_x2,
        value_dtype=torch_npu.float4_e2m1fn_x2,
        scale_value=(2 * q.size(-1)) ** -0.5,
        num_key_value_heads=h,
        output_dtype=dtype,
    )


def invoke(inputs, algo, flag):
    return torch.ops.mindiesd.eagle_quant_block_sparse_attention(**inputs, inner_precise=algo, softmax_lse_flag=flag)


def reference(packed, mask, algo):
    return simulate_mxfp4_flash_attention(*packed, block_sparse_mask=mask, return_lse=True, inner_precise=algo)


def identical(left, right):
    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def check_outputs(off, on, lse, expected, mask, dtype):
    """Validate only defined outputs. With LSE disabled its storage is unwritten."""
    golden, golden_lse = expected
    for result in (off, on):
        if result.shape != golden.shape or result.dtype != dtype:
            raise AssertionError(f"Unexpected O: {result.shape}, {result.dtype}")
    if lse.shape != golden_lse.shape or lse.dtype != torch.float32:
        raise AssertionError(f"Unexpected LSE: {lse.shape}, {lse.dtype}")
    if not identical(off, on):
        raise AssertionError("LSE flag changed O bits")
    out, lse = on.cpu(), lse.cpu()
    for name, tensor in (("O", out), ("reference O", golden)):
        invalid = ~torch.isfinite(tensor)
        if invalid.any():
            raise AssertionError(f"{name} nonfinite at {invalid.nonzero()[0].tolist()}")
    empty = (~mask.any(-1)).repeat_interleave(128, -1)[..., : out.size(-2)]
    if out[empty].count_nonzero() or not torch.equal(torch.isneginf(lse.squeeze(-1)), empty):
        raise AssertionError("Fully masked rows require zero O and -inf LSE")
    if not torch.isfinite(lse[~empty]).all():
        raise AssertionError("Nonfinite LSE on a visible row")
    diff = (out.float() - golden.to(dtype).float()).abs()
    bad = (diff > 1e-3 + 1e-3 * golden.abs()).float().mean().item()
    if bad > 1e-3:
        raise AssertionError(f"O bad ratio {bad} exceeds 0.001, max abs error {diff.max().item()}")
    torch.testing.assert_close(lse, golden_lse, atol=5e-3, rtol=1e-4)
    delta = (lse[~empty] - golden_lse[~empty]).abs()
    return dict(
        o_bad_ratio=bad,
        o_max_abs=diff.max().item(),
        o_bits_equal=True,
        lse_max_abs=delta.max().item() if delta.numel() else 0,
        lse_close=True,
        output_contract=True,
    )


def _decode(data, key, lut):
    packed = data[key].int()
    indices = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    values = lut.index_select(0, indices.flatten().long()).reshape(indices.shape)
    scale = (data[key + "_dtype_scale"].float() - 127).exp2()
    if key == "value":
        scale = scale.transpose(-1, -2).flatten(2, 3).repeat_interleave(32, 2)
        return values * scale[:, :, : values.size(2)]
    return values * scale.repeat_interleave(32, -1)


def _weights(scores, visible, algo, lut):
    # Compute the P codes for each 32-token group before applying the per-row exponent.
    ln2, inv_ln2, offset = (scores.new_tensor(x) for x in (math.log(2), 1 / math.log(2), 1.96))
    aligned = (scores.amax(-1, keepdim=True) * inv_ln2).float().ceil()
    maximum = aligned.masked_fill(~visible, -math.inf).amax(1)
    if algo == 4:
        centered = scores - (aligned * ln2).half()
        affine = (centered.float() * 2.603515625 + 7.8046875).half()
        codes = torch.where(affine >= -5.046875, affine.clamp(1, 7), 0).long()
        p = lut.index_select(0, codes.flatten()).reshape(scores.shape)
    else:
        e = (scores - (aligned.half() * ln2 - offset)).exp()
        # Positive E2M1 midpoints, rounding ties up without an extra LUT dimension.
        p = torch.zeros_like(e)
        for cut, step in zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5), (0.5, 0.5, 0.5, 0.5, 1, 1, 2)):
            p.add_((e >= cut).half() * step)
    factor = (aligned - maximum.unsqueeze(1)).masked_fill(~visible, -math.inf).exp2()
    return (p * factor).flatten(1), maximum * math.log(2) - offset.float()


def production_reference(data, algo, scale):
    """Same-device composition over the encoded inputs. Bound memory by splitting Q."""
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data["query"].device)
    lut = torch.cat((levels, -levels))
    q, k, v = (_decode(data, key, lut) for key in ("query", "key", "value"))
    batch, heads, sq, _ = q.shape
    sk = k.size(2)
    out = torch.empty_like(q)
    lse = q.new_empty((batch, heads, sq, 1))
    for b in range(batch):
        for h in range(heads):
            kv = h * k.size(1) // heads
            mask = data["block_sparse_mask"][b, h].bool().repeat_interleave(4, -1)
            for start in range(0, sq, 1024):
                end = min(start + 1024, sq)
                logits = ((q[b, h, start:end] @ k[b, kv].t()) * scale).half()
                groups = F.pad(logits, (0, -sk % 32), value=-math.inf).unflatten(-1, (-1, 32))
                visible = mask[start // 128 : (end + 127) // 128, : groups.size(1)].repeat_interleave(128, 0)
                weights, base = _weights(groups, visible[: end - start, :, None], algo, lut)
                weights = weights[:, :sk].contiguous()
                den = weights.sum(-1, keepdim=True)
                out[b, h, start:end] = (weights @ v[b, kv]) * data["value_scale"][b, kv] / den.clamp_min(1e-12)
                lse[b, h, start:end] = den.log() + base
    return out, lse

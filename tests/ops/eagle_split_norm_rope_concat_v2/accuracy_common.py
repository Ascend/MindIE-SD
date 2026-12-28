# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared input contract and independent, slice-based CPU/NPU reference."""

from dataclasses import replace
import hashlib
import math
import random

import torch

from tests.ops.eagle_split_norm_rope_concat_v2.indexed_common import indexed_inputs, indexed_reference

INPUT_NAMES = ("qkv", "qw", "kw", "cos", "sin", "heads", "token_indices", "weight_indices")


def make_inputs(case, triton=False):
    """Generate final input tensors on CPU, in a reproducible order on every process."""
    rng = random.Random(case.seed)
    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[case.dtype]

    def draw(name, shape):
        buf = torch.empty(shape, dtype=torch.float32, device="cpu")
        if case.distribution == "normal":
            mean, std = rng.uniform(-5, 5), rng.uniform(0.1, 2)
            buf.normal_(mean, std, generator=generator)
            params = f"mean={mean} std={std} clamp=False"
        else:
            buf.uniform_(-5, 5, generator=generator)
            params = "low=-5 high=5"
        target = (
            torch.float32
            if (case.fp32_phase and name in ("cos", "sin"))
            or (case.fp32_gamma and name in ("qw", "kw"))
            or (case.index_groups and name != "qkv")
            else dtype
        )
        print(
            f"{name} distribution={case.distribution} seed={case.seed} {params} shape={shape} dtype={target}",
            flush=True,
        )
        return buf.to(target)

    if case.index_groups:
        return indexed_inputs(case, draw, generator, triton)
    packed = draw("qkv", case.shape)
    qw, kw = (draw("qw", (case.dim,)), draw("kw", (case.dim,))) if case.norm == 3 else (None, None)
    return (
        packed,
        qw,
        kw,
        draw("cos", case.cache),
        draw("sin", case.cache),
        None if case.interleaved else list(case.heads),
    )


def move(inputs, device):
    return tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs)


def describe(inputs, case, triton=False):
    layout = ("BHS3D" if case.batch else "SH3D") if case.interleaved else ("BSND" if case.batch else "SND")
    names = INPUT_NAMES
    if triton:
        names = ("qkv", "q_delta", "k_delta", "sin_cos", "token_indices", "weight_indices")
        layout = "TND flattened as [T,9216]"
    attrs = {"eps": case.eps} if triton else case.attrs()
    if case.index_groups:
        attrs["validate_indices"] = False
    print(
        f"input_layout={layout} heads={case.heads} eps={case.eps} attrs={attrs} {case.label()}",
        flush=True,
    )
    for name, x in zip(names, inputs):
        if name == "heads":
            continue
        if x is None:
            print(name, "absent", flush=True)
        else:
            print(
                f"{name} shape={tuple(x.shape)} dtype={x.dtype} device={x.device} stride={x.stride()} "
                f"contiguous={x.is_contiguous()}",
                flush=True,
            )


def call(inputs, case, path="v2"):
    if path == "composed":
        return reference(inputs, case)
    if path == "v1" and case.baseline != "v1":
        raise ValueError("V1 cannot represent this V2 configuration")
    from mindiesd.fused_ops import eagle_split_norm_rope_concat, eagle_split_norm_rope_concat_v2

    op = eagle_split_norm_rope_concat if path == "v1" else eagle_split_norm_rope_concat_v2
    if case.index_groups:
        return op(
            *inputs[:6], token_indices=inputs[6], weight_indices=inputs[7], validate_indices=False, **case.attrs()
        )
    return op(*inputs, **case.attrs(legacy=path == "v1"))


def expand(cache, sections, mode):
    pieces = cache.split([width // 2 for width in sections], dim=-1)
    if mode == 0:
        return torch.cat([part.repeat_interleave(2, dim=-1) for part in pieces], dim=-1)
    return torch.cat([torch.cat((part, part), dim=-1) for part in pieces], dim=-1)


def fma_fp32(x, cosine, addend):
    """Round x * cosine + addend once for finite FP32 inputs on CPU."""
    # FP64 holds the exact product. TwoSum recovers the error of its addition.
    product = x.double() * cosine.double()
    total = product + addend
    recovered = total - product
    error = (product - (total - recovered)) + (addend - recovered)
    # Round an inexact FP64 sum to odd before narrowing, so tiny addends
    # cannot turn a near-midpoint into an exact FP32 tie.
    adjust = (error != 0) & ((total.view(torch.int64) & 1) == 0)
    direction = torch.copysign(torch.full_like(total, math.inf), error)
    return torch.where(adjust, torch.nextafter(total, direction), total).float()


def reference(inputs, case):
    if case.index_groups:
        return indexed_reference(inputs, case)
    packed, qw, kw, cos, sin, heads = inputs
    parts = case.sections or (case.r,)
    if heads is None:
        by_token = packed.transpose(1, 2) if case.batch else packed.unsqueeze(0)
        q, k, v = by_token.unbind(dim=-2)
    else:
        q, k, v = packed.reshape(-1, case.seq, sum(heads), case.dim).split(heads, dim=2)

    def coefficients(table):
        width = table.shape[-1]
        x = table.reshape(-1, case.seq, 1, width).float()
        if width != case.r:
            x = expand(x, parts, case.mode)
        return x.split(parts, dim=-1)

    cosines, sines = coefficients(cos), coefficients(sin)

    def normalize(x, weight):
        pro_rms = case.dim == 128 and case.norm_bf16_gain
        x = x.contiguous().float() if pro_rms else x.float()
        variance = x.square().mean(dim=-1, keepdim=True) + case.eps
        scale = variance.double().rsqrt().float() if x.device.type == "cpu" and not pro_rms else variance.rsqrt()
        z = x * scale
        if case.norm_bf16_gain:
            return z.bfloat16() * weight
        if case.norm == 3:
            z = z * weight.float()
        return z if case.fp32 else z.to(packed.dtype)

    def rotate(z):
        z = z.float()
        groups = z[..., : case.r].split(parts, dim=-1)
        out = []
        for block, c, s in zip(groups, cosines, sines):
            if case.mode == 0:
                even, odd = block[..., 0::2], block[..., 1::2]
                rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
            else:
                left, right = block.chunk(2, dim=-1)
                rotated = torch.cat((-right, left), dim=-1)
            if case.rope_fused:
                addend = rotated * s
                # addcmul keeps the reference on the device. CPU tests independently check exact FMA ties.
                out.append(fma_fp32(block, c, addend) if z.device.type == "cpu" else torch.addcmul(addend, block, c))
            else:
                out.append(block * c + rotated * s)
        if case.r < case.dim:
            out.append(z[..., case.r :])
        return torch.cat(out, dim=-1).to(packed.dtype)

    def layout(x):
        if case.bnsd:
            return x.transpose(1, 2).contiguous()
        return (x if case.batch else x.squeeze(0)).contiguous()

    q_out = layout(rotate(normalize(q, qw)))
    k_norm = normalize(k, kw)
    outputs = q_out, layout(rotate(k_norm)), layout(v)
    if case.k_cache_mode is None:
        return outputs
    cache = None
    if case.k_cache_mode:
        cache = layout(k if case.k_cache_mode == 1 else k_norm)
    return (*outputs, cache)


def metadata(outputs, case, source):
    assert len(outputs) == len(case.output_names), (case.output_names, len(outputs))
    for name, x, shape in zip(case.output_names, outputs, case.outputs):
        if shape is None:
            assert x is None, "k_cache_mode=0 must return None"
            continue
        assert isinstance(x, torch.Tensor), f"missing {name}"
        assert x.shape == shape and x.is_contiguous(), (name, x.shape, shape, x.stride())
        assert x.dtype == source.dtype and x.device == source.device, (
            name,
            x.dtype,
            x.device,
            source.dtype,
            source.device,
        )


def check_outputs(outputs, case, inputs):
    """Real tensors only. Compare storage bases so even offset views are detected."""
    metadata(outputs, case, inputs[0])
    owners = {
        x.untyped_storage().data_ptr(): name for name, x in zip(INPUT_NAMES, inputs) if isinstance(x, torch.Tensor)
    }
    for name, x in zip(case.output_names, outputs):
        if x is None:
            continue
        address = x.untyped_storage().data_ptr()
        assert address not in owners, f"{name} shares storage with {owners.get(address)}"
        owners[address] = name


def checked_repeat(inputs, case, original):
    """Freeze each comparison operand before dispatch can reuse the returned buffers."""
    first = call(inputs, case)
    check_outputs(first, case, inputs)
    expected = snapshot(first)
    unchanged(inputs, original)
    for path in ("v2", "v1") if case.baseline == "v1" else ("v2",):
        current = call(inputs, case, path)
        check_outputs(current, case, inputs)
        exact(current, expected, "repeat" if path == "v2" else "V1 compatibility")
        unchanged(inputs, original)
    if case.pro_workload:
        # Verify the switch independently of the floating-point tolerance against the composed reference.
        legacy = replace(case, k_cache_mode=None)
        if case.k_cache_mode is not None:
            exact(expected[:3], call(inputs, legacy), "K cache must preserve QKV")
        if case.k_cache_mode == 2 or case.r < case.dim:
            identity = (*inputs[:3], torch.ones_like(inputs[3]), torch.zeros_like(inputs[4]), None)
            normalized = call(identity, legacy)
            if case.k_cache_mode == 2:
                assert torch.equal(expected[3], normalized[1]), "normalized_k differs from pre-RoPE K"
            if case.r < case.dim:
                for index in (0, 1):
                    tail = expected[index][..., case.r :]
                    assert torch.equal(bits(tail), bits(normalized[index][..., case.r :])), "audio tail changed"
        unchanged(inputs, original)
    return expected


def bits(x):
    return x.detach().contiguous().view(torch.int16)


def fingerprints(inputs):
    return [
        hashlib.sha256(memoryview(bits(x).cpu().numpy())).hexdigest() if isinstance(x, torch.Tensor) else x
        for x in inputs
    ]


def unchanged(inputs, saved):
    for name, x, original in zip(INPUT_NAMES, inputs, saved):
        if isinstance(x, torch.Tensor):
            assert torch.equal(bits(x), bits(original)), f"input {name} changed"
        else:
            assert x == original, f"input {name} changed"


def snapshot(inputs):
    return tuple(x.clone() if isinstance(x, torch.Tensor) else list(x) if isinstance(x, list) else x for x in inputs)


def exact(actual, expected, reason):
    assert len(actual) == len(expected) and len(actual) in (3, 4)
    for name, a, b in zip(("Q", "K", "V", "K_cache"), actual, expected):
        if a is None or b is None:
            assert name == "K_cache" and a is b, (reason, name, "unexpected None")
            continue
        assert a.shape == b.shape and a.dtype == b.dtype, (reason, name, a.shape, b.shape, a.dtype, b.dtype)
        if torch.equal(bits(a), bits(b)):
            continue
        a, b = a.cpu(), b.cpu()
        unequal = bits(a) != bits(b)
        count = int(unequal.sum())
        index = int(unequal.flatten().int().argmax())
        delta = (a.float() - b.float()).abs()
        rel = delta / b.float().abs().clamp_min(1e-30)
        raise AssertionError(
            f"{reason} {name} bit mismatch={count}/{a.numel()} ratio={count / a.numel():.6g} "
            f"first_flat_index={index} bits={bits(a).flatten()[index].item()}/{bits(b).flatten()[index].item()} "
            f"max_abs={delta.max().item()} flat_index={delta.argmax().item()} "
            f"max_rel={rel.max().item()} flat_index={rel.argmax().item()}"
        )


def measure(actual, golden):
    # Reduce metrics in bounded CPU chunks for either reference device.
    tol = 2 ** (-10 if actual.dtype == torch.float16 else -7)
    aa = gg = ag = 0.0
    matched = offset = 0
    maximum = -1.0
    worst_error = None
    for x, y in zip(actual.flatten().split(1 << 20), golden.flatten().split(1 << 20)):
        if not x.numel():
            continue
        a, g = x.cpu().double(), y.cpu().double()
        assert bool(torch.isfinite(a).all() & torch.isfinite(g).all()), "nonfinite DUT or reference"
        error = (a - g).abs()
        matched += int((error <= tol + tol * g.abs()).sum())
        peak, local = error.max(dim=0)
        if float(peak) > maximum:
            maximum = float(peak)
            worst_error = (offset + int(local), float(a[local]), float(g[local]))
        aa += float(a.dot(a))
        gg += float(g.dot(g))
        ag += float(a.dot(g))
        offset += a.numel()
    assert worst_error is not None, "Cannot measure empty tensors"
    worst, av, gv = worst_error
    cosine = ag / math.sqrt(aa * gg) if aa and gg else float(aa == gg)
    ratio = math.sqrt(aa / gg) if gg else (1.0 if not aa else None)
    ulp = tol * 2 ** (math.frexp(max(abs(gv), torch.finfo(actual.dtype).tiny))[1] - 1)
    limit = max(0.1, 32 * ulp)
    return dict(
        output_dtype=str(actual.dtype),
        tolerance_dtype=str(actual.dtype),
        tolerance_reason="final output rounding",
        ulp32=32 * ulp,
        fallback=0.1,
        matched_ok=matched / offset >= 0.99,
        max_abs_ok=maximum <= limit,
        cosine_ok=cosine >= 0.99,
        norm_ok=ratio is not None and 0.9 <= ratio <= 1.1,
        coordinate=list(map(int, torch.unravel_index(torch.tensor(worst), actual.shape))),
        atol=tol,
        rtol=tol,
        matched=matched / offset,
        matched_min=0.99,
        max_abs=maximum,
        limit=limit,
        ulp=ulp,
        index=worst,
        actual=av,
        golden=gv,
        cosine=cosine,
        cosine_min=0.99,
        norm_ratio=ratio,
        norm_range=[0.9, 1.1],
        mixed_ok=matched / offset >= 0.99 and maximum <= limit,
        shape_ok=cosine >= 0.99 and ratio is not None and 0.9 <= ratio <= 1.1,
    )


def compare(actual, expected, large=False, case=None):
    results = {}
    names = case.output_names if case else ("Q", "K", "V")
    assert len(actual) == len(expected) == len(names)
    pro = case is not None and case.pro_workload
    soft = large
    for name, x, y in zip(names, actual, expected):
        if name == "K_cache" and case.k_cache_mode == 0:
            assert x is None and y is None
            results[name] = {"absent": True}
            continue
        assert x is not None and y is not None, f"missing {name}"
        assert x.shape == y.shape and x.dtype == y.dtype, (name, x.shape, y.shape, x.dtype, y.dtype)
        if name == "V" or (name == "K_cache" and case.k_cache_mode == 1):
            assert torch.isfinite(x).all().item(), f"nonfinite {name}"
            assert torch.equal(bits(x), bits(y)), f"{name} copy changed bit patterns"
            results[name] = {"exact": True}
        else:
            results[name] = measure(x, y)
            results[name]["mixed_gate"] = "soft" if soft else "hard"
            if pro:
                results[name]["bit_mismatches"] = int((bits(x) != bits(y)).sum().item())
        print(name, results[name], flush=True)
    errors = [
        (name, m)
        for name, m in results.items()
        if "shape_ok" in m and (not m["shape_ok"] or (not soft and not m["mixed_ok"]))
    ]
    assert not errors, f"failed cosine, norm ratio or hard mixed tolerance: {errors}"
    return results

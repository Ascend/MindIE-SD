# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real dispatcher tests. Run with --test-mode=NPU."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP, V1, indexed_case, small_cases
from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
    bits,
    call,
    check_outputs,
    compare,
    exact,
    expand,
    make_inputs,
    metadata,
    move,
    reference,
    snapshot,
    unchanged,
)


from tests.ops.eagle_split_norm_rope_concat_v2.indexed_common import grouped_reference
from tests.ops.eagle_split_norm_rope_concat_v2.checks import (
    BASE,
    INVALID,
    assert_compiled_keys,
    assert_v2_schema,
    encoded,
    grouped_case_950,
    verify,
    verify_pipeline,
    invoke_indexed,
    indexed_invalid_inputs,
    contract_cases,
)


@pytest.mark.parametrize("case", list(small_cases()), ids=lambda c: c.label())
def test_rotary(case, device, record_property):
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("backend", ["native", "fake", "meta"])
def test_fp32_phase_contract(backend, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        x = torch.ones((3, 5, 3, 128), dtype=torch.bfloat16, device=target)
        table = torch.ones((3, 64), dtype=torch.float32, device=target)
        op = getattr(torch.ops.mindiesd, OP)
        result = op(x, None, None, table, table, None, 2, 1, rotary_dim=[32, 48, 48])
        assert len(result) == 4 and result[3] is None
        assert all(y.shape == (1, 5, 3, 128) and y.dtype == x.dtype for y in result[:3])
        invalid_phases = (
            (x.half(), table, table),
            (x, table, table.bfloat16()),
            (x, table.bfloat16(), table),
            (x, table.half(), table.half()),
        )
        for qkv, c, s in contract_cases(backend, invalid_phases):
            with pytest.raises(RuntimeError):
                op(qkv, None, None, c, s, None, 2, 1)
        weight = table.new_ones((128,))
        with pytest.raises(RuntimeError):
            op(x, weight, weight, table, table, None, 3, 1)
        with pytest.raises(RuntimeError):
            getattr(torch.ops.mindiesd, V1)(x.view(3, 15, 128), None, None, table, table, [5, 5, 5], 2, 1)


@pytest.mark.parametrize("dim,parts,mode", [(128, (32, 48, 48), 1), (128, (96,), 1), (64, (16, 32), 0)])
@pytest.mark.parametrize("compact", [False, True])
def test_fp32_phase_rounding(dim, parts, mode, compact, device):
    # A BF16 cast of either coefficient would turn one of the two residuals into zero.
    case = replace(
        BASE,
        dim=dim,
        sections=parts,
        mode=mode,
        compact=compact,
        dtype="bf16",
        heads=(5,) * 3,
        batch=0,
        interleaved=True,
        norm_bf16_gain=True,
        rope_fused=True,
        fp32_phase=True,
    )
    x, qw, kw, cos, sin, heads = make_inputs(case)
    x.fill_(1)
    qw.fill_(1)
    kw.fill_(1)
    cos.fill_(1)
    sin.fill_(1)
    cos[0] += 2**-10
    sin[1] += 2**-10
    host = (x, qw, kw, cos, sin, heads)
    inputs = move(host, device)
    actual = move(call(inputs, case), "cpu")
    exact(actual, reference(host, case), "FP32 phase residual")
    if compact and case.grouped_half:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

        compiled = torch.compile(eagle_split_norm_rope_concat_v2, backend="eager", fullgraph=True, dynamic=False)
        exact(move(compiled(*inputs, **case.attrs()), "cpu"), actual, "compiled FP32 phases")
    for y in actual[:2]:
        assert torch.all(y[0, :, 0] == 2**-10)
        assert torch.all(y[1, :, 0] == -(2**-10))


@pytest.mark.parametrize(
    "case",
    [
        replace(c, rope_fused=True)
        for c in small_cases()
        if len(c.sections or ()) <= 1 or c.sections in ((32, 48, 48), (16, 32, 48))
    ],
    ids=lambda c: c.label(),
)
def test_rotary_fused(case, device, record_property):
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("dim,parts,mode", [(128, (32, 48, 48), 1), (128, (96,), 1), (128, None, 0), (64, (48,), 1)])
@pytest.mark.parametrize("dtype,weight,residual", [("bf16", 1.0, 0x32B0), ("fp16", 4096.0, 0x0580)])
def test_rope_fused_switch(dim, parts, mode, dtype, weight, residual, device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    # Five heads exercise both the four-row loop and its tail. With equal
    # partners, Separate cancels to zero and fusing the wrong product flips the sign.
    case = replace(BASE, dim=dim, sections=parts, mode=mode, dtype=dtype, batch=0, heads=(5, 5, 5), fp32=True, eps=1e-6)
    host = encoded(case)
    host[1].fill_(weight)
    host[2].fill_(-weight)
    # Make the high register cancel on the addition side as well (40 <-> 64).
    if parts == (32, 48, 48):
        host[2][64] = weight
    host[3].fill_(0.70703125)
    host[4].fill_(0.70703125)
    inputs = move(host, device)
    original = snapshot(inputs)
    default = move(call(inputs, case), "cpu")
    kwargs = dict(epsilon=case.eps, output_bnsd=False, norm_out_fp32=True, rotary_dim=list(parts) if parts else None)
    golden = reference(host, replace(case, rope_fused=True))
    for fused in (True, False, True):
        actual = eagle_split_norm_rope_concat_v2(*inputs, 3, mode, rope_fused=fused, **kwargs)
        check_outputs(actual, case, inputs)
        result = move(actual, "cpu")
        exact(result, golden if fused else default, "RoPE FMA switch")
        channel = 40 if parts == (32, 48, 48) else 0
        assert torch.all(bits(result[0][..., channel]) == (residual if fused else 0))
        if parts == (32, 48, 48):
            assert torch.all(bits(result[1][..., 64]) == (residual if fused else 0))
        unchanged(inputs, original)

    if parts == (32, 48, 48) and dtype == "bf16":

        def invoke(qkv, qw, kw, cos, sin, heads, fused):
            return torch.ops.mindiesd.eagle_split_norm_rope_concat_v2(
                qkv,
                qw,
                kw,
                cos,
                sin,
                heads,
                3,
                1,
                eps=case.eps,
                output_bnsd=False,
                norm_out_fp32=True,
                rotary_dim=list(parts),
                rope_fused=fused,
            )[:3]

        compiled = torch.compile(invoke, backend="eager", fullgraph=True, dynamic=False)
        for fused in (False, True, False):
            exact(move(compiled(*inputs, fused), "cpu"), golden if fused else default, "compiled RoPE FMA switch")


@pytest.mark.parametrize("fp32", [False, True], ids=["rounded", "direct"])
@pytest.mark.parametrize(
    "parts,mode,dtype",
    [
        ((2, 30), 1, "bf16"),
        ((14, 2, 48), 1, "fp16"),
        ((16, 32, 48), 1, "bf16"),
        ((16, 56, 56), 1, "fp16"),
        (None, 1, "fp16"),
        ((96,), 1, "bf16"),
        ((32, 48, 48), 0, "bf16"),
    ],
)
def test_norm_rounding_boundary(parts, mode, fp32, dtype, device, record_property):
    rounded, direct = (0.79345703125, 0.7939453125) if dtype == "fp16" else (0.796875, 0.79296875)
    # 1/sqrt(3) * 1.375 differs by one output ULP depending on where RMSNorm is rounded.
    case = replace(
        BASE,
        sections=parts or (96,),
        mode=mode,
        dtype=dtype,
        fp32=fp32,
        eps=2.0,
        compact=dtype == "fp16",
    )
    host = make_inputs(case)
    for x in host[:3]:
        x.fill_(1)
    host[3].fill_(1.375)
    host[4].zero_()
    result = verify(case, host, device, record_property)
    for name, out in zip("QK", result):
        prefix = out[..., : case.r]
        expected = torch.full_like(prefix, direct if fp32 else rounded)
        assert torch.equal(bits(prefix), bits(expected)), (name, case.label(), case.eps)
    if not fp32:
        attrs = case.attrs()
        del attrs["norm_out_fp32"]
        inputs = move(host, device)
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

        default = eagle_split_norm_rope_concat_v2(*inputs, **attrs)
        check_outputs(default, case, inputs)
        exact(move(default, "cpu"), result, "default norm_out_fp32=False")


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("missing", [(), (1,), (2,)], ids=["both-present", "only-k", "only-q"])
def test_unweighted_ignores_weights(mode, missing, device, record_property):
    case = replace(BASE, norm=2, mode=mode, eps=0.125)
    host = make_inputs(case)
    expected = verify(case, host, device, record_property)
    supplied = list(host)
    for i in (1, 2):
        if i not in missing:
            supplied[i] = host[0].new_full((case.dim,), (-2.0 if i == 1 else 3.0))
    exact(verify(case, tuple(supplied), device, record_property), expected, "norm_type=2 ignores weights")


@pytest.mark.parametrize("options", ["defaults", "nondefault"])
@pytest.mark.parametrize("parts,mode", [(None, 1), ((96,), 1), ((32, 48, 48), 0), ((32, 48, 48), 1)])
def test_public_contract(options, parts, mode, device, record_property):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat, eagle_split_norm_rope_concat_v2

    defaults = options == "defaults"
    case = replace(
        BASE,
        sections=parts,
        mode=mode,
        bnsd=defaults,
        fp32=not defaults,
        eps=1e-5 if defaults else 2.0,
        batch=0 if defaults else 2,
    )
    host = make_inputs(case)
    expected = verify(case, host, device, record_property)
    inputs = move(host, device)
    kwargs = {} if defaults else dict(epsilon=case.eps, output_bnsd=False, norm_out_fp32=True)
    if parts is not None:
        kwargs["rotary_dim"] = list(parts)
    actual = eagle_split_norm_rope_concat_v2(*inputs[:5], split_sizes=inputs[5], norm_type=3, rope_mode=mode, **kwargs)
    check_outputs(actual, case, inputs)
    exact(move(actual, "cpu"), expected, "public V2 versus registered V2")
    if case.baseline == "v1":
        if parts is not None:
            kwargs["rotary_dim"] = case.r
        legacy = eagle_split_norm_rope_concat(*inputs, 3, mode, **kwargs)
        check_outputs(legacy, case, inputs)
        exact(move(legacy, "cpu"), expected, "public V1 versus V2")


@pytest.mark.parametrize("heads", [(7, 3, 5), (1, 128, 128), (128, 1, 2)])
def test_independent_heads(heads, device, record_property):
    case = replace(BASE, heads=heads)
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("compact,slots", [(True, 1), (False, 2)])
def test_fp32_phase_cache_slots(compact, slots, device, request, record_property):
    # 55/56 tokens per core: a half-width FP32 table fits one slot, a full table needs prefetching.
    case = replace(
        BASE,
        batch=0,
        seq=3096,
        heads=(8,) * 3,
        dtype="bf16",
        compact=compact,
        interleaved=True,
        norm_bf16_gain=True,
        fp32_phase=True,
    )
    verify_pipeline(case, device, request, record_property, slots)


@pytest.mark.parametrize("batch,dim,parts,mode", [(1, 128, (16, 32, 48), 1), (2, 128, (32,), 0), (2, 64, (48,), 1)])
def test_fp32_phase_equivalent_values(batch, dim, parts, mode, device, record_property):
    case = replace(
        BASE,
        batch=batch,
        dim=dim,
        sections=parts,
        mode=mode,
        dtype="bf16",
        fp32_phase=True,
        fp32=True,
        heads=(5,) * 3,
        rank=4,
        interleaved=batch > 1,
    )
    host = make_inputs(case)
    verify(case, host, device, record_property)
    rounded = make_inputs(replace(case, fp32_phase=False))
    widened = (*rounded[:3], rounded[3].float(), rounded[4].float(), rounded[5])
    actual = call(move(widened, device), case)
    expected = call(move(rounded, device), replace(case, fp32_phase=False))
    exact(actual, expected, "representable BF16 phases loaded as FP32")
    for full, low in zip(host[3:5], rounded[3:5]):
        assert full.dtype == torch.float32 and torch.equal(full.bfloat16(), low)


@pytest.mark.parametrize("compact,bnsd", [(False, True), (True, False)])
def test_950_grouped_cache_and_value_tiles(compact, bnsd, device, request, record_property):
    # Both 248 and 256 KiB UB give 2/43/1 tiles. At 56 cores even the 20-token window rolls over.
    case = grouped_case_950(2049, (82, 3, 123), compact, bnsd)
    verify_pipeline(case, device, request, record_property)


def test_fp32_phase_asymmetric_heads(device, record_property):
    # With 248 KiB UB, only one full-width FP32 token fits per slot for these tiles.
    case = grouped_case_950(2049, (82, 3, 123), False, True)
    case = replace(case, dtype="bf16", fp32_phase=True)
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("compact,bnsd", [(False, True), (True, False)])
def test_950_grouped_numerical_regression(compact, bnsd, device, record_property):
    # This shape can fall back to 127 target rows and equal Q/V tiles on 248 KiB UB.
    case = grouped_case_950(1025, (85, 3, 124), compact, bnsd)
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("fp32", [False, True])
def test_950_grouped_rstd_boundary(fp32, device, record_property):
    import torch_npu

    case = replace(BASE, heads=(5, 5, 1), dtype="bf16", fp32=fp32)
    host = make_inputs(case)
    host[0][..., :64] = 135 / 8192
    host[0][..., 64:] = -201 / 8192
    for weight in host[1:3]:
        weight.fill_(135 / 128)
    host[3].fill_(1)
    host[4].zero_()
    actual = verify(case, host, device, record_property)
    # Identity phases expose the norm result for every channel of the grouped route.
    packed, qw, kw = move(host[:3], device)
    q, k, v = packed.split(case.heads, dim=2)
    refs = [torch_npu.npu_rms_norm(x.contiguous(), w, epsilon=case.eps)[0] for x, w in ((q, qw), (k, kw))]
    assert refs[0][0, 0, 0, 0].item() == 0.8203125
    exact(actual, move((*refs, v), "cpu"), "950 BF16 rstd rounding")


@pytest.mark.parametrize("parts", [(32, 48, 48), (16, 32, 48)])
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_pair_sign_phase_and_switch(parts, dtype, device, record_property):
    case = replace(BASE, sections=parts, dtype=dtype)
    host = encoded(case)
    first = None
    for mode in (0, 1, 0):
        spec = replace(case, mode=mode)
        out = verify(spec, host, device, record_property)
        exact(out, reference(host, spec), "every signed partner and normalized suffix")
        if first is None:
            first = out
        elif mode == 0:
            exact(out, first, "switch back to Interleave")
        if mode == 1 and spec.r == 96:
            assert out[0][0, 0, 0, 64] == -89 and out[0][0, 0, 0, 72] == 49
        if spec.r == 128:
            assert out[0][0, 0, 0, 40] == (-65 if mode else -42)
            assert out[1][0, 0, 0, 40] == (65 if mode else 42)
        phase = torch.arange(1, spec.r // 2 + 1, dtype=host[4].dtype).expand_as(host[4]).contiguous()
        half = (*host[:4], phase, host[5])
        full = (*host[:3], expand(host[3], parts, mode), expand(phase, parts, mode), host[5])
        encoded_out = verify(spec, half, device, record_property)
        exact(encoded_out, verify(replace(spec, compact=False), full, device, record_property), "R/2 versus R")
        if spec.r == 128:
            phase_result = encoded_out[0][0, 0, 0, 40]
            assert phase_result == phase_result.new_tensor(-65 * 25 if mode else -42 * 21)


def test_full_width_asymmetric(device, record_property):
    case = replace(BASE, compact=False)
    host = encoded(case)
    before = verify(case, host, device, record_property)
    host[4][1, 64] = 2
    after = verify(case, host, device, record_property)
    for old, new in zip(before[:2], after[:2]):
        changed = torch.zeros_like(old, dtype=torch.bool)
        changed[:, 1, :, 64] = True
        assert torch.equal(bits(old) != bits(new), changed)


@pytest.mark.parametrize("mode", [0, 1])
def test_full_head_reduction_and_suffix(mode, device, record_property):
    case = replace(BASE, sections=(16, 32, 48), mode=mode)
    host = encoded(case)
    before = verify(case, host, device, record_property)
    host[0][..., :4, 96:] = 4
    after = verify(case, host, device, record_property)
    for old, new in zip(before[:2], after[:2]):
        assert torch.all(old[..., :96] != new[..., :96])
    host[3].fill_(1)
    host[4].zero_()
    identity = verify(case, host, device, record_property)
    for output, norm in zip(after[:2], identity[:2]):
        assert torch.equal(bits(output[..., 96:]), bits(norm[..., 96:]))


@pytest.mark.parametrize("shared", [False, True])
def test_batch_and_token_coefficients(shared, device, record_property):
    case = replace(BASE, rank=4, shared=shared, seq=17, bnsd=True)
    host = encoded(case)
    host[4].copy_(torch.arange(1, 1 + case.cache[0] * case.seq).reshape(-1, case.seq, 1, 1))
    out = verify(case, host, device, record_property)
    for x in out[:2]:
        assert torch.equal(x[0], x[1]) == shared
        assert not torch.equal(x[0, :, 0], x[0, :, -1])


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "fullgraph"])
def test_change_sections_same_shape(graph, device, record_property):
    case = replace(BASE, seq=33, heads=(17, 1, 1))
    host = encoded(case)
    inputs = move(host, device)
    captured = []

    def backend(gm, example_inputs):
        captured.append(str(gm.graph))
        return gm.forward

    def invoke(qkv, qw, kw, cos, sin, heads, sections):
        return torch.ops.mindiesd.eagle_split_norm_rope_concat_v2(
            qkv, qw, kw, cos, sin, heads, 3, 1, output_bnsd=False, rotary_dim=sections
        )[:3]

    fn = torch.compile(invoke, backend=backend, fullgraph=True, dynamic=False) if graph else invoke
    for parts in (case.sections, (64, 32, 32), case.sections):
        result = fn(*inputs, list(parts))
        check_outputs(result, case, inputs)
        exact(move(result, "cpu"), reference(host, replace(case, sections=parts)), "changed sections")
    if graph:
        assert captured and all(OP in gm for gm in captured)
        record_property("graph_count", len(captured))


@pytest.mark.parametrize("dim, parts, mode", [(128, (32, 48, 48), 1), (128, (32,), 1), (64, (16, 32), 0)])
@pytest.mark.parametrize("fused", [False, True])
def test_bf16_gain(dim, parts, mode, fused, device, record_property):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    case = replace(
        BASE,
        heads=(5, 4, 2),
        dim=dim,
        sections=parts,
        mode=mode,
        dtype="bf16",
        rope_fused=fused,
        norm_bf16_gain=True,
        eps=2.0,
    )
    verify(case, make_inputs(case), device, record_property)
    # 1/sqrt(3) * 1.03125 distinguishes rounding before the gain from rounding only afterwards.
    host = make_inputs(case)
    host[0].fill_(1)
    host[1].fill_(1.03125)
    host[2].fill_(-1.03125)
    host[3].fill_(1)
    host[4].zero_()
    inputs = move(host, device)
    for gain, expected in ((False, 0.59375), (True, 0.59765625)):
        # Explicit precision override matters only when gain rounding is enabled.
        for fp32 in (False, True) if gain else (fused,):
            q, k, v = eagle_split_norm_rope_concat_v2(
                *inputs,
                3,
                mode,
                epsilon=case.eps,
                output_bnsd=False,
                rotary_dim=list(parts),
                norm_out_fp32=fp32,
                norm_bf16_gain=gain,
                rope_fused=fused,
            )
            assert torch.equal(q, torch.full_like(q, expected))
            assert torch.equal(k, torch.full_like(k, -expected))
            assert torch.equal(v, inputs[0][..., -2:, :])


@pytest.mark.parametrize("backend", ["native", "fake", "meta"])
@pytest.mark.parametrize("dtype, norm", [("fp16", 3), ("bf16", 2)])
def test_reject_invalid_gain(backend, dtype, norm, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    case = replace(BASE, dtype=dtype, norm=norm, norm_bf16_gain=True)
    with FakeTensorMode() if backend == "fake" else nullcontext():
        inputs = move(make_inputs(case), "meta" if backend == "meta" else device)
        with pytest.raises(RuntimeError, match="norm_bf16_gain"):
            call(inputs, case)


@pytest.mark.parametrize("batch", [0, 2], ids=["sh3d", "bhs3d"])
@pytest.mark.parametrize(
    "seq, heads, dim, parts, mode, dtype, gain, fused",
    [
        (27, 32, 128, (32,), 1, "bf16", False, True),
        (257, 8, 128, (32, 48, 48), 1, "bf16", True, True),
        (337, 32, 128, (32, 48, 48), 1, "bf16", False, False),
        (129, 5, 64, (16, 32), 0, "bf16", True, False),
        (111, 1, 128, None, 0, "fp16", False, False),
        (259, 7, 128, (32, 64), 0, "fp16", False, True),
    ],
)
def test_interleaved(seq, heads, dim, parts, mode, dtype, gain, fused, batch, device, record_property):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    # Both input layouts, alternating native and BNSD output across the six configurations.
    bnsd = bool(batch) != fused
    case = replace(
        BASE,
        batch=batch,
        seq=seq,
        heads=(heads,) * 3,
        dim=dim,
        sections=parts,
        mode=mode,
        dtype=dtype,
        norm_bf16_gain=gain,
        rope_fused=fused,
        fp32=fused,
        bnsd=bnsd,
        interleaved=True,
        rank=4 if batch and not gain else 2,
        compact=dtype == "bf16",
        norm=2 if heads == 1 else 3,
    )
    host = make_inputs(case)
    output = verify(case, host, device, record_property)
    # Explicitly concatenate Q, K, V for a bitwise comparison against packed V2.
    x = host[0].transpose(1, 2) if batch else host[0]
    packed = torch.cat(x.unbind(-2), dim=-2)
    legacy = move((packed, *host[1:5], list(case.heads)), device)
    expected = call(legacy, replace(case, interleaved=False))
    exact(output, move(expected, "cpu"), "interleaved vs packed")
    actual = eagle_split_norm_rope_concat_v2(
        *move(host[:5], device),
        split_sizes=None,
        norm_type=case.norm,
        rope_mode=mode,
        output_bnsd=bnsd,
        norm_out_fp32=case.fp32,
        rotary_dim=list(parts) if parts else None,
        rope_fused=fused,
        norm_bf16_gain=gain,
    )
    exact(actual, expected, "public split_sizes=None")


def test_interleaved_cache_windows(device):
    # More than one phase window per core. V can advance across a Q/K window boundary.
    case = replace(BASE, batch=1, seq=6145, heads=(32,) * 3, compact=False, bnsd=True, interleaved=True)
    host = make_inputs(case)
    actual = call(move(host, device), case)
    packed = torch.cat(host[0].transpose(1, 2).unbind(-2), dim=2)
    inputs = move((packed, *host[1:5], list(case.heads)), device)
    exact(actual, call(inputs, replace(case, interleaved=False)), "cache window boundary")


@pytest.mark.parametrize("backend", ["native", "fake", "meta"])
def test_layout_contract(backend, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        op = getattr(torch.ops.mindiesd, OP)
        x = torch.ones((2, 5, 3, 128), dtype=torch.bfloat16, device=target)
        for counts, seq, expected in (([1, 1, 1], 5, (2, 5, 1, 128)), (None, 2, (2, 5, 128))):
            cache = x.new_ones((seq, 64))
            out = op(x, None, None, cache, cache, counts, 2, 1, output_bnsd=False)
            assert len(out) == 4 and out[3] is None
            assert all(t.shape == expected and t.is_contiguous() for t in out[:3])
        for batch in (0, 2):
            case = replace(BASE, batch=batch, heads=(5,) * 3, interleaved=True, dtype="bf16", norm_bf16_gain=True)
            inputs = move(make_inputs(case), target)
            metadata(call(inputs, case), case, inputs[0])
        cache = x.new_ones((2, 64))
        bad_layouts = (
            (x, []),
            (x[0], None),
            (x[:, :, :2].contiguous(), None),
            (x.transpose(0, 1), None),
            (x.unsqueeze(0), [1, 1, 1]),
            (x.new_empty((2, 129, 3, 128)), None),
        )
        for bad, counts in contract_cases(backend, bad_layouts):
            with pytest.raises(RuntimeError):
                op(bad, None, None, cache, cache, counts, 2, 1)


def test_950_kernel_signatures(device):
    assert_compiled_keys()


CACHE_ARGS = dict(split_sizes=None, norm_type=3, rope_mode=1, output_bnsd=False, norm_bf16_gain=True)


def test_k_cache_schema(device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    op = getattr(torch.ops.mindiesd, OP).default
    x = torch.ones((3, 8, 3, 128), device=device, dtype=torch.bfloat16)
    w = x.new_ones(128)
    c = torch.ones((3, 64), device=device, dtype=torch.float32)
    args = (x, w, w, c, c, None, 3, 1)
    attrs = dict(output_bnsd=False, rotary_dim=[32, 48, 48], norm_bf16_gain=True)
    legacy = eagle_split_norm_rope_concat_v2(*args, epsilon=1e-6, **attrs)
    assert len(legacy) == 3
    for mode in (None, 0, 1, 2):
        out = eagle_split_norm_rope_concat_v2(*args, epsilon=1e-6, **attrs, k_cache_mode=mode)
        native = op(*args, eps=1e-6, **attrs, k_cache_mode=mode)
        assert len(out) == (3 if mode is None else 4)
        assert len(native) == 4 and (native[3] is None) == (not mode)
        exact(out[:3], legacy, "K cache switch")
        exact(native, (*out, None) if mode is None else out, "V2 public versus native")


@pytest.mark.parametrize("backend", ["native", "meta", "fake"])
def test_k_cache_contract(backend, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        # Select a zero-length and a non-empty configuration for each dispatch backend.
        shapes = [(0, 32, [32, 48, 48]) if backend != "fake" else (0, 8, [32]), (3, 8, [32])]
        if backend == "native":
            shapes.insert(0, (0, 8, [32]))
        for seq, heads, widths in shapes:
            x = torch.ones((seq, heads, 3, 128), dtype=torch.bfloat16, device=target)
            w = x.new_ones(128)
            c = torch.ones((seq, sum(widths) // 2), dtype=torch.float32, device=target)
            args = (x, w, w, c, c)
            attrs = dict(**CACHE_ARGS, rotary_dim=widths, epsilon=1e-6)
            for mode in (None, 0, 1, 2):
                result = eagle_split_norm_rope_concat_v2(*args, **attrs, k_cache_mode=mode)
                case = replace(BASE, batch=0, seq=seq, heads=(heads,) * 3, dtype="bf16", k_cache_mode=mode)
                metadata(result, case, x)
            # Exercise all valid zero-length forms. Invalid attributes are independent of shape.
            if not seq:
                continue
            invalid_attrs = (
                dict(k_cache_mode=-1),
                dict(k_cache_mode=3),
                dict(norm_bf16_gain=False),
                dict(output_bnsd=True),
                dict(rope_mode=0),
                dict(rotary_dim=None),
                dict(rotary_dim=[16, 16]),
                dict(rotary_dim=[32, 48, 48] if widths == [32] else [32]),
                dict(rotary_dim=[96]),
                dict(epsilon=0.0),
            )
            for invalid in contract_cases(backend, invalid_attrs):
                with pytest.raises(RuntimeError):
                    eagle_split_norm_rope_concat_v2(*args, **(attrs | dict(k_cache_mode=0) | invalid))
            bad_inputs = (
                (x, w, w, c.bfloat16(), c.bfloat16()),
                (x, w.float(), w, c, c),
                (x.half(), w.half(), w.half(), c, c),
                (x.unsqueeze(0), w, w, c, c),
                (x, w, w, c.unsqueeze(0), c.unsqueeze(0)),
            )
            for bad in contract_cases(backend, bad_inputs):
                with pytest.raises(RuntimeError):
                    eagle_split_norm_rope_concat_v2(*bad, **attrs, k_cache_mode=2)
        with pytest.raises(RuntimeError):
            eagle_split_norm_rope_concat_v2(x.transpose(0, 1), w, w, c, c, **attrs, k_cache_mode=1)


@pytest.mark.parametrize("seq,h", [(25, 8), (129, 5), (33, 32)])
@pytest.mark.parametrize("fused", [False, True])
def test_k_cache_values(seq, h, fused, device):
    widths = [32] if seq == 25 else [32, 48, 48]
    case = replace(
        BASE,
        batch=0,
        seq=seq,
        heads=(h,) * 3,
        sections=tuple(widths),
        dtype="bf16",
        interleaved=True,
        norm_bf16_gain=True,
        fp32_phase=True,
        rope_fused=fused,
        eps=1e-6,
    )
    cpu = make_inputs(case)
    raw = cpu[0][:, :, 1, :]
    raw[0, 0, :2] = torch.tensor([-0.0, 0.0])
    inputs = move(cpu, device)
    orig = snapshot(inputs)
    baseline = move(call(inputs, case), "cpu")
    # A unit rotation exposes exactly the BF16 product, including the unrotated audio tail.
    identity = (*inputs[:3], torch.ones_like(inputs[3]), torch.zeros_like(inputs[4]), None)
    normalized = call(identity, case)[1].cpu()
    expected = raw.float() * torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + case.eps)
    compare((normalized, normalized, baseline[2]), (expected.bfloat16() * cpu[2],) * 2 + (baseline[2],))
    for mode in (1, 2, 0, 2, 1):
        current = replace(case, k_cache_mode=mode)
        result = call(inputs, current)
        check_outputs(result, current, inputs)
        exact(move(result[:3], "cpu"), baseline, "cache mode must preserve QKV")
        cache = result[3]
        if mode == 1:
            assert torch.equal(bits(cache.cpu()), bits(raw))
        elif mode == 2:
            assert torch.equal(cache.cpu(), normalized)
            if seq == 25:
                assert torch.equal(bits(cache.cpu()[..., 32:]), bits(baseline[1][..., 32:]))
        unchanged(inputs, orig)


@pytest.mark.parametrize("fused,expected", [(0, 0.0169677734375), (1, 0.01708984375)])
def test_k_cache_precision(fused, expected, device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    x = torch.ones((3, 5, 3, 128), dtype=torch.bfloat16)
    w = torch.ones(128, dtype=torch.bfloat16)
    w[0], w[16] = 0.08056640625, 0.031494140625
    cos = torch.full((3, 64), 0.5403022766113281)
    sin = torch.full_like(cos, 0.8414709568023682)
    args = move((x, w, w, cos, sin), device)

    def invoke(*tensors):
        return eagle_split_norm_rope_concat_v2(
            *tensors, **CACHE_ARGS, epsilon=1e-6, rotary_dim=[32, 48, 48], rope_fused=bool(fused), k_cache_mode=2
        )

    for fn in (invoke, torch.compile(invoke, backend="eager", fullgraph=True)):
        q, k, v, cache = move(fn(*args), "cpu")
        assert (q[..., 0] == expected).all() and (k[..., 0] == expected).all()
        assert torch.equal(cache, w.expand_as(cache)) and torch.equal(v, x[:, :, 2])


@pytest.mark.parametrize("widths", [[32], [32, 48, 48]])
@pytest.mark.parametrize("fused", [False, True])
def test_950_bf16_gain_rstd_boundary(widths, fused, device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    # The sum of squares is exact. Five heads exercise both the packed and tail paths.
    x = torch.full((1, 5, 3, 128), 115 / 64, device=device, dtype=torch.bfloat16)
    x[..., :64] = 28 / 64
    x[..., 64] = 233 / 64
    weight = x.new_ones(128)
    cos = torch.ones((1, sum(widths) // 2), device=device, dtype=torch.float32)
    args = (x, weight, weight, cos, torch.zeros_like(cos), None, 3, 1, widths)
    kwargs = dict(epsilon=1e-6, output_bnsd=False, rope_fused=fused)
    q, k, v, cache = eagle_split_norm_rope_concat_v2(*args, **kwargs, norm_bf16_gain=True, k_cache_mode=2)
    src = x[:, :, 0].contiguous().float()
    expected = (src * (src.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16()
    assert expected[0, 0, 0].item() == 0.328125
    exact((q, k, v, cache), (expected, expected, x[:, :, 2], expected), "BF16 gain rstd rounding")
    # Ordinary RMSNorm rounds to the adjacent BF16 value for the same input.
    q, k, _ = eagle_split_norm_rope_concat_v2(*args, **kwargs)
    assert torch.all(q[..., 0] == 0.326171875) and torch.all(k[..., 0] == 0.326171875)


def test_k_cache_gain_boundary(device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    # The gain product must be rounded after an already rounded BF16 normalized value.
    x = torch.ones((1, 8, 3, 128), device=device, dtype=torch.bfloat16)
    qw = x.new_ones(128)
    kw = x.new_full((128,), 1.03125)
    cos = torch.zeros((1, 16), device=device, dtype=torch.float32)
    sin = torch.ones_like(cos)
    _, k, _, cache = eagle_split_norm_rope_concat_v2(
        x, qw, kw, cos, sin, **CACHE_ARGS, epsilon=2.0, rotary_dim=[32], k_cache_mode=2
    )
    assert torch.all(cache == 0.59765625)
    assert torch.all(k[..., :16] == -0.59765625)
    assert torch.equal(bits(cache[..., 32:]), bits(k[..., 32:]))


def test_schema_and_public_call(device):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    op = getattr(torch.ops.mindiesd, OP).default
    legacy = getattr(torch.ops.mindiesd, V1).default

    assert_v2_schema(op, legacy)
    inputs = move(make_inputs(BASE), device)
    args = (*inputs, 3, 1, None, 1e-5, False)
    result = op(*args)
    assert result[3] is None
    exact(snapshot(result[:3]), legacy(*args), "explicit None")
    exact(
        snapshot(eagle_split_norm_rope_concat_v2(*inputs, 3, 1, output_bnsd=False, rotary_dim=list(BASE.sections))),
        op(*inputs, 3, 1, list(BASE.sections), 1e-5, False)[:3],
        "public keyword forwarding",
    )
    with pytest.raises((RuntimeError, TypeError)):
        op(*args, False)
    with pytest.raises((RuntimeError, TypeError), match="rotary_dim"):
        op(*inputs, 3, 1, 128)


@pytest.mark.parametrize(
    "backend,invalid",
    [(backend, row) for backend in ("native", "fake", "meta") for row in contract_cases(backend, INVALID)],
    ids=lambda value: value[0] if isinstance(value, tuple) else value,
)
def test_reject_invalid(backend, invalid, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _, parts, mode, dim, width, message = invalid
    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        x = torch.ones((3, 5, dim), device=target, dtype=torch.float16)
        cache = torch.ones((3, width), device=target, dtype=x.dtype)
        with pytest.raises(RuntimeError, match=message) as caught:
            getattr(torch.ops.mindiesd, OP)(x, None, None, cache, cache, [3, 1, 1], 2, mode, parts)
        assert str(caught.value)


@pytest.mark.parametrize(
    "backend,error",
    [
        (backend, error)
        for backend in ("native", "fake", "meta")
        for error in contract_cases(
            backend, ("missing-q", "missing-k", "zero-eps", "nan-eps", "underflow-eps", "q129", "k129", "v129")
        )
    ],
)
def test_inherited_invalid_arguments(backend, error, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    heads = [3, 1, 1]
    eps = 1e-5
    if error.endswith("129"):
        heads["qkv".index(error[0])] = 129
        message = r"each Q/K/V head count in \[1,128\]"
    elif error.endswith("eps"):
        eps = {"zero-eps": 0.0, "nan-eps": float("nan"), "underflow-eps": 1e-50}[error]
        message = "eps must be finite and positive"
    else:
        message = "required for norm_type=3"
    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        x = torch.ones((3, sum(heads), 128), device=target, dtype=torch.float16)
        qw = None if error == "missing-q" else x.new_ones((128,))
        kw = None if error == "missing-k" else x.new_ones((128,))
        cache = x.new_ones((3, 64))
        with pytest.raises(RuntimeError, match=message):
            getattr(torch.ops.mindiesd, OP)(x, qw, kw, cache, cache, heads, 3, 1, eps=eps, rotary_dim=[32, 48, 48])


@pytest.mark.parametrize("backend", ["fake", "meta"])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("case", [BASE, replace(BASE, dim=64, sections=(16, 32), mode=0, batch=0, bnsd=True)])
def test_registered_shape(backend, case, fused, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        inputs = move(make_inputs(case), "meta" if backend == "meta" else device)
        metadata(call(inputs, replace(case, rope_fused=fused)), case, inputs[0])


@pytest.mark.parametrize(
    "seq,groups,tbits,wbits,distribution",
    [
        (1, 1, 32, 32, "uniform"),
        (4, 3, 64, 64, "normal"),
        (5, 1, 64, 32, "normal"),
        (5, 3, 32, 64, "uniform"),
        (6, 3, 64, 32, "normal"),
        (61, 3, 32, 32, "uniform"),
    ],
)
def test_indexed_permutation(seq, groups, tbits, wbits, distribution, device, record_property):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    counts = {1: (0, 1, 0), 4: (2, 0, 2)}.get(seq, ())
    case = indexed_case(seq, groups, distribution, tbits, wbits, counts)
    host = make_inputs(case)
    x = host[0]
    # Preserve zero RMS, head-scale and signed-zero regressions in the same cases.
    x[0, :48] = x[0, :48].float() * torch.logspace(-5, 2, 48).unsqueeze(1)
    x[0, [0, 47]] = 0
    x[:, 48, 0] = -0.0
    cpu = verify(case, host, device, record_property)
    inputs = move(host, device)
    strict = eagle_split_norm_rope_concat_v2(
        *inputs[:6], token_indices=inputs[6], weight_indices=inputs[7], **case.attrs()
    )
    exact(move(strict, "cpu"), cpu, "strict and trusted mapping")
    exact(strict, grouped_reference(inputs), "grouped RMSNorm, inverse permutation and Half RoPE")
    alternate = eagle_split_norm_rope_concat_v2(
        *inputs[:6],
        token_indices=inputs[6],
        weight_indices=inputs[7] if groups == 3 else None,
        validate_indices=False,
        **case.attrs(),
    )
    exact(alternate, strict, "optional group index")


def test_indexed_independent_mappings(device):
    """Contiguous input runs can still change weight group on every output row."""
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    count = 1025
    ids = torch.arange(count, device=device)
    x = torch.ones((count, 72, 128), dtype=torch.bfloat16, device=device)
    x[:, 48:, 0] = ids[:, None].bfloat16()
    cos = torch.ones((count, 48), device=device)
    sin = torch.zeros_like(cos)
    gain = torch.tensor([1.0, 2.0, 3.0], device=device).view(3, 1).expand(3, 128).contiguous()
    for shift, order in enumerate((ids, ids.flip(0), ids)):
        modes = (ids + shift) % 3
        q, k, v = eagle_split_norm_rope_concat_v2(
            x,
            gain,
            -gain,
            cos,
            sin,
            [24] * 3,
            3,
            1,
            [96],
            1e-6,
            False,
            norm_out_fp32=True,
            token_indices=order,
            weight_indices=modes,
            validate_indices=False,
        )
        selected = gain.index_select(0, modes).bfloat16()[:, None].expand_as(q)
        exact((q, k, v), (selected, -selected, x[:, 48:].index_select(0, order)), "independent mappings")


@pytest.mark.parametrize("backend", ["native", "fake", "meta"])
def test_indexed_contract(backend, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        x = torch.ones((3, 72, 128), dtype=torch.bfloat16, device=target)
        gamma = x.new_ones((3, 128), dtype=torch.float32)
        phase = gamma.new_ones((3, 48))
        ids = torch.arange(3, dtype=torch.int64, device=target)

        def invoke(**changes):
            return invoke_indexed(x, gamma, phase, ids, **changes)

        result = invoke()
        assert len(result) == 4 and result[3] is None
        assert all(y.shape == (3, 24, 128) and y.dtype == x.dtype for y in result[:3])
        invalid = indexed_invalid_inputs(x, gamma, phase, ids)
        for change in contract_cases(backend, invalid):
            with pytest.raises(RuntimeError):
                invoke(validate_indices=False, **change)
        if backend == "native":
            for values in ([0, 1, 1], [-1, 1, 2], [0, 1, 3], [0, 1, 2**32 + 2]):
                bad = ids.new_tensor(values)
                with pytest.raises(RuntimeError, match="token_indices"):
                    invoke(token_indices=bad)
                if values[-1] != 1:
                    with pytest.raises(RuntimeError, match="weight_indices"):
                        invoke(weight_indices=bad, norm_query_weight=gamma[0], norm_key_weight=gamma[0])

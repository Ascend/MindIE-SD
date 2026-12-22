#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Keep all operator cases in the single pytest entry required by this suite.
# pylint: disable=too-many-lines

import itertools
import math
import os
import sys

import pytest
import torch

from tests.ops.a3_device import verify_selected_die
from tests.ops.device_support import current_device_family, init_test_device, require_support

from tests.ops.eagle_split_norm_rope_concat.eagle_split_norm_rope_concat_accuracy_common import (
    call_dut,
    compare,
    golden,
    inputs_to_cpu,
    log_inputs,
    make_inputs,
)


@pytest.fixture(scope="module", name="device")
def device_fixture():
    if os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU":
        pytest.skip("eagle_split_norm_rope_concat requires an NPU")
    selected = init_test_device()
    if current_device_family() == "A3":
        verify_selected_die(selected.index)
    import mindiesd  # noqa: F401

    print(f"selected={selected} ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!r}")
    return selected


@pytest.mark.parametrize("dtype,rope,compact", [(torch.float16, 0, True), (torch.bfloat16, 1, False)])
@pytest.mark.parametrize("sequence", [7, 8])
def test_head64_token_groups(device, supported_soc, dtype, rope, compact, sequence):
    heads = (80, 20, 20) if sequence == 8 else (64, 16, 16)
    inputs = make_inputs((2, sequence, sum(heads), 64), heads, 48, dtype, device, "normal", compact=compact)
    attrs = dict(rotary_dim=48, rope_type=rope, output_bnsd=sequence == 7, norm_out_fp32=sequence == 8)
    actual = call_dut(inputs, **attrs)
    compare(tuple(t.cpu() for t in actual), golden(inputs_to_cpu(inputs), **attrs))


@pytest.fixture(scope="module", name="device_950")
def device_950_fixture(device):
    family = require_support("eagle_split_norm_rope_concat")
    if family != "A5":
        pytest.skip(f"Ascend 950 tests require A5, selected {family}")
    return device


@pytest.fixture(scope="module", name="supported_soc")
def supported_soc_fixture(device):
    require_support("eagle_split_norm_rope_concat", kind="positive")


@pytest.fixture(scope="module", name="device_910b")
def device_910b_fixture(device):
    family = require_support("eagle_split_norm_rope_concat")
    if family not in ("A2", "A3"):
        pytest.skip(f"Paired-store tests require A2 or A3, selected {family}")
    return device


@pytest.fixture(scope="module", name="registered_op")
def registered_op_fixture(device):
    return torch.ops.mindiesd.eagle_split_norm_rope_concat.default


# Shared 910B/950 regression matrix: 38 accuracy cases and 62 interface checks.
@pytest.mark.parametrize(
    "distribution,dtype,rotary_dim,rope_type,norm_type,output_bnsd,rank,rope_rank,shared",
    [
        ("uniform", torch.float16, 32, 0, 2, False, 3, 2, True),
        ("normal", torch.bfloat16, 32, 1, 3, True, 4, 2, True),
        ("normal", torch.float16, 64, 0, 3, True, 4, 3, False),
        ("uniform", torch.bfloat16, 64, 1, 2, False, 4, 3, True),
        ("uniform", torch.bfloat16, 96, 0, 3, False, 4, 4, False),
        ("normal", torch.float16, 96, 1, 2, True, 4, 4, True),
        ("normal", torch.bfloat16, 128, 0, 2, True, 4, 3, True),
        ("uniform", torch.float16, 128, 1, 3, False, 4, 4, False),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_compact_cache_matches_expanded(
    device,
    distribution,
    dtype,
    rotary_dim,
    rope_type,
    norm_type,
    output_bnsd,
    rank,
    rope_rank,
    shared,
):
    shape = (3, 12, 128) if rank == 3 else (2, 3, 12, 128)
    compact = list(
        make_inputs(shape, (8, 2, 2), rotary_dim, dtype, device, distribution, rope_rank=rope_rank, compact=True)
    )
    if shared and rope_rank > 2:
        compact[3:5] = [cache[:1].contiguous() for cache in compact[3:5]]
    if norm_type == 2:
        compact[1] = compact[2] = None
    attrs = dict(rotary_dim=rotary_dim, rope_type=rope_type, norm_type=norm_type, output_bnsd=output_bnsd)
    expected = golden(inputs_to_cpu(compact), **attrs)
    actual = tuple(x.cpu() for x in call_dut(compact, **attrs))
    compare(actual, expected)
    # Construct the explicitly equivalent full-width cache, not an input-format workaround.
    expanded = list(compact)
    for index in (3, 4):
        cache = compact[index].cpu()
        full = torch.cat((cache, cache), dim=-1) if rope_type == 1 else cache.repeat_interleave(2, dim=-1)
        expanded[index] = full.to(device)
    full_outputs = tuple(x.cpu() for x in call_dut(expanded, **attrs))
    compare(full_outputs, expected)
    for half_out, full_out in zip(actual, full_outputs):
        assert torch.equal(half_out.view(torch.int16), full_out.view(torch.int16)), "Cache encodings must agree bitwise"


@pytest.mark.parametrize(
    "rotary_dim,rope_type,compact,backend",
    [
        (32, 0, True, "fake"),
        (64, 1, False, "meta"),
        (96, 0, True, "meta"),
        (128, 1, False, "fake"),
    ],
)
def test_cache_width_fake_and_meta(device, registered_op, rotary_dim, rope_type, compact, backend):
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = device if backend == "fake" else "meta"
        qkv = torch.empty((2, 3, 12, 128), dtype=torch.bfloat16, device=target)
        width = rotary_dim // 2 if compact else rotary_dim
        cache = torch.empty((2, 3, 1, width), dtype=qkv.dtype, device=target)
        outputs = registered_op(
            qkv, None, None, cache, cache, [8, 2, 2], norm_type=2, rope_type=rope_type, rotary_dim=rotary_dim
        )
        for output, heads in zip(outputs, (8, 2, 2)):
            assert output.shape == (2, heads, 3, 128)
            assert output.dtype == qkv.dtype and output.device == qkv.device
            assert output.is_contiguous()


@pytest.mark.parametrize(
    "backend,width,sin_width",
    [
        ("real", 47, 47),
        ("fake", 49, 49),
        ("meta", 64, 64),
        ("real", 48, 96),
        ("fake", 96, 48),
    ],
)
def test_rejects_invalid_cache_width(device, registered_op, backend, width, sin_width):
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        qkv = torch.empty((1, 6, 128), dtype=torch.bfloat16, device=target)
        cos = torch.empty((1, width), dtype=qkv.dtype, device=target)
        sin = torch.empty((1, sin_width), dtype=qkv.dtype, device=target)
        with pytest.raises(RuntimeError):
            registered_op(qkv, None, None, cos, sin, [2, 2, 2], norm_type=2, rope_type=0, rotary_dim=96)


@pytest.mark.parametrize(
    "distribution,norm_type,dtype,heads,batch,seq,rank,rotary_dim,rope_type,output_bnsd",
    [
        ("uniform", 2, torch.bfloat16, (2, 2, 2), 1, 1, 3, 96, 1, False),
        ("normal", 3, torch.float16, (8, 2, 2), 1, 16, 3, 128, 0, True),
        ("uniform", 3, torch.bfloat16, (8, 1, 1), 2, 17, 4, 64, 0, False),
        ("normal", 2, torch.float16, (2, 2, 2), 2, 17, 4, 32, 1, True),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_accuracy(
    device,
    distribution,
    norm_type,
    dtype,
    heads,
    batch,
    seq,
    rank,
    rotary_dim,
    rope_type,
    output_bnsd,
):
    shape = (seq, sum(heads), 128) if rank == 3 else (batch, seq, sum(heads), 128)
    inputs = list(make_inputs(shape, heads, rotary_dim, dtype, device, distribution, rope_rank=rank))
    if norm_type == 2:
        inputs[1] = inputs[2] = None
    attrs = dict(norm_type=norm_type, rotary_dim=rotary_dim, rope_type=rope_type, output_bnsd=output_bnsd)
    expected = golden(inputs_to_cpu(inputs), **attrs)
    actual = call_dut(inputs, **attrs)
    compare(tuple(x.cpu() for x in actual), expected)


@pytest.mark.parametrize(
    "dim",
    [
        64,
        129,
    ],
)
def test_rejects_unsupported_head_dim(device, dim):
    inputs = make_inputs((1, 6, dim), (2, 2, 2), 32, torch.bfloat16, device, "uniform")
    with pytest.raises(RuntimeError, match="head_dim must be 128"):
        call_dut(inputs, rotary_dim=32)


@pytest.mark.parametrize(
    "distribution,dtype,heads,output_bnsd,compact",
    [
        ("uniform", torch.float16, 15, False, True),
        ("normal", torch.bfloat16, 16, True, False),
        ("normal", torch.float16, 17, False, False),
        ("uniform", torch.bfloat16, 63, True, True),
        ("uniform", torch.float16, 64, True, False),
        ("normal", torch.bfloat16, 65, False, True),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_interleave_r96_gather_boundaries(device, distribution, dtype, heads, output_bnsd, compact):
    inputs = make_inputs((1, 3 * heads, 128), (heads, heads, heads), 96, dtype, device, distribution, compact=compact)
    attrs = dict(rope_type=0, rotary_dim=96, output_bnsd=output_bnsd)
    actual = tuple(x.cpu() for x in call_dut(inputs, **attrs))
    expected = golden(inputs_to_cpu(inputs), **attrs)
    compare(actual, expected)
    # Check the suffix separately so a prefix error cannot obscure the R=96 boundary.
    compare(tuple(x[..., 96:].contiguous() for x in actual), tuple(x[..., 96:].contiguous() for x in expected))


@pytest.mark.parametrize(
    "rope_type,norm_type,compact,dtype,rounded,direct",
    [
        (0, 2, True, torch.float16, 0.79345703125, 0.7939453125),
        (1, 3, False, torch.bfloat16, 0.796875, 0.79296875),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_norm_output_precision(device, rope_type, norm_type, compact, dtype, rounded, direct):
    inputs = make_inputs((1, 6, 128), (2, 2, 2), 96, dtype, device, "uniform", compact=compact)
    inputs[0].fill_(1)
    inputs[1].fill_(1)
    inputs[2].fill_(1)
    inputs[3].fill_(1.375)
    inputs[4].zero_()
    # Pass every legacy positional argument, including output_bnsd.
    op = torch.ops.mindiesd.eagle_split_norm_rope_concat
    args = (*inputs, norm_type, rope_type, 96, 2.0, False)
    for options, expected in (({}, rounded), ({"norm_out_fp32": False}, rounded), ({"norm_out_fp32": True}, direct)):
        query, key, value = op(*args, **options)
        for output in (query, key):
            prefix = output[..., :96]
            assert torch.equal(prefix, torch.full_like(prefix, expected))
        assert torch.equal(value, inputs[0][:, -2:])
    with pytest.raises((RuntimeError, TypeError)):
        op(*args, True)


@pytest.mark.parametrize(
    "rope_type,rope_rank,distribution,compact",
    [
        (0, 2, "uniform", False),
        (0, 4, "normal", True),
        (1, 4, "uniform", False),
        (1, 2, "normal", True),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_resident_rope_reused_across_head_tiles(device, rope_type, rope_rank, distribution, compact):
    inputs = make_inputs(
        (2, 1, 4098, 128), (4096, 1, 1), 96, torch.bfloat16, device, distribution, rope_rank=rope_rank, compact=compact
    )
    attrs = dict(rope_type=rope_type, rotary_dim=96, output_bnsd=True)
    if current_device_family() == "A5":
        with pytest.raises(RuntimeError, match=r"each Q/K/V head count in \[1,128\]"):
            call_dut(inputs, **attrs)
        return
    actual = tuple(x.cpu() for x in call_dut(inputs, **attrs))
    compare(actual, golden(inputs_to_cpu(inputs), **attrs))


@pytest.mark.usefixtures("supported_soc")
def test_zero_input(device):
    inputs = make_inputs((1, 6, 128), (2, 2, 2), 96, torch.bfloat16, device, "uniform")
    inputs[0].zero_()
    compare(tuple(x.cpu() for x in call_dut(inputs)), golden(inputs_to_cpu(inputs)))


@pytest.mark.parametrize(
    "distribution,rope_type,dtype,seq,heads,rotary_dim,output_bnsd,compact",
    [
        pytest.param("uniform", 0, torch.float16, 1, (130, 65, 65), 128, False, False, id="fp16-idle-cores-r128-snd"),
        pytest.param("normal", 1, torch.bfloat16, 129, (56, 56, 56), 96, True, True, id="bf16-h56-r96-bnsd"),
        pytest.param("uniform", 1, torch.bfloat16, 129, (130, 65, 65), 32, False, False, id="bf16-gqa-r32-snd"),
        pytest.param("normal", 0, torch.float16, 81, (512, 1, 1), 64, True, True, id="fp16-mqa-r64-bnsd"),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_pipeline_reuse(device, distribution, rope_type, dtype, seq, heads, rotary_dim, output_bnsd, compact):
    # Include idle K/V cores, repeated buffer reuse, and a one-head final tile.
    attrs = dict(rotary_dim=rotary_dim, rope_type=rope_type, output_bnsd=output_bnsd)
    for seed in (20261017, 20261018):
        inputs = make_inputs(
            (seq, sum(heads), 128), heads, rotary_dim, dtype, device, distribution, seed=seed, compact=compact
        )
        if max(heads) > 128 and current_device_family() == "A5":
            with pytest.raises(RuntimeError, match=r"each Q/K/V head count in \[1,128\]"):
                call_dut(inputs, **attrs)
            continue
        expected = golden(inputs_to_cpu(inputs), **attrs)
        actual = tuple(x.cpu() for x in call_dut(inputs, **attrs))
        compare(actual, expected)
        assert torch.equal(actual[2].view(torch.int16), expected[2].view(torch.int16)), "V bits must be preserved"
        repeated = tuple(x.cpu() for x in call_dut(inputs, **attrs))
        for first, second in zip(actual, repeated):
            assert torch.equal(first.view(torch.int16), second.view(torch.int16)), (
                "Repeated outputs must be bitwise equal"
            )


@pytest.mark.parametrize(
    "dtype,heads,rotary,rope,layout,compact,distribution",
    [
        (torch.bfloat16, (56, 56, 56), 96, 1, False, False, "normal"),
        (torch.bfloat16, (56, 56, 56), 96, 0, True, True, "uniform"),
        (torch.float16, (56, 56, 56), 128, 0, False, False, "normal"),
        (torch.float16, (56, 56, 56), 32, 1, True, True, "uniform"),
        (torch.bfloat16, (55, 55, 55), 64, 0, True, True, "normal"),
        (torch.float16, (57, 57, 57), 96, 0, True, True, "uniform"),
        (torch.bfloat16, (112, 56, 56), 96, 1, False, False, "normal"),
        (torch.float16, (7, 1, 1), 32, 0, False, True, "uniform"),
    ],
)
@pytest.mark.parametrize("seq", [1, 2, 3, 128, 129])
def test_910b_paired_output_rotation(device_910b, dtype, heads, rotary, rope, layout, compact, distribution, seq):
    # 55 heads need Brcb padding; 57+ heads retain the original 64-head capacity.
    # S=1/3/129 exercises per-batch tails; S=2/128 exercises complete 512-byte BNSD bursts.
    inputs = make_inputs(
        (2, seq, sum(heads), 128),
        heads,
        rotary,
        dtype,
        "cpu",
        distribution,
        rope_rank=4 if seq in (3, 129) else 2,
        compact=compact,
    )
    value = inputs[0][:, :, sum(heads[:2]) :, :]
    value[..., 0] = -0.0
    value[..., 1] = 0.0
    attrs = dict(norm_type=3, rope_type=rope, rotary_dim=rotary, output_bnsd=layout)
    expected = golden(inputs, **attrs)
    device_inputs = _to_device(inputs, device_910b)
    first = None
    for _ in range(3):
        actual = tuple(output.cpu() for output in call_dut(device_inputs, **attrs))
        compare(actual, expected)
        assert torch.equal(actual[2].view(torch.int16), expected[2].view(torch.int16)), "V bits must be preserved"
        if first is not None:
            for previous, current in zip(first, actual):
                assert torch.equal(previous.view(torch.int16), current.view(torch.int16)), "Output reuse changed bits"
        first = actual


@pytest.mark.parametrize("output_bnsd", [False, True])
@pytest.mark.usefixtures("supported_soc")
def test_value_signed_zero_bits(device, output_bnsd):
    inputs = make_inputs((1, 6, 128), (2, 2, 2), 96, torch.bfloat16, device, "uniform")
    inputs[0][:, 4:, :].fill_(-0.0)
    expected = inputs[0][:, 4:, :].cpu().contiguous()
    # Inspect storage on CPU so an NPU signbit implementation cannot affect this copy test.
    assert bool((expected.view(torch.int16) == -32768).all()), "Input must contain BF16 negative zero (0x8000)"
    if output_bnsd:
        expected = expected.unsqueeze(0).transpose(1, 2).contiguous()
    value = call_dut(inputs, output_bnsd=output_bnsd)[2].cpu()
    assert value.dtype == expected.dtype and value.shape == expected.shape
    assert value.is_contiguous()
    assert torch.equal(value.view(torch.int16), expected.view(torch.int16)), "V must preserve negative-zero bits"


@pytest.mark.parametrize("rope_type", [0, 1])
@pytest.mark.usefixtures("supported_soc")
def test_tail_is_normalized_but_not_rotated(device, rope_type):
    inputs = list(make_inputs((17, 12, 128), (8, 2, 2), 96, torch.bfloat16, device, "uniform"))
    first = call_dut(inputs, rope_type=rope_type)
    compare(tuple(x.cpu() for x in first), golden(inputs_to_cpu(inputs), rope_type=rope_type))
    inputs[3].fill_(3)
    inputs[4].fill_(-2)
    second = call_dut(inputs, rope_type=rope_type)
    compare(tuple(x.cpu() for x in second), golden(inputs_to_cpu(inputs), rope_type=rope_type))
    for before, after in zip(first[:2], second[:2]):
        assert torch.equal(before[..., 96:], after[..., 96:]), "RoPE must not alter the normalized suffix"
    assert torch.equal(first[2], second[2])


@pytest.mark.parametrize(
    "norm_type,dim,rope_type,batched,compact",
    [
        (2, 128, 0, False, True),
        (3, 128, 1, True, False),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_full_rope_and_bnsd_defaults(device, norm_type, dim, rope_type, batched, compact):
    shape = (2, 17, 12, dim) if batched else (17, 12, dim)
    inputs = list(make_inputs(shape, (8, 2, 2), dim, torch.bfloat16, device, "normal", compact=compact))
    if norm_type == 2:
        inputs[1] = inputs[2] = None
    attrs = dict(norm_type=norm_type, rope_type=rope_type)
    # Call the public schema directly so fixture defaults cannot mask API defaults.
    actual = torch.ops.mindiesd.eagle_split_norm_rope_concat(*inputs, **attrs)
    expected = golden(inputs_to_cpu(inputs), rotary_dim=None, output_bnsd=True, **attrs)
    compare(tuple(x.cpu() for x in actual), expected)
    explicit = torch.ops.mindiesd.eagle_split_norm_rope_concat(*inputs, rotary_dim=dim, output_bnsd=True, **attrs)
    for default, specified in zip(actual, explicit):
        assert torch.equal(default.cpu().view(torch.int16), specified.cpu().view(torch.int16))


@pytest.mark.parametrize(
    "dim,rope_type,missing_weights",
    [
        (128, 0, (1,)),
        (128, 1, (2,)),
        (128, 0, (1, 2)),
    ],
)
@pytest.mark.usefixtures("supported_soc")
def test_unweighted_rmsnorm_ignores_supplied_weights(device, dim, rope_type, missing_weights):
    inputs = list(make_inputs((17, 12, dim), (8, 2, 2), 32, torch.bfloat16, device, "normal"))
    attrs = dict(norm_type=2, rope_type=rope_type, rotary_dim=32, output_bnsd=False)
    with_weights = call_dut(inputs, **attrs)
    for index in missing_weights:
        inputs[index] = None
    without_weights = call_dut(inputs, **attrs)
    expected = golden(inputs_to_cpu(inputs), **attrs)
    compare(tuple(x.cpu() for x in without_weights), expected)
    for first, second in zip(with_weights, without_weights):
        assert torch.equal(first.cpu().view(torch.int16), second.cpu().view(torch.int16))


@pytest.mark.parametrize(
    "norm_type",
    [
        0,
        9,
    ],
)
def test_unsupported_norm_type(device, norm_type):
    inputs = make_inputs((1, 6, 128), (2, 2, 2), 96, torch.bfloat16, device, "uniform")
    with pytest.raises(RuntimeError, match="norm_type"):
        call_dut(inputs, norm_type=norm_type)


@pytest.mark.parametrize("weight_index", [1, 2])
def test_affine_rmsnorm_requires_weights(device, weight_index):
    inputs = list(make_inputs((1, 6, 128), (2, 2, 2), 96, torch.bfloat16, device, "uniform"))
    inputs[weight_index] = None
    with pytest.raises(RuntimeError, match="required for norm_type=3"):
        call_dut(inputs, norm_type=3)


@pytest.mark.parametrize(
    "case,message",
    [
        ("head_empty", "three"),
        ("head_zero", "each head count"),
        ("head_large", "each head count"),
        ("head_sum", "sum to Htotal"),
        ("head_gqa", "Hk=Hv"),
        ("head_divisibility", "divisible"),
        ("qkv_rank", "qkv must be"),
        ("qkv_empty", "numel"),
        ("qkv_dtype", "float16 or bfloat16"),
        ("qkv_noncontiguous", "contiguous"),
        ("dim_alignment", "head_dim"),
        ("weight_shape", "shape"),
        ("weight_dtype", "same dtype"),
        ("weight_device", "same NPU"),
        ("rope_shape", "identical shapes"),
        ("rope_sequence", "sequence"),
        ("rope_batch", "batch"),
        ("rope_head", "head dimension"),
        ("rope_width", "last dimension"),
        ("rotary_small", "rotary_dim"),
        ("rotary_large", "rotary_dim"),
        ("rotary_alignment", "rotary_dim"),
        ("rope_type", "rope_type"),
        ("eps_zero", "eps"),
        ("eps_nan", "eps"),
        ("eps_underflow", "eps"),
    ],
)
def test_invalid_parameters(device, case, message):
    inputs = list(make_inputs((17, 12, 128), (8, 2, 2), 96, torch.bfloat16, device, "uniform"))
    attrs = {}
    if case.startswith("head_"):
        inputs[5] = {
            "head_empty": [],
            "head_zero": [12, 0, 0],
            "head_large": [13, 1, 1],
            "head_sum": [7, 2, 2],
            "head_gqa": [7, 2, 3],
            "head_divisibility": [2, 5, 5],
        }[case]
    elif case == "qkv_rank":
        inputs[0] = torch.empty((12, 128), dtype=torch.bfloat16, device=device)
    elif case == "qkv_empty":
        inputs[0] = torch.empty((0, 12, 128), dtype=torch.bfloat16, device=device)
    elif case == "qkv_dtype":
        inputs[0] = torch.empty((17, 12, 128), dtype=torch.float32, device=device)
    elif case == "qkv_noncontiguous":
        inputs[0] = torch.empty((17, 12, 256), dtype=torch.bfloat16, device=device)[..., ::2]
    elif case == "dim_alignment":
        inputs[0] = torch.empty((17, 12, 127), dtype=torch.bfloat16, device=device)
    elif case == "weight_shape":
        inputs[1] = torch.empty((1, 128), dtype=torch.bfloat16, device=device)
    elif case == "weight_dtype":
        inputs[1] = torch.empty(128, dtype=torch.float32, device=device)
    elif case == "weight_device":
        inputs[1] = torch.empty(128, dtype=torch.bfloat16, device="cpu")
    elif case == "rope_shape":
        inputs[4] = torch.empty((1, 17, 96), dtype=torch.bfloat16, device=device)
    elif case.startswith("rope_") and case != "rope_type":
        shape = {
            "rope_sequence": (16, 96),
            "rope_batch": (2, 17, 96),
            "rope_head": (1, 17, 2, 96),
            "rope_width": (17, 128),
        }[case]
        inputs[3] = torch.empty(shape, dtype=torch.bfloat16, device=device)
        inputs[4] = torch.empty(shape, dtype=torch.bfloat16, device=device)
    elif case.startswith("rotary_"):
        attrs["rotary_dim"] = {"rotary_small": 0, "rotary_large": 160, "rotary_alignment": 94}[case]
    elif case == "rope_type":
        attrs["rope_type"] = 2
    else:
        attrs["eps"] = {"eps_zero": 0, "eps_nan": float("nan"), "eps_underflow": 1e-100}[case]
    if case in ("head_gqa", "head_divisibility") and current_device_family() == "A5":
        actual = tuple(value.cpu() for value in call_dut(inputs, **attrs))
        compare(actual, golden(inputs_to_cpu(inputs), **attrs))
        return
    with pytest.raises(RuntimeError, match=message):
        call_dut(inputs, **attrs)


def test_dispatcher_contract(registered_op):
    schema = registered_op._schema
    assert [arg.name for arg in schema.arguments] == [
        "qkv",
        "norm_query_weight",
        "norm_key_weight",
        "rope_cos",
        "rope_sin",
        "head_counts",
        "norm_type",
        "rope_type",
        "rotary_dim",
        "eps",
        "output_bnsd",
        "norm_out_fp32",
        "num_head_partitions",
    ]
    assert [arg.kwarg_only for arg in schema.arguments] == [False] * 11 + [True, True]
    assert not schema.arguments[6].has_default_value()
    assert not schema.arguments[7].has_default_value()
    assert [arg.default_value for arg in schema.arguments[8:]] == [None, 1e-5, True, False, 1]
    assert len(schema.returns) == 3
    assert str(schema.arguments[5].type) == "List[int]"
    assert torch.Tag.dynamic_output_shape not in registered_op.tags
    qkv = torch.empty((17, 24, 128), dtype=torch.float16, device="meta")
    cache = qkv.new_empty((17, 128))
    with pytest.raises(RuntimeError, match="positional|argument"):
        registered_op(qkv, None, None, cache, cache, [12, 4, 8], 2, 1, None, 1e-5, False, 4, norm_out_fp32=False)


@pytest.mark.parametrize(
    "dim",
    [
        32,
        256,
    ],
)
def test_fake_rejects_unsupported_head_dim(device, registered_op, dim):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((1, 6, dim), dtype=torch.bfloat16, device=device)
        cache = torch.empty((1, 32), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError, match="head_dim must be 128"):
            registered_op(qkv, None, None, cache, cache, [2, 2, 2], norm_type=2, rope_type=0, rotary_dim=32)


@pytest.mark.parametrize(
    "eps",
    [
        1e-100,
        1e100,
        -1e-5,
    ],
)
def test_fake_rejects_invalid_float32_eps(device, registered_op, eps):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((17, 12, 128), dtype=torch.bfloat16, device=device)
        heads = [8, 2, 2]
        weight = torch.empty(128, dtype=qkv.dtype, device=qkv.device)
        cache = torch.empty((17, 96), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError, match="eps must be finite and positive after conversion to float32"):
            registered_op(qkv, weight, weight, cache, cache, heads, norm_type=3, rope_type=1, rotary_dim=96, eps=eps)


@pytest.mark.parametrize(
    "batched,output_bnsd,eps,heads",
    [
        (False, False, 1e-5, [2, 2, 2]),
        (False, True, 2.0**-149, [8, 2, 2]),
        (True, False, float.fromhex("0x1.fffffep127"), [8, 1, 1]),
        (True, True, 1e-5, [4, 4, 4]),
    ],
)
def test_fake_explicit_heads(device, registered_op, batched, output_bnsd, eps, heads):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # No ShapeEnv or data-dependent output-shape opt-in is needed for integer heads.
    with FakeTensorMode():
        shape = (2, 17, sum(heads), 128) if batched else (17, sum(heads), 128)
        qkv = torch.empty(shape, dtype=torch.bfloat16, device=device)
        weight = torch.empty(128, dtype=qkv.dtype, device=qkv.device)
        cache = torch.empty((17, 96), dtype=qkv.dtype, device=qkv.device)
        query, key, value = registered_op(
            qkv,
            weight,
            weight,
            cache,
            cache,
            heads,
            norm_type=3,
            rope_type=1,
            rotary_dim=96,
            eps=eps,
            output_bnsd=output_bnsd,
        )
        head_axis = 1 if output_bnsd else -2
        assert [output.shape[head_axis] for output in (query, key, value)] == heads
        for output in (query, key, value):
            assert output.dtype == qkv.dtype and output.device == qkv.device
            assert output.is_contiguous()
            assert output.shape[-1] == 128
            assert output.shape[-2 if output_bnsd else -3] == 17
            assert output.ndim == (4 if batched or output_bnsd else 3)
            if output_bnsd:
                assert output.shape[0] == (2 if batched else 1)


@pytest.mark.parametrize(
    "norm_type,rope_type,compact",
    [
        (2, 0, False),
        (3, 1, True),
    ],
)
def test_fake_omitted_rotary_dim_uses_full_head(device, registered_op, norm_type, rope_type, compact):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((17, 12, 128), dtype=torch.bfloat16, device=device)
        heads = [8, 2, 2]
        weight = torch.empty(128, dtype=qkv.dtype, device=qkv.device) if norm_type == 3 else None
        cache = torch.empty((17, 64 if compact else 128), dtype=qkv.dtype, device=qkv.device)
        outputs = registered_op(qkv, weight, weight, cache, cache, heads, norm_type=norm_type, rope_type=rope_type)
        assert all(output.shape[-1] == 128 for output in outputs)
        assert all(output.ndim == 4 and output.shape[0] == 1 and output.shape[2] == 17 for output in outputs)
        short_cache = torch.empty((17, 96), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError):
            registered_op(
                qkv, weight, weight, short_cache, short_cache, heads, norm_type=norm_type, rope_type=rope_type
            )


@pytest.mark.parametrize("missing", ["norm_type", "rope_type"])
def test_modes_are_required(registered_op, missing):
    tensor = torch.empty(0)
    attrs = {"norm_type": 3, "rope_type": 1}
    del attrs[missing]
    with pytest.raises(RuntimeError, match=missing):
        registered_op(tensor, tensor, tensor, tensor, tensor, [8, 2, 2], **attrs)


@pytest.mark.parametrize(
    "norm_type",
    [
        4,
    ],
)
def test_fake_rejects_unsupported_norm_type(device, registered_op, norm_type):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((17, 12, 128), dtype=torch.bfloat16, device=device)
        heads = [8, 2, 2]
        cache = torch.empty((17, 128), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError, match="norm_type"):
            registered_op(qkv, None, None, cache, cache, heads, norm_type=norm_type, rope_type=1)


@pytest.mark.parametrize(
    "rope_type",
    [
        -1,
    ],
)
def test_fake_rejects_invalid_rope_type(device, registered_op, rope_type):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((17, 12, 128), dtype=torch.bfloat16, device=device)
        heads = [8, 2, 2]
        cache = torch.empty((17, 128), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError, match="rope_type"):
            registered_op(qkv, None, None, cache, cache, heads, norm_type=2, rope_type=rope_type)


@pytest.mark.parametrize(
    "heads,message",
    [
        ([], "three"),
        ([2, 5, 5], "divisible"),
    ],
)
def test_fake_rejects_invalid_heads(device, registered_op, heads, message):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty((17, 12, 128), dtype=torch.bfloat16, device=device)
        cache = torch.empty((17, 128), dtype=qkv.dtype, device=qkv.device)
        if heads == [2, 5, 5] and current_device_family() == "A5":
            outputs = registered_op(qkv, None, None, cache, cache, heads, norm_type=2, rope_type=1)
            assert [out.shape[1] for out in outputs] == heads
            return
        with pytest.raises(RuntimeError, match=message):
            registered_op(qkv, None, None, cache, cache, heads, norm_type=2, rope_type=1)


@pytest.mark.parametrize("output_bnsd", [False, True])
def test_meta_output_shapes(registered_op, output_bnsd):
    qkv = torch.empty((2, 17, 12, 128), dtype=torch.bfloat16, device="meta")
    cache = torch.empty((17, 128), dtype=qkv.dtype, device="meta")
    outputs = registered_op(qkv, None, None, cache, cache, [8, 2, 2], 2, 1, None, 1e-5, output_bnsd, norm_out_fp32=True)
    for output, heads in zip(outputs, (8, 2, 2)):
        assert output.shape == ((2, heads, 17, 128) if output_bnsd else (2, 17, heads, 128))
        assert output.device.type == "meta"
        assert output.is_contiguous()


def test_fake_preserves_symbolic_input_dimensions(registered_op):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    mode = FakeTensorMode(shape_env=ShapeEnv(allow_dynamic_output_shape_ops=False))
    qkv = mode.from_tensor(torch.empty((2, 17, 12, 128), dtype=torch.bfloat16), static_shapes=False)
    cache = mode.from_tensor(torch.empty((17, 128), dtype=torch.bfloat16), static_shapes=False)
    with mode:
        outputs = registered_op(qkv, None, None, cache, cache, [8, 2, 2], norm_type=2, rope_type=1)
    for output, heads in zip(outputs, (8, 2, 2)):
        assert output.shape[1] == heads
        for out_axis, in_axis in ((0, 0), (2, 1)):
            assert isinstance(output.shape[out_axis], torch.SymInt)
            assert output.shape[out_axis].node.expr == qkv.shape[in_axis].node.expr


def _probe_inputs(dtype, *, heads=(7, 1, 1), seq=3, rotary_dim=96, compact=False, rope_rank=4, shared=False):
    """Generate exact CPU inputs with distinct lane, token, head, and batch data.

    The scheduling probes use at most 2*33*260*128 elements (4.2 MiB at 16 bits);
    no production-size allocation or random-device dependency is needed.
    """
    batch, dim = 2, 128
    width = rotary_dim // 2 if compact else rotary_dim
    lanes = torch.arange(dim, dtype=torch.float32)
    tokens = torch.arange(batch * seq, dtype=torch.float32).reshape(batch, seq, 1, 1)
    head = torch.arange(sum(heads), dtype=torch.float32).reshape(1, 1, -1, 1)
    packed = ((lanes + 1) / 32 + tokens / 8 - (head.remainder(13)) / 16).to(dtype)
    # Deliberately different Q/K weights, including sign changes, expose lane remaps.
    qw = ((lanes.remainder(11) - 4) / 8 + 1).to(dtype)
    kw = ((lanes.remainder(17) - 8) / 16 - 1).to(dtype)
    cache_batch = 1 if shared or rope_rank == 2 else batch
    coefficient = torch.arange(width, dtype=torch.float32).reshape(1, 1, width)
    cache_token = torch.arange(cache_batch * seq, dtype=torch.float32).reshape(cache_batch, seq, 1)
    cos = (0.375 + coefficient / 256 + cache_token / 16).to(dtype)
    sin = (-0.625 + coefficient / 128 - cache_token / 32).to(dtype)
    if rope_rank == 2:
        cos, sin = cos[0], sin[0]
    elif rope_rank == 4:
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    elif rope_rank != 3:
        raise ValueError("rope_rank must be 2, 3, or 4")
    return [packed.contiguous(), qw, kw, cos.contiguous(), sin.contiguous(), list(heads)]


def _to_device(inputs, device):
    return [value.to(device) if isinstance(value, torch.Tensor) else value for value in inputs]


def _check(device_inputs, cpu_inputs, **attrs):
    expected = golden(cpu_inputs, **attrs)
    actual = tuple(value.cpu() for value in call_dut(device_inputs, **attrs))
    compare(actual, expected)
    return actual, expected


def _assert_lanes(actual, expected, indices):
    # A sparse boundary error cannot hide inside the global 99% matched gate.
    for out, ref in zip(actual[:2], expected[:2]):
        tolerance = torch.finfo(out.dtype).eps
        torch.testing.assert_close(out[..., indices], ref[..., indices], rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_950_conversion_order_128_lanes(device_950, dtype):
    inputs = _probe_inputs(dtype, heads=(2, 1, 1), rotary_dim=128)
    inputs[0].copy_(torch.arange(128).to(dtype).expand_as(inputs[0]))
    inputs[3].fill_(1)
    inputs[4].zero_()
    actual, expected = _check(
        _to_device(inputs, device_950), inputs, rotary_dim=128, rope_type=1, norm_type=2, output_bnsd=False
    )
    _assert_lanes(actual, expected, list(range(128)))


@pytest.mark.parametrize(
    "dtype,compact", [(torch.float16, False), (torch.float16, True), (torch.bfloat16, False), (torch.bfloat16, True)]
)
def test_950_half_r96_cross_register_and_non_symmetric_coefficients(device_950, dtype, compact):
    inputs = _probe_inputs(dtype, compact=compact)
    actual, expected = _check(
        _to_device(inputs, device_950), inputs, rotary_dim=96, rope_type=1, norm_type=3, output_bnsd=True
    )
    _assert_lanes(actual, expected, [0, 15, 16, 47, 48, 63, 64, 95, 96, 127])
    assert bool((expected[0][..., 96:] != 0).all()), "Probe must exercise a nonzero unrotated suffix"


@pytest.mark.parametrize(
    "dtype,rotary_dim,rope_type,compact,output_bnsd,rope_rank,shared",
    [
        (torch.float16, 32, 0, True, False, 2, True),
        (torch.bfloat16, 32, 1, False, True, 3, False),
        (torch.bfloat16, 64, 0, False, True, 4, True),
        (torch.float16, 64, 1, True, False, 4, False),
        (torch.bfloat16, 96, 0, True, True, 3, True),
        (torch.float16, 96, 1, False, False, 3, False),
        (torch.float16, 128, 0, False, False, 4, False),
        (torch.bfloat16, 128, 1, True, True, 2, True),
    ],
)
def test_950_cache_batch_mapping_and_rotary_boundaries(
    device_950, dtype, rotary_dim, rope_type, compact, output_bnsd, rope_rank, shared
):
    inputs = _probe_inputs(dtype, rotary_dim=rotary_dim, compact=compact, rope_rank=rope_rank, shared=shared)
    attrs = dict(rotary_dim=rotary_dim, rope_type=rope_type, norm_type=3, output_bnsd=output_bnsd)
    actual, expected = _check(_to_device(inputs, device_950), inputs, **attrs)
    boundaries = {0, 1, 63, 64, 127, rotary_dim - 1, rotary_dim // 2 - 1, rotary_dim // 2}
    if rotary_dim < 128:
        boundaries.add(rotary_dim)
    _assert_lanes(actual, expected, sorted(boundaries))
    if compact:
        expanded = list(inputs)
        for index in (3, 4):
            cache = inputs[index]
            expanded[index] = (
                torch.cat((cache, cache), dim=-1) if rope_type == 1 else cache.repeat_interleave(2, dim=-1)
            )
        full, _ = _check(_to_device(expanded, device_950), expanded, **attrs)
        for first, second in zip(actual, full):
            assert torch.equal(first.view(torch.int16), second.view(torch.int16)), "Compact/full encodings differ"


@pytest.mark.parametrize("dtype,rope_type", [(torch.float16, 0), (torch.bfloat16, 1)])
def test_950_norm2_ignores_weight_values(device_950, dtype, rope_type):
    inputs = _probe_inputs(dtype)
    inputs[1].fill_(-23)
    inputs[2].fill_(17)
    attrs = dict(rotary_dim=96, rope_type=rope_type, norm_type=2, output_bnsd=True)
    weighted, _ = _check(_to_device(inputs, device_950), inputs, **attrs)
    inputs[1] = inputs[2] = None
    omitted, _ = _check(_to_device(inputs, device_950), inputs, **attrs)
    for first, second in zip(weighted, omitted):
        assert torch.equal(first.view(torch.int16), second.view(torch.int16)), "norm_type=2 must ignore weights"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_950_zero_and_near_zero_rows(device_950, dtype):
    inputs = _probe_inputs(dtype, heads=(2, 1, 1))
    inputs[0].zero_()
    inputs[0][:, 1:, :, 0] = 2**-14
    inputs[0][:, 1:, :, 127] = -(2**-14)
    actual, expected = _check(
        _to_device(inputs, device_950), inputs, rotary_dim=96, rope_type=1, norm_type=3, output_bnsd=False
    )
    for out, ref in zip(actual[:2], expected[:2]):
        assert bool((out[:, 0] == 0).all()), "A zero row must remain numerically zero"
        # Use a scale-sensitive assertion for tiny values; the standard absolute
        # tolerance alone could accept an incorrectly zeroed near-zero row.
        torch.testing.assert_close(out[:, 1:], ref[:, 1:], rtol=2 * torch.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("rope_type,output_bnsd", [(1, False), (0, True)])
def test_950_fp32_norm_then_one_final_rounding(device_950, rope_type, output_bnsd):
    inputs = _probe_inputs(torch.bfloat16)
    inputs[0].fill_(1)
    inputs[1].fill_(1)
    inputs[2].fill_(1)
    inputs[3].fill_(1.375)
    inputs[4].zero_()
    actual, _ = _check(
        _to_device(inputs, device_950),
        inputs,
        rotary_dim=96,
        rope_type=rope_type,
        norm_type=3,
        output_bnsd=output_bnsd,
        eps=2.0,
        norm_out_fp32=True,
    )
    for output in actual[:2]:
        assert torch.equal(output[..., :96], torch.full_like(output[..., :96], 0.79296875))
        assert torch.equal(output[..., 96:], torch.full_like(output[..., 96:], 0.578125))


def test_950_rstd_at_bf16_rounding_boundary(device_950):
    import torch_npu

    # Each 64-lane half is constant so the FP32 sum of squares is exact.
    inputs = _probe_inputs(torch.bfloat16, heads=(5, 5, 1))
    inputs[0][..., :64] = 135 / 8192
    inputs[0][..., 64:] = -201 / 8192
    inputs[1].fill_(135 / 128)
    inputs[2].fill_(135 / 128)
    inputs[3].fill_(1)
    inputs[4].zero_()
    packed, qw, kw, cos, sin, heads = _to_device(inputs, device_950)
    q, k, v = packed.split(heads, dim=2)
    refs = [torch_npu.npu_rms_norm(x.contiguous(), w, epsilon=1e-5)[0] for x, w in ((q, qw), (k, kw))]
    # Plain 1/sqrt on 950 gives 0.82421875 in the first half of every head.
    assert refs[0][0, 0, 0, 0].item() == 0.8203125
    for keep_fp32 in (False, True):
        actual = call_dut((packed, qw, kw, cos, sin, heads), norm_out_fp32=keep_fp32)
        for out, ref in zip(actual, (*refs, v)):
            assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "dtype,heads,rope_type,output_bnsd,compact,shared",
    [
        (torch.bfloat16, (1, 128, 128), 1, False, False, False),
        (torch.float16, (128, 65, 43), 0, True, True, True),
        (torch.bfloat16, (7, 1, 1), 0, True, False, False),
        (torch.float16, (7, 1, 1), 1, False, True, True),
    ],
)
def test_950_multi_tile_q_k_transition_pipeline_and_value_bits(
    device_950, dtype, heads, rope_type, output_bnsd, compact, shared
):
    # Independent Q/K/V token tiles, repeated calls and both value zero signs.
    seq = 33 if heads[0] > 64 else 129
    inputs = _probe_inputs(dtype, heads=heads, seq=seq, compact=compact, shared=shared)
    value = inputs[0][:, :, sum(heads[:2]) :, :]
    # Both zero signs plus nonzero payloads expose conversion/copy errors in V.
    value[..., ::4] = -0.0
    value[..., 1::4] = 0.0
    assert bool((value[..., ::4].contiguous().view(torch.int16) == -32768).all())
    device_inputs = _to_device(inputs, device_950)
    attrs = dict(rotary_dim=96, rope_type=rope_type, norm_type=3, output_bnsd=output_bnsd)
    baseline, _ = _check(device_inputs, inputs, **attrs)
    # Alternate token coefficients between calls, then restore the same baseline.
    # This catches stale cross-call/token cache state as well as queue reuse races.
    other = list(inputs)
    other[3], other[4] = inputs[3] + 0.125, inputs[4] - 0.25
    device_other = _to_device(other, device_950)
    for repeat in range(16):
        _check(device_other, other, **attrs)
        actual, _ = _check(device_inputs, inputs, **attrs)
        for first, second in zip(baseline, actual):
            assert torch.equal(first.view(torch.int16), second.view(torch.int16)), f"Non-deterministic repeat={repeat}"


@pytest.mark.parametrize(
    "heads,rotary",
    [
        ((1, 128, 128), 96),
        ((32, 43, 65), 32),
        ((43, 65, 86), 64),
        ((56, 56, 56), 128),
        ((65, 1, 128), 32),
        ((86, 100, 32), 64),
        ((100, 43, 1), 96),
        ((128, 128, 1), 128),
    ],
)
@pytest.mark.parametrize("rope,layout,compact", [(1, False, False), (0, True, True)])
def test_950_independent_head_tiles(device_950, heads, rotary, rope, layout, compact):
    dtype = torch.float16 if compact else torch.bfloat16
    inputs = make_inputs((2, 319, sum(heads), 128), heads, rotary, dtype, "cpu", "normal", rope_rank=4, compact=compact)
    attrs = dict(rotary_dim=rotary, rope_type=rope, norm_type=3, output_bnsd=layout)
    device_inputs = _to_device(inputs, device_950)
    _check(device_inputs, inputs, **attrs)


@pytest.mark.parametrize("branch", [0, 1, 2])
def test_950_rejects_each_head_above_128(device_950, registered_op, branch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    heads = [1, 1, 1]
    heads[branch] = 129
    inputs = make_inputs((1, 3, sum(heads), 128), heads, 96, torch.bfloat16, device_950, "normal")
    with pytest.raises(RuntimeError, match=r"each Q/K/V head count in \[1,128\]"):
        call_dut(inputs)
    with FakeTensorMode():
        qkv = torch.empty((1, 3, sum(heads), 128), dtype=torch.bfloat16, device=device_950)
        cache = torch.empty((3, 96), dtype=qkv.dtype, device=qkv.device)
        with pytest.raises(RuntimeError, match=r"each Q/K/V head count in \[1,128\]"):
            registered_op(qkv, None, None, cache, cache, heads, norm_type=2, rope_type=1, rotary_dim=96)


@pytest.fixture(name="route_capture")
def _route_capture_fixture(request):
    mode = os.environ.get("EAGLE_CHECK_HOST_ROUTE", "0")
    if mode not in ("0", "1"):
        pytest.fail("EAGLE_CHECK_HOST_ROUTE must be 0 or 1")
    return request.getfixturevalue("capfd") if mode == "1" else None


def _read_and_relay(capture):
    # Drain fd 1/2 to isolate this launch, preserving native diagnostics on both streams.
    out, err = capture.readouterr()
    with capture.disabled():
        print(out, end="", file=sys.stdout, flush=True)
        print(err, end="", file=sys.stderr, flush=True)
    return out + "\n" + err


def _check_host_route(text, expected):
    marker = "EAGLE950_HOST_ROUTE "
    end = " END_EAGLE_ROUTE"
    records = []
    for line in text.splitlines():
        if marker in line:
            record, terminator, _ = line.partition(marker)[2].partition(end)
            assert terminator and line.count(marker) == 1, f"Malformed Host route log: {line!r}"
            records.append(record)
    assert records, f"No Host tiling log for {expected}; enable CANN debug logging to stdout/stderr"
    assert all(record == expected for record in records), f"Expected {expected}; observed {records}"
    print(f"Verified Host tiling: {expected} ({len(records)} record(s))")


@pytest.mark.parametrize("rotary", [32, 64, 96, 128], ids=["R32", "R64", "R96", "R128"])
@pytest.mark.parametrize(
    "rope,layout,compact,batch,seq,distribution",
    [
        pytest.param(0, False, False, 1, 1, "uniform", id="interleave-bsnd-full-b1s1"),
        pytest.param(0, False, True, 2, 2, "normal", id="interleave-bsnd-compact-b2s2"),
        pytest.param(0, True, False, 2, 3, "normal", id="interleave-bnsd-full-b2s3"),
        pytest.param(0, True, True, 1, 4, "uniform", id="interleave-bnsd-compact-b1s4"),
        pytest.param(1, False, False, 2, 5, "normal", id="half-bsnd-full-b2s5"),
        pytest.param(1, False, True, 1, 7, "uniform", id="half-bsnd-compact-b1s7"),
        pytest.param(1, True, False, 1, 3, "uniform", id="half-bnsd-full-b1s3"),
        pytest.param(1, True, True, 2, 4, "normal", id="half-bnsd-compact-b2s4"),
    ],
)
def test_950_rotary_boundaries(device_950, route_capture, rotary, rope, layout, compact, batch, seq, distribution):
    heads = (56, 56, 56)
    attrs = dict(norm_type=3, rope_type=rope, rotary_dim=rotary, eps=1e-5, output_bnsd=layout)
    inputs = make_inputs(
        (batch, seq, sum(heads), 128),
        heads,
        rotary,
        torch.bfloat16,
        device_950,
        distribution,
        rope_rank=4,
        compact=compact,
    )
    # Signed zero and NaN payloads must survive the V copy and layout change bit for bit.
    value = inputs[0][:, :, sum(heads[:2]) :, :]
    value.view(torch.int16)[..., :4] = torch.tensor([0, -32768, 0x7FC1, -1], dtype=torch.int16, device=device_950)
    cpu_inputs = inputs_to_cpu(inputs)
    if route_capture is not None:
        _read_and_relay(route_capture)
    try:
        actual = tuple(item.cpu() for item in call_dut(inputs, **attrs))
    finally:
        if route_capture is not None:
            logs = _read_and_relay(route_capture)
    if route_capture is not None:
        q, k, v = heads
        width = rotary // 2 if compact else rotary
        signature = (
            f"b={batch} s={seq} q={q} k={k} v={v} R={rotary} W={width} "
            f"rope={rope} norm=3 bnsd={int(layout)} dtype=BF16 route=Ascend950"
        )
        with route_capture.disabled():
            _check_host_route(logs, signature)
    expected = golden(cpu_inputs, **attrs)
    compare(actual, expected)
    # One wrong lane out of 128 can satisfy the global 99% match threshold.
    # Check the RoPE split, register boundary and first unrotated lane separately.
    boundaries = {0, 1, rotary // 2 - 1, rotary // 2, 63, 64, rotary - 1, 127}
    if rotary < 128:
        boundaries.add(rotary)
    _assert_lanes(actual, expected, sorted(boundaries))


@pytest.mark.parametrize("batched,output_bnsd", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("fp32", [False, True])
def test_head_partitions_one(device, supported_soc, registered_op, batched, output_bnsd, fp32):
    shape = (2, 17, 16, 128) if batched else (17, 16, 128)
    inputs = make_inputs(shape, (8, 4, 4), 96, torch.bfloat16, device, "normal")
    args = (*inputs, 3, 1, 96, 1e-5, output_bnsd)
    expected = registered_op(*args, norm_out_fp32=fp32)
    actual = registered_op(*args, norm_out_fp32=fp32, num_head_partitions=1)
    for out, ref in zip(actual, expected):
        assert out.shape == ref.shape and out.is_contiguous()
        assert torch.equal(out.cpu().view(torch.int16), ref.cpu().view(torch.int16))


@pytest.mark.parametrize("dim,rotary", [(64, 48), (128, 96)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp32", [False, True])
def test_950_partitioned_store(device_950, registered_op, dim, rotary, dtype, fp32):
    check_partitioned_store(device_950, registered_op, (12, 4, 8), 17, 4, dim, rotary, dtype, fp32)


@pytest.mark.parametrize("seq,partitions", [(9440, 4), (4720, 8)], ids=["USP4", "USP8"])
def test_950_partitioned_production_shapes(device_950, registered_op, seq, partitions):
    check_partitioned_store(device_950, registered_op, (56, 56, 56), seq, partitions, 128, 96, torch.bfloat16, False)


def check_partitioned_store(device_950, registered_op, heads, seq, partitions, dim, rotary, dtype, fp32):
    inputs = make_inputs((seq, sum(heads), dim), heads, rotary, dtype, device_950, "normal", compact=True)
    args = (*inputs, 3, 1, rotary)
    dense = registered_op(*args, output_bnsd=False, norm_out_fp32=fp32)
    actual = registered_op(*args, output_bnsd=False, norm_out_fp32=fp32, num_head_partitions=partitions)
    for out, ref, count in zip(actual, dense, heads):
        packed = ref.reshape(seq, partitions, count // partitions, dim).transpose(0, 1).contiguous()
        assert out.shape == packed.shape and out.dtype == dtype and out.is_contiguous()
        assert torch.equal(out.cpu().view(torch.int16), packed.cpu().view(torch.int16))


@pytest.mark.parametrize("backend", ["fake", "meta"])
def test_950_partitioned_shape(device_950, registered_op, backend):
    from contextlib import nullcontext
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        device = device_950 if backend == "fake" else "meta"
        qkv = torch.empty((1, 17, 24, 128), dtype=torch.bfloat16, device=device)
        cache = qkv.new_empty((17, 128))
        outputs = registered_op(
            qkv, None, None, cache, cache, [12, 4, 8], 2, 1, output_bnsd=False, num_head_partitions=4
        )
        for out, count in zip(outputs, (3, 1, 2)):
            assert out.shape == (4, 17, count, 128) and out.is_contiguous()
            assert out.dtype == qkv.dtype and out.device == qkv.device


@pytest.mark.parametrize("backend", ["real", "meta"])
@pytest.mark.parametrize(
    "parts,batch,bnsd,heads,message",
    [
        (0, 1, True, [8, 4, 4], "positive"),
        (4, 2, False, [8, 4, 4], "batch one"),
        (4, 1, True, [8, 4, 4], "output_bnsd"),
        (4, 1, False, [7, 4, 4], "divisible"),
        (4, 1, False, [8, 3, 4], "divisible"),
        (4, 1, False, [8, 4, 3], "divisible"),
    ],
)
def test_950_partitioned_contract(device_950, registered_op, backend, parts, batch, bnsd, heads, message):
    device = device_950 if backend == "real" else "meta"
    qkv = torch.empty((batch, 17, sum(heads), 128), dtype=torch.float16, device=device)
    cache = qkv.new_empty((17, 128))
    with pytest.raises(RuntimeError, match=message):
        registered_op(qkv, None, None, cache, cache, heads, 2, 1, output_bnsd=bnsd, num_head_partitions=parts)


_MX_SWITCHES = tuple(itertools.product((False, True), repeat=3))


def _mx_reference(x, dst_type, axis=-1):
    """Group along the requested axis, then restore data order before packing D."""
    axis %= x.ndim
    length = x.size(axis)
    rows = x.double().movedim(axis, -1)
    padded = torch.nn.functional.pad(rows, (0, -length % 64))
    groups = padded.reshape(-1, 32)
    fp4 = dst_type == "mxfp4"
    peak = groups.abs().amax(-1)
    _, exponent = torch.frexp(peak)
    biased = (exponent - 1 + 127 - (2 if fp4 else 8)).clamp_min(0)
    biased[peak == 0] = 0
    biased[~peak.isfinite()] = 255
    # CANN uses a zero multiplier for E8M0 code 0, preserving the sign of zero.
    multiplier = torch.ldexp(torch.ones_like(peak), 127 - biased)
    multiplier[biased == 0] = 0
    scaled = (groups * multiplier[:, None]).reshape(padded.shape)
    scaled = scaled[..., :length].movedim(-1, axis).contiguous().float()
    scales = biased.byte().reshape(*rows.shape[:-1], -1, 2).movedim(-2, axis).contiguous()
    if not fp4:
        return scaled.clamp(-448, 448).to(torch.float8_e4m3fn), scales
    # E2M1 midpoints. A tie goes to the code with an even low bit.
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    mag = scaled.abs()
    code = torch.bucketize(mag, mid)
    code += (code & 1) * (mag == mid[code.clamp_max(6)])
    code = code.byte() | (scaled.signbit().byte() << 3)
    return code[..., ::2] | (code[..., 1::2] << 4), scales


@pytest.mark.parametrize("fmt,exponent", [("mxfp4", -124), ("mxfp8", -118)])
@pytest.mark.parametrize("axis", [-1, 0])
def test_mx_zero_scale_boundary(fmt, exponent, axis):
    """Check both sides of the first nonzero E8M0 code, including signed zero."""
    threshold = 2.0**exponent
    below = threshold * (255.0 / 256.0)  # Adjacent BF16 value below the power of two.
    x = torch.full((64, 1, 64), below, dtype=torch.bfloat16)
    x.narrow(axis, 32, 32).fill_(threshold)
    x[..., 1::2].neg_()
    data, scale = _mx_reference(x, fmt, axis)
    assert (scale[..., 0] == 0).all() and (scale[..., 1] == 1).all()
    codes = data.view(torch.uint8)
    if fmt == "mxfp4":
        assert (codes[0, 0, :16] == 0x80).all()
        assert (codes[-1, 0, 16:] == 0xE6).all()
    else:
        assert codes[0, 0, :2].tolist() == [0x00, 0x80]
        assert codes[-1, 0, -2:].tolist() == [0x78, 0xF8]
    # One value at the threshold enables its whole group, including smaller values.
    x[0, 0, 0] = threshold
    data, scale = _mx_reference(x, fmt, axis)
    assert scale.flatten()[0].item() == 1
    codes = data.view(torch.uint8)
    if fmt == "mxfp4":
        # For V, the high nibble is the adjacent channel with its own S-axis scale.
        expected = [0x86, 0x86] if axis == 0 else [0xE6, 0x80]
    else:
        expected = [0x78, 0x78] if axis == 0 else [0x78, 0]
    assert codes[:2, 0, 0].tolist() == expected


def _check_mx_dynamic(args, attrs, fmt, flags):
    import torch_npu

    plain = call_dut(args, **attrs)
    out = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args,
        **attrs,
        is_q_quant=flags[0] == "1",
        is_k_quant=flags[1] == "1",
        is_v_quant=flags[2] == "1",
        dst_type=fmt,
    )
    dtype = torch_npu.float4_e2m1fn_x2 if fmt == "mxfp4" else torch.float8_e4m3fn
    seq_axis = -2 if attrs["output_bnsd"] else -3
    for i, name in enumerate("QKV"):
        if flags[i] == "0":
            assert out[i + 3] is None
            _mx_bytes(name, out[i].cpu(), plain[i].cpu())
            continue
        axis = seq_axis if i == 2 else -1
        data, scale = torch_npu.npu_dynamic_mx_quant(plain[i], axis=axis, dst_type=dtype, scale_alg=0)
        _mx_bytes(name, out[i].view(torch.uint8).cpu(), data.view(torch.uint8).cpu())
        _mx_bytes(name + "_scale", out[i + 3].cpu(), scale.view(torch.uint8).cpu())


@pytest.mark.parametrize("fmt,exponent", [("mxfp4", -124), ("mxfp8", -118)])
def test_mx_staged_zero_scale(device_950, fmt, exponent):
    """Q/K group along D, V along S. Check tiny, mixed, normal and tail groups."""
    # Ones with eps=3 normalize to 0.5. The weights restore the desired Q/K values.
    threshold = 2.0**exponent
    below = threshold * (255.0 / 256.0)
    row = torch.full((128,), below, dtype=torch.bfloat16)
    row[32] = threshold
    row[64:96] = threshold
    row[96:] = 2.0**-126
    row[1::2].neg_()
    x = torch.ones((65, 3, 128), dtype=row.dtype)
    x[:, 2] = row
    x[32, 2, :32] = threshold
    cos = torch.ones((65, 96), dtype=row.dtype)
    args = _to_device((x, 2 * row, -2 * row, cos, torch.zeros_like(cos), [1, 1, 1]), device_950)
    attrs = dict(norm_type=3, rope_type=1, rotary_dim=96, eps=3.0, output_bnsd=False, norm_out_fp32=True)
    _check_mx_dynamic(args, attrs, fmt, "111")


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_mx_reference_bytes(device_950, fmt):
    x = torch.zeros((2, 3, 64), dtype=torch.bfloat16)
    x[1, 2, :10] = 7
    row = x[0, 2]
    row[:10] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -6, -0.0, 7])
    cos = torch.ones((2, 24), dtype=x.dtype)
    args = _to_device((x, None, None, cos, cos * 0, [1, 1, 1]), device_950)
    result = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, 2, 1, 48, output_bnsd=False, is_v_quant=True, dst_type=fmt
    )
    data = result[2].view(torch.uint8).cpu()[0, 0]
    expected = torch.zeros((1, 1, 64, 2), dtype=torch.uint8)
    expected[0, 0, :10, 0] = 127 if fmt == "mxfp4" else 121
    _mx_bytes("v_scale", result[5].cpu(), expected)
    if fmt == "mxfp4":
        assert data[:5].tolist() == [0x20, 0x42, 0x64, 0xF6, 0x78]
    else:
        assert data[7:10].tolist() == [0xFC, 0x80, 0x7E]


@pytest.mark.parametrize(
    "dim,rotary,mode,bnsd,fp32,dst_type,distribution,seed",
    [
        (64, 48, 0, True, False, "mxfp4", "uniform", 104200),
        (64, 48, 0, True, False, "mxfp8", "normal", 104201),
        (128, 32, 1, False, True, "mxfp4", "normal", 104202),
        (128, 32, 1, False, True, "mxfp8", "uniform", 104203),
        (128, 64, 0, True, True, "mxfp4", "uniform", 104204),
        (128, 64, 0, True, True, "mxfp8", "normal", 104205),
        (128, 96, 1, True, False, "mxfp4", "normal", 104206),
        (128, 96, 1, True, False, "mxfp8", "uniform", 104207),
        (128, 128, 1, False, True, "mxfp4", "uniform", 104208),
        (128, 128, 1, False, True, "mxfp8", "normal", 104209),
    ],
)
def test_mx_quant(device_950, dst_type, dim, rotary, mode, bnsd, fp32, distribution, seed):
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_mx_quant

    q, k, v = _MX_SWITCHES[(seed - 104200) % 8]
    heads = (5, 3, 7) if rotary != 128 else (32, 4, 4)
    shape = (2, 97, sum(heads), dim) if bnsd else (137, sum(heads), dim)
    norm = 2 if mode == 0 else 3
    inputs = make_inputs(
        shape,
        heads,
        rotary,
        torch.bfloat16,
        "cpu",
        distribution,
        seed=seed,
        rope_rank=3 if bnsd else 2,
        compact=True,
        with_weights=norm == 3,
    )
    args = _to_device(inputs, device_950)
    attrs = dict(rotary_dim=rotary, output_bnsd=bnsd, norm_out_fp32=fp32)
    original = tuple(t.cpu() for t in call_dut(args, norm_type=norm, rope_type=mode, **attrs))
    reference = golden(inputs, norm_type=norm, rope_type=mode, **attrs)
    compare(original, reference)
    print(f"Q/K/V quantization={(q, k, v)} dst_type={dst_type}")
    actual = eagle_split_norm_rope_concat_mx_quant(
        *args, norm, mode, is_q_quant=q, is_k_quant=k, is_v_quant=v, dst_type=dst_type, **attrs
    )
    assert len(actual) == 6
    for i, enabled in enumerate((q, k, v)):
        # Q/K use the validated BF16 stage to isolate quantization from RMS
        # reduction order. V comes directly from the independent input split.
        source = reference[2] if i == 2 else original[i]
        axis = (-2 if bnsd else -3) if i == 2 else -1
        expected, scale = _mx_reference(source, dst_type, axis) if enabled else (source, None)
        out = actual[i]
        assert out.is_contiguous() and out.dtype == expected.dtype and out.shape == expected.shape
        assert torch.equal(out.view(torch.uint8).cpu(), expected.contiguous().view(torch.uint8))
        if enabled:
            assert actual[i + 3].is_contiguous() and actual[i + 3].dtype == torch.uint8
            assert torch.equal(actual[i + 3].cpu(), scale)
        else:
            assert actual[i + 3] is None


@pytest.mark.parametrize("rotary,distribution", [(96, "normal"), (128, "uniform")])
def test_mx_staged_half(device_950, rotary, distribution):
    """Check all four Q/K scale groups, including the unrotated last group at R=96."""
    inputs = make_inputs(
        (65, 40, 128), (32, 4, 4), rotary, torch.bfloat16, "cpu", distribution, seed=230440, compact=True
    )
    attrs = dict(norm_type=3, rope_type=1, rotary_dim=rotary, eps=1e-6, output_bnsd=False, norm_out_fp32=True)
    args = _to_device(inputs, device_950)
    plain = inputs_to_cpu(call_dut(args, **attrs))
    compare(plain, golden(inputs, **attrs))
    outputs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, **attrs, is_q_quant=True, is_k_quant=True, is_v_quant=True, dst_type="mxfp4"
    )
    for i, name in enumerate("QKV"):
        data, scale = _mx_reference(plain[i], "mxfp4", 0 if i == 2 else -1)
        _mx_bytes(name, outputs[i].cpu(), data)
        _mx_bytes(name + "_scale", outputs[i + 3].cpu(), scale)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize(
    "shape,heads,rotary,mode,bnsd,fp32,flags",
    [
        ((129, 40, 128), (32, 4, 4), 96, 1, False, True, "111"),
        ((65, 40, 128), (32, 4, 4), 96, 1, False, True, "110"),
        ((2, 33, 9, 64), (5, 3, 1), 48, 0, True, False, "101"),
        ((65, 9, 128), (1, 5, 3), 96, 1, True, True, "011"),
        ((3, 15, 64), (5, 3, 7), 48, 1, False, False, "001"),
        ((113, 175, 128), (86, 87, 2), 128, 0, True, True, "111"),
    ],
)
def test_mx_staged_dynamic(device_950, fmt, shape, heads, rotary, mode, bnsd, fp32, flags):
    """Compare packed data and paired E8M0 bytes with CANN, including a tiny V group."""
    inputs = make_inputs(shape, heads, rotary, torch.bfloat16, "cpu", "normal", seed=9620, compact=False)
    inputs[0][..., -heads[2] :, 0] = 2.0**-126
    args = _to_device(inputs, device_950)
    attrs = dict(norm_type=3, rope_type=mode, rotary_dim=rotary, eps=1e-6, output_bnsd=bnsd, norm_out_fp32=fp32)
    _check_mx_dynamic(args, attrs, fmt, flags)


@pytest.mark.parametrize("dst_type", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("q,k,v", _MX_SWITCHES)
def test_mx_quant_meta(device_950, dst_type, q, k, v):
    op = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant.default
    x = torch.empty((7, 40, 128), device="meta", dtype=torch.bfloat16)
    cache = x.new_empty((7, 64))
    result = op(
        x, None, None, cache, cache, [32, 4, 4], 2, 1, is_q_quant=q, is_k_quant=k, is_v_quant=v, dst_type=dst_type
    )
    for i, (heads, enabled) in enumerate(((32, q), (4, k), (4, v))):
        assert result[i].shape == (1, heads, 7, 64 if enabled and dst_type == "mxfp4" else 128)
        if enabled:
            assert result[i].dtype == (torch.uint8 if dst_type == "mxfp4" else torch.float8_e4m3fn)
            assert result[i + 3].shape == ((1, heads, 1, 128, 2) if i == 2 else (1, heads, 7, 2, 2))
            assert result[i + 3].dtype == torch.uint8
        else:
            assert result[i].dtype == torch.bfloat16
            assert result[i + 3] is None
    with pytest.raises(RuntimeError, match="dst_type"):
        op(x, None, None, cache, cache, [32, 4, 4], 2, 1, dst_type="fp16")


def _mx_math_reference(inputs, attrs):
    """Compute the unrounded CPU FP64 result by indexing pairs, independently of golden()."""
    x, qw, kw, cos, sin, heads = inputs
    rotary = attrs["rotary_dim"]
    col = torch.arange(rotary)
    if attrs["rope_type"]:
        partner = (col + rotary // 2) % rotary
        negative = col < rotary // 2
        index = col % (rotary // 2)
    else:
        partner = col ^ 1
        negative = col % 2 == 0
        index = col // 2
    if cos.shape[-1] == rotary:
        index = col
    shape = (-1, x.shape[-3], 1, cos.shape[-1])
    c = cos.double().reshape(shape)[..., index]
    s = sin.double().reshape(shape)[..., index] * torch.where(negative, -1, 1)
    result = []
    for start, size, weight in ((0, heads[0], qw), (heads[0], heads[1], kw)):
        row = x.narrow(-2, start, size).double().reshape(-1, x.shape[-3], size, x.shape[-1])
        norm = row / (row.square().mean(-1, keepdim=True) + attrs.get("eps", 1e-5)).sqrt()
        if attrs["norm_type"] == 3:
            norm *= weight.double()
        rotated = norm[..., col] * c + norm[..., partner] * s
        y = torch.cat((rotated, norm[..., rotary:]), dim=-1)
        if attrs["output_bnsd"]:
            y = y.transpose(1, 2)
        elif x.ndim == 3:
            y = y[0]
        result.append(y)
    return result


def _mx_expand_scale(scale, axis, length):
    axis %= scale.ndim - 1
    codes = scale.movedim(-1, axis + 1).flatten(axis, axis + 1)
    return codes.repeat_interleave(32, dim=axis).narrow(axis, 0, length)


def _mx_decode(data, scale, axis):
    if data.dtype == torch.uint8:
        codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
        values = levels[(codes & 7).long()] * torch.where(codes >= 8, -1, 1)
    else:
        values = data.double()
    return torch.ldexp(values, _mx_expand_scale(scale, axis, values.size(axis)).int() - 127)


def _mx_error(name, value, ref):
    a, b = value.double().flatten(), ref.double().flatten()
    delta = a - b
    assert delta.isfinite().all(), name
    an, bn = a.norm().item(), b.norm().item()
    cosine = a.dot(b).item() / (an * bn) if an and bn else float(an == bn)
    ratio = an / bn if bn else (1.0 if not an else float("inf"))
    print(
        f"{name} max_abs={delta.abs().max():.9g} rmse={delta.square().mean().sqrt():.9g} "
        f"cosine={cosine:.9g} norm_ratio={ratio:.9g}"
    )
    return cosine, ratio


def _mx_bytes(name, out, ref):
    assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous(), name
    a, b = out.view(torch.uint8), ref.contiguous().view(torch.uint8)
    if not torch.equal(a, b):
        changed = a != b
        idx = tuple(int(i) for i in torch.unravel_index(changed.byte().argmax(), changed.shape))
        pytest.fail(
            f"{name} byte={idx} got={a[idx].item():02x} expected={b[idx].item():02x} "
            f"mismatches={changed.sum().item()}/{a.numel()}"
        )


def _mx_check_branch(name, data, scale, source, stage, fmt, axis):
    expected, exponent = _mx_reference(source, fmt, axis)
    _mx_bytes(name + "_scale", scale, exponent)
    _mx_bytes(name, data, expected)
    decoded = _mx_decode(data, scale, axis)
    _mx_error(name + " quantization loss", decoded, source)
    ref_data, ref_scale = _mx_reference(stage, fmt, axis)
    ref = _mx_decode(ref_data, ref_scale, axis)
    cosine, ratio = _mx_error(name + " vs quantized stage", decoded, ref)
    assert cosine >= 0.99 and 0.9 <= ratio <= 1.1, name
    tol = 0.5 if fmt == "mxfp4" else 0.125
    diff = (decoded - ref).abs().flatten()
    assert (diff <= tol * (1 + ref.abs().flatten())).double().mean() >= 0.99, name
    worst = int(diff.argmax())
    codes = _mx_expand_scale(ref_scale, axis, ref.size(axis))
    unit = 2.0 ** (int(codes.flatten()[worst]) - 127)
    magnitude = abs(float(ref.flatten()[worst])) / unit
    min_normal = 1.0 if fmt == "mxfp4" else 2.0**-6
    ulp = unit * tol * 2 ** math.floor(math.log2(max(min_normal, magnitude)))
    assert float(diff[worst]) <= max(1.0, 32 * ulp), (name, worst, ulp)


# Each shape and format covers both layouts, cache widths and Norm precisions.
_MX_SMALL = (
    ((1, 3, 128), (1, 1, 1), 32),
    ((2, 5, 6, 128), (1, 2, 3), 64),
    ((2, 7, 15, 128), (5, 3, 7), 96),
    ((13, 40, 128), (32, 4, 4), 128),
    ((2, 9, 15, 64), (5, 3, 7), 48),
)


def _mx_small_inputs(family, fmt, bnsd, compact, fp32, distribution, seed):
    shape, heads, rotary = _MX_SMALL[family]
    batched = len(shape) == 4
    fp8 = fmt == "mxfp8"
    norm = 2 + (family + fp8) % 2
    mode = int(bnsd if rotary == 96 else not bnsd)
    rope_rank = 2 if not batched else (4 if not bnsd or rotary == 96 else 3)
    inputs = make_inputs(
        shape,
        heads,
        rotary,
        torch.bfloat16,
        "cpu",
        distribution,
        seed=seed,
        rope_rank=rope_rank,
        compact=compact,
        shared_rope=bnsd,
        with_weights=norm == 3,
    )
    attrs = dict(norm_type=norm, rope_type=mode, rotary_dim=rotary, output_bnsd=bnsd, norm_out_fp32=fp32)
    return inputs, attrs


def _mx_branch_cases():
    for family in range(len(_MX_SMALL)):
        for index, fmt in enumerate(("mxfp4", "mxfp8")):
            distribution = "normal" if (family // 2 + index) % 2 else "uniform"
            for bnsd, compact, fp32 in itertools.product((False, True), repeat=3):
                # Reuse the seed across cache widths and Norm precisions for the same layout.
                seed = 104100 + 10 * family + 2 * index + int(not bnsd)
                width = "half" if compact else "full"
                precision = "fp32" if fp32 else "bf16"
                name = f"family{family}-{fmt}-bnsd{int(bnsd)}-{width}-{precision}-{distribution}-{seed}"
                yield pytest.param(family, fmt, bnsd, compact, fp32, distribution, seed, id=name)


@pytest.mark.parametrize("family,fmt,bnsd,compact,fp32,distribution,seed", list(_mx_branch_cases()))
def test_mx_branch_isolation(device_950, family, fmt, bnsd, compact, fp32, distribution, seed):
    inputs, attrs = _mx_small_inputs(family, fmt, bnsd, compact, fp32, distribution, seed)
    stage = golden(inputs, **attrs)
    truth = _mx_math_reference(inputs, attrs)
    args = _to_device(inputs, device_950)
    log_inputs(args, **attrs)
    op = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant
    results = {}
    for q, k, v in _MX_SWITCHES:
        print(f"Q/K/V quantization={(q, k, v)} dst_type={fmt}")
        outputs = op(*args, **attrs, is_q_quant=q, is_k_quant=k, is_v_quant=v, dst_type=fmt)
        assert len(outputs) == 6
        for out, enabled in zip(outputs[3:], (q, k, v)):
            assert (out is not None) == enabled
        assert all(t.device == device_950 and t.is_contiguous() for t in outputs if t is not None)
        results[q, k, v] = inputs_to_cpu(outputs)
    off, full = results[False, False, False], results[True, True, True]
    compare(off[:3], stage)
    for i, name in enumerate(("q", "k", "v")):
        if i < 2:
            _mx_error(name + " DUT vs FP64", off[i], truth[i])
            _mx_error(name + " stage vs FP64", stage[i], truth[i])
        for flags, outputs in results.items():
            expected = full if flags[i] else off
            _mx_bytes(f"{name} {flags}", outputs[i], expected[i])
            if flags[i]:
                _mx_bytes(f"{name}_scale {flags}", outputs[i + 3], full[i + 3])
        source = off[i] if i < 2 else stage[i]
        axis = (-2 if bnsd else -3) if i == 2 else -1
        _mx_check_branch(name, full[i], full[i + 3], source, stage[i], fmt, axis)


@pytest.mark.parametrize("case", range(1, 18), ids=lambda n: f"D{n:02d}")
def test_mx_exact_groups(device_950, case):
    fmt = "mxfp4" if case in (1, 2, 3, 6, 7, 8, 9, 10, 11) else "mxfp8"
    qk = case in (11, 17)
    seq = 5 if case in (9, 15) else 3
    x = torch.ones((seq, 4, 128), dtype=torch.bfloat16)
    v = x[:, -1].zero_()
    weight = torch.zeros(128, dtype=x.dtype)
    weight[:2] = torch.tensor([15.0, -15.0])
    values = {
        1: [1, -3, 5, 7],
        2: [1, -1.5, -1.5, 1, 4],
        3: [4, 1.2421875, 1.25, 1.2578125, -1.2421875, -1.25, -1.2578125],
        4: [7.5, -7.5, 7, -7],
        5: [256, 1.0546875, 1.0625, 1.0703125],
    }
    if case in values:
        v[:, : len(values[case])] = torch.tensor(values[case])
    elif case in (6, 12):
        v[:, ::32] = torch.tensor([3.984375, 4, 4.03125, 8])
    elif case in (7, 13):
        v[:, 1] = -0.0
    elif case in (8, 14):
        v[:, 32] = 2.0**-126
    elif case in (9, 15):
        v[torch.arange(seq), [31, 32, 63, 64, 127]] = 4
    elif case in (10, 16):
        v[:, ::32] = 4
        v[:, 32] = torch.tensor([float("nan"), float("inf"), -float("inf")], dtype=x.dtype)
    cos = torch.ones((seq, 64), dtype=x.dtype)
    inputs = (x, weight, weight.clone(), cos, cos * 0, [2, 1, 1])
    args = _to_device(inputs, device_950)
    outputs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, 3, 1, 128, 3.0, False, is_q_quant=qk, is_k_quant=qk, is_v_quant=True, dst_type=fmt, norm_out_fp32=True
    )
    stage = golden(inputs, rotary_dim=128, eps=3.0, norm_out_fp32=True)
    for i, name in enumerate(("q", "k", "v")):
        if i < 2 and not qk:
            _mx_bytes(name, outputs[i].cpu(), stage[i])
            assert outputs[i + 3] is None
            continue
        data, scale = _mx_reference(stage[i], fmt, 0 if i == 2 else -1)
        actual = outputs[i].cpu()
        _mx_bytes(name + "_scale", outputs[i + 3].cpu(), scale)
        if case in (10, 16) and i == 2:
            # Payload for a non-finite group is unspecified. Its exponent and neighbors are not.
            valid = _mx_expand_scale(scale, 0, seq) != 255
            if fmt == "mxfp4":
                # Adjacent D channels have independent S-axis scales, even in one packed byte.
                mask = (valid[..., ::2].byte() * 0x0F) | (valid[..., 1::2].byte() * 0xF0)
            else:
                mask = valid.byte() * 0xFF
            data = data.view(torch.uint8) & mask
            actual = actual.view(torch.uint8) & mask
        _mx_bytes(name, actual, data)


@pytest.mark.parametrize("fp32,expected", [(False, 0.984375), (True, 0.98046875)], ids=["D22", "D23"])
def test_mx_norm_rounding(device_950, fp32, expected):
    x = torch.ones((3, 4, 128), device=device_950, dtype=torch.bfloat16)
    cos = x.new_ones((3, 64))
    result = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        x, None, None, cos, cos * 0.3125, [2, 1, 1], 2, 1, 128, 0.7864, False, norm_out_fp32=fp32
    )
    for out in result[:2]:
        assert (out[..., 64].cpu() == expected).all()


@pytest.mark.parametrize(
    "fmt,dim,rotary,distribution,seed",
    [("mxfp4", 128, 128, "uniform", 1041), ("mxfp8", 64, 48, "normal", 1041)],
    ids=["D27-uniform-1041", "D28-normal-1041"],
)
def test_mx_layout_bytes(device_950, fmt, dim, rotary, distribution, seed):
    shape = (7, 15, dim) if dim == 128 else (2, 9, 15, dim)
    inputs = make_inputs(
        shape,
        (5, 3, 7),
        rotary,
        torch.bfloat16,
        device_950,
        distribution,
        seed=seed,
        rope_rank=2 if dim == 128 else 4,
        compact=dim == 128,
    )
    attrs = dict(norm_out_fp32=True, is_q_quant=True, is_k_quant=True, is_v_quant=True, dst_type=fmt)
    op = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant
    plain = op(*inputs, 3, 1, rotary, output_bnsd=False, **attrs)
    bnsd = op(*inputs, 3, 1, rotary, output_bnsd=True, **attrs)
    for i, (before, after) in enumerate(zip(plain, bnsd)):
        before = before.cpu()
        if len(shape) == 3:
            before = before.unsqueeze(0)
        _mx_bytes(f"output {i}", after.cpu(), before.transpose(1, 2))


def test_mx_final_round_before_quant(device_950):
    """D31: 1.25390625 must round to BF16 1.25 before E2M1 tie-to-even."""
    x = torch.ones((3, 4, 128), dtype=torch.bfloat16)
    w = torch.zeros(128, dtype=x.dtype)
    w[0], w[64], w[2] = 2, -2, 8
    cos = torch.ones((3, 64), dtype=x.dtype)
    inputs = _to_device((x, w, w.clone(), cos, cos * 0.25390625, [2, 1, 1]), device_950)
    out = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *inputs, 3, 1, 128, 3.0, False, is_q_quant=True, is_k_quant=True, is_v_quant=True, norm_out_fp32=True
    )
    for i in (0, 1):
        assert (out[i + 3].cpu()[..., 0, 0] == 127).all()
        assert ((out[i].cpu()[..., 0] & 15) == 2).all()


@pytest.mark.parametrize("q,k,v", _MX_SWITCHES[1:])
@pytest.mark.parametrize("fp32", [False, True])
def test_mx_fp8_saturation(device_950, q, k, v, fp32):
    """Check the RNE overflow boundary in every FP8 route, independently of norm precision."""
    # Peak 480 gives E8M0 byte 127. 464 rounds to 448, while 466 and 480 need saturation.
    row = torch.tensor([448, 464, 466, 480, -448, -464, -466, -480], dtype=torch.bfloat16).repeat(16)
    x = torch.ones((1, 3, 128), dtype=row.dtype)
    x[0, 2] = row
    cos = torch.ones((1, 64), dtype=row.dtype)
    # RMSNorm(ones, eps=3) = 0.5. Identity RoPE leaves the weighted row unchanged.
    args = _to_device((x, 2 * row, 2 * row, cos, torch.zeros_like(cos), [1, 1, 1]), device_950)
    outputs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, 3, 1, 128, 3.0, False, norm_out_fp32=fp32, is_q_quant=q, is_k_quant=k, is_v_quant=v, dst_type="mxfp8"
    )
    codes = torch.tensor([0x7E] * 4 + [0xFE] * 4, dtype=torch.uint8).repeat(16).view(1, 1, 128)
    for i, enabled in enumerate((q, k, v)):
        data, scale = outputs[i], outputs[i + 3]
        if enabled:
            assert data.dtype == torch.float8_e4m3fn
            _mx_bytes("QKV"[i], data.view(torch.uint8).cpu(), codes)
            expected = torch.full((1, 1, 2, 2), 127, dtype=torch.uint8)
            if i == 2:
                expected = torch.zeros((1, 1, 128, 2), dtype=torch.uint8)
                expected[..., 0] = 127
            _mx_bytes("QKV"[i] + "_scale", scale.cpu(), expected)
        else:
            assert scale is None
            _mx_bytes("QKV"[i], data.cpu(), row.view(1, 1, 128))


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("seq", [31, 32, 33, 63, 64, 65, 97])
def test_mx_value_sequence_groups(device_950, fmt, seq):
    bnsd = (seq % 2 == 0) == (fmt == "mxfp4")
    # Distinct peaks per batch, head, S group and channel catch cross-boundary reductions.
    x = torch.zeros((2, seq, 4, 128), dtype=torch.bfloat16)
    exponent = (torch.arange(seq) // 32)[:, None, None] + torch.arange(128) % 5
    exponent = exponent + 5 * torch.arange(2)[:, None] + 10 * torch.arange(2)[:, None, None, None]
    x[:, :, 2:] = 2.0**exponent
    x[:, 1::2, 2:] *= -0.75
    cos = torch.ones((seq, 64), dtype=x.dtype)
    args = _to_device((x, None, None, cos, cos * 0, [1, 1, 2]), device_950)
    outputs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, 2, 1, 128, output_bnsd=bnsd, is_v_quant=True, dst_type=fmt
    )
    value = x[:, :, 2:]
    data, scale = _mx_reference(value.transpose(1, 2) if bnsd else value, fmt, 2 if bnsd else 1)
    _mx_bytes("v", outputs[2].cpu(), data)
    _mx_bytes("v_scale", outputs[5].cpu(), scale)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_mx_single_token_many_value_heads(device_950, fmt):
    """One Q/K token leaves most AIVs with only V tasks."""
    inputs = make_inputs((1, 130, 128), (1, 1, 128), 128, torch.bfloat16, "cpu", "normal", seed=1041, compact=True)
    attrs = dict(norm_type=3, rope_type=1, rotary_dim=128, eps=1e-6, output_bnsd=False, norm_out_fp32=True)
    _check_mx_dynamic(_to_device(inputs, device_950), attrs, fmt, "001")


@pytest.mark.parametrize("layout", ["SND", "BSND", "BNSD"])
@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("v_heads", [1, 4])
@pytest.mark.parametrize("seq", [8, 129])
def test_mx_value_tile_layout(device_950, layout, fmt, dim, v_heads, seq):
    """Check V data and paired E8M0 scales for a short tile and two full tiles plus a tail."""
    batch = 2 if layout != "SND" and seq == 129 else 1
    batch_id = torch.arange(batch).view(batch, 1, 1, 1)
    token = torch.arange(seq).view(1, seq, 1, 1)
    head = torch.arange(v_heads).view(1, 1, v_heads, 1)
    channel = torch.arange(dim).view(1, 1, 1, dim)
    # Encode each row in the signs of 11 channels (at most 2 * 4 * 129 rows).
    # Each head has up to five S groups. Distinct exponents expose scale misalignment.
    batch_head = batch_id * v_heads + head
    row = batch_head * seq + token
    sign = torch.where(((row >> (channel % 11)) & 1) == 0, 1.0, -1.0)
    exponent = batch_head * 5 + token // 32 + channel % 3 - 20
    qkv = torch.ones((batch, seq, 2 + v_heads, dim), dtype=torch.bfloat16)
    qkv[:, :, 2:] = torch.ldexp(sign, exponent)
    if layout == "SND":
        qkv = qkv[0]

    rotary = 48 if dim == 64 else 96
    cos = torch.ones((seq, rotary // 2), dtype=qkv.dtype)
    args = _to_device((qkv, None, None, cos, torch.zeros_like(cos), [1, 1, v_heads]), device_950)
    outputs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *args, 2, 1, rotary, output_bnsd=layout == "BNSD", is_v_quant=True, dst_type=fmt
    )
    value = qkv[..., 2:, :]
    if layout == "BNSD":
        value = value.transpose(1, 2)
    axis = layout.index("S")
    expected, expected_scale = _mx_reference(value, fmt, axis)
    data, scale = outputs[2].cpu(), outputs[5].cpu()
    _mx_bytes("v", data, expected)
    _mx_bytes("v_scale", scale, expected_scale)
    # Powers of two are exactly representable in both formats with these shared scales.
    torch.testing.assert_close(_mx_decode(data, scale, axis), value.double(), atol=0, rtol=0)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_mx_attention(device_950, fmt):
    """Compare attention on fused outputs with the same kernel on standalone MX outputs."""
    import torch_npu

    from mindiesd.layers.flash_attn.fused_infer_attention_score import _mxfp8_attention_forward
    from mindiesd.layers.flash_attn.quant_attention_mxfp4 import _mxfp4_attention_forward

    # Already aligned to QuantFlashAttn's 512-token boundary. FIA uses a single TND sequence.
    inputs = make_inputs((512, 8, 128), (4, 2, 2), 128, torch.bfloat16, device_950, "uniform", seed=1041)
    fp4 = fmt == "mxfp4"
    attrs = dict(norm_type=3, rope_type=1, rotary_dim=128, output_bnsd=fp4, norm_out_fp32=True)
    plain = call_dut(inputs, **attrs)
    q, k, v, qs, ks, vs = torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
        *inputs, **attrs, is_q_quant=True, is_k_quant=True, is_v_quant=True, dst_type=fmt
    )
    scale = 128**-0.5
    window = 2147483647
    if fp4:
        options = dict(
            layout="BNSD",
            layout_kv="BNSD",
            layout_out="BNSD",
            scale=scale,
            win_left=window,
            win_right=window,
            mxfp4_scale_alg=0,
        )
        expected = _mxfp4_attention_forward(*plain, **options)
        pairs = iter(((q, qs), (k, ks)))
        actual = _mxfp4_attention_forward(
            *plain, **options, qk_quant_fn=lambda _: next(pairs), v_quant_fn=lambda _, axis: (v, vs)
        )
    else:
        expected = _mxfp8_attention_forward(
            *(x.unsqueeze(0) for x in plain), layout="BSND", scale=scale, pre_tokens=window, next_tokens=window
        )[0]
        actual = torch_npu.npu_fused_infer_attention_score_v2(
            q,
            k,
            v,
            input_layout="TND",
            num_query_heads=4,
            num_key_value_heads=2,
            softmax_scale=scale,
            actual_seq_qlen=[512],
            actual_seq_kvlen=[512],
            sparse_mode=0,
            pre_tokens=window,
            next_tokens=window,
            query_quant_mode=6,
            key_quant_mode=6,
            value_quant_mode=8,
            dequant_scale_query=qs,
            dequant_scale_key=ks,
            dequant_scale_value=vs,
            query_dtype=q.dtype,
            key_dtype=k.dtype,
            value_dtype=v.dtype,
            dequant_scale_query_dtype=torch_npu.float8_e8m0fnu,
            dequant_scale_key_dtype=torch_npu.float8_e8m0fnu,
            dequant_scale_value_dtype=torch_npu.float8_e8m0fnu,
            out_dtype=torch.bfloat16,
        )[0]
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)

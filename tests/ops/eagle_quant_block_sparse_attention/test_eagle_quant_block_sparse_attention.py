# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Small real-operator tests. CPU arithmetic is only the golden, never the DUT."""

import json
import math
import pytest
import torch
from tests.ops.device_support import init_test_device, require_support
from tests.ops.eagle_quant_block_sparse_attention.eagle_quant_block_sparse_attention_accuracy_common import (
    OP,
    _double_cast_reference,
    _quantize_probability,
    attributes,
    bit_difference,
    compare,
    compare_output,
    contract,
    dut,
    fingerprint,
    golden,
    input_hashes,
    lengths,
    make_inputs,
    metadata,
    name,
    preview,
    scenario,
    to_device,
)
from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import save, small_device_identity

# Twelve random cases, uniform/normal split 6:6; cross-select instead of a product.
CASES = [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=256 + (i % 2),
        kv_seq_len=256 + (i % 2),
        head_dim=128 if i < 4 else 64,
        layout="BNSD" if i % 4 < 2 else "TND",
        output_dtype="bf16" if i % 2 == 0 else "fp16",
        distribution="uniform" if i % 2 == 0 else "normal",
        seed=20260811 + i,
    )
    for i in range(8)
]
CASES += [
    scenario(
        batch_size=2,
        num_query_heads=4,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=513,
        head_dim=128,
        layout="BNSD" if i < 2 else "TND",
        output_dtype="fp16" if i % 2 else "bf16",
        distribution="normal" if i % 2 else "uniform",
        seed=20260900 + i,
        **({"query_lengths": [257, 256], "kv_lengths": [513, 512]} if i >= 2 else {}),
    )
    for i in range(4)
]
# Dense 512/513 keys exercise the fused 512-column softmax and online max rescaling.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=256,
        kv_seq_len=513,
        head_dim=128,
        layout=layout,
        output_dtype="bf16",
        special=special,
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
    for special in ("dense", "zero", "empty", "partial_empty")
]

# Sparse Q blocks can start inside a 64-token quantization group or straddle its boundary.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=q_len,
        kv_seq_len=385,
        head_dim=64,
        layout=layout,
        output_dtype="fp16",
        distribution="uniform",
        special="q_scale_groups",
        q_block_size=q_block,
    )
    for layout in ("BNSD", "TND")
    for q_block, q_len in ((32, 128), (96, 225), (65, 137))
]

# Exercise both sides of every AIV split boundary, with real and empty final tiles.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=256 + tail,
        kv_seq_len=513,
        head_dim=64 if i % 2 == 0 else 128,
        layout=layout,
        output_dtype="fp16" if i % 2 == 0 else "bf16",
        special="empty" if i % 3 == 0 else "dense",
        distribution="uniform" if layout == "BNSD" else "normal",
        seed=20261000 + i,
    )
    for layout in ("BNSD", "TND")
    for i, tail in enumerate((1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128))
]
# Four gathered KV tiles wrap the three-slot pipeline and exercise middle rescaling at D=64.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=129,
        kv_seq_len=1537,
        head_dim=64,
        layout=layout,
        output_dtype="bf16",
        special="dense",
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
]

# More than one task per core, with a three-tile period mixing empty and nonempty rows.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=64,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=129,
        head_dim=64,
        layout=layout,
        output_dtype="bf16",
        special="partial_empty",
        distribution="uniform" if layout == "BNSD" else "normal",
    )
    for layout in ("BNSD", "TND")
]


# Padded nRound=512 must mask dequantized logits in both DN32 query blocks.
# Reuse the failing negative-logit seed; zero logits independently check valid-key counts.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=2,
        query_seq_len=288,
        kv_seq_len=497 if special == "dense" else 511,
        head_dim=64 if special == "dense" else 128,
        layout=layout,
        output_dtype="fp16" if special == "dense" else "bf16",
        special=special,
        distribution="normal",
        seed=20261002,
    )
    for layout in ("BNSD", "TND")
    for special in ("dense", "zero")
]


CASES += [
    scenario(
        batch_size=1,
        num_query_heads=1,
        num_kv_heads=1,
        query_seq_len=size,
        kv_seq_len=size,
        head_dim=64,
        special="constant_value",
    )
    for size in (256, 257)
]
# Exercise all layout/output keys, aligned and ragged blocks, and empty rows for fixed-scale P.
CASES += [dict(s, precision="mxfp8") for s in CASES if s["special"] != "q_scale_groups"]
# Identical inputs across modes, both layouts/output types, and LSE off/on.
CASES += [dict(s, inner_precise=6) for s in CASES[:4]]


# Prefix presence must preserve the upstream O identity between LSE modes.
CASES += [
    scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=257,
        kv_seq_len=513,
        head_dim=dim,
        precision="mxfp8",
        layout=layout,
        prefix=prefix,
        eff_rows=mode,
    )
    for layout, dim, prefix, mode in [
        ("BNSD", 64, "full", "preset"),
        ("BNSD", 128, "mixed", "preset"),
        ("TND", 64, "mixed", "uniform1-128"),
        ("TND", 128, "mixed", "q128_kv96"),
    ]
]


@pytest.fixture(scope="module", name="device")
def npu_device(request):
    device = init_test_device().index
    require_support(OP)
    import mindiesd  # Register the real operator and its FakeTensor implementation.

    batch = request.config._eqbsa_batch
    if device != batch.plan["parameters"]["device"]:
        raise RuntimeError("small-shape logical device changed after collection")
    path = batch.path / "device.json"
    if not path.exists():
        save(path, small_device_identity(device))
    return device


@pytest.mark.parametrize("s", CASES, ids=name)
def test_small_cpu_golden_and_lse_identity(s, device, request):
    cpu, parameters = make_inputs(s)
    inputs = to_device(cpu, device)
    detail = metadata(inputs, s, parameters)
    print(json.dumps(detail), flush=True)
    request.node.user_properties.append(("inputs", detail))
    off = dict(s, softmax_lse_flag=0)
    original = dut(inputs, off)
    enabled = dut(inputs, s)
    torch.npu.synchronize()
    contract(original, off)
    contract(enabled, s)
    identity_pass = fingerprint(original[0]) == fingerprint(enabled[0])
    request.node.user_properties.append(
        ("O_bitwise_identity", dict(passed=identity_pass, **bit_difference(enabled[0], original[0])))
    )
    expected = golden(cpu, s, staged=True)
    metrics = compare(enabled, expected, s)
    metrics["input_unchanged"] = input_hashes(inputs) == input_hashes(cpu)
    metrics["passed"] &= metrics["input_unchanged"]
    request.node.user_properties.append(("metrics", metrics))
    assert identity_pass, "LSE flag changed O bits (including signed zero)"
    assert metrics["passed"], "O/LSE gates failed; inspect per-output report"
    if s["special"] == "constant_value":
        # Zero logits and unit values give O=1 and LSE=log(number of keys) for every row.
        out, lse = (tensor.cpu() for tensor in enabled)
        torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
        torch.testing.assert_close(lse, torch.full_like(lse, math.log(s["kv_seq_len"])), rtol=0, atol=1e-6)
    if s["special"] == "zero":
        # Independent analytical oracle; does not reuse the staged softmax implementation.
        lses = []
        for b, (qlen, klen) in enumerate(zip(lengths(s, "query"), lengths(s, "kv"))):
            q_block, k_block = detail["attributes"]["block_shape"]
            mask = cpu["block_sparse_mask"][b].repeat_interleave(q_block, -2).repeat_interleave(k_block, -1)
            lses.append(mask[:, :qlen, :klen].sum(-1).float().log().unsqueeze(-1))
        analytical = (
            torch.cat([v.transpose(0, 1) for v in lses]).contiguous() if s["layout"] == "TND" else torch.stack(lses)
        )
        report = compare_output(
            enabled[1], analytical, "LSE", "fp32", basis="zero logits: FP32 log of exact integer valid-key count"
        )
        request.node.user_properties.append(("zero_logits_analytic", report))
        assert report["passed"]


@pytest.mark.parametrize("flag", [-1, 2])
def test_reject_invalid_lse_flag(flag, device, request):
    s = scenario(batch_size=1, num_query_heads=1, num_kv_heads=1, query_seq_len=128, kv_seq_len=128)
    cpu, parameters = make_inputs(s)
    inputs = to_device(cpu, device)
    invalid = dict(s, softmax_lse_flag=flag)
    detail = metadata(inputs, invalid, parameters)
    print(json.dumps(detail), flush=True)
    request.node.user_properties.append(("inputs", detail))

    # Establish that the same inputs and backend work before testing flag rejection.
    valid = dut(inputs, s)
    torch.npu.synchronize()
    contract(valid, s)
    with pytest.raises(RuntimeError):
        dut(inputs, invalid)
        torch.npu.synchronize()


@pytest.mark.parametrize("layout", ["BNSD", "TND"])
@pytest.mark.parametrize("precision,inner_precise", [("int8", 4), ("int8", 6), ("mxfp8", 4)])
@pytest.mark.parametrize("flag", [-1, 0, 1, 2])
def test_fake_lse_flag_contract(layout, precision, inner_precise, flag, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(
        batch_size=1,
        num_query_heads=2,
        num_kv_heads=1,
        query_seq_len=128,
        kv_seq_len=256,
        layout=layout,
        precision=precision,
        inner_precise=inner_precise,
        output_dtype="bf16" if layout == "BNSD" else "fp16",
    )
    spec = preview(s)
    attrs = dict(attributes(s), softmax_lse_flag=flag)
    if layout == "TND":
        attrs["output_dtype"] = torch.float16
    with FakeTensorMode():
        keys = ("query", "key", "value", "block_sparse_mask", "query_scale", "key_scale", "value_scale")
        inputs = {
            key: torch.empty(
                spec[key]["shape"],
                dtype=getattr(torch, spec[key]["dtype"].split()[0]),
                device=f"npu:{device}",
            )
            for key in keys
        }
        op = torch.ops.mindiesd.eagle_quant_block_sparse_attention
        if flag not in (0, 1):
            with pytest.raises(RuntimeError, match="softmax_lse_flag must be 0 or 1"):
                op(**inputs, **attrs)
        else:
            outputs = op(**inputs, **attrs)
            contract(outputs, s, finite=False)
            assert all(output.device == inputs["query"].device for output in outputs)


@pytest.mark.parametrize("precision", ["int8", "mxfp8"])
def test_default_inner_precise_matches_mode_4(precision, device):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from mindiesd.layers._custom_ops import eagle_quant_block_sparse_attention

    s = scenario(
        precision=precision,
        batch_size=1,
        num_query_heads=1,
        num_kv_heads=1,
        query_seq_len=128,
        kv_seq_len=128,
        softmax_lse_flag=1,
    )
    cpu, _ = make_inputs(s)
    inputs = to_device(cpu, device)
    attrs = attributes(s)
    del attrs["inner_precise"]
    op = torch.ops.mindiesd.eagle_quant_block_sparse_attention
    expected = op(**inputs, **attrs, inner_precise=4)
    for entry in (op, eagle_quant_block_sparse_attention):
        actual = entry(**inputs, **attrs)
        assert all(fingerprint(a) == fingerprint(b) for a, b in zip(actual, expected))
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor) for key, tensor in inputs.items()}
        contract(op(**fake, **attrs), s, finite=False)


@pytest.mark.parametrize("layout", ["BNSD", "TND"])
def test_mxfp8_reject_kv_length_mismatch(layout, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(
        precision="mxfp8",
        layout=layout,
        batch_size=1,
        num_query_heads=1,
        num_kv_heads=1,
        query_seq_len=128,
        kv_seq_len=127,
    )
    cpu, _ = make_inputs(s)
    contract(dut(to_device(cpu, device), s), s)
    # V has one extra token. Both 127 and 128 tokens require two scale groups.
    axis = 2 if layout == "BNSD" else 0
    value = cpu["value"]
    cpu["value"] = torch.cat((value, value.narrow(axis, 0, 1)), dim=axis)
    inputs = to_device(cpu, device)
    with pytest.raises(RuntimeError, match="call aclnnEagleQuantBlockSparseAttention failed"):
        dut(inputs, s)
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor) for key, tensor in inputs.items()}
        with pytest.raises(RuntimeError, match="K/V token counts"):
            dut(fake, s)


@pytest.mark.parametrize("layout", ["BNSD", "TND"])
@pytest.mark.parametrize("extra_heads", [("key",), ("value",), ("key", "value")])
def test_mxfp8_fake_reject_kv_heads(layout, extra_heads, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(
        precision="mxfp8",
        layout=layout,
        batch_size=1,
        num_query_heads=4,
        num_kv_heads=1,
        query_seq_len=128,
        kv_seq_len=128,
    )
    cpu, _ = make_inputs(s)
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor).to(f"npu:{device}") for key, tensor in cpu.items()}
        for key in extra_heads:
            for field in (key, key + "_scale"):
                fake[field] = fake[field].repeat_interleave(2, dim=1)
        with pytest.raises(RuntimeError, match="K/V head counts"):
            dut(fake, s)


@pytest.mark.parametrize("layout,q_heads,kv_heads", [("BNSD", 3, 2), ("TND", 1, 2), ("TND", 0, 2), ("BNSD", 2, 0)])
@pytest.mark.parametrize("prefix", ["none", "full"])
def test_mxfp8_reject_invalid_gqa_heads(layout, q_heads, kv_heads, prefix, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(
        precision="mxfp8",
        layout=layout,
        batch_size=1,
        num_query_heads=4,
        num_kv_heads=2,
        query_seq_len=128,
        kv_seq_len=128,
        prefix=prefix,
    )
    cpu, _ = make_inputs(s)
    for key, tensor in cpu.items():
        heads = kv_heads if key in ("key", "value", "key_scale", "value_scale") else q_heads
        cpu[key] = tensor.narrow(1, 0, heads).contiguous()
    s.update(num_query_heads=q_heads, num_kv_heads=kv_heads)
    inputs = to_device(cpu, device)
    with pytest.raises(RuntimeError, match="call aclnnEagleQuantBlockSparseAttention failed"):
        dut(inputs, s)
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor) for key, tensor in inputs.items()}
        with pytest.raises(RuntimeError, match="Q heads must be a positive multiple of KV heads"):
            dut(fake, s)


@pytest.mark.parametrize(
    "precision,precise",
    [("mxfp8", i) for i in (0, 1, 5, 6, 7)] + [("int8", i) for i in (0, 1, 5, 7, 8)],
)
def test_reject_invalid_inner_precise(precision, precise, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(
        precision=precision, batch_size=1, num_query_heads=1, num_kv_heads=1, query_seq_len=128, kv_seq_len=128
    )
    cpu, _ = make_inputs(s)
    inputs = to_device(cpu, device)
    attrs = attributes(s)
    attrs["inner_precise"] = precise
    op = torch.ops.mindiesd.eagle_quant_block_sparse_attention
    message = "inner_precise=4" if precision == "mxfp8" else "inner_precise"
    with pytest.raises(RuntimeError, match=message):
        op(**inputs, **attrs)
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor) for key, tensor in inputs.items()}
        with pytest.raises(RuntimeError, match=message):
            op(**fake, **attrs)


@pytest.mark.parametrize(
    "problem,message",
    [
        ("dtype", "INT32"),
        ("rank", "covering both axes"),
        ("batch", "covering both axes"),
        ("qheads", "covering both axes"),
        ("blocks", "covering both axes"),
        ("axes", "covering both axes"),
        ("mask_grid", "block grid"),
        ("int8_qk", "requires MXFP8"),
    ],
)
def test_block_eff_rows_schema(problem, message, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Use the registered schema and fake implementation with the same physical grid as S=257.
    with FakeTensorMode():

        def tensor(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=f"npu:{device}")

        shape = (1, 2, 257, 128)
        q = tensor(shape, torch.int8 if problem == "int8_qk" else torch.float8_e4m3fn)
        qs = tensor((*shape[:-1], 2, 2), torch.uint8)
        vs = tensor((1, 2, 5, 128, 2), torch.uint8)
        mask = tensor((1, 2, 3, 2 if problem == "mask_grid" else 3), torch.int8)
        row_shape = {
            "rank": (1, 2, 3),
            "batch": (2, 2, 3, 2),
            "qheads": (1, 1, 3, 2),
            "blocks": (1, 2, 2, 2),
            "axes": (1, 2, 3, 1),
        }.get(problem, (1, 2, 3, 2))
        rows = tensor(row_shape, torch.int64 if problem == "dtype" else torch.int32)
        with pytest.raises(RuntimeError, match=message):
            torch.ops.mindiesd.eagle_quant_block_sparse_attention(
                q,
                q,
                q,
                block_sparse_mask=mask,
                num_key_value_heads=2,
                query_scale=qs,
                key_scale=qs,
                value_scale=vs,
                block_eff_rows=rows,
            )


@pytest.mark.parametrize("layout,dim", [("BNSD", 128), ("TND", 64), ("BNSD", 64), ("TND", 128)])
def test_mxfp8_block_eff_rows(layout, dim, device, record_property):
    """Make a shift in a K token or a V scale visible in the weighted mean."""
    qlens, klens = [129, 97], [2305, 1801]
    nh, nk = 4, 2
    ny = (max(klens) + 127) // 128
    scale_lens = [((n + 63) // 64) for n in klens]

    def allocate(seq_lengths, heads, tail, value, dtype):
        shape = (2, heads, max(seq_lengths)) if layout == "BNSD" else (sum(seq_lengths), heads)
        return torch.full((*shape, *tail), value, dtype=dtype)

    def heads_first(tensor, b, seq_lengths):
        if layout == "BNSD":
            return tensor[b, :, : seq_lengths[b]]
        return tensor.narrow(0, sum(seq_lengths[:b]), seq_lengths[b]).transpose(0, 1)

    fp8 = torch.float8_e4m3fn
    q = allocate(qlens, nh, (dim,), 0, fp8)
    k = allocate(klens, nk, (dim,), 1, fp8)
    v = allocate(klens, nk, (dim,), 1, fp8)
    qs = allocate(qlens, nh, (dim // 64, 2), 127, torch.uint8)
    ks = allocate(klens, nk, (dim // 64, 2), 127, torch.uint8)
    vs = allocate(scale_lens, nk, (dim, 2), 127, torch.uint8)
    for b, length in enumerate(klens):
        heads_first(q, b, qlens)[1:, :, 32] = 1
        signal = torch.where(torch.arange(384, length) % 3 == 2, 4.0, -2.0)
        heads_first(v, b, klens)[:, 384:, :] = signal.to(fp8).view(1, -1, 1)
        heads_first(ks, b, klens)[..., 0, 1] = (126 + torch.arange(length) % 3).to(torch.uint8)
        scale = heads_first(vs, b, scale_lens)
        scale[:, 4, :, 0], scale[:, 4, :, 1] = 128, 129
        scale += b
    mask = torch.ones(2, nh, 2, ny, dtype=torch.int8)
    mask[:, 0] = 0
    mask[:, 0, :, 0] = mask[:, 0, :, 2] = 1
    mask[:, 3] = 0
    rows = torch.full((2, nh, ny + 1, 2), 127, dtype=torch.int32)
    rows[:, 0, 0, 1], rows[:, 0, 2, 1] = 17, 33
    rows[:, 0, 0, 0], rows[:, 1, 0, 0] = 65, 97
    rows[:, 2, :, 1] = -1
    rows[:, 1, 1, 0] = 200
    rows[:, 1, -2, 1] = 200

    # Batch 1, Q head 2 uses KV head 1. Each V channel reads exactly one of
    # three token classes, so a misplaced Q/K scale or V scale changes its output.
    rows[1, 2, 0, 0] = 65
    rows[1, 2, 0, 1], rows[1, 2, 2, 1] = 17, 33
    groups = dim // 32
    q_codes = torch.tensor([127, 125, 126, 124][:groups], dtype=torch.uint8)
    k_codes = torch.tensor([125, 127, 124, 126][:groups], dtype=torch.uint8)
    heads_first(q, 1, qlens)[2, :, ::32] = 1
    q_parity = (torch.arange(qlens[1]) % 2).to(torch.uint8).view(-1, 1, 1)
    heads_first(qs, 1, qlens)[2] = q_codes.view(-1, 2) + q_parity
    key_scales = heads_first(ks, 1, klens)[1]
    key_scales[:17] = k_codes.view(-1, 2)
    key_scales[256:288] = q_codes.view(-1, 2)
    key_scales[288] = (q_codes + 1).view(-1, 2)
    channels = torch.arange(dim)
    heads_first(vs, 1, scale_lens)[1] += (channels % 2).to(torch.uint8).view(1, -1, 1)
    values = heads_first(v, 1, klens)[1]
    for start, stop, lane, amplitude in ((0, 17, 0, 8), (256, 288, 1, 2), (288, 289, 2, 16)):
        values[start:stop] = ((channels % 3 == lane) * amplitude).to(fp8)

    args = tuple(t.to(f"npu:{device}") for t in (q, k, v, qs, ks, vs))
    device_rows = rows.to(f"npu:{device}")
    kwargs = {
        "block_eff_rows": device_rows,
        "block_shape": [128, 128],
        "q_input_layout": layout,
        "kv_input_layout": layout,
        "num_key_value_heads": nk,
        "scale_value": 1.0,
        "inner_precise": 4,
        "actual_seq_lengths": qlens,
        "actual_seq_lengths_kv": klens,
        "softmax_lse_flag": 0,
        "query_scale": args[3],
        "key_scale": args[4],
        "value_scale": args[5],
        "output_dtype": torch.bfloat16,
    }

    def forward(sparse, op):
        sparse = sparse.to(f"npu:{device}")
        result, lse = op(*args[:3], block_sparse_mask=sparse, **kwargs)
        assert result.shape == args[0].shape and result.dtype == torch.bfloat16
        assert lse.shape == (*result.shape[:-1], 1) and lse.dtype == torch.float32
        return result.cpu()

    from mindiesd.layers._custom_ops import eagle_quant_block_sparse_attention

    result = forward(mask, torch.ops.mindiesd.eagle_quant_block_sparse_attention)
    ids = torch.arange(ny, dtype=torch.int32).expand(mask.shape)
    table = torch.where(mask.bool(), ids, ny).sort(-1).values
    indexed = forward(table.masked_fill(table == ny, -1), eagle_quant_block_sparse_attention)
    for b, (nq, nkey) in enumerate(zip(qlens, klens)):
        actual = heads_first(result, b, qlens)
        torch.testing.assert_close(actual, heads_first(indexed, b, qlens), rtol=0, atol=0)
        host = tuple(
            heads_first(t, b, lengths).unsqueeze(0)
            for t, lengths in (
                (q, qlens),
                (k, klens),
                (v, klens),
                (qs, qlens),
                (ks, klens),
                (vs, scale_lens),
            )
        )
        batch_s, encoded = _prefix_case((*host, mask[b : b + 1]), rows[b : b + 1])
        expected = golden(encoded, dict(batch_s, scale_value=1.0), staged=True)[0][0]
        metrics = compare_output(actual, expected, "O", "fp8_e4m3")
        record_property(f"batch_{b}_metrics", metrics)
        assert metrics["passed"]
        pos = torch.arange(nkey)
        for h in range(nh):
            kh = h // (nh // nk)
            for x, start in enumerate(range(0, nq, 128)):
                stop = min(start + 128, nq)
                valid = mask[b, h, x, pos // 128].bool() & (pos % 128 < rows[b, h, pos // 128, 1])
                count = min(rows[b, h, x, 0].item(), stop - start) if valid.any() else 0
                assert torch.count_nonzero(actual[h, start + count : stop]) == 0
                if count and h == 2:
                    # This head has distinct results by row and by channel. Check
                    # each live element against the staged golden, including the
                    # single token at original KV position 288 (second scale byte).
                    live = slice(start, start + count)
                    tile = actual[h, live]
                    torch.testing.assert_close(tile, expected[h, live], rtol=0.015, atol=0)
                elif count:
                    logits = heads_first(q, b, qlens)[h, start, 32].float() * torch.exp2(
                        heads_first(ks, b, klens)[kh, :, 0, 1].float() - 127
                    )
                    scales = heads_first(vs, b, scale_lens)[kh, pos // 64, 0, (pos // 32) % 2]
                    encoded = heads_first(v, b, klens)[kh, :, 0].float()
                    values = torch.exp2(scales.float() - 127) * encoded
                    mean = (logits[valid].softmax(0) * values[valid]).sum()
                    if h == 0:
                        assert mean.item() == pytest.approx(1.7 * (2**b), abs=1e-5)
                    tile = actual[h, start : start + count].float()
                    torch.testing.assert_close(tile, mean.expand_as(tile), atol=0.04, rtol=0.04)


def _prefix_inputs(q_len, kv_len):
    """Single-head BNSD inputs with exact E4M3 zeros and unit E8M0 scales."""
    dim = 64
    q = torch.zeros(1, 1, q_len, dim, dtype=torch.float8_e4m3fn)
    k = torch.zeros(1, 1, kv_len, dim, dtype=torch.float8_e4m3fn)
    qs = torch.full((1, 1, q_len, 1, 2), 127, dtype=torch.uint8)
    ks = torch.full((1, 1, kv_len, 1, 2), 127, dtype=torch.uint8)
    vs = torch.full((1, 1, ((kv_len + 63) // 64), dim, 2), 127, dtype=torch.uint8)
    nx, ny = ((q_len + 127) // 128), ((kv_len + 127) // 128)
    mask = torch.ones(1, 1, nx, ny, dtype=torch.int8)
    rows = torch.full((1, 1, max(nx, ny), 2), 128, dtype=torch.int32)
    return (q, k, torch.zeros_like(k), qs, ks, vs, mask), rows


def _prefix_case(host, rows=None):
    q, k = host[:2]
    keys = ("query", "key", "value", "query_scale", "key_scale", "value_scale", "block_sparse_mask")
    s = scenario(
        batch_size=q.shape[0],
        num_query_heads=q.shape[1],
        num_kv_heads=k.shape[1],
        query_seq_len=q.shape[2],
        kv_seq_len=k.shape[2],
        head_dim=q.shape[3],
        prefix="none" if rows is None else "mixed",
        precision="mxfp8",
    )
    inputs = dict(zip(keys, host))
    if rows is not None:
        inputs["block_eff_rows"] = rows
    return s, inputs


def _check_prefix_output(host, rows, device, record_property, metric="metrics"):
    s, cpu = _prefix_case(host, rows)
    inputs = to_device(cpu, device)
    result = dut(inputs, s)
    expected = golden(cpu, s, staged=True)
    metrics = compare(result, expected, s)
    record_property(metric, metrics)
    assert metrics["passed"]
    return result[0].cpu()


@pytest.mark.parametrize("table", [[[1], [3]], [[1, -1], [2, 3]]], ids=["width-1", "width-2-padded"])
def test_mxfp8_compact_index_table(table, device):
    host, _ = _prefix_inputs(256, 512)
    s, cpu = _prefix_case(host)
    for block in range(4):
        cpu["value"][:, :, 128 * block : 128 * (block + 1)] = block + 1
    cpu["block_sparse_mask"] = torch.tensor([[table]], dtype=torch.int32)
    out, lse = dut(to_device(cpu, device), s)
    for row, indices in enumerate(table):
        selected = [idx for idx in indices if idx >= 0]
        q = slice(128 * row, 128 * (row + 1))
        # Zero logits give equal weights, with V constant within each selected block.
        expected = sum(idx + 1 for idx in selected) / len(selected)
        actual = out[0, 0, q].cpu().float()
        torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=0, atol=0)
        actual_lse = lse[0, 0, q].cpu()
        torch.testing.assert_close(actual_lse, torch.full_like(actual_lse, math.log(128 * len(selected))))


def test_mxfp8_block_eff_rows_shared_axes(device, record_property):
    host, rows = _prefix_inputs(256, 384)
    _, _, v, _, _, _, mask = host
    mask[0, 0] = torch.tensor([[1, 0, 1], [0, 1, 1]])
    rows[0, 0, :2, 0] = torch.tensor([1, 65])
    rows[0, 0, :, 1] = torch.tensor([17, 32, 33])
    v[:, :, :128], v[:, :, 128:256], v[:, :, 256:] = 1, 3, 5
    result = _check_prefix_output(host, rows, device, record_property)[0, 0].float()

    # Both Q blocks read the same 33-token prefix of KV block 2.
    for live, mean in (
        (slice(0, 1), (17 + 33 * 5) / 50),
        (slice(128, 193), (32 * 3 + 33 * 5) / 65),
    ):
        target = torch.full_like(result[live], mean)
        torch.testing.assert_close(result[live], target, rtol=0.005, atol=0)


@pytest.mark.parametrize("last_prefix", [0, 64, 65], ids=["packed-448", "packed-512", "packed-576"])
def test_mxfp8_block_eff_rows_packed_tile(last_prefix, device, record_property):
    host, rows = _prefix_inputs(128, 640)
    q, k, v = host[:3]
    rows[0, 0, 0, 0] = 65
    rows[0, 0, :, 1] = torch.tensor([128, 128, 128, 63, last_prefix])
    q[..., 0] = 1
    k[0, 0, 576, 0] = 16  # score 2 at the first valid column of the second tile
    for token in (447, 577):
        k[0, 0, token, 0] = 64
        v[0, 0, token, 3::4] = 448
    for lane, token in enumerate((446, 575, 576)):
        v[0, 0, token, lane::4] = 256
    result = _check_prefix_output(host, rows, device, record_property)[0, 0, :65].float()

    # Original positions 446, 575 and 576 each contribute to a separate lane.
    # When 576 enters, its new maximum also rescales the first tile's numerator and sum.
    peak = math.exp(2) if last_prefix == 65 else 0.0
    denominator = 447 + min(last_prefix, 64) + peak
    means = torch.tensor([256, 256 if last_prefix >= 64 else 0, 256 * peak, 0]) / denominator
    torch.testing.assert_close(result, means.repeat(16).expand_as(result), rtol=0.005, atol=0)


def test_mxfp8_block_eff_rows_masked_kv_invariance(device, record_property):
    data, _ = make_inputs(
        scenario(
            batch_size=1,
            num_query_heads=1,
            num_kv_heads=1,
            query_seq_len=128,
            kv_seq_len=384,
            head_dim=64,
            precision="mxfp8",
            distribution="uniform",
        )
    )
    host = tuple(
        data[k] for k in ("query", "key", "value", "query_scale", "key_scale", "value_scale", "block_sparse_mask")
    )
    q, k, v, qs, ks, vs, mask = host
    mask[0, 0, 0] = torch.tensor([1, 0, 1])
    rows = torch.tensor([[[[65, 17], [0, 128], [0, 33]]]], dtype=torch.int32)
    vs[0, 0, 0, :, 1] = 0x7E  # 0.5 for the fully masked tokens [32, 64).
    baseline = _check_prefix_output(host, rows, device, record_property, "baseline_metrics")

    # Vary only the unused high half. The low byte still scales live tokens.
    changed_vs = vs.clone()
    changed_vs[0, 0, 0, :, 1] = 0x81  # 4.0
    scale_only = (q, k, v, qs, ks, changed_vs, mask)
    rescaled = _check_prefix_output(scale_only, rows, device, record_property, "scale_metrics")
    assert torch.equal(baseline.view(torch.int16), rescaled.view(torch.int16))

    changed_k, changed_v = k.clone(), v.clone()
    for excluded in (slice(17, 128), slice(128, 256), slice(289, 384)):
        changed_k[:, :, excluded] = 448
        changed_v[:, :, excluded] = -448
    changed = (q, changed_k, changed_v, qs, ks, changed_vs, mask)
    after = _check_prefix_output(changed, rows, device, record_property, "changed_metrics")
    assert torch.equal(baseline.view(torch.int16), after.view(torch.int16))


def test_mxfp8_block_eff_rows_v_slot_reuse(device, record_property):
    # One Q task consumes four packed tiles on the same AIC: ping, pong, ping, pong.
    host, rows = _prefix_inputs(128, 2305)
    q, k, v = host[:3]
    rows[0, 0, 0, 0] = 65
    rows[0, 0, 8:, 1] = 0
    rows[0, 0, 8:14, 1] = torch.tensor([1, 63, 128, 128, 128, 33])
    # A constant score keeps the probabilities uniform. Its FP16 low byte is 0x7f
    # (E4M3 NaN) in the UB shared by S and P: (8 + 1 - 1/128) / 8 = FP16 0x3c7f.
    q[..., :3] = torch.tensor([8, 1, -0.125], dtype=q.dtype)
    k[..., :3] = torch.tensor([1, 1, 0.0625], dtype=k.dtype)
    v[..., 2:] = 1

    # The two signed markers in each priming tile cancel. Tile 2 has a gap at
    # [1,64) in ping. In pong, tile 3 pads [33,48) and skips [48,64).
    v[0, 0, 16:32, 0] = 448
    v[0, 0, 64:80, 0] = -448
    v[0, 0, 512 + 32 : 512 + 64, 1] = 448
    v[0, 0, 512 + 64 : 512 + 96, 1] = -448

    live = _check_prefix_output(host, rows, device, record_property)[0, 0, :65]
    assert torch.count_nonzero(live[:, 0]) == 0, "ping: contribution from an internal KV gap"
    assert torch.count_nonzero(live[:, 1]) == 0, "pong: contribution from the 64-row MX tail"
    torch.testing.assert_close(live[:, 2:], torch.ones_like(live[:, 2:]), rtol=0.01, atol=0)


def test_int8_probability_modes_reject_non_int8_key(device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    s = scenario(num_query_heads=1, num_kv_heads=1, query_seq_len=128, kv_seq_len=128, inner_precise=6)
    cpu, _ = make_inputs(s)
    cpu["key"] = cpu["key"].half()
    inputs = to_device(cpu, device)
    with pytest.raises(RuntimeError, match="INT8 Q/K"):
        dut(inputs, s)
    with FakeTensorMode() as mode:
        fake = {key: mode.from_tensor(tensor) for key, tensor in inputs.items()}
        with pytest.raises(RuntimeError, match="INT8 Q/K"):
            dut(fake, s)


@pytest.mark.parametrize("keys", [128, 512])
def test_int8_probability_modes(keys, device):
    """Isolate the PV numerator on both the generic and fused softmax paths."""

    # Both small gaps give half(448 * p) == 400. FP32 scaling preserves
    # 400.09375 vs 399.875 on opposite sides of the E4M3 midpoint.
    gaps = torch.tensor([32.0, 0.11309814453125, 0.1136474609375])
    heads, rows, dim = len(gaps), 128, 64
    s = scenario(
        query_seq_len=rows, kv_seq_len=keys, num_query_heads=heads, num_kv_heads=1, head_dim=dim, output_dtype="fp16"
    )
    q = torch.zeros(1, heads, rows, dim, dtype=torch.int8)
    q[..., 0] = 1
    k = torch.zeros(1, 1, keys, dim, dtype=torch.int8)
    k[0, 0, 0, 0] = 1
    v = torch.ones_like(k)
    v[:, :, 0] = 0
    inputs = {
        "query": q,
        "key": k,
        "value": v.to(torch.float8_e4m3fn).view(torch.int8),
        "query_scale": (gaps * math.sqrt(dim)).view(1, heads, 1).repeat(1, 1, rows // 64),
        "key_scale": torch.ones(1, 1, keys // 64),
        "value_scale": torch.ones(1, 1, dim),
        "block_sparse_mask": torch.ones(1, heads, 1, keys // 128, dtype=torch.int8),
    }
    data = to_device(inputs, device)
    expected = {4: [2**-9, 416, 416], 6: [0, 416, 416]}
    # Omit the schema argument itself. The gap-32 head distinguishes mode 4 from 6.
    attrs = dict(attributes(s), output_dtype=torch.float16)
    del attrs["inner_precise"]
    op = torch.ops.mindiesd.eagle_quant_block_sparse_attention
    default_out, default_lse = op(**data, **attrs)
    lse_fingerprints = set()
    for mode, weights in expected.items():
        out, lse = op(**data, **attrs, inner_precise=mode)
        if mode == 4:
            assert fingerprint(default_out) == fingerprint(out)
            assert fingerprint(default_lse) == fingerprint(lse)
        lse_fingerprints.add(fingerprint(lse))
        row_sum = (lse.cpu() - gaps.view(1, heads, 1, 1)).exp()
        weight = out.cpu().float() * row_sum * (448 / (keys - 1))
        ref = torch.tensor(weights, dtype=torch.float32).view(1, heads, 1, 1)
        torch.testing.assert_close(weight, ref.expand_as(weight), rtol=2**-9, atol=0)
    assert len(lse_fingerprints) == 1, "Changing P encoding changed LSE"


@pytest.mark.parametrize("stride", [1, 4])
def test_int8_constant_value_peak_position(stride, device):
    """Mode 6 lets negligible probabilities round to zero."""

    rows, keys, dim = 256, 65537, 128
    peaks = [0, keys // 2, keys - 1]
    s = scenario(query_seq_len=rows, kv_seq_len=keys, num_query_heads=len(peaks), num_kv_heads=1, head_dim=dim)
    q = torch.zeros(1, len(peaks), rows, dim, dtype=torch.int8)
    k = torch.zeros(1, 1, keys, dim, dtype=torch.int8)
    mask = torch.zeros(1, len(peaks), rows // 128, (keys + 127) // 128, dtype=torch.int8)
    mask[..., ::stride] = 1
    for head, peak in enumerate(peaks):
        q[0, head, :, head] = 16
        k[0, 0, peak, head] = 16
        mask[0, head, :, peak // 128] = 1
    inputs = {
        "query": q,
        "key": k,
        "value": torch.ones_like(k).to(torch.float8_e4m3fn).view(torch.int8),
        "query_scale": torch.ones(1, len(peaks), rows // 64),
        "key_scale": torch.ones(1, 1, (keys + 63) // 64),
        "value_scale": torch.ones(1, 1, dim),
        "block_sparse_mask": mask,
    }
    out, lse = dut(to_device(inputs, device), dict(s, inner_precise=6))
    # A convex combination of identical vectors is the same vector, independent of peak location.
    torch.testing.assert_close(out.cpu(), torch.ones_like(q, dtype=out.dtype), rtol=0, atol=2**-7)
    assert torch.isfinite(lse).all()


@pytest.mark.parametrize("keys", [497, 512])
def test_int8_softmax_subnormals(keys, device):
    """A zero-only fix must not discard representable E4M3 subnormals."""

    peaks = [99, 93, 90, 88, 86, 84, 83, 82]
    heads, rows, dim = len(peaks), 128, 64
    s = scenario(query_seq_len=rows, kv_seq_len=keys, num_query_heads=heads, num_kv_heads=1, head_dim=dim)
    q = torch.zeros(1, heads, rows, dim, dtype=torch.int8)
    k = torch.zeros(1, 1, keys, dim, dtype=torch.int8)
    v = torch.ones_like(k)
    v[:, :, 0] = 0
    for h, peak in enumerate(peaks):
        q[0, h, :, h] = 1
        k[0, 0, 0, h] = peak
    inputs = {
        "query": q,
        "key": k,
        "value": v.to(torch.float8_e4m3fn).view(torch.int8),
        "query_scale": torch.ones(1, heads, rows // 64),
        "key_scale": torch.ones(1, 1, (keys + 63) // 64),
        "value_scale": torch.ones(1, 1, dim),
        "block_sparse_mask": torch.ones(1, heads, 1, (keys + 127) // 128, dtype=torch.int8),
    }
    out, lse = dut(to_device(inputs, device), dict(s, inner_precise=6))
    # 448 * exp(-peak / 8) rounds to codes 1..8. Undo the unquantized
    # normalization to isolate the weight of each of the keys - 1 equal terms.
    maximum = torch.tensor(peaks).view(1, heads, 1, 1) / math.sqrt(dim)
    expected_lse = maximum + torch.log1p((keys - 1) * torch.exp(-maximum))
    torch.testing.assert_close(lse.cpu(), expected_lse.expand_as(lse), atol=0.004, rtol=0)
    code = out.cpu().float() * (lse.cpu() - maximum).exp() * (448 * 512 / (keys - 1))
    expected = torch.arange(1, 9, dtype=torch.float32).view(1, heads, 1, 1)
    torch.testing.assert_close(code, expected.expand_as(code), atol=0.06, rtol=0)


@pytest.mark.parametrize("on_npu", [False, True], ids=["cpu", "npu"])
def test_int8_softmax_e4m3_rounding(on_npu, device):
    """Check every nonnegative half probability against exact E4M3 midpoints."""

    p = torch.arange(0x3C01, dtype=torch.int16).view(torch.float16)
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = (levels[:-1] + levels[1:]) * 0.5
    expected = torch.bucketize((p * 448).float(), midpoints, right=True)
    # The double-cast reference scales in FP32. At an exact midpoint select the even code.
    lower = torch.bucketize(p.float() * 448, midpoints)
    upper = torch.bucketize(p.float() * 448, midpoints, right=True)
    expected_even = torch.where(lower % 2 == 0, lower, upper)
    if on_npu:
        p = p.to(f"npu:{device}")
    else:
        assert torch.equal(_quantize_probability(p, 6), levels[expected])
        assert torch.equal(_double_cast_reference(p), levels[expected_even])
    scaled = (p * 400) * torch.full_like(p, 1.75 / 400)
    codes = (scaled.cpu().view(torch.int16).int() + 64) >> 7
    assert expected[402].item() == 5
    assert torch.equal(codes.long(), expected)
    cast = (p.float() * 448).to(torch.float8_e4m3fn).view(torch.int8).cpu()
    assert torch.equal(cast.long(), expected_even)

# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Independent numerical anchors for the BNSD MXFP4 CPU reference."""

import math

import pytest
import torch

from tests.ops.eagle_quant_block_sparse_attention import mxfp4_attention_common as fp4
from tests.ops.eagle_quant_block_sparse_attention.eagle_quant_block_sparse_attention_accuracy_common import (
    golden,
    make_inputs,
    preview,
    scenario,
)
from tests.ops.eagle_quant_block_sparse_attention.eqbsa_cases import parse, scene_name, selections
from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import Batch


@pytest.mark.parametrize("algo", [4, 5])
def test_zero_logits_and_masked_tail(algo):
    packed, mask = fp4.make_case(1, 4, 4, 65, 257, "zero")
    out, lse = fp4.reference(packed, mask, algo)
    assert out.shape == (1, 4, 65, 128)
    assert lse.shape == (1, 4, 65, 1)
    # Three KV blocks of length 128, 128 and 1. Each visible key contributes P=6.
    for head, count in enumerate((1, 129, 257)):
        expected = math.log(6 * count) - 1.9599609375
        torch.testing.assert_close(lse[:, head], torch.full_like(lse[:, head], expected), rtol=0, atol=1e-6)
        assert (out[:, head, :, ::2] == 1).all()
        assert (out[:, head, :, 1::2] == -1).all()
    assert not out[:, 3].count_nonzero()
    assert torch.isneginf(lse[:, 3]).all()


@pytest.mark.parametrize("algo,weight", [(4, 4), (5, 6)])
def test_exp_half_rounding(algo, weight):
    # Dot = -412, FP16 score = -36.40625, aligned exponent = -52.
    # EXP subtracts -38.03125, so exp(1.625) rounds to FP4 6. FP32 sub would give 4.
    packed, mask = fp4.make_case(1, 1, 1, 1, 1, "rounding")
    out, lse = fp4.reference(packed, mask, algo)
    assert (out == 1).all()
    assert lse.item() == pytest.approx(math.log(weight) - 52 * math.log(2) - 1.9599609375, abs=5e-6)


@pytest.mark.parametrize("sk", [513, 576, 577])
def test_v_scale_pairs(sk):
    # One E8M0 byte per 32 tokens, two consecutive bytes per channel.
    scales = torch.arange(math.ceil(sk / 32) * 128, dtype=torch.int32).reshape(1, 1, -1, 128)
    scales = (scales % 31 + 100).to(torch.uint8)
    pairs = fp4.pack_v_scales(scales)
    assert pairs.shape == (1, 1, math.ceil(sk / 64), 128, 2)
    for i in range(scales.size(2)):
        assert torch.equal(pairs[:, :, i // 2, :, i % 2], scales[:, :, i])
    if scales.size(2) % 2:
        assert (pairs[:, :, -1, :, 1] == 127).all()


@pytest.mark.parametrize("algo", [4, 5])
@pytest.mark.parametrize("kind", ["normal", "zero", "rounding"])
def test_production_reference_matches_staged(algo, kind):
    packed, mask = fp4.make_case(1, 4, 2, 7, 257, kind)
    data = fp4.packed_inputs(packed, mask)
    s = scenario(precision="mxfp4", inner_precise=algo)
    out, lse = golden(data, s, staged=True)
    expected, expected_lse = fp4.reference(packed, mask, algo)
    torch.testing.assert_close(out, expected.bfloat16(), atol=0.001, rtol=0.001)
    torch.testing.assert_close(lse, expected_lse, atol=5e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["accuracy", "perf"])
def test_mxfp4_batch_selection(kind):
    _, plan = parse(kind, [])
    cases = selections(plan, perf=kind == "perf")
    assert len({scene_name(s) for s in cases}) == len(cases)
    fp4_cases = [s for s in cases if s["precision"] == "mxfp4"]
    assert len(fp4_cases) == (4 if kind == "perf" else 8)
    assert {(s["inner_precise"], s["softmax_lse_flag"]) for s in fp4_cases} == {
        (4, 0),
        (4, 1),
        (5, 0),
        (5, 1),
    }
    args = ["--precision", "mxfp4", "--inner-precise", "5", "--softmax-lse-flag", "1"]
    if kind == "accuracy":
        args.extend(["--distribution", "normal"])
    _, filtered = parse(kind, args)
    matches = selections(filtered, perf=kind == "perf")
    assert len(matches) == 1
    case = matches[0]
    assert (case["inner_precise"], case["softmax_lse_flag"]) == (5, 1)
    for invalid in (["--layout", "TND"], ["--head-dim", "64"], ["--prefix", "full"]):
        with pytest.raises(SystemExit):
            parse(kind, args + invalid)


def test_mxfp4_physical_inputs():
    s = scenario(precision="mxfp4", num_query_heads=2, num_kv_heads=1, query_seq_len=7, kv_seq_len=513)
    inputs, _ = make_inputs(s)
    spec = preview(s)
    for key, tensor in inputs.items():
        assert list(tensor.shape) == spec[key]["shape"]
        assert tensor.is_contiguous()
    assert spec["attention_out"]["shape"] == [1, 2, 7, 128]
    assert (inputs["value_dtype_scale"][..., -1, :, 1] == 127).all()


def test_mxfp4_batch_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("R", str(tmp_path))
    _, plan = parse("accuracy", ["--precision", "mxfp4"])
    path = tmp_path / "batch"
    batch = Batch("accuracy", plan, output=path)
    try:
        batch.commit("case/1", metric=1)
    finally:
        batch.close()
    with pytest.raises(FileExistsError):
        Batch("accuracy", plan, output=path)
    with pytest.raises(SystemExit):
        parse("accuracy", ["--resume", str(path), "--inner-precise", "4"])
    resumed = Batch("accuracy", plan, resume=path)
    try:
        assert resumed.get("case/1")["metric"] == 1
    finally:
        resumed.close()

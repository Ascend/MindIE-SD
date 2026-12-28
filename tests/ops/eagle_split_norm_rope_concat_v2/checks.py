# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reusable device assertions and directed inputs for V2."""

from dataclasses import replace
import json
from pathlib import Path
import re

import torch
from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP, Case, SEED
from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
    checked_repeat,
    compare,
    describe,
    fingerprints,
    make_inputs,
    move,
    reference,
    snapshot,
)

BASE = Case(3, (3, 1, 1), (32, 48, 48), 1, "fp16", True, False, False, "normal", SEED, rank=2)


def verify(case, host, device, record_property):
    inputs = move(host, device)
    describe(inputs, case)
    saved = snapshot(inputs)
    record_property("inputs", fingerprints(host))
    actual = checked_repeat(inputs, case, saved)
    cpu = move(actual, "cpu")
    metrics = compare(cpu, reference(host, case), case=case)
    record_property("metrics", metrics)
    return cpu


def verify_pipeline(case, device, request, record_property, expected_slots=2):
    """Optionally require evidence of the actual host plan instead of inferring it from shape."""
    strict = request.config._snrc_v2_batch.plan["settings"]["check_host_route"]
    capture = request.getfixturevalue("capfd") if strict else None
    if capture:
        capture.readouterr()
    verify(case, make_inputs(case), device, record_property)
    if not capture:
        record_property("host_route", "UNVERIFIED")
        return
    out, err = capture.readouterr()
    log = out + "\n" + err
    print(log)
    plans = re.findall(
        r"EAGLE950_TILE C=(\d+) Tq=(\d+) Tk=(\d+) Tv=(\d+) cacheTokens=(\d+) cacheSlots=(\d+) phaseBytes=(\d+)", log
    )
    blocks = re.findall(r"is950=1, UB query=.*?blockDim=(\d+)", log)
    assert plans and blocks, f"Missing Ascend 950 Host tiling logs for {case.label()}"
    assert len(set(plans)) == len(set(blocks)) == 1, (plans, blocks)
    _, tq, tk, tv, window, slots, phase_bytes = map(int, plans[0])
    # These probes use B=1. The longest interval is ceil(S/blockDim).
    cores = int(blocks[0])
    span = (case.seq + cores - 1) // cores
    assert slots == expected_slots and phase_bytes == (4 if case.fp32_phase else 2), plans
    assert (span > window) == (slots == 2), (plans, span)
    if len(set(case.heads)) > 1:
        assert len({tq, tk, tv}) == 3, plans
        assert min(tk, window, span) > tv, f"K did not need a second V transfer: {plans} span={span}"
    record_property("host_route", dict(tq=tq, tk=tk, tv=tv, cache=window, slots=slots, blockDim=cores, span=span))


def grouped_case_950(seq, heads, compact, bnsd):
    return replace(
        BASE,
        seq=seq,
        batch=1,
        heads=heads,
        sections=(16, 56, 56),
        compact=compact,
        bnsd=bnsd,
        fp32=bnsd,
        dtype="bf16" if compact else "fp16",
        distribution="normal" if compact else "uniform",
    )


def encoded(case):
    dtype = torch.float16 if case.dtype == "fp16" else torch.bfloat16
    heads = list(case.heads)
    qkv = torch.ones(case.shape, dtype=dtype)
    qkv[..., sum(heads[:2]) :, ::2] = -0.0
    qkv[..., sum(heads[:2]) :, 1::2] = 0.0
    qw = torch.arange(1, case.dim + 1, dtype=dtype)
    print("Directed input Q/K=1, V alternating -0/+0, Q weight=1..D, K weight=-Q weight")
    return qkv, qw, -qw, torch.zeros(case.cache, dtype=dtype), torch.ones(case.cache, dtype=dtype), heads


def assert_compiled_keys():
    """Inspect the packaged kernel lists, including unreachable keys that runtime tests cannot detect."""
    import mindiesd

    vendor = Path(mindiesd.__file__).parent / "ops/vendors/aie_ascendc"
    folder = vendor / "op_impl/ai_core/tbe/kernel/ascend950" / OP
    if not folder.is_dir():
        raise AssertionError(f"Missing bundled Ascend 950 kernel metadata in {folder}")
    seen = set()
    all_keys = set()
    for path in folder.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        args = data["supportInfo"]["inputs"]
        signature = (args[0]["dtype"], args[4]["dtype"])
        assert signature not in seen and args[4]["dtype"] == args[5]["dtype"]
        seen.add(signature)
        modes = (11, 21) if signature[0] == "float16" else (12, 22, 32)
        expected = {key + dim + fma for key in modes for dim in (0, 100, 1000) for fma in (0, 10000)}
        if signature == ("bfloat16", "float32"):
            expected.update({20012, 30012, 31012, 40012, 41012})
        keys = [int(item["kernelName"].rsplit("_", 1)[1]) for item in data["kernelList"]]
        assert sorted(keys) == sorted(expected), (signature, keys)
        all_keys.update(keys)
    assert seen == {("float16", "float16"), ("bfloat16", "bfloat16"), ("bfloat16", "float32")}
    assert len(all_keys) == 35


INVALID = (
    ("empty", [], 1, 128, 64, "1 to 64"),
    ("zero", [0, 128], 1, 128, 64, "positive even"),
    ("negative", [-2, 34], 0, 128, 16, "positive even"),
    ("odd", [31, 49, 48], 0, 128, 64, "positive even"),
    ("overflow", [64, 66], 1, 128, 64, "exceeds"),
    ("too-many", [2] * 65, 1, 128, 64, "1 to 64"),
    ("int64", [2, 2**63 - 2], 1, 128, 64, "exceeds"),
    ("invalid-R", [16, 32], 0, 128, 24, "must total"),
    ("zero-R", [0], 1, 128, 64, "positive even"),
    ("width", [32, 48, 48], 1, 128, 48, "last dimension"),
    ("mode", [32, 48, 48], 2, 128, 64, "rope_type"),
    ("D64-half", [16, 32], 1, 64, 24, "grouped Half"),
    ("D64-R", [32], 0, 64, 16, "must total"),
    ("D64-omitted", None, 0, 64, 24, "head_dim"),
)


def invoke_indexed(x, gamma, phase, ids, **changes):
    args = dict(
        qkv=x,
        norm_query_weight=gamma,
        norm_key_weight=gamma,
        rope_cos=phase,
        rope_sin=phase,
        head_counts=[24] * 3,
        norm_type=3,
        rope_type=1,
        rotary_dim=[96],
        output_bnsd=False,
        norm_out_fp32=True,
        token_indices=ids,
        weight_indices=ids,
    )
    return getattr(torch.ops.mindiesd, OP)(**{**args, **changes})


def contract_cases(backend, invalid):
    # Native validates all cases. FakeTensor and Meta share the shape function.
    return invalid if backend == "native" else invalid[int(backend == "meta") :: 2]


def assert_v2_schema(op, legacy):
    def fields(schema):
        return [(a.name, str(a.type), a.kwarg_only, a.default_value) for a in schema.arguments]

    packed = fields(legacy._schema)
    current = fields(op._schema)[:-6]
    # Only V1 can append the optional partition count to the shared arguments.
    if packed[-1] == ("num_head_partitions", "int", True, 1):
        packed.pop()
    assert packed[8] == ("rotary_dim", "Optional[int]", False, None)
    packed[5] = ("head_counts", "Optional[List[int]]", False, None)
    packed[8] = ("rotary_dim", "Optional[List[int]]", False, None)
    assert current == packed
    assert not op._schema.arguments[5].has_default_value()
    assert op._schema.arguments[8].has_default_value()
    fused, gain, cache = op._schema.arguments[-6:-3]
    assert fields(op._schema)[-3:] == [
        ("token_indices", "Optional[Tensor]", True, None),
        ("weight_indices", "Optional[Tensor]", True, None),
        ("validate_indices", "bool", True, True),
    ]
    assert cache.name == "k_cache_mode" and cache.kwarg_only and cache.has_default_value()
    assert cache.default_value is None and len(op._schema.returns) == 4
    assert len(legacy._schema.returns) == 3
    assert gain.name == "norm_bf16_gain" and gain.kwarg_only and gain.default_value is False
    assert fused.name == "rope_fused" and fused.kwarg_only and fused.default_value is False


def indexed_invalid_inputs(x, gamma, phase, ids):
    return (
        dict(token_indices=None),
        dict(weight_indices=None),
        dict(weight_indices=ids[:2]),
        dict(token_indices=ids.float()),
        dict(token_indices=ids.repeat(2)[::2]),
        dict(norm_key_weight=gamma[0]),
        dict(norm_query_weight=gamma.bfloat16()),
        dict(rotary_dim=[48, 48]),
        dict(rope_cos=phase.bfloat16(), rope_sin=phase.bfloat16()),
        dict(rope_fused=True),
        dict(norm_bf16_gain=True),
        dict(norm_out_fp32=False),
        dict(k_cache_mode=0),
        dict(qkv=x.unsqueeze(0)),
        dict(head_counts=[12, 24, 36]),
        dict(output_bnsd=True),
    )

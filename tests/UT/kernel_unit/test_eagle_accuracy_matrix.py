"""CPU assertions prevent reduced device matrices from dropping coverage axes."""

import ast
import importlib
import os
import sys
import unittest
from itertools import product
from math import prod
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from tests.ops.eagle_indexed_gate_norm_modulate.accuracy_cases import (
    ACCURACY_CASES,
    BOUNDARY_CASES,
    DEFAULT_EPS_CASES,
    DEFAULT_OUTPUT_CASES,
    DTYPE_PAIRS,
)


def test_all_original_boundaries_and_dtype_distribution_triples():
    assert len(BOUNDARY_CASES) == 23
    assert {case[1] for case in BOUNDARY_CASES} == {
        1,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        3968,
        3969,
        4095,
        4096,
        4097,
        5376,
        6144,
        6145,
        6655,
        6656,
        6657,
        7167,
        7168,
    }
    assert {case[0] for case in BOUNDARY_CASES} == {0, 1, 3, 81}
    assert len(ACCURACY_CASES) == 28
    assert {tuple(case[3:]) for case in ACCURACY_CASES} == set(BOUNDARY_CASES)
    assert {tuple(case[:3]) for case in ACCURACY_CASES} == {
        (distribution, *pair) for distribution, pair in product(("uniform", "normal"), DTYPE_PAIRS)
    }
    assert {tuple(case[1:3]) for case in ACCURACY_CASES if case[3] == 0} == set(DTYPE_PAIRS)
    for width in (1, 7168):
        assert {case[1] for case in ACCURACY_CASES if case[4] == width} == {torch.float16, torch.bfloat16}
    assert {case[5] for case in ACCURACY_CASES if case[6]} == {torch.int32, torch.int64}


def test_defaults_preserve_pairwise_axes():
    assert {tuple(case[:2]) for case in DEFAULT_OUTPUT_CASES} == set(
        product(("uniform", "normal"), (torch.float16, torch.bfloat16))
    )
    assert {case[2] for case in DEFAULT_OUTPUT_CASES} == {1e-6, 1e-3}
    for first, second in ((0, 1), (0, 2), (1, 2)):
        assert len({(case[first], case[second]) for case in DEFAULT_EPS_CASES}) == 4


def test_actual_pytest_matrix_uses_representative_rows():
    path = (
        Path(__file__).parents[2]
        / "ops/eagle_indexed_gate_norm_modulate/test_eagle_indexed_gate_norm_modulate_accuracy.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_accuracy")
    count = 1
    for decorator in function.decorator_list:
        if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute):
            if decorator.func.attr == "parametrize":
                values = decorator.args[1]
                count *= (
                    len(ACCURACY_CASES)
                    if isinstance(values, ast.Name) and values.id == "ACCURACY_CASES"
                    else len(values.elts)
                )
    assert count == 28


def test_mx_branch_isolation_covers_effective_inputs():
    module = importlib.import_module("tests.ops.eagle_split_norm_rope_concat.test_eagle_split_norm_rope_concat")
    marks = module.test_mx_branch_isolation.pytestmark
    (cases,) = (mark.args[1] for mark in marks if mark.name == "parametrize")
    covered = set()
    # Inspect the actual cache widths and operator attributes, not just the pytest IDs.
    with torch.random.fork_rng(devices=[]):
        for case in cases:
            family, fmt, *_ = case.values
            inputs, attrs = module._mx_small_inputs(*case.values)
            rotary = attrs["rotary_dim"]
            width = inputs[3].shape[-1]
            assert width == inputs[4].shape[-1] and width in (rotary, rotary // 2)
            covered.add((family, fmt, attrs["output_bnsd"], width == rotary, attrs["norm_out_fp32"]))
    flags = (False, True)
    expected = set(product(range(5), ("mxfp4", "mxfp8"), flags, flags, flags))
    assert covered == expected
    assert len(cases) == len(expected)
    assert set(module._MX_SWITCHES) == set(product(flags, repeat=3))


def test_split_retains_unique_regression_matrix():
    folder = Path(__file__).parents[2] / "ops/eagle_split_norm_rope_concat"
    assert [path.name for path in folder.glob("test*.py")] == ["test_eagle_split_norm_rope_concat.py"]
    module = importlib.import_module(f"tests.ops.{folder.name}.test_{folder.name}")
    functions = {
        name: getattr(function, "pytestmark", ()) for name, function in vars(module).items() if name.startswith("test_")
    }
    counts = {
        name: prod(len(mark.args[1]) for mark in marks if mark.name == "parametrize")
        for name, marks in functions.items()
    }
    legacy = {name for name in counts if not name.startswith(("test_950_", "test_910b_", "test_mx_"))}
    assert counts["test_head64_token_groups"] == 4
    assert sum(counts[name] for name in legacy) == 100 + 4 + 8
    native = {
        name
        for name in legacy
        if any(mark.name == "usefixtures" and "supported_soc" in mark.args for mark in functions[name])
    }
    assert sum(counts[name] for name in native) == 38
    assert counts["test_950_rotary_boundaries"] == 32
    assert counts["test_950_independent_head_tiles"] == 16
    assert counts["test_950_rejects_each_head_above_128"] == 3
    assert counts["test_910b_paired_output_rotation"] == 40
    assert counts["test_head_partitions_one"] == 8
    assert counts["test_950_partitioned_store"] == 8
    assert counts["test_950_partitioned_production_shapes"] == 2
    assert counts["test_950_partitioned_shape"] == 2
    assert counts["test_950_partitioned_contract"] == 12
    mx_count = sum(count for name, count in counts.items() if name.startswith("test_mx_"))
    assert sum(counts.values()) - mx_count == 100 + 4 + 24 + 32 + 16 + 3 + 40 + 1 + 8 + 8 + 2 + 2 + 12
    assert counts["test_mx_branch_isolation"] == 80
    assert mx_count == 100 + 80 + 48 + 2
    assert counts["test_mx_single_token_many_value_heads"] == 2
    tile_axes = {
        mark.args[0]: set(mark.args[1]) for mark in functions["test_mx_value_tile_layout"] if mark.name == "parametrize"
    }
    assert counts["test_mx_value_tile_layout"] == 48
    assert tile_axes == {
        "layout": {"SND", "BSND", "BNSD"},
        "fmt": {"mxfp4", "mxfp8"},
        "dim": {64, 128},
        "v_heads": {1, 4},
        "seq": {8, 129},
    }
    paired_axes = {
        mark.args[0]: mark.args[1]
        for mark in functions["test_910b_paired_output_rotation"]
        if mark.name == "parametrize"
    }
    assert set(paired_axes["seq"]) == {1, 2, 3, 128, 129}
    axes = {
        mark.args[0]: mark.args[1] for mark in functions["test_950_rotary_boundaries"] if mark.name == "parametrize"
    }
    assert set(axes["rotary"]) == {32, 64, 96, 128}
    rows = [param.values for param in axes["rope,layout,compact,batch,seq,distribution"]]
    assert {row[:3] for row in rows} == set(product((0, 1), (False, True), (False, True)))
    assert {row[3] for row in rows} == {1, 2}
    assert {row[4] for row in rows} == {1, 2, 3, 4, 5, 7}
    assert {row[5] for row in rows} == {"uniform", "normal"}
    assert {
        "test_interleave_r96_gather_boundaries",
        "test_norm_output_precision",
        "test_resident_rope_reused_across_head_tiles",
        "test_pipeline_reuse",
        "test_value_signed_zero_bits",
        "test_tail_is_normalized_but_not_rotated",
    } <= functions.keys()


@pytest.mark.parametrize("name", ["eagle_indexed_gate_norm_modulate", "eagle_split_norm_rope_concat"])
@pytest.mark.parametrize("family", ["A2", "A3", "A5", "Duo"])
def test_fixture_selects_logical_device_and_actual_registered_family(monkeypatch, name, family):
    from tests.ops import device_support

    filename = (
        "test_eagle_indexed_gate_norm_modulate_accuracy" if "indexed" in name else "test_eagle_split_norm_rope_concat"
    )
    module = importlib.import_module(f"tests.ops.{name}.{filename}")
    monkeypatch.setenv("MINDIE_TEST_MODE", "NPU")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1,2")
    monkeypatch.setenv("MINDIE_TEST_DEVICE_ID", "1")
    select = Mock(return_value="npu:1")
    monkeypatch.setattr(module, "init_test_device", select)
    monkeypatch.setattr(device_support, "current_device_family", lambda: family)
    if "split" in name:
        monkeypatch.setattr(module, "current_device_family", lambda: family)
        monkeypatch.setattr(module, "verify_selected_die", Mock())
        select.return_value = Mock(index=1)
    fixture = module.npu_device if "indexed" in name else module.device_fixture
    monkeypatch.setitem(sys.modules, "mindiesd", ModuleType("mindiesd"))
    assert fixture.__wrapped__() == select.return_value
    select.assert_called_once_with()
    assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "1,2"
    if family in ("A2", "A3", "A5"):
        module.supported_soc_fixture.__wrapped__("npu:1")
    else:
        with pytest.raises(unittest.SkipTest):
            module.supported_soc_fixture.__wrapped__("npu:1")

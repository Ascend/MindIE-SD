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

"""Guard the cache benchmark against checking only the initial cache miss."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_quant_cache", Path(__file__).resolve().parent / "benchmark_quant_cache.py"
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
fidelity = _MOD.fidelity
parse_shapes = _MOD.parse_shapes


def test_fidelity_checks_later_hits():
    reference = [torch.zeros(2) for _ in range(8)]
    candidate = [value.clone() for value in reference]
    candidate[-1][0] = 1
    result = fidelity(reference, candidate)
    assert result["max_abs_error"] == 1
    assert result["psnr_infinite"] is False
    assert isinstance(result["psnr_db"], float)
    json.dumps(result, allow_nan=False)


def test_identical_window():
    values = [torch.ones(2) for _ in range(8)]
    result = fidelity(values, values)
    assert result["max_abs_error"] == 0
    assert result["psnr_db"] is None
    assert result["psnr_infinite"] is True
    serialized = json.dumps(result, allow_nan=False)
    assert json.loads(serialized)["psnr_db"] is None


@pytest.mark.parametrize("candidate", [[], [torch.zeros(3)], [torch.full((2,), float("nan"))]])
def test_invalid_window(candidate):
    with pytest.raises(ValueError):
        fidelity([torch.zeros(2)], candidate)


def test_parse_shapes_requires_positive_square_matrices():
    assert parse_shapes("512,512;2048,2048") == [(512, 512), (2048, 2048)]
    for bad in ("4096,3072", "512", "0,0", "-64,-64", ""):
        with pytest.raises(ValueError):
            parse_shapes(bad)


def test_prototype_interface_guard_points_to_pr613():
    class _UnpatchedConfig:
        def __init__(self, method="attention_cache"):
            self.method = method

    class _UnpatchedAgent:
        def apply(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    with pytest.raises(RuntimeError, match="!613"):
        _MOD._validate_cache_agent_interface(_UnpatchedAgent, _UnpatchedConfig)

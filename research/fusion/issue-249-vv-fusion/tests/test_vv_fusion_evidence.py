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

"""Negative controls for the offline evidence reader."""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import json

import pytest
import torch

from contract_probe import inputs
from summarize import EXPECTED_PROFILE_KEYS, summarize_case, summarize_profiles, summarize_results


def _fixture(root, rows, relative_key="baseline"):
    target = root / "profiles" / relative_key / "run_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
    target.mkdir(parents=True)
    with (target / "kernel_details.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("Name", "Duration(us)"))
        writer.writeheader()
        writer.writerows(rows)


def _sample_results(profile=True):
    return {
        "options": {"profile": profile},
        "environment": {"device": "cpu-fixture"},
        "cases": [
            {
                "shape": [1, 4096, 5120],
                "dtype": "torch.bfloat16",
                "accuracy": {
                    "baseline_repeat_bitwise": True,
                    "fused_repeat_bitwise": True,
                    "baseline_fused_bitwise": True,
                    "max_abs_error": 0.0,
                    "relative_l2_error": 0.0,
                },
                "measurements": [
                    {
                        "round": 0,
                        "order": ["baseline", "fused"],
                        "arms": [
                            {"arm": "baseline", "device_us": 200.0, "wall_us": 210.0},
                            {"arm": "fused", "device_us": 180.0, "wall_us": 190.0},
                        ],
                    }
                ],
            }
        ],
    }


def test_profile_fixture(tmp_path):
    rows = [{"Name": name, "Duration(us)": 10} for name in ("aclnnMul_Mul", "aclnnAdd_Add") for _ in range(5)]
    _fixture(tmp_path, rows)
    result = summarize_profiles(tmp_path)["baseline"]
    assert result["kernel_us_per_call"] == 20
    assert result["counts"] == {"aclnnMul_Mul": 5, "aclnnAdd_Add": 5}


def test_missing_profile_rejected(tmp_path):
    with pytest.raises(AssertionError, match="no profiler"):
        summarize_profiles(tmp_path)


def test_empty_profile_rejected(tmp_path):
    _fixture(tmp_path, [])
    with pytest.raises(AssertionError, match="invalid profiler"):
        summarize_profiles(tmp_path)


def test_wrong_call_count_rejected(tmp_path):
    _fixture(tmp_path, [{"Name": "aclnnMul_Mul", "Duration(us)": 10}])
    with pytest.raises(AssertionError, match="expected five"):
        summarize_profiles(tmp_path)


def test_non_deterministic_evidence_rejected():
    record = {"accuracy": {"baseline_repeat_bitwise": False, "fused_repeat_bitwise": True}}
    with pytest.raises(AssertionError, match="nondeterministic"):
        summarize_case(record)


def test_existing_benchmark_output_rejected(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmark import prepare_output

    fresh = tmp_path / "fresh"
    prepare_output(fresh)
    assert fresh.is_dir()
    with pytest.raises(FileExistsError):
        prepare_output(fresh)


def test_incomplete_profile_matrix_rejected(tmp_path):
    baseline_rows = [
        {"Name": name, "Duration(us)": 10} for name in ("aclnnMul_Mul", "aclnnAdd_Add") for _ in range(5)
    ]
    _fixture(tmp_path, baseline_rows, relative_key="torch.bfloat16/baseline")
    with (tmp_path / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(_sample_results(profile=True), stream)
    with pytest.raises(AssertionError) as exc_info:
        summarize_results(tmp_path)
    message = str(exc_info.value)
    for missing in ("torch.bfloat16/fused", "torch.float32/baseline", "torch.float32/fused"):
        assert missing in message
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "report.md").exists()


def test_complete_profile_matrix_passes(tmp_path):
    baseline_rows = [
        {"Name": name, "Duration(us)": 10} for name in ("aclnnMul_Mul", "aclnnAdd_Add") for _ in range(5)
    ]
    fused_rows = [{"Name": "aclnnAddcmul_AxpyV2", "Duration(us)": 12} for _ in range(5)]
    for key in EXPECTED_PROFILE_KEYS:
        _fixture(tmp_path, fused_rows if key.endswith("/fused") else baseline_rows, relative_key=key)
    with (tmp_path / "results.json").open("w", encoding="utf-8") as stream:
        json.dump(_sample_results(profile=True), stream)
    summary = summarize_results(tmp_path)
    assert set(summary["profiles"]) == set(EXPECTED_PROFILE_KEYS)
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "report.md").is_file()


def test_cancellation_inputs_are_unique_and_cover_grid():
    values = inputs()
    assert len(values) == 3
    assert all(value.shape == (18, 1, 1) for value in values)
    assert all(value.dtype == torch.float32 and value.is_contiguous() for value in values)
    rows = list(zip(*(value.flatten().tolist() for value in values)))
    assert len(rows) == len(set(rows)) == 18
    expected = {
        (sign, -sign * (1.0 + perturbation) * scale, (1.0 + perturbation) / scale)
        for scale in (2.0**-20, 1.0, 2.0**20)
        for perturbation in (2.0**-23, 2.0**-22, 2.0**-12)
        for sign in (-1.0, 1.0)
    }
    assert set(rows) == expected

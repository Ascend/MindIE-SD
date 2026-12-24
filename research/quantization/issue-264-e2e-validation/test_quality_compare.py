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

import contextlib
import importlib.util
import json
from pathlib import Path
from urllib.error import URLError

import pytest
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "quality_compare", Path(__file__).resolve().parent / "quality_compare.py"
)
quality_compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(quality_compare)

main = quality_compare.main


def _write_frame(directory, name, value, size=(8, 8)):
    Image.new("RGB", size, (value, value, value)).save(directory / name)


def _loads_strict(raw_json: str) -> dict:
    def _reject_nonstandard(token: str):
        raise ValueError(f"Non-standard JSON token: {token}")

    return json.loads(raw_json, parse_constant=_reject_nonstandard)


def test_quality_compare_passes_identical_frames(tmp_path, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 32)
    _write_frame(candidate, "frame_0.png", 32)

    assert (
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "psnr",
                "--threshold",
                "psnr=40",
            ]
        )
        == 0
    )
    report = _loads_strict(capsys.readouterr().out)
    assert report["threshold_result"] == "pass"
    assert report["metrics"]["psnr"]["n_valid"] == 1
    assert report["metrics"]["psnr"]["missing_frames"] == 0
    assert report["metrics"]["psnr"]["median"] == "inf"


def test_quality_compare_fails_below_threshold(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(candidate, "frame_0.png", 255)

    assert (
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "ssim",
                "--threshold",
                "ssim=0.99",
            ]
        )
        == 1
    )


def test_quality_compare_rejects_unrequested_or_nonfinite_threshold(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(candidate, "frame_0.png", 0)

    with pytest.raises(SystemExit):
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "psnr",
                "--threshold",
                "ssim=0.9",
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "psnr",
                "--threshold",
                "psnr=nan",
            ]
        )


def test_quality_compare_rejects_mismatched_frame_counts(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(baseline, "frame_1.png", 0)
    _write_frame(candidate, "frame_0.png", 0)

    with pytest.raises(SystemExit):
        main(["--baseline", str(baseline), "--config", str(candidate)])


def test_quality_compare_rejects_same_count_but_mismatched_names(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(baseline, "frame_1.png", 0)
    _write_frame(candidate, "sample_0.png", 0)
    _write_frame(candidate, "sample_1.png", 0)

    with pytest.raises(SystemExit, match="文件名集合不一致"):
        main(["--baseline", str(baseline), "--config", str(candidate)])


def test_lpips_threshold_is_upper_bound(tmp_path, monkeypatch):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(candidate, "frame_0.png", 0)
    monkeypatch.setattr(quality_compare, "_lpips_pair", lambda *_: 0.2)

    assert (
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "lpips",
                "--threshold",
                "lpips=0.3",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--baseline",
                str(baseline),
                "--config",
                str(candidate),
                "--metric",
                "lpips",
                "--threshold",
                "lpips=0.1",
            ]
        )
        == 1
    )


def test_multi_frame_aggregation_and_output_file(tmp_path, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    for idx, delta in enumerate((2, 4, 10)):
        _write_frame(baseline, f"frame_{idx}.png", 100)
        _write_frame(candidate, f"frame_{idx}.png", 100 + delta)

    out_path = tmp_path / "nested" / "quality.json"
    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "psnr",
            "--metric",
            "ssim",
            "--threshold",
            "psnr=30",
            "--threshold",
            "ssim=0.9",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0
    stdout_report = _loads_strict(capsys.readouterr().out)
    assert out_path.is_file()
    file_report = _loads_strict(out_path.read_text(encoding="utf-8"))
    assert file_report == stdout_report
    assert file_report["n_pairs"] == 3
    assert file_report["threshold_result"] == "pass"
    psnr = file_report["metrics"]["psnr"]
    assert psnr["n_valid"] == 3
    assert psnr["n_total"] == 3
    assert psnr["missing_frames"] == 0
    assert len(psnr["per_frame"]) == 3
    assert psnr["min"] == min(psnr["per_frame"])
    assert psnr["median"] == sorted(psnr["per_frame"])[1]


def test_partial_frame_lpips_failure_fails_closed(tmp_path, monkeypatch, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    for idx in range(3):
        _write_frame(baseline, f"frame_{idx}.png", 64)
        _write_frame(candidate, f"frame_{idx}.png", 64)

    calls = {"count": 0}

    def flaky_lpips(*_):
        calls["count"] += 1
        if calls["count"] == 1:
            return 0.1
        raise RuntimeError("transient backend failure")

    monkeypatch.setattr(quality_compare, "_lpips_pair", flaky_lpips)

    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "lpips",
            "--threshold",
            "lpips=0.3",
        ]
    )
    assert code == 1
    report = _loads_strict(capsys.readouterr().out)
    assert report["threshold_result"] == "fail"
    lpips_stats = report["metrics"]["lpips"]
    assert lpips_stats["n_valid"] == 1
    assert lpips_stats["n_total"] == 3
    assert lpips_stats["missing_frames"] == 2
    assert lpips_stats["per_frame"] == [0.1, None, None]
    assert any("缺失 2/3" in msg for msg in report["failures"])


def test_offline_lpips_urlerror_skips_cleanly(tmp_path, monkeypatch, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 32)
    _write_frame(candidate, "frame_0.png", 32)

    def offline_init():
        raise URLError("network unreachable")

    monkeypatch.setattr(quality_compare, "_init_lpips_model", offline_init)

    code_gated = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "lpips",
            "--threshold",
            "lpips=0.3",
        ]
    )
    assert code_gated == 1
    gated_report = _loads_strict(capsys.readouterr().out)
    assert gated_report["threshold_result"] == "fail"
    assert gated_report["metrics"]["lpips"]["skipped"] is True
    assert gated_report["metrics"]["lpips"]["missing_frames"] == 1

    code_unjudged = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "lpips",
        ]
    )
    assert code_unjudged == 0
    unjudged_report = _loads_strict(capsys.readouterr().out)
    assert unjudged_report["threshold_result"] == "unjudged"
    assert unjudged_report["metrics"]["lpips"]["skipped"] is True


def test_lpips_initializes_model_once_across_frames(tmp_path, monkeypatch, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    for idx in range(3):
        _write_frame(baseline, f"frame_{idx}.png", 32)
        _write_frame(candidate, f"frame_{idx}.png", 32)

    counts = {"init": 0, "eval": 0}

    class _FakeScalar:
        def __init__(self, value):
            self._value = value

        def item(self):
            return self._value

    class _FakeLpipsMod:
        @staticmethod
        def load_image(path):
            return path

        @staticmethod
        def im2tensor(img):
            return img

    class _FakeTorchMod:
        @staticmethod
        def no_grad():
            return contextlib.nullcontext()

    def _fake_loss(a, b):
        counts["eval"] += 1
        return _FakeScalar(0.05)

    def _fake_init():
        counts["init"] += 1
        return _FakeLpipsMod, _FakeTorchMod, _fake_loss

    monkeypatch.setattr(quality_compare, "_init_lpips_model", _fake_init)

    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "lpips",
            "--threshold",
            "lpips=0.2",
        ]
    )
    assert code == 0
    report = _loads_strict(capsys.readouterr().out)
    assert report["threshold_result"] == "pass"
    assert counts["init"] == 1
    assert counts["eval"] == 3


def test_unrounded_median_boundary_rejects_below_threshold(tmp_path, monkeypatch, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 32)
    _write_frame(candidate, "frame_0.png", 32)
    monkeypatch.setattr(quality_compare, "_ssim_pair", lambda *_: 0.9499996)

    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "ssim",
            "--threshold",
            "ssim=0.95",
        ]
    )
    assert code == 1
    report = _loads_strict(capsys.readouterr().out)
    assert report["threshold_result"] == "fail"
    assert report["metrics"]["ssim"]["median"] == 0.95
    assert any("0.9499996" in msg for msg in report["failures"])


def test_identical_frames_psnr_strict_json_and_output(tmp_path, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    for idx in range(2):
        _write_frame(baseline, f"frame_{idx}.png", 80)
        _write_frame(candidate, f"frame_{idx}.png", 80)

    out_path = tmp_path / "identical.json"
    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "psnr",
            "--threshold",
            "psnr=40",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0
    raw_stdout = capsys.readouterr().out
    raw_file = out_path.read_text(encoding="utf-8")
    assert "Infinity" not in raw_stdout
    assert "Infinity" not in raw_file
    report = _loads_strict(raw_file)
    assert report["threshold_result"] == "pass"
    assert report["metrics"]["psnr"]["mean"] == "inf"
    assert report["metrics"]["psnr"]["median"] == "inf"
    assert report["metrics"]["psnr"]["min"] == "inf"
    assert report["metrics"]["psnr"]["per_frame"] == ["inf", "inf"]


def test_unjudged_mode_without_thresholds_does_not_report_pass(tmp_path, capsys):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 0)
    _write_frame(candidate, "frame_0.png", 255)

    code = main(
        [
            "--baseline",
            str(baseline),
            "--config",
            str(candidate),
            "--metric",
            "ssim",
        ]
    )
    assert code == 0
    report = _loads_strict(capsys.readouterr().out)
    assert report["threshold_result"] == "unjudged"
    assert report["failures"] == []


def test_resolution_mismatch_rejected(tmp_path):
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    _write_frame(baseline, "frame_0.png", 32, size=(8, 8))
    _write_frame(candidate, "frame_0.png", 32, size=(16, 16))

    with pytest.raises(SystemExit, match="分辨率不一致"):
        main(["--baseline", str(baseline), "--config", str(candidate)])

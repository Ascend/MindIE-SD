#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Check prebuilt input selection and relocation without compiling or packaging MindIE."""

from importlib import import_module
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture(name="packager")
def _packager(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "build/block_causal"))
    module = import_module("package_flash_attn")
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("MINDIESD_FLASH_ATTN_SDIST", raising=False)
    return module


def test_download_verified_pypi_source_once(packager, monkeypatch):
    data = b"the PyPI source distribution"
    monkeypatch.setattr(packager, "SDIST_SHA256", hashlib.sha256(data).hexdigest())
    download = Mock(return_value=BytesIO(data))
    monkeypatch.setattr(packager, "urlopen", download)
    path = packager.source_archive()
    assert path.read_bytes() == data
    assert packager.source_archive() == path
    download.assert_called_once_with(packager.SDIST_URL, timeout=90)


def test_bad_download_is_not_published(packager, monkeypatch):
    monkeypatch.setattr(packager, "urlopen", lambda *args, **kwargs: BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="SHA256"):
        packager.source_archive()
    assert not (packager.PROJECT_ROOT / "build/output" / packager.SDIST_NAME).exists()


def test_offline_source_never_falls_back_to_network(packager, monkeypatch, tmp_path):
    archive = tmp_path / "offline.tar.gz"
    monkeypatch.setenv("MINDIESD_FLASH_ATTN_SDIST", str(archive))
    monkeypatch.setattr(packager, "urlopen", Mock(side_effect=AssertionError("Unexpected network request")))
    with pytest.raises(FileNotFoundError):
        packager.source_archive()
    archive.write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="SHA256"):
        packager.source_archive()


def test_flex_filter_preserves_worker_names(packager):
    targets = ["torch113", "torch28", "torch29:a", "torch210:b", "torch30:future"]
    assert packager.flex_targets(targets) == ["torch29:a", "torch210:b", "torch30:future"]


def test_invalid_opt_out(packager, monkeypatch):
    monkeypatch.setenv("MINDIESD_BUILD_FLASH_ATTN", "typo")
    with pytest.raises(ValueError, match="MINDIESD_BUILD_FLASH_ATTN"):
        packager.runtime_requirements()


@pytest.mark.parametrize("problem", ["corrupt", "duplicate", "missing", "changed_source", "wrong_arch"])
def test_invalid_spans_target_preserves_seed(packager, tmp_path, monkeypatch, problem):
    monkeypatch.setattr(packager, "PROJECT_ROOT", tmp_path)
    adapter = tmp_path / "mindiesd/layers/flash_attn"
    adapter.mkdir(parents=True)
    (adapter / "_block_causal_fa4.py").touch()
    (adapter / "_prebuilt.py").touch()

    payload = tmp_path / "payload"
    payload.mkdir()
    binary = payload / "kernel.o"
    binary.write_bytes(b"kernel")
    record = packager.target_record("torch29", payload, ["3.12", "torch29", "torch29", "2.2.0", "cann"])
    (tmp_path / "target.json").write_text(json.dumps(record), encoding="utf8")
    targets = [str(tmp_path)]
    if problem == "duplicate":
        targets.append(str(tmp_path))
    elif problem == "corrupt":
        binary.write_bytes(b"damaged")
    elif problem == "changed_source":
        (adapter / "_prebuilt.py").write_text("# changed")
    elif problem == "wrong_arch":
        monkeypatch.setattr(packager.platform, "machine", lambda: "other-architecture")
    monkeypatch.setenv("MINDIESD_SPANS_TARGETS", os.pathsep.join(targets))

    seed = tmp_path / "lib/mindiesd/_block_causal_seed/previous"
    seed.parent.mkdir(parents=True)
    seed.touch()
    error = {"duplicate": "Duplicate", "missing": "Missing"}.get(problem, "does not match")
    with pytest.raises(ValueError, match=error):
        packager.stage_spans_kernels(("torch29", "torch210"), tmp_path / "lib")
    assert seed.exists()

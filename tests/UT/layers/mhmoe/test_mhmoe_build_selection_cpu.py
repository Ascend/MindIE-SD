#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU unit tests for CANN-version operator filtering across build_ops.sh and func.cmake."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
D512_OPS = (
    "local_moe_ffn_bf16_d512",
    "local_moe_ffn_mixed_w4a4_w8a8_d512",
    "local_moe_ffn_w8a8_d512",
    "local_moe_ffn_w4a4_d512",
)
CANN91_ONLY_OPS = (
    "eagle_quant_block_sparse_attention",
    "local_moe_ffn_bf16",
    "local_moe_ffn_mixed_w4a4_w8a8",
    "mindie_moe_gating_top_k",
    *D512_OPS,
)


def _select_ops_via_cmake(
    tmp_path: Path,
    compute_unit: str,
    op_name: str,
    exclude_op_name: str = "",
) -> set[str]:
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        pytest.skip("cmake is required to verify csrc/ops/cmake/func.cmake")
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "select_ops.cmake"
    script.write_text(
        """cmake_minimum_required(VERSION 3.16)
set(BUILD_OPEN_PROJECT ON)
include(cmake/func.cmake)
op_add_subdirectory(ops dirs)
string(JOIN "," _joined ${ops})
message(STATUS "SELECTED_OPS=${_joined}")
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            cmake_bin,
            f"-DASCEND_COMPUTE_UNIT={compute_unit}",
            f"-DASCEND_OP_NAME={op_name}",
            f"-DASCEND_EXCLUDE_OP_NAME={exclude_op_name}",
            "-P",
            str(script),
        ],
        cwd=REPO_ROOT / "csrc" / "ops",
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"cmake failed:\n{res.stderr}"
    for line in res.stdout.splitlines():
        if "SELECTED_OPS=" in line:
            payload = line.split("SELECTED_OPS=", 1)[1].strip()
            return set(payload.split(",")) if payload else set()
    raise AssertionError(f"SELECTED_OPS marker not found in cmake output:\n{res.stdout}")


def _run_build_ops_dry(
    tmp_path: Path,
    *,
    cann_version: str,
    ascend_op_name: str | None = None,
    ascend_compute_unit: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, str] | None]:
    bash_bin = shutil.which("bash")
    if not bash_bin:
        pytest.skip("bash is required to verify build/build_ops.sh")

    work = tmp_path / "repo"
    build_dir = work / "build"
    build_dir.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "build" / "build_ops.sh", build_dir / "build_ops.sh")

    captured_path = tmp_path / "captured.json"
    (build_dir / "build_ascendc_ops.sh").write_text(
        f"""#!/bin/bash
_op=""
_cu=""
_ex=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--op-name) _op="$2"; shift 2 ;;
        -c|--compute-unit) _cu="$2"; shift 2 ;;
        -e|--exclude-op-name) _ex="$2"; shift 2 ;;
        *) shift ;;
    esac
done
python3 - "$_op" "$_cu" "$_ex" <<'PY'
import json, sys
from pathlib import Path
Path({str(captured_path)!r}).write_text(
    json.dumps({{"op_name": sys.argv[1], "compute_unit": sys.argv[2], "exclude_op_name": sys.argv[3]}}),
    encoding="utf-8",
)
PY
mkdir -p "${{current_script_dir}}/vendors/aie_ascendc"
""",
        encoding="utf-8",
        newline="\n",
    )
    (build_dir / "build_tik_ops.sh").write_text("#!/bin/bash\n:\n", encoding="utf-8", newline="\n")

    toolkit = tmp_path / "toolkit"
    msopgen = toolkit / "python" / "site-packages" / "bin" / "msopgen"
    msopgen.parent.mkdir(parents=True)
    msopgen.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8", newline="\n")
    ver_file = toolkit / "compiler" / "version.info"
    ver_file.parent.mkdir(parents=True)
    ver_file.write_text(f"Version={cann_version}\n", encoding="utf-8", newline="\n")

    env = os.environ.copy()
    env["ASCEND_TOOLKIT_HOME"] = str(toolkit)
    if ascend_op_name is None:
        env.pop("ASCEND_OP_NAME", None)
    else:
        env["ASCEND_OP_NAME"] = ascend_op_name
    if ascend_compute_unit is None:
        env.pop("ASCEND_COMPUTE_UNIT", None)
    else:
        env["ASCEND_COMPUTE_UNIT"] = ascend_compute_unit

    res = subprocess.run(
        [bash_bin, str(build_dir / "build_ops.sh"), str(build_dir)],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    captured = json.loads(captured_path.read_text(encoding="utf-8")) if captured_path.exists() else None
    return res, captured


@pytest.mark.parametrize("selection", ["ALL", "all", ""])
def test_cann_90x_all_selection_excludes_d512_and_cann91_ops(tmp_path, selection):
    res, captured = _run_build_ops_dry(
        tmp_path,
        cann_version="9.0.0",
        ascend_op_name=selection if selection else None,
        ascend_compute_unit="ascend910b;ascend950",
    )
    assert res.returncode == 0, f"build_ops.sh failed:\n{res.stderr}\n{res.stdout}"
    assert captured is not None
    assert "CANN 9.1.x+ APIs" in res.stdout
    assert "Note: for eagle_quant_block_sparse_attention" in res.stdout
    assert "If the 4bit feature of" not in res.stdout
    excluded = set(captured["exclude_op_name"].split(";"))
    assert set(CANN91_ONLY_OPS).issubset(excluded)

    selected = _select_ops_via_cmake(
        tmp_path,
        compute_unit=captured["compute_unit"],
        op_name=captured["op_name"],
        exclude_op_name=captured["exclude_op_name"],
    )
    assert "laser_attention" in selected
    for op in CANN91_ONLY_OPS:
        assert op not in selected, f"CANN 9.0.x build unexpectedly selected {op}"


@pytest.mark.parametrize("selection", ["ALL", "all"])
def test_cann_91x_all_selection_includes_d512_ops_on_ascend950(tmp_path, selection):
    res, captured = _run_build_ops_dry(
        tmp_path,
        cann_version="9.1.0",
        ascend_op_name=selection,
        ascend_compute_unit="ascend950",
    )
    assert res.returncode == 0, f"build_ops.sh failed:\n{res.stderr}\n{res.stdout}"
    assert captured is not None
    assert captured["exclude_op_name"] == ""

    selected = _select_ops_via_cmake(
        tmp_path,
        compute_unit=captured["compute_unit"],
        op_name=captured["op_name"],
        exclude_op_name=captured["exclude_op_name"],
    )
    assert "laser_attention" in selected
    for op in D512_OPS:
        assert op in selected, f"CANN 9.1.x ascend950 build missed {op}"


def test_cann_85x_all_selection_and_non_950_and_empty_filter(tmp_path):
    # CANN 8.5.0 with ALL excludes all ascend950-only and CANN 9+ ops
    res_85, cap_85 = _run_build_ops_dry(tmp_path / "c85", cann_version="8.5.0", ascend_op_name="ALL")
    assert res_85.returncode == 0, res_85.stderr
    assert cap_85 is not None
    assert "ascend950" not in cap_85["compute_unit"]
    selected_85 = _select_ops_via_cmake(
        tmp_path / "c85",
        compute_unit=cap_85["compute_unit"],
        op_name=cap_85["op_name"],
        exclude_op_name=cap_85["exclude_op_name"],
    )
    assert "laser_attention" in selected_85
    for op in CANN91_ONLY_OPS:
        assert op not in selected_85

    # Non-ascend950 target excludes D512 ops even without explicit exclusion list
    selected_910b = _select_ops_via_cmake(tmp_path / "c910b", compute_unit="ascend910b", op_name="ALL")
    for op in D512_OPS:
        assert op not in selected_910b

    # Explicit exclusion overrides explicit selection in func.cmake
    selected_explicit = _select_ops_via_cmake(
        tmp_path / "explicit",
        compute_unit="ascend950",
        op_name="laser_attention;local_moe_ffn_w4a4_d512",
        exclude_op_name="local_moe_ffn_w4a4_d512",
    )
    assert "laser_attention" in selected_explicit
    assert "local_moe_ffn_w4a4_d512" not in selected_explicit

    # Selecting only CANN 9.1+ ops on CANN 9.0.0 exits non-zero cleanly
    res_empty, _ = _run_build_ops_dry(
        tmp_path / "empty90",
        cann_version="9.0.0",
        ascend_op_name="local_moe_ffn_w4a4_d512",
    )
    assert res_empty.returncode != 0
    assert "No compatible AscendC operators remain" in res_empty.stderr


@pytest.mark.parametrize("selection", ["ALL", "all"])
@pytest.mark.parametrize("cann_version,expect_d512", [("9.0.0", False), ("9.1.0", True)])
def test_prepare_subbuild_propagates_exclude_op_name_for_all_selection(tmp_path, selection, cann_version, expect_d512):
    """Verify config.cmake -> prepare.sh -> child CMake keeps ASCEND_EXCLUDE_OP_NAME in sync with outer CMake."""
    bash_bin = shutil.which("bash")
    cmake_bin = shutil.which("cmake")
    if not bash_bin or not cmake_bin:
        pytest.skip("bash and cmake are required to verify config.cmake + prepare.sh propagation")

    res_outer, captured = _run_build_ops_dry(
        tmp_path / "outer",
        cann_version=cann_version,
        ascend_op_name=selection,
        ascend_compute_unit="ascend910b;ascend950",
    )
    assert res_outer.returncode == 0, res_outer.stderr
    assert captured is not None

    # Verify config.cmake encodes ASCEND_EXCLUDE_OP_NAME and passes --ascend-exclude-op-name to prepare.sh
    config_text = (REPO_ROOT / "csrc" / "ops" / "cmake" / "config.cmake").read_text(encoding="utf-8")
    assert '--ascend-exclude-op-name "${EP_ASCEND_EXCLUDE_OP_NAME}"' in config_text

    # Run real prepare.sh with the exact ::-encoded list that config.cmake generates, capturing child cmake args
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    child_args_path = tmp_path / "child_cmake_args.json"
    fake_cmake = stub_bin / "cmake"
    fake_cmake.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
Path({str(child_args_path)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
""",
        encoding="utf-8",
        newline="\n",
    )
    fake_cmake.chmod(0o755)
    fake_make = stub_bin / "make"
    fake_make.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8", newline="\n")
    fake_make.chmod(0o755)

    ep_cu = captured["compute_unit"].replace(";", "::")
    ep_ex = captured["exclude_op_name"].replace(";", "::")
    env = os.environ.copy()
    env["PATH"] = f"{stub_bin}{os.pathsep}{env.get('PATH', '')}"
    prep_build = tmp_path / "prepare_build"
    res_prep = subprocess.run(
        [
            bash_bin,
            str(REPO_ROOT / "csrc" / "ops" / "cmake" / "scripts" / "prepare.sh"),
            "-s",
            str(REPO_ROOT / "csrc" / "ops"),
            "-b",
            str(prep_build),
            "-p",
            str(tmp_path / "cann"),
            "--autogen-dir",
            str(tmp_path / "autogen"),
            "--build-open-project",
            "ON",
            "--binary-out-dir",
            str(tmp_path / "binary"),
            "--impl-out-dir",
            str(tmp_path / "impl"),
            "--op-build-tool",
            str(tmp_path / "op_build"),
            "--ascend-cmake-dir",
            str(tmp_path / "cmake"),
            "--tiling-key",
            "FALSE",
            "--ops-compile-options",
            "FALSE",
            "--check-compatible",
            "true",
            "--ascend-compute_unit",
            ep_cu,
            "--op_debug_config",
            "false",
            "--ascend-op-name",
            captured["op_name"],
            "--ascend-exclude-op-name",
            ep_ex,
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert res_prep.returncode == 0, f"prepare.sh failed:\n{res_prep.stderr}\n{res_prep.stdout}"
    child_args = json.loads(child_args_path.read_text(encoding="utf-8"))
    child_defs = {}
    for arg in child_args:
        if arg.startswith("-D") and "=" in arg:
            k, v = arg[2:].split("=", 1)
            child_defs[k] = v

    assert child_defs["ASCEND_OP_NAME"] == captured["op_name"]
    assert child_defs["ASCEND_COMPUTE_UNIT"] == captured["compute_unit"]
    assert child_defs["ASCEND_EXCLUDE_OP_NAME"] == captured["exclude_op_name"]

    # Feed child CMake's exact definitions back into real func.cmake op_add_subdirectory
    outer_ops = _select_ops_via_cmake(
        tmp_path / "outer_sel",
        compute_unit=captured["compute_unit"],
        op_name=captured["op_name"],
        exclude_op_name=captured["exclude_op_name"],
    )
    child_ops = _select_ops_via_cmake(
        tmp_path / "child_sel",
        compute_unit=child_defs["ASCEND_COMPUTE_UNIT"],
        op_name=child_defs["ASCEND_OP_NAME"],
        exclude_op_name=child_defs["ASCEND_EXCLUDE_OP_NAME"],
    )
    assert child_ops == outer_ops
    assert "laser_attention" in child_ops
    for op in D512_OPS:
        assert (op in child_ops) == expect_d512, f"prepare subbuild mismatch for {op} on CANN {cann_version}"

# SPDX-License-Identifier: Apache-2.0
"""Exercise MC2 selection without compiling kernels or opening an NPU."""

import subprocess
from pathlib import Path

import pytest

MC2 = "mla_prolog_no_absorb_mc2"
DUAL = "ascend910b;ascend910_93"


@pytest.mark.parametrize(
    "targets,selection,expected",
    [
        (DUAL, "", False),
        (DUAL, "laser_attention", False),
        (DUAL, MC2, True),
        ("ascend910b", "ALL", True),
        ("ascend910_93", "all", True),
        (f"ascend910;{DUAL};ascend950", "ALL", True),
        ("ascend950", "ALL", False),
    ],
)
def test_mc2_build_selection(tmp_path, targets, selection, expected):
    # Only header discovery runs during selection.
    header = tmp_path / "catlass" / "arch" / "arch.hpp"
    header.parent.mkdir(parents=True)
    header.touch()
    result = _select(tmp_path, targets, selection)
    assert result.returncode == 0, result.stderr
    assert ("MC2 selected" in result.stdout) == expected
    assert "Skipping mla_prolog_no_absorb_mc2" not in result.stderr


@pytest.mark.parametrize("selection", ["ALL", "all", "", MC2, f"laser_attention;{MC2}"])
def test_missing_catlass(tmp_path, selection):
    result = _select(tmp_path, DUAL, selection)
    if MC2 in selection.split(";"):
        assert result.returncode != 0
        assert "requires CATLASS headers" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    assert "MC2 selected" not in result.stdout
    assert "laser_attention selected" in result.stdout
    assert ("Skipping mla_prolog_no_absorb_mc2" in result.stderr) == (selection.lower() == "all")


def _select(tmp_path, targets, selection):
    ops = Path(__file__).resolve().parents[3] / "csrc" / "ops"
    script = tmp_path / "select.cmake"
    script.write_text(
        """cmake_minimum_required(VERSION 3.16)
set(BUILD_OPEN_PROJECT ON)
include(cmake/func.cmake)
op_add_subdirectory(ops dirs)
if("mla_prolog_no_absorb_mc2" IN_LIST ops)
    message(STATUS "MC2 selected")
endif()
if("laser_attention" IN_LIST ops)
    message(STATUS "laser_attention selected")
endif()
""",
        encoding="utf-8",
    )
    return subprocess.run(
        [
            "cmake",
            f"-DASCEND_COMPUTE_UNIT={targets}",
            f"-DASCEND_OP_NAME={selection}",
            f"-DCATLASS_INCLUDE_DIR={tmp_path.as_posix()}",
            "-P",
            str(script),
        ],
        cwd=ops,
        check=False,
        capture_output=True,
        text=True,
    )

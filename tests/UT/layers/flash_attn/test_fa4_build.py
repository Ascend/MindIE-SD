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
"""Run the wheel and Docker entry points with deterministic stand-ins for the NPU toolchain."""

from email.parser import BytesParser
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from runpy import run_path
import shutil
import subprocess
import sys
import tarfile
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
import pytest


REPO = Path(__file__).resolve().parents[4]
BUILD = Path("build/block_causal")
VARIANTS = ("torch27", "torch28", "torch29", "torch210", "torch211", "torch212", "torch213")
ADAPTER = Path("mindiesd/layers/flash_attn")


@pytest.fixture(name="project")
def _wheel_project(tmp_path, monkeypatch):
    root = tmp_path / "repo with spaces"
    files = ["setup.py", "version.py", "MANIFEST.in", "mindiesd/__init__.py"]
    for name in [
        *files,
        ADAPTER / "_prebuilt.py",
        ADAPTER / "_block_causal_fa4.py",
        "build/build_multi_torch_wheel.sh",
    ]:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, dest)
    shutil.copytree(REPO / BUILD, root / BUILD, ignore=shutil.ignore_patterns("__pycache__"))

    archive = tmp_path / "pinned source.tar.gz"
    files = {
        "LICENSE": "license",
        "AUTHORS": "authors",
        "flash_attn_npu_4/flash_attn_npu_interface_950.py": (
            "import native_950\nclass TensorwiseScales: pass\nclass BlockScales: pass\n"
        ),
        "flash_attn_npu_4/catlass_dsl/graph.py": '"flash_attn_npu_4_catlass::forward"',
        "flash_attn_npu_4/catlass_dsl/persistent.py": '"flash_attn_npu_4.catlass_dsl.mods"',
        "flash_attn_npu_4_950.so": "excluded",
    }
    with tarfile.open(archive, "w:gz") as src:
        for name, value in files.items():
            data = value.encode()
            member = tarfile.TarInfo("flash_attn_npu-0.6.0/" + name)
            member.size = len(data)
            src.addfile(member, BytesIO(data))
    packager = root / BUILD / "package_flash_attn.py"
    expected = run_path(str(packager))["SDIST_SHA256"]
    packager.write_text(packager.read_text().replace(expected, hashlib.sha256(archive.read_bytes()).hexdigest()))
    # Both entry points export the same target manifest. Only the hardware compiler is replaced.
    (root / BUILD / "build_spans_kernels.py").write_text(
        """import json, os, sys
from pathlib import Path
from package_flash_attn import target_record

variant = sys.argv[sys.argv.index('--variant') + 1]
out = Path(sys.argv[sys.argv.index('--output') + 1])
if '--plugin' in sys.argv:
    assert out.parent.name.startswith('mindiesd-spans.')
    assert Path(sys.argv[sys.argv.index('--plugin') + 1]).read_text().strip() == 'mindiesd_' + variant
if os.getenv('FA4_SCENARIO') == 'flex-failure':
    sys.exit('compiler failed')
payload = out / 'payload'
payload.mkdir(parents=True)
(payload / 'kernel.o').write_bytes(b'fresh executor')
record = target_record(variant, payload, ['3.12', variant, variant, '2.2.0', 'cann'])
(out / 'target.json').write_text(json.dumps(record))
"""
    )
    for name in tuple(os.environ):
        if name.startswith("MINDIESD_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("MINDIESD_FLASH_ATTN_SDIST", str(archive))
    monkeypatch.setenv("MINDIE_SD_VERSION_OVERRIDE", "9.9.0")
    return root


def check_wheel(root, variants, plugin_count):
    (wheel,) = (root / "dist").glob("mindiesd-9.9.0-*.whl")
    with ZipFile(wheel) as z:
        names = z.namelist()
        metadata = BytesParser().parsebytes(z.read(next(n for n in names if n.endswith(".dist-info/METADATA"))))
        requirements = (Requirement(value) for value in metadata.get_all("Requires-Dist", []))
        catlass = [req for req in requirements if canonicalize_name(req.name) == "ascend-catlass-dsl"]
        assert bool(catlass) == bool(variants)
        assert all(req.specifier == SpecifierSet("==2.2.0") and req.marker is None for req in catlass)
        assert sum(n.endswith("libPTAExtensionOPS.so") for n in names) == plugin_count
        seed = "mindiesd/_block_causal_seed/"
        assert any(n.startswith(seed) for n in names) == bool(variants)
        assert {n.split("/")[2] for n in names if "/flash_attn/flash_attn_npu_4/" in n} == set(variants)
        if variants:
            records = json.loads(z.read(seed + "variants.json"))
            assert {t["selector"][1] for t in records} == set(variants)
            for t in records:
                assert z.read(seed + t["id"] + "/kernel.o") == b"fresh executor"
        for variant in variants:
            prefix = f"mindiesd/plugin/{variant}/flash_attn/"
            module = prefix + "flash_attn_npu_4/"
            parent = z.read(module + "__init__.py")
            assert b"class TensorwiseScales" in parent
            assert b"class BlockScales" in parent
            assert b"import native_950" not in parent
            assert b"mindiesd_flash_attn_npu_4_catlass::" in z.read(module + "catlass_dsl/graph.py")
            assert prefix.replace("/", ".").encode() in z.read(module + "catlass_dsl/persistent.py")
            assert z.read(prefix + "LICENSE") == b"license" and z.read(prefix + "AUTHORS") == b"authors"
        assert not any("flash_attn" in n and n.endswith(".so") for n in names)


def test_fixed_build(project, tmp_path, monkeypatch):
    plugin = project / "build/plugin_build"
    plugin.mkdir()
    (plugin / "libPTAExtensionOPS.so").touch()
    for version, flex_setting, variants in [
        ("2.9.0", "1", ["torch29"]),
        ("2.13.0", "1", ["torch213"]),
        ("3.0.0", "1", ["torch30"]),
        ("2.9.0", None, []),
        ("2.8.0", "1", []),
        ("2.13.0", "0", []),
    ]:
        metadata = tmp_path / version
        for name in ("torch", "torch_npu"):
            info = metadata / f"{name}-{version}.dist-info"
            info.mkdir(parents=True, exist_ok=True)
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        monkeypatch.setenv("PYTHONPATH", str(metadata))
        if flex_setting is None:
            monkeypatch.delenv("MINDIESD_BUILD_FLASH_ATTN", raising=False)
        else:
            monkeypatch.setenv("MINDIESD_BUILD_FLASH_ATTN", flex_setting)
        command = [sys.executable, "setup.py", "bdist_wheel"]
        subprocess.run(command, cwd=project, check=True)
        check_wheel(project, variants, 1)
        if version == "3.0.0":
            Path(os.environ["MINDIESD_FLASH_ATTN_SDIST"]).write_bytes(b"broken")
            failed = subprocess.run(command, cwd=project, capture_output=True, text=True, check=False)
            assert failed.returncode and "SHA256" in failed.stderr and "MINDIESD_BUILD_FLASH_ATTN=0" in failed.stderr
    subprocess.run([sys.executable, "setup.py", "sdist"], cwd=project, check=True)
    (sdist,) = (project / "dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        names = {n.partition("/")[2] for n in archive.getnames()}
        scripts = {p.relative_to(project).as_posix() for p in (project / BUILD).glob("*.py")}
        assert scripts | {"version.py"} <= names
        assert not any(n.endswith(".tar.xz") for n in names)


@pytest.mark.parametrize("scenario", ["default", "copy-failure", "opt-out", "flex-failure"])
def test_docker_build(project, tmp_path, monkeypatch, scenario):
    bash = shutil.which("bash")
    if sys.platform == "win32" and (git := shutil.which("git")):
        bash = str(Path(git).parents[1] / "bin/bash.exe")
    if not bash or not Path(bash).is_file():
        pytest.skip("Docker entry contract requires Bash")
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/bin/bash
set -eu
if [[ $1 == cp ]]; then
    [[ $FA4_SCENARIO != opt-out ]] && cp "${2#*:}" "$3"
    exit $?
fi
shift
while [[ $1 == -e ]]; do export "$2"; shift 2; done
export FA4_CONTAINER=$1
shift
if command -v cygpath >/dev/null && [[ -n ${MINDIESD_SPANS_TARGETS:-} ]]; then
    export MINDIESD_SPANS_TARGETS=$(cygpath -wp "$MINDIESD_SPANS_TARGETS")
fi
exec "$@"
""",
        newline="\n",
    )
    docker.chmod(0o755)
    (project / "build/build_plugin.sh").write_text(
        'set -eu\n[[ $PWD == "$1" && ! -e plugin_build ]]\nmkdir plugin_build\n'
        '[[ $FA4_SCENARIO == copy-failure ]] || echo "$FA4_CONTAINER" > plugin_build/libPTAExtensionOPS.so\n',
        newline="\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHON_BIN", Path(sys.executable).as_posix())
    monkeypatch.setenv("FA4_SCENARIO", scenario)
    if scenario == "opt-out":
        monkeypatch.setenv("MINDIESD_BUILD_FLASH_ATTN", "0")
        Path(os.environ["MINDIESD_FLASH_ATTN_SDIST"]).unlink()
    result = subprocess.run(
        [bash, "build/build_multi_torch_wheel.sh"],
        cwd=project,
        text=True,
        capture_output=True,
        check=False,
    )
    if scenario in ("default", "opt-out"):
        assert result.returncode == 0, result.stderr
        check_wheel(project, VARIANTS[2:] if scenario == "default" else [], len(VARIANTS))
    else:
        assert result.returncode and not (project / "dist").exists()
        assert ("compiler failed" if scenario == "flex-failure" else "Failed to copy") in result.stderr
        assert ("MINDIESD_BUILD_FLASH_ATTN=0" in result.stderr) == (scenario == "flex-failure")

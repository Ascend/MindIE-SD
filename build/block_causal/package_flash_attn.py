#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Bundle the PyPI spans DSL and qualified A5 executors for each target Torch."""

import ast
from contextlib import contextmanager
import hashlib
from http.client import IncompleteRead
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import subprocess
import tempfile
import tarfile
from urllib.request import urlopen

from packaging.version import Version


SDIST_NAME = "flash_attn_npu-0.6.0.tar.gz"
SDIST_SHA256 = "482fa54a24709ecff9b7b5b94f37337cbd64c3d3feeefdb6f819106b8f48e6de"
SDIST_URL = (
    "https://files.pythonhosted.org/packages/9d/bf/"
    "074d2ae3cb63e097895f2cf0b8d441894325eb1168b1991ee65e8f5c34a6/" + SDIST_NAME
)
SPANS_DTYPES = ("bfloat16", "float16")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIN_FLEX_TORCH = (2, 9)


def flex_targets(targets):
    """Select eligible entries from the existing torch{major}{minor}[:container] lists."""
    selected = []
    for target in targets:
        digits = target.partition(":")[0].removeprefix("torch")
        if (int(digits[0]), int(digits[1:])) >= MIN_FLEX_TORCH:
            selected.append(target)
    return selected


def current_variant():
    torch = Version(metadata.version("torch"))
    return f"torch{torch.major}{torch.minor}"


def build_enabled(*, current_only: bool = False) -> bool:
    value = os.environ.get("MINDIESD_BUILD_FLASH_ATTN", "1").strip().lower()
    if value in ("0", "false", "no", "off"):
        return False
    if value not in ("1", "true", "yes", "on"):
        raise ValueError("MINDIESD_BUILD_FLASH_ATTN must be 1 (default) or 0 (disable FA4).")
    if not current_only:
        return True
    try:
        torch = Version(metadata.version("torch"))
    except metadata.PackageNotFoundError:
        # Metadata can be generated before Torch is installed. The wheel build checks the environment.
        return True
    return (torch.major, torch.minor) >= MIN_FLEX_TORCH


def runtime_requirements(*, current_only: bool = False) -> list[str]:
    """Only wheels carrying Flex kernels require the CATLASS runtime."""
    return ["ascend-catlass-dsl==2.2.0"] if build_enabled(current_only=current_only) else []


@contextmanager
def flex_build_step():
    """Preserve the failing Flex stage and tell the packager how to opt out."""
    try:
        yield
    except Exception as exc:
        raise RuntimeError(
            f"Flex packaging failed: {exc}\nTo build without Flex, set MINDIESD_BUILD_FLASH_ATTN=0 and retry."
        ) from exc


def remove_flex_payload(build_lib):
    """Remove only Flex files left in a reused setuptools build directory."""
    package = Path(build_lib) / "mindiesd"
    paths = (package / "plugin").glob("torch*/flash_attn")
    for path in [*paths, package / "_block_causal_seed"]:
        if path.is_dir():
            shutil.rmtree(path)


def source_archive() -> Path:
    """Fetch the pinned PyPI sdist without invoking its native build backend."""
    offline = os.environ.get("MINDIESD_FLASH_ATTN_SDIST")
    path = Path(offline).expanduser().resolve() if offline else PROJECT_ROOT / "build/output" / SDIST_NAME
    if offline or path.is_file():
        if _sha256(path) != SDIST_SHA256:
            raise ValueError(f"Unexpected SHA256 for {path}, expected {SDIST_SHA256}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        download = Path(temporary) / SDIST_NAME
        with urlopen(SDIST_URL, timeout=90) as response, download.open("wb") as output:
            expected = getattr(response, "length", None)
            shutil.copyfileobj(response, output)
            if expected is not None and output.tell() < expected:
                raise IncompleteRead(b"", expected - output.tell())
        if _sha256(download) != SDIST_SHA256:
            raise ValueError(f"Unexpected SHA256 downloading {SDIST_NAME}")
        download.replace(path)
    return path


def stage_dsl(archive: Path, destination: Path, variant: str) -> None:
    """Install the Python DSL under MindIE's private namespace, without importing the 950 extension."""
    prefix = f"mindiesd.plugin.{variant}.flash_attn."
    root = SDIST_NAME.removesuffix(".tar.gz") + "/"
    package = destination / "flash_attn_npu_4"
    package.mkdir(parents=True)
    (destination / "__init__.py").touch()
    with tarfile.open(archive, "r:gz") as source:
        # The upstream parent registers native ops on import. The DSL only imports these two types.
        interface = source.extractfile(root + "flash_attn_npu_4/flash_attn_npu_interface_950.py").read().decode()
        types = [
            ast.get_source_segment(interface, node)
            for node in ast.parse(interface).body
            if isinstance(node, ast.ClassDef) and node.name in {"TensorwiseScales", "BlockScales"}
        ]
        if len(types) != 2:
            raise ValueError("Missing scale definitions in the upstream 950 interface")
        header = "# Copyright (c) 2026, Minghua Shen.\nfrom typing import NamedTuple, Optional\nimport torch\n"
        (package / "__init__.py").write_bytes(("\n\n".join([header, *types]) + "\n").encode())
        for member in source:
            if not member.isfile() or not member.name.startswith(root + "flash_attn_npu_4/catlass_dsl/"):
                continue
            name = member.name.removeprefix(root)
            if ".." in Path(name).parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe source archive member: {name}")
            if Path(name).suffix not in (".py", ".md"):
                continue
            data = source.extractfile(member).read()
            if name.endswith("/graph.py"):
                data = data.replace(b'"flash_attn_npu_4_catlass::', b'"mindiesd_flash_attn_npu_4_catlass::')
            elif name.endswith("/persistent.py"):
                # Keep dependency fingerprints and serialized MaskMod types portable after relocation.
                text = data.decode().replace('.split(".")[0]', f'.removeprefix("{prefix}").split(".")[0]')
                data = text.replace(
                    '"flash_attn_npu_4.catlass_dsl.mods"', f'"{prefix}flash_attn_npu_4.catlass_dsl.mods"'
                ).encode()
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for filename in ("LICENSE", "AUTHORS"):
            (destination / filename).write_bytes(source.extractfile(root + filename).read())


def stage_artifacts(archive, variants, plugin_dir):
    """Replace only the Flex payloads in the setuptools output."""
    plugin_dir = Path(plugin_dir)
    plugin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flash-attn-", dir=plugin_dir.parent) as temporary:
        for variant in variants:
            stage_dsl(archive, Path(temporary) / variant, variant)
        for previous in plugin_dir.glob("torch*/flash_attn"):
            if previous.is_dir():
                shutil.rmtree(previous)
        for variant in variants:
            destination = plugin_dir / variant / "flash_attn"
            destination.parent.mkdir(parents=True, exist_ok=True)
            (Path(temporary) / variant).rename(destination)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_record(variant, payload, selector):
    """Bind a build job's outputs to the exact producer inputs and wheel platform."""
    adapter = PROJECT_ROOT / "mindiesd/layers/flash_attn"
    recipe = [
        Path(__file__),
        Path(__file__).with_name("build_spans_kernels.py"),
        adapter / "_block_causal_fa4.py",
        adapter / "_prebuilt.py",
    ]
    return {
        "selector": selector,
        "dtypes": [f"torch.{name}" for name in SPANS_DTYPES],
        "variant": variant,
        "platform": [sys.platform, platform.machine(), list(sys.version_info[:2])],
        "pypi_sdist": SDIST_SHA256,
        "recipe": {p.name: _sha256(p) for p in recipe},
        "files": {p.relative_to(payload).as_posix(): _sha256(p) for p in payload.rglob("*") if p.is_file()},
    }


def stage_spans_kernels(variants, build_lib):
    """Produce or collect the selected release targets, then install their common index."""
    build_lib = Path(build_lib).resolve()
    seed = build_lib / "mindiesd/_block_causal_seed"
    with tempfile.TemporaryDirectory(prefix=".spans-", dir=build_lib.parent) as temporary:
        work = Path(temporary)
        staging = work / "seed"
        targets = []
        configured = os.getenv("MINDIESD_SPANS_TARGETS", "")
        if configured:
            targets = [Path(path) for path in configured.split(os.pathsep)]
        else:
            for variant in variants:
                target = work / variant
                executable = os.environ.get(f"MINDIESD_FA4_{variant.upper()}_PYTHON") if len(variants) > 1 else None
                command = [
                    executable or sys.executable,
                    str(Path(__file__).with_name("build_spans_kernels.py")),
                    "--package-root",
                    str(build_lib),
                    "--output",
                    str(target),
                    "--variant",
                    variant,
                ]
                subprocess.run(command, check=True)
                targets.append(target)
        records = []
        collected = set()
        for target in targets:
            record = json.loads((target / "target.json").read_text(encoding="utf8"))
            variant, selector = record["variant"], record["selector"]
            payload = target / "payload"
            if variant not in variants or not record["files"] or record != target_record(variant, payload, selector):
                raise ValueError(f"Spans target does not match this wheel or is incomplete: {target}")
            identity = hashlib.sha256(json.dumps(selector).encode()).hexdigest()[:24]
            if (staging / identity).exists():
                raise ValueError(f"Duplicate spans release selector: {selector}")
            shutil.copytree(payload, staging / identity)
            records.append({"id": identity, "selector": selector, "dtypes": record["dtypes"]})
            collected.add(variant)
        if collected != set(variants):
            raise ValueError(f"Missing spans release targets: {sorted(set(variants) - collected)}")
        if records:
            (staging / "variants.json").write_text(json.dumps(records, sort_keys=True), encoding="utf8")
        if seed.is_dir():
            shutil.rmtree(seed)
        if records:
            staging.rename(seed)


def package_flex(build_lib, multi_variants):
    """Add the Flex payload after the normal setuptools build has staged MindIE."""
    if not build_enabled(current_only=multi_variants is None):
        remove_flex_payload(build_lib)
        return
    with flex_build_step():
        variants = flex_targets(multi_variants) if multi_variants is not None else (current_variant(),)
        stage_artifacts(source_archive(), variants, Path(build_lib) / "mindiesd/plugin")
        stage_spans_kernels(variants, build_lib)


if __name__ == "__main__":
    print(" ".join(flex_targets(sys.argv[1:])))

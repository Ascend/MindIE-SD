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

"""Immutable inputs shared by the cp312 wheel jobs. No PyPI write operations."""

import ast
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import time
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

UPSTREAM = "https://gitcode.com/Ascend/MindIE-SD.git"
FLEX_SDIST = "flash_attn_npu.tar.gz"
ARCHES = ("aarch64", "x86_64")
SOCS = ["ascend910", "ascend910b", "ascend910_93", "ascend950"]
# Use the A5 Omni tag from docker/omni/daily for the Ascend 950 runtime operators.
RELEASE_IMAGE = "swr.cn-north-4.myhuaweicloud.com/images_sync/vllm-omni:nightly-20261125-574fb73-a5"
CANN_BY_IMAGE = {
    RELEASE_IMAGE: "9.3.0",
    "swr.cn-north-4.myhuaweicloud.com/images_sync/vllm-omni"
    "@sha256:fabf61c7a6743c4b8cbcb8b98487c8e027f2bac28b6774747761c3d4d0049f34": "9.3.0",
}
# [PyTorch, torch-npu] from the validated ARM release. Never substitute a nearby build.
TORCH = {
    "torch27": ["2.7.1+cpu", "2.7.1.post11"],
    "torch28": ["2.8.0+cpu", "2.8.0.post4"],
    "torch29": ["2.9.0+cpu", "2.9.0.post9"],
    "torch210": ["2.10.0+cpu", "2.10.0.post7"],
    "torch211": ["2.11.0+cpu", "2.11.0.post3"],
    "torch212": ["2.12.0+cpu", "2.12.0.post3"],
    "torch213": ["2.13.0+cpu", "2.13.0"],
}
FLEX = [name for name, (pin, _) in TORCH.items() if tuple(map(int, pin.split(".")[:2])) >= (2, 9)]
PLUGIN = "libPTAExtensionOPS.so"
VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
RUN_FIELDS = ("run_id", "workflow_sha")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_git(*args, cwd=None):
    executable = shutil.which("git")
    check(executable and os.path.isabs(executable), "Git must resolve to an absolute path")
    return subprocess.check_output([executable, *args], cwd=cwd, text=True).strip()


def identity():
    run = os.getenv("ATOMGIT_RUN_ID", "")
    sha = os.getenv("ATOMGIT_SHA", "")
    check(re.fullmatch("[A-Za-z0-9_-]+", run), "Invalid or missing ATOMGIT_RUN_ID")
    check(re.fullmatch("[0-9a-f]{40}", sha), "Expected a full workflow SHA")
    actual = run_git("rev-parse", "HEAD")
    check(actual == sha, f"Workflow checkout mismatch: {actual} != {sha}")
    return {"run_id": run, "workflow_sha": sha}


def resolve_sha(value, history):
    value = value.strip().lower()
    check(history, "Missing upstream dev history")
    if not value:
        return history[0]
    check(re.fullmatch("[0-9a-f]{7,40}", value), "Expected a 7–40 character commit ID")
    matches = [sha for sha in history if sha.startswith(value)]
    check(len(matches) == 1, f"Expected one matching dev commit, found {len(matches)}")
    return matches[0]


def release_version(value, releases):
    if value:
        check(VERSION.fullmatch(value), "Expected a stable X.Y.Z release version")
        return value
    stable = [
        tuple(map(int, v.split(".")))
        for v, files in releases.items()
        if VERSION.fullmatch(v) and any(not f.get("yanked") for f in files)
    ]
    check(stable, "No non-yanked stable release on PyPI")
    major, minor, patch = max(stable)
    return f"{major}.{minor}.{patch + 1}"


def read_version():
    value = os.getenv("RELEASE_VERSION", "").strip()
    if value:
        return release_version(value, {})
    with urlopen("https://pypi.org/pypi/mindiesd/json", timeout=30) as response:
        return release_version("", json.load(response)["releases"])


def constant(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise ValueError(f"{path} does not declare {name}")


def check_source(src):
    name = "SUPPORTED_TORCH_PLUGIN_VARIANTS"
    plugins = constant(src / "setup.py", name)
    mapping = constant(src / "mindiesd/layers/register_ops.py", name)
    expected = {".".join(v[0].split(".")[:2]): k for k, v in TORCH.items()}
    check(
        list(plugins) == list(TORCH) and mapping == expected,
        "Source Torch matrix changed, review pins",
    )
    packager = src / "build/block_causal/package_flash_attn.py"
    check(constant(packager, "MIN_FLEX_TORCH") == (2, 9), "Review the Flex matrix for this commit")
    for filename in ("build_spans_kernels.py", "verify_spans_wheel.py"):
        check((packager.parent / filename).is_file(), f"Missing {filename}")


def checkout(src, frozen=None):
    src.mkdir()

    def git(*args):
        return run_git(*args, cwd=src)

    git("init", "--quiet")
    git("remote", "add", "origin", UPSTREAM)
    if frozen:
        check(re.fullmatch("[0-9a-f]{40}", frozen), "Invalid frozen SHA")
        git("fetch", "--no-tags", "--depth=1", "origin", frozen)
        sha = frozen
    else:
        requested = os.getenv("SOURCE_COMMIT", "").strip()
        # Only explicit IDs need the full history to prove uniqueness and membership.
        scope = "--filter=blob:none" if requested else "--depth=1"
        git("fetch", "--no-tags", scope, "origin", "refs/heads/dev")
        sha = resolve_sha(requested, git("rev-list", "FETCH_HEAD").splitlines())
    git("checkout", "--quiet", "--detach", sha)
    check(git("rev-parse", "HEAD") == sha, "Wrong source checkout")
    check_source(src)
    return sha


def wheel_tag(arch):
    check(arch in ARCHES, f"Unsupported architecture: {arch}")
    return f"cp312-cp312-manylinux_2_35_{arch}"


def verify_wheel_files(root, plan):
    (wheel,) = root.glob("*.whl")
    check(wheel.name == f"mindiesd-{plan['version']}-{plan['tag']}.whl", "Unexpected wheel")
    check(wheel.name == plan["wheel"] and digest(wheel) == plan["sha256"], "Wheel transfer mismatch")
    sums = (root / "SHA256SUMS").read_text(encoding="utf-8")
    check(sums.strip() == f"{plan['sha256']}  {wheel.name}", "Invalid wheel checksum list")
    return wheel


def check_plan(plan, run, arch):
    for key in RUN_FIELDS:
        check(plan.get(key) == run[key], f"Different workflow run: {key}")
    check(re.fullmatch("[0-9a-f]{40}", plan["source_sha"]), "Invalid source SHA")
    check(VERSION.fullmatch(plan["version"]), "Bad version")
    check(re.fullmatch(r"3\.12\.[0-9]+", plan.get("python", "")), "Python version incompatible with cp312")
    check(
        plan["source"] == UPSTREAM and plan["socs"] == SOCS and plan["tag"] == wheel_tag(arch),
        "Source, SoC or wheel tag mismatch",
    )
    check(
        plan["image"] in CANN_BY_IMAGE and plan["cann"] == CANN_BY_IMAGE[plan["image"]] and plan["catlass"] == "2.2.0",
        "Unverified image, CANN or CATLASS version",
    )
    check(
        plan["mode"] == "multi_torch" and plan["matrix"] == TORCH and plan["flex"] == FLEX,
        "Unexpected build profile",
    )


def prepare(src, run):
    number = os.getenv("ATOMGIT_RUN_NUMBER", "").strip()
    if number.isdecimal():
        print(f"Workflow run #{number}")
    sha = checkout(src)
    version = read_version()
    print(f"Ascend/MindIE-SD dev {sha} -> mindiesd {version} cp312 multi_torch")
    return dict(
        run,
        source_sha=sha,
        version=version,
        source=UPSTREAM,
        mode="multi_torch",
        matrix=TORCH,
        flex=FLEX,
        socs=SOCS,
        image=os.environ["RELEASE_IMAGE"],
        cann=CANN_BY_IMAGE[os.environ["RELEASE_IMAGE"]],
        catlass="2.2.0",
    )


def flex_packager(src):
    return runpy.run_path(str(src / "build/block_causal/package_flash_attn.py"))


def stage_flex_source(src, directory):
    # The pinned upstream downloader verifies SHA-256 before returning a path.
    fetch = flex_packager(src)["source_archive"]
    for attempt in range(1, 4):
        try:
            archive = fetch()
            break
        except (TimeoutError, ConnectionError, URLError, IncompleteRead) as error:
            if attempt == 3:
                raise
            print(f"Flex download attempt {attempt} failed: {error}. Retrying...", flush=True)
            time.sleep(5 * attempt)
    shutil.copyfile(archive, directory / FLEX_SDIST)


def main():
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "source"
        frozen = prepare(src, identity())
        Path("plan").mkdir(exist_ok=True)
        stage_flex_source(src, Path("plan"))
        save(Path("plan/release.json"), frozen)


if __name__ == "__main__":
    main()

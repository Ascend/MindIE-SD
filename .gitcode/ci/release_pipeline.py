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

"""CPU plugins -> A5 Flex -> CPU repair -> A5 clean install tests."""

import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from check_release_wheel import inspect_wheel
from release_plan import (
    CANN_BY_IMAGE,
    FLEX,
    FLEX_SDIST,
    PLUGIN,
    SOCS,
    TORCH,
    check,
    check_plan,
    checkout,
    digest,
    flex_packager,
    identity,
    save,
    verify_wheel_files,
    wheel_tag,
)

TORCH_DIR = Path("torch-wheels").resolve()
MIRROR = "https://repo.huaweicloud.com/repository/pypi/simple"
CHECKS = Path(__file__).resolve().with_name("check_release_wheel.py")
PARTS = Path("parts").resolve()
BUNDLE = Path("bundle").resolve()
# Previously audited CANN / PyTorch / Python runtime libraries. No automatic exclusions.
RUNTIME_LIBS = (
    "libascendalog.so",
    "libascendcl.so",
    "libc10.so",
    "libc_sec.so",
    "liberror_manager.so",
    "libexe_graph.so",
    "libgraph.so",
    "libgraph_base.so",
    "libmmpa.so",
    "libnnopbase.so",
    "libopapi.so",
    "libplatform.so",
    "libpython3.12.so.1.0",
    "libregister.so",
    "libtorch_cpu.so",
    "libtorch_npu.so",
)


def run(*command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def pip(python, *args):
    run(python, "-m", "pip", "--isolated", "install", "--disable-pip-version-check", *args)


def torch_wheel(python, variant, hashes, npu):
    pin = TORCH[variant][0]
    if not npu:
        run(
            python,
            "-m",
            "pip",
            "--isolated",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "--dest",
            TORCH_DIR,
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            f"torch=={pin}",
        )
    (wheel,) = TORCH_DIR.glob(f"torch-{pin}-*.whl")
    check(wheel.is_file() and not wheel.is_symlink(), "Unsafe Torch wheel")
    sha = digest(wheel)
    if npu or variant in hashes:
        check(hashes.get(variant) == sha, f"Torch transfer mismatch: {variant}")
    else:
        hashes[variant] = sha
    return wheel


@contextmanager
def environment(variant, hashes, npu=False):
    """One disposable venv per Torch pair, with compiler tools from the pinned image."""
    with TemporaryDirectory(prefix=variant + "-") as tmp:
        root = Path(tmp)
        run(sys.executable, "-m", "venv", "--system-site-packages", root)
        python = root / "bin/python"
        torch, torch_npu = TORCH[variant]
        wheel = torch_wheel(python, variant, hashes, npu)
        pip(python, "--no-index", "--no-deps", "--force-reinstall", wheel)
        # CMake locates torch_npu next to torch even if the image already has the pinned version.
        pip(
            python,
            "--force-reinstall",
            "--no-deps",
            "--only-binary=:all:",
            "--index-url",
            MIRROR,
            f"torch-npu=={torch_npu}",
        )
        if npu and variant in FLEX:
            pip(
                python,
                "--only-binary=:all:",
                "--index-url",
                MIRROR,
                "ascend-catlass-dsl==2.2.0",
                f"torch=={torch}",
                f"torch-npu=={torch_npu}",
            )
        env = dict(
            os.environ,
            PATH=f"{root}/bin:{os.environ['PATH']}",
            VIRTUAL_ENV=str(root),
            PYTHON_BIN=str(python),
        )
        run(python, CHECKS, "environment", variant, "a5" if npu else "cpu", env=env, cwd=root)
        yield python, env, root


def plugins(src, plan):
    PARTS.mkdir()
    plan["torch_sha256"] = {}
    shutil.copyfile(Path("plan") / FLEX_SDIST, PARTS / FLEX_SDIST)
    for variant in TORCH:
        with environment(variant, plan["torch_sha256"]) as (_, env, root):
            # build_plugin.sh writes to a fixed plugin_build path. Keep a clean tree per variant.
            tree = root / "source"
            shutil.copytree(src, tree, ignore=shutil.ignore_patterns(".git"), symlinks=True)
            build = tree / "build"
            run("bash", "build_plugin.sh", build, cwd=build, env=env)
            output = PARTS / variant / PLUGIN
            output.parent.mkdir()
            shutil.copyfile(build / "plugin_build" / PLUGIN, output)
            check(output.stat().st_size > 0, f"Empty plugin: {variant}")
    plan["plugins"] = {v: digest(PARTS / v / PLUGIN) for v in TORCH}
    save(PARTS / "build-manifest.json", plan)


def flex_source(src):
    archive = PARTS / FLEX_SDIST
    check(archive.is_file() and not archive.is_symlink(), "Missing Flex sdist")
    check(digest(archive) == flex_packager(src)["SDIST_SHA256"], "Unexpected Flex sdist SHA256")
    return archive


def flex(src, plan):
    archive = flex_source(src)
    for variant in FLEX:
        with environment(variant, plan["torch_sha256"], npu=True) as (python, env, root):
            env["MINDIESD_FLASH_ATTN_SDIST"] = str(archive)
            target = PARTS / "spans" / variant
            run(
                python,
                src / "build/block_causal/build_spans_kernels.py",
                "--variant",
                variant,
                "--plugin",
                PARTS / variant / PLUGIN,
                "--output",
                target,
                env=env,
                cwd=root,
            )
            record = json.loads((target / "target.json").read_text())
            check(record["variant"] == variant, "Wrong Flex variant")
            check(
                record["selector"][:4] == [plan["python"], *TORCH[variant], plan["catlass"]],
                f"Flex producer mismatch: {variant}",
            )


def build_and_repair(src, paths, plan):
    archive = flex_source(src)
    BUNDLE.mkdir()
    check("torch213" in plan["torch_sha256"], "Missing packaging Torch digest")
    with environment("torch213", plan["torch_sha256"]) as (python, env, root):
        env.update(
            MINDIESD_MULTI_TORCH_PLUGIN_DIR=str(PARTS),
            MINDIESD_SPANS_TARGETS=os.pathsep.join(map(str, paths)),
            MINDIESD_FLASH_ATTN_SDIST=str(archive),
        )
        pip(python, "--index-url", MIRROR, "auditwheel==6.8.2", "patchelf", "twine==6.2.0", "wheel", "setuptools>=65.5")
        raw = root / "raw"
        run(python, "setup.py", "bdist_wheel", "--dist-dir", raw, cwd=src, env=env)
        (original,) = raw.glob("*.whl")
        libraries = subprocess.check_output([python, CHECKS, "library-paths"], text=True, env=env, cwd=root).strip()
        env["AUDITWHEEL_LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (libraries, env.get("LD_LIBRARY_PATH"))))
        run("auditwheel", "show", original, cwd=root, env=env)
        excluded = [arg for lib in RUNTIME_LIBS for arg in ("--exclude", lib)]
        run(
            "auditwheel",
            "repair",
            "--only-plat",
            "--plat",
            plan["tag"].split("-", 2)[2],
            *excluded,
            "-w",
            BUNDLE,
            original,
            env=env,
            cwd=root,
        )
        (wheel,) = BUNDLE.glob("*.whl")
        run("auditwheel", "show", wheel, env=env, cwd=root)
        run(python, "-m", "twine", "check", wheel, env=env, cwd=root)
        return wheel


def package(src, plan):
    paths = [PARTS / "spans" / v for v in FLEX]
    check(all((p / "target.json").is_file() for p in paths), "Missing Flex target")
    wheel = build_and_repair(src, paths, plan)
    inspect_wheel(wheel, plan["version"], plan["python"], plan["tag"])
    plan.update(wheel=wheel.name, sha256=digest(wheel), runtime_libraries=list(RUNTIME_LIBS))
    save(BUNDLE / "build-manifest.json", plan)
    (BUNDLE / "SHA256SUMS").write_text(f"{plan['sha256']}  {wheel.name}\n")


def validate(src, plan):
    wheel = verify_wheel_files(BUNDLE, plan)
    inspect_wheel(wheel, plan["version"], plan["python"], plan["tag"])
    passed, spans = [], []
    for variant in TORCH:
        with environment(variant, plan["torch_sha256"], npu=True) as (python, env, root):
            install = root / "install"
            pip(python, "--no-index", "--no-deps", "--target", install, wheel)
            run(python, CHECKS, "installed", install, variant, plan["version"], env=env, cwd=root)
            passed.append(variant)
            if variant in FLEX:
                run(
                    python,
                    src / "build/block_causal/verify_spans_wheel.py",
                    wheel,
                    env=env,
                    cwd=root,
                )
                spans.append(variant)
    check(digest(wheel) == plan["sha256"], "Wheel changed during validation")
    save(
        BUNDLE / "test-report.json",
        dict(
            identity(),
            source_sha=plan["source_sha"],
            sha256=plan["sha256"],
            tag=plan["tag"],
            version=plan["version"],
            device="A5",
            passed=passed,
            spans_passed=spans,
            mul_add_dtypes=["float16", "bfloat16"],
        ),
    )


def main(stage):
    arch = os.environ["RELEASE_ARCH"]
    tag = wheel_tag(arch)
    check(sysconfig.get_config_var("SOABI") == f"cpython-312-{arch}-linux-gnu", f"{arch} cp312 required")
    check(os.environ["MINDIESD_WHEEL_MODE"] == "multi_torch", "Only multi_torch is supported")
    cann = CANN_BY_IMAGE[os.environ["RELEASE_IMAGE"]]
    for module in ("compiler", "opp"):
        info = Path(os.environ["ASCEND_TOOLKIT_HOME"]) / module / "version.info"
        check(f"Version={cann}" in info.read_text().splitlines(), f"CANN version mismatch: {info}")
    run_info = identity()
    with TemporaryDirectory(prefix="release-") as tmp:
        src = Path(tmp) / "source"
        if stage == "plugins":
            plan = json.loads(Path("plan/release.json").read_text(encoding="utf-8"))
            plan.update(
                tag=tag,
                python=platform.python_version(),
                glibc=platform.libc_ver()[1],
            )
        else:
            directory = BUNDLE if stage == "validate" else PARTS
            plan = json.loads((directory / "build-manifest.json").read_text())
        check_plan(plan, run_info, arch)
        check(
            plan["python"] == platform.python_version() and plan["image"] == os.environ["RELEASE_IMAGE"],
            "Release image or Python version changed",
        )
        if stage in ("flex", "package"):
            check(
                plan["plugins"] == {v: digest(PARTS / v / PLUGIN) for v in TORCH},
                "Plugin mismatch",
            )
        checkout(src, plan["source_sha"])
        os.environ.update(MINDIE_SD_VERSION_OVERRIDE=plan["version"], ASCEND_COMPUTE_UNIT=";".join(SOCS))
        version = subprocess.check_output([sys.executable, "version.py"], cwd=src, text=True).strip()
        check(version == plan["version"], "Version override was not honored")
        print(stage, plan["source_sha"], version, tag, flush=True)
        {"plugins": plugins, "flex": flex, "package": package, "validate": validate}[stage](src, plan)


if __name__ == "__main__":
    main(sys.argv[1])

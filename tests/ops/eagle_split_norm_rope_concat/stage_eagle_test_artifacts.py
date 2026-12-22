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

"""Copy built plugin and CANN artifacts into a source checkout for NPU tests."""

import argparse
import filecmp
import shutil
import tempfile
from pathlib import Path


def stage_tree(source, target):
    source = source.resolve(strict=True)
    if target.parent.resolve() != target.parent:
        raise ValueError(f"Refusing to deploy through a linked parent: {target.parent}")
    if target.is_symlink() and target.resolve() != source:
        raise ValueError(f"Unexpected link target: {target} -> {target.resolve()}")
    if not target.is_symlink() and target.exists() and target != source:
        raise FileExistsError(f"Refusing to overwrite an existing directory: {target}")
    # CANN can generate an internal liboptiling.so link. Copy its contents,
    # but never follow links to files outside this build.
    for path in source.rglob("*"):
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not resolved.is_file() or source not in resolved.parents:
                raise ValueError(f"Invalid build artifact link: {path}")
    if source != target:
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            shutil.copytree(source, staged, symlinks=False)
            for path in staged.rglob("*"):
                if path.is_file() and not filecmp.cmp(path, source / path.relative_to(staged), shallow=False):
                    raise OSError(f"Artifact copy differs from build: {path}")
            if target.is_symlink():
                target.unlink()
            staged.rename(target)
    if target.is_symlink() or any(p.is_symlink() for p in target.rglob("*")):
        raise ValueError(f"Unexpected link in deployed artifacts: {target}")
    print(f"Verified {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-dir", type=Path, required=True, help="Directory containing libPTAExtensionOPS.so")
    parser.add_argument("--vendors-dir", type=Path, default=Path("build/vendors"))
    args = parser.parse_args()
    package = Path.cwd() / "mindiesd"
    if not (args.plugin_dir / "libPTAExtensionOPS.so").is_file():
        parser.error("Missing libPTAExtensionOPS.so")
    if not (args.vendors_dir / "aie_ascendc/op_api/lib/libcust_opapi.so").is_file():
        parser.error("Missing aie_ascendc/op_api/lib/libcust_opapi.so")
    stage_tree(args.plugin_dir, package / "plugin")
    stage_tree(args.vendors_dir, package / "ops/vendors")


if __name__ == "__main__":
    main()

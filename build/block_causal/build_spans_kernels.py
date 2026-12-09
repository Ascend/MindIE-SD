# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile and qualify the spans executors for one release target on an Ascend A5."""

import argparse
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import package_flash_attn as packager


# Exercise full and partial 128-token tiles. The holdouts
# run the serialized executors with different head counts and no compiler.
BUILD_CASES = ((256, 32), (257, 32))
HOLDOUT_CASES = ((256, 16), (257, 16))
SPANS = ((3, 34), (127, 161), (201, 236))


def check_case(run, device, dtype, size, heads):
    import torch

    rng = torch.Generator().manual_seed(837 + size + heads)
    q, k, v = [(torch.randn(1, size, heads, 128, generator=rng) * 0.25).to(dtype) for _ in range(3)]
    visible = torch.ones(size, size, dtype=torch.bool).tril()
    for start, end in SPANS:
        visible[start:end, start:end] = True
    q_ref, k_ref, v_ref = (x.transpose(1, 2).float() for x in (q, k, v))
    expected = torch.nn.functional.scaled_dot_product_attention(q_ref, k_ref, v_ref, attn_mask=visible).transpose(1, 2)
    actual = run(q.to(device), k.to(device), v.to(device), SPANS, None)
    rtol, atol = (0.002, 0.0005) if dtype == torch.float16 else (0.015, 0.004)
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=rtol, atol=atol)


def compile_target(payload, cache):
    import catlass
    from catlass import bc_compile
    import torch
    from mindiesd.utils.get_platform import is_a5_device

    _prebuilt = importlib.import_module("mindiesd.layers.flash_attn._prebuilt")

    if version("ascend-catlass-dsl") != "2.2.0":
        raise RuntimeError("Spans release generation requires CATLASS 2.2.0.")
    device = torch.device("npu", torch.npu.current_device())
    if not is_a5_device():
        raise RuntimeError("Spans release generation requires an Ascend A5 device.")
    print(f"[spans] Compiling CATLASS BC in {cache}", flush=True)
    bc_compile.init()
    bc_compile.check_bc()
    key = bc_compile.compute_cache_key(bc_compile._resolve_toolchain().ccec)
    source = cache / "bc" / key
    destination = payload / "bc" / key
    destination.mkdir(parents=True)
    shutil.copy2(source / "manifest.json", destination)
    for variant in ("normal", "print"):
        for filename in bc_compile.get_bc_paths("mix", variant=variant).split(","):
            path = Path(filename)
            if path.parent.resolve() != source:
                raise RuntimeError(f"CATLASS resolved BC outside the fresh build cache: {path}")
            shutil.copy2(path, destination)
    origin = {"bc": str(source.parent), "catlass": str(Path(catlass.__file__).resolve().parent)}
    (payload / "origin.json").write_text(json.dumps(origin), encoding="utf8")

    run = importlib.import_module("mindiesd.layers.flash_attn._block_causal_fa4").run

    prefix = _prebuilt._backend_prefix()
    persistent = importlib.import_module(f"{prefix}.persistent")
    runtime = importlib.import_module(f"{prefix}.runtime")
    directory = payload / "executors" / persistent.source_fingerprint() / "attention"
    exported = {}

    def compile_and_export(kernel_key, compile_fn):
        family = kernel_key[0]
        delivery_key = _prebuilt.executor_key(kernel_key)
        if delivery_key is None or not (digest := persistent.key_digest(delivery_key)):
            raise RuntimeError(f"Unsupported spans release specialization: {family}")
        path = directory / family / digest
        if path not in exported:
            print(f"[spans] Compiling {family}/{digest}", flush=True)
            executor = compile_fn()
            path.mkdir(parents=True)
            persistent.export_function(executor, path)
            exported[path] = executor
        return exported[path]

    runtime.compile_cache.get_or_compile = compile_and_export
    with torch.inference_mode():
        dtypes = [getattr(torch, name) for name in packager.SPANS_DTYPES]
        for count, dtype in enumerate(dtypes, start=1):
            for case in BUILD_CASES:
                check_case(run, device, dtype, *case)
            if len(list((directory / "mask").glob("*/manifest.json"))) != 1 or len(exported) != 1 + 2 * count:
                raise RuntimeError(f"Expected one shared mask and two forward executors per dtype after {dtype}.")
        store = _prebuilt._Store(persistent, directory, [str(dtype) for dtype in dtypes])
        runtime.compile_cache.get_or_compile = lambda kernel_key, compile_fn: store.lookup(kernel_key)
        for dtype in dtypes:
            for case in HOLDOUT_CASES:
                check_case(run, device, dtype, *case)
    return [platform.python_version(), version("torch"), version("torch_npu"), version("ascend-catlass-dsl"), key]


def stage_producer_package(root, variant, plugin):
    """Use the release sources and the same private FA4 import layout as the final wheel."""
    package = root / "mindiesd"
    source = packager.PROJECT_ROOT / "mindiesd"
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "_block_causal_seed", "plugin"))
    plugin_dir = package / "plugin" / variant
    plugin_dir.mkdir(parents=True)
    shutil.copy2(plugin, plugin_dir / "libPTAExtensionOPS.so")
    packager.stage_dsl(packager.source_archive(), plugin_dir / "flash_attn", variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--package-root", type=Path, help="MindIE build_lib containing the staged native libraries")
    group.add_argument("--plugin", type=Path, help="Target Torch's built libPTAExtensionOPS.so")
    parser.add_argument("--output", type=Path, required=True, help="New build-job output directory")
    parser.add_argument("--variant", help="Expected plugin name for this interpreter, e.g. torch213")
    args = parser.parse_args()
    variant = packager.current_variant()
    if not packager.build_enabled(current_only=True):
        raise RuntimeError(f"Flex spans generation requires an enabled build with Torch >= 2.9, got {variant}.")
    if args.variant and args.variant != variant:
        raise RuntimeError(f"Spans producer requires its target Torch interpreter, got {variant} for {args.variant}.")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Spans build output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".produce-") as temporary:
        work = Path(temporary)
        root = args.package_root.resolve() if args.package_root else work / "package"
        if args.plugin:
            stage_producer_package(root, variant, args.plugin)
        sys.path.insert(0, str(root))
        cache = work / "catlass"
        os.environ["CATLASS_DSL_CACHE_DIR"] = str(cache)
        os.environ["FLASH_ATTENTION_CATLASS_DSL_CACHE_ENABLED"] = "0"
        target = work / "target"
        payload = target / "payload"
        selector = compile_target(payload, cache)
        record = packager.target_record(variant, payload, selector)
        (target / "target.json").write_text(json.dumps(record, sort_keys=True), encoding="utf8")
        target.rename(output)
    print(f"[spans] Generated and verified {selector} in {output}", flush=True)


if __name__ == "__main__":
    main()

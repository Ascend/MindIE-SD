# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check default piecewise and the first opt-in automatic Flex call in an installed wheel on A5."""

import argparse
import importlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


def verify(wheel, install, work, precision, length):
    sys.path.insert(0, str(install))
    os.environ["CATLASS_DSL_CACHE_DIR"] = str(work / "catlass")
    os.environ["FLASH_ATTENTION_CATLASS_DSL_CACHE_DIR"] = str(work / "fa4")

    import torch
    from catlass import bc_compile

    mindiesd = importlib.import_module("mindiesd")
    _block_causal = importlib.import_module("mindiesd.layers.flash_attn._block_causal")
    _prebuilt = importlib.import_module("mindiesd.layers.flash_attn._prebuilt")

    if not Path(mindiesd.__file__).resolve().is_relative_to(install):
        raise RuntimeError(f"Imported MindIE from outside the wheel: {mindiesd.__file__}")
    runtime = importlib.import_module(_prebuilt._backend_prefix() + ".runtime")
    persistent = importlib.import_module(_prebuilt._backend_prefix() + ".persistent")
    device = torch.device("npu", torch.npu.current_device())
    dtype = getattr(torch, precision)
    rtol, atol = (0.002, 0.0005) if dtype == torch.float16 else (0.04, 0.005)
    torch.manual_seed(837)
    with (
        torch.inference_mode(),
        patch.object(bc_compile, "init", side_effect=AssertionError("BC compilation")) as bc,
        patch.object(runtime, "_compile_kernel", side_effect=AssertionError("Flex compilation")) as jit,
        patch.object(persistent, "load_function", wraps=persistent.load_function) as load,
        patch.object(_block_causal, "_run_flex", wraps=_block_causal._run_flex) as flex,
        patch.object(_block_causal, "_piecewise", wraps=_block_causal._piecewise) as piecewise,
    ):
        spans = ((1, 8), (20, 40), (41, 62), (75, length))
        q, k, v = (torch.randn(1, length, 2, 128, device=device, dtype=dtype) * 0.2 for _ in range(3))
        auto = mindiesd.block_causal_attention(q, k, v, spans=spans, backend="auto")
        flex.assert_called_once()
        piecewise.assert_not_called()
        seed = install / "mindiesd/_block_causal_seed"
        entries = [Path(call.args[0]).resolve() for call in load.call_args_list]
        if sorted(p.parent.name for p in entries) != ["fwd", "mask"] or not all(
            p.is_relative_to(seed) for p in entries
        ):
            raise AssertionError(f"Expected wheel mask and forward executors, got {entries}")
        if auto.dtype != dtype or not torch.equal(
            auto, mindiesd.block_causal_attention(q, k, v, spans=spans, backend="auto")
        ):
            raise AssertionError(f"Unexpected dtype or non-repeatable Flex result at length {length}")
        with patch.object(_block_causal, "packaged_execution", side_effect=AssertionError("Default probed Flex")):
            reference = mindiesd.block_causal_attention(q, k, v, spans=spans)
        piecewise.assert_called_once()
        torch.testing.assert_close(auto.float(), reference.float(), atol=atol, rtol=rtol)
        max_abs = (auto.float() - reference.float()).abs().max().item()
        bc.assert_not_called()
        jit.assert_not_called()
        print(
            json.dumps(
                {
                    "wheel": wheel.name,
                    "dtype": precision,
                    "length": length,
                    "first_backend": "flex",
                    "max_abs": max_abs,
                    "rtol": rtol,
                    "atol": atol,
                    "loaded": [str(p.relative_to(seed)) for p in entries],
                    "bc_compiles": bc.call_count,
                    "executor_compiles": jit.call_count,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), help="Check only this precision")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="spans-cold-") as temporary:
        root = Path(temporary).resolve()
        wheel_path = args.wheel.resolve()
        install_dir = root / "install"
        pip_install = [sys.executable, "-m", "pip", "--isolated", "install", "--no-index", "--no-deps", "--no-compile"]
        subprocess.run([*pip_install, "--target", str(install_dir), str(wheel_path)], check=True)
        for dtype_name in (args.dtype,) if args.dtype else ("float16", "bfloat16"):
            for size in (28000, 28160):
                cache_dir = root / dtype_name / str(size)
                cache_dir.mkdir(parents=True)
                worker = get_context("spawn").Process(
                    target=verify, args=(wheel_path, install_dir, cache_dir, dtype_name, size)
                )
                worker.start()
                worker.join()
                if worker.exitcode:
                    raise SystemExit(worker.exitcode)

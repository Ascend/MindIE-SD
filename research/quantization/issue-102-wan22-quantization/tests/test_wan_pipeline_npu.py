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

"""Opt-in video pipeline smoke with real weights and CPU model offload."""

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ARCHIVE_DIR = Path(__file__).resolve().parents[1]


def _load_archive_module(name):
    module_path = (ARCHIVE_DIR / f"{name}.py").resolve()
    for existing in list(sys.modules.values()):
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == module_path:
            return existing
    mod_name = name if name not in sys.modules else f"_wan22_archive_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _build_pipeline_report(
    mode,
    steps,
    disk_root,
    counts,
    quant_calls,
    output,
    frames_shape,
    elapsed_ms,
    peak_allocated_gib,
):
    return {
        "mode": mode,
        "steps": steps,
        "seed": 102,
        "cpu_offload": not bool(disk_root),
        "offload_storage": "disk" if disk_root else "cpu",
        "calls": counts,
        "quant_matmul_calls": quant_calls,
        "frames": str(output),
        "shape": list(frames_shape),
        "request_ms": elapsed_ms,
        "peak_allocated_gib": peak_allocated_gib,
        "quality_gate_evaluated": False,
    }


def test_archive_quantization_example_path_and_offload_report_fields():
    example = _load_archive_module("quantization_example")
    assert Path(example.__file__).resolve() == (ARCHIVE_DIR / "quantization_example.py").resolve()
    cpu_report = _build_pipeline_report(
        "bf16", 4, None, {"transformer": 2, "transformer_2": 2}, 0, "bf16.npy", (1, 5, 256, 256, 3), 10.0, 1.5
    )
    assert cpu_report["cpu_offload"] is True
    assert cpu_report["offload_storage"] == "cpu"
    disk_report = _build_pipeline_report(
        "online", 4, "/tmp/offload", {"transformer": 2, "transformer_2": 2}, 1616, "online.npy", (1, 5, 256, 256, 3), 10.0, 1.5
    )
    assert disk_report["cpu_offload"] is False
    assert disk_report["offload_storage"] == "disk"


@pytest.mark.parametrize("mode", ["bf16", "online", "offline"])
def test_wan_full_pipeline_cpu_offload(mode, tmp_path, monkeypatch):
    if os.environ.get("MINDIE_WAN22_TEST_PIPELINE") != "1":
        pytest.skip("Set MINDIE_WAN22_TEST_PIPELINE=1 for the real video pipeline")
    root = os.environ["MINDIE_WAN22_CHECKPOINT"]
    steps = int(os.environ.get("MINDIE_WAN22_PIPELINE_STEPS", "4"))
    disk_root = os.environ.get("MINDIE_WAN22_DISK_OFFLOAD")
    descriptions = None
    if mode == "offline":
        descriptions = (
            os.environ.get("MINDIE_WAN22_QUANT_DESCRIPTION"),
            os.environ.get("MINDIE_WAN22_QUANT_DESCRIPTION_2"),
        )
        if not all(descriptions):
            pytest.skip("Set both MINDIE_WAN22_QUANT_DESCRIPTION variables for offline PTQ")
    assert steps >= 4, "At least four steps are required to exercise both noise stages"
    import torch_npu  # noqa: F401
    from diffusers import WanPipeline

    torch.npu.set_device(0)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(8)
    pipe = None
    handles = []
    counts = dict.fromkeys(("text_encoder", "transformer", "transformer_2", "vae_decode"), 0)
    quant_calls = 0
    original_quant_matmul = torch_npu.npu_quant_matmul

    def counted_quant_matmul(*args, **kwargs):
        nonlocal quant_calls
        quant_calls += 1
        return original_quant_matmul(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_quant_matmul", counted_quant_matmul)
    example = _load_archive_module("quantization_example")
    assert Path(example.__file__).resolve() == (ARCHIVE_DIR / "quantization_example.py").resolve()
    load_disk_offloaded_pipeline = example.load_disk_offloaded_pipeline
    quantize_pipeline = example.quantize_pipeline
    try:
        if disk_root:
            pipe = load_disk_offloaded_pipeline(root, disk_root, mode, descriptions=descriptions)
        else:
            pipe = WanPipeline.from_pretrained(root, torch_dtype=torch.bfloat16, local_files_only=True)
            quantize_pipeline(pipe, SimpleNamespace(
                mode=mode, cpu_offload=True,
                quant_description=descriptions[0] if descriptions else None,
                quant_description_2=descriptions[1] if descriptions else None,
            ))
            pipe.enable_model_cpu_offload(device="npu:0")
        for name in ("text_encoder", "transformer", "transformer_2"):

            def record_forward(module, args, output, component=name):
                counts[component] += 1

            handles.append(getattr(pipe, name).register_forward_hook(record_forward))
        original_decode = pipe.vae.decode

        def counted_decode(*args, **kwargs):
            counts["vae_decode"] += 1
            return original_decode(*args, **kwargs)

        monkeypatch.setattr(pipe.vae, "decode", counted_decode)
        torch.npu.reset_peak_memory_stats()
        torch.npu.synchronize()
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
            frames = pipe(
                prompt="a red kite over a mountain lake",
                height=256,
                width=256,
                num_frames=5,
                num_inference_steps=steps,
                guidance_scale=1.0,
                output_type="np",
                generator=torch.Generator(device="cpu").manual_seed(102),
            ).frames
        torch.npu.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert frames.shape == (1, 5, 256, 256, 3)
        assert np.isfinite(frames).all()
        assert np.ptp(frames) > 0
        assert counts["text_encoder"] > 0
        assert counts["transformer"] > 0 and counts["transformer_2"] > 0
        assert counts["transformer"] + counts["transformer_2"] == steps
        assert counts["vae_decode"] == 1
        assert quant_calls == (404 * steps if mode in ("online", "offline") else 0)
        output = tmp_path / f"{mode}.npy"
        np.save(output, frames)
        print(
            json.dumps(
                _build_pipeline_report(
                    mode=mode,
                    steps=steps,
                    disk_root=disk_root,
                    counts=counts,
                    quant_calls=quant_calls,
                    output=output,
                    frames_shape=frames.shape,
                    elapsed_ms=elapsed_ms,
                    peak_allocated_gib=torch.npu.max_memory_allocated() / 2**30,
                )
            ),
            flush=True,
        )
    finally:
        for handle in handles:
            handle.remove()
        if pipe is not None and not disk_root:
            pipe.remove_all_hooks()
        del pipe
        gc.collect()
        torch.npu.empty_cache()
        torch.set_num_threads(previous_threads)

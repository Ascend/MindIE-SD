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

"""Profile one full FLUX.2-klein-4B Transformer forward after warmup."""

import argparse
import hashlib
from pathlib import Path
import time

import torch
import torch_npu
from diffusers import Flux2KleinPipeline

from benchmark import EvidenceBackend, PROMPT, write_json
from mindiesd.compilation.compiliation_config import CompilationConfig


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=12)
    args = parser.parse_args()
    if args.warmup < 12:
        parser.error("Use at least 12 warmup forwards")
    if args.resolution <= 0 or args.resolution % 16:
        parser.error("Resolution must be a positive multiple of 16")
    args.model_path = args.model_path.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    return args


def first_step_inputs(pipe, resolution):
    inputs = {}

    def capture(module, args, kwargs):
        if not inputs:
            inputs.update(
                {
                    key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                    for key, value in kwargs.items()
                }
            )

    handle = pipe.transformer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        pipe(
            prompt=PROMPT,
            height=resolution,
            width=resolution,
            num_inference_steps=4,
            guidance_scale=1.0,
            max_sequence_length=512,
            generator=torch.Generator(device="cpu").manual_seed(42),
        )
    finally:
        handle.remove()
    return inputs


def collect(target, inputs, args, arm):
    from torch_npu.profiler import (
        AiCMetrics,
        ProfilerActivity,
        ProfilerLevel,
        _ExperimentalConfig,
        profile,
        schedule,
        tensorboard_trace_handler,
    )

    for _ in range(args.warmup):
        target(**inputs)
    torch.npu.synchronize()
    directory = args.output_dir / arm
    directory.mkdir()
    (directory / ".start_epoch").write_text(str(time.time()), encoding="utf-8")
    handler = tensorboard_trace_handler(str(directory), worker_name=f"flux2-{arm}", analyse_flag=False)
    config = _ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=config,
        on_trace_ready=handler,
        schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
    ) as prof:
        with torch.profiler.record_function(f"Flux2Transformer.{arm}"):
            output = target(**inputs)[0]
            torch.npu.synchronize()
        prof.step()
    return {
        "arm": arm,
        "profile_dir": str(directory),
        "warmup_forwards": args.warmup,
        "captured_forwards": 1,
        "finite": torch.isfinite(output).all().item(),
        "shape": list(output.shape),
        "input_shapes": {key: list(value.shape) for key, value in inputs.items() if isinstance(value, torch.Tensor)},
    }


def main():
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if not torch_npu.npu.is_available():
        raise RuntimeError("Ascend NPU is required")
    torch.npu.set_device(args.device)
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to(f"npu:{args.device}")
    pipe.set_progress_bar_config(disable=True)
    inputs = first_step_inputs(pipe, args.resolution)
    EvidenceBackend.output_dir = args.output_dir
    EvidenceBackend.records = []
    CompilationConfig.aclgraph_only = False
    CompilationConfig.aclgraph_lazy_capture = False
    compiled = torch.compile(pipe.transformer.forward, backend=EvidenceBackend(), dynamic=False)
    receipt = {
        "status": "running",
        "resolution": args.resolution,
        "seed": 42,
        "prompt": PROMPT,
        "scope": "full Transformer, first denoising input of a four-step pipeline; excludes text encoder and VAE",
        "profile_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).with_name("benchmark.py").read_bytes()).hexdigest(),
        "arms": [],
    }
    try:
        with torch.no_grad():
            for arm, target in (("eager", pipe.transformer.forward), ("fusion", compiled)):
                receipt["arms"].append(collect(target, inputs, args, arm))
                write_json(args.output_dir / "receipt.json", receipt)
        receipt["status"] = "complete"
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = str(error)
        raise
    finally:
        write_json(args.output_dir / "receipt.json", receipt)


if __name__ == "__main__":
    main()

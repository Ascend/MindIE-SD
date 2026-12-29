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

"""Verify the real FLUX.2-klein-4B pipeline on a single Ascend NPU.

This experiment records failed consistency gates. Completion of an experiment
does not imply that its candidate is suitable for deployment.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch_npu
from diffusers import Flux2KleinPipeline

from mindiesd.compilation.compiliation_config import CompilationConfig
from mindiesd.compilation.mindie_sd_backend import MindieSDBackend

try:
    from mindiesd.utils import logger
except ImportError:
    class _FallbackLogger:
        def info(self, message, *args):
            print(message % args if args else message, file=sys.stderr)

    logger = _FallbackLogger()


PROMPT = "A red fox sitting in a snowy forest, soft morning sunlight, detailed photograph"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class EvidenceBackend(MindieSDBackend):
    output_dir = None
    records = []

    @classmethod
    def apply_pattern_match_passes(cls, graph, inputs):
        from collections import Counter
        from mindiesd.compilation.passes import activate_pattern_once
        from mindiesd.compilation.passes.register_pattern_to_pass import patterns

        activate_pattern_once()
        record = {"before": dict(Counter(str(node.target) for node in graph.graph.nodes)), "matches": 0}
        original = patterns.pattern_pass.apply

        def counted(module):
            count = original(module)
            record["matches"] += count
            return count

        patterns.pattern_pass.apply = counted
        try:
            super().apply_pattern_match_passes(graph, inputs)
        finally:
            patterns.pattern_pass.apply = original
        record["after"] = dict(Counter(str(node.target) for node in graph.graph.nodes))
        index = len(cls.records)
        (cls.output_dir / f"graph-{index}.txt").write_text(str(graph.graph), encoding="utf-8")
        cls.records.append(record)
        write_json(cls.output_dir / "graphs.json", cls.records)
        logger.info("Graph %d: %d replacements", index, record["matches"])


class PhaseTimer:
    def __init__(self, pipe):
        self.events = {}
        self.handles = []
        self.vae = None
        self.decode = None
        try:
            for name in ("text_encoder", "transformer"):
                module = getattr(pipe, name)
                self.handles.append(module.register_forward_pre_hook(self.before(name)))
                self.handles.append(module.register_forward_hook(self.after(name)))
            self.vae = pipe.vae
            self.decode = pipe.vae.decode
            pipe.vae.decode = self.timed_decode
        except Exception:
            self.close()
            raise

    def before(self, name):
        def hook(module, args):
            start = torch.npu.Event(enable_timing=True)
            start.record()
            self.events.setdefault(name, []).append([start, None])

        return hook

    def after(self, name):
        def hook(module, args, output):
            end = torch.npu.Event(enable_timing=True)
            end.record()
            self.events[name][-1][1] = end

        return hook

    def timed_decode(self, *args, **kwargs):
        self.before("vae_decode")(None, None)
        result = self.decode(*args, **kwargs)
        self.after("vae_decode")(None, None, None)
        return result

    def results(self):
        values = {}
        for name, events in self.events.items():
            durations = [start.elapsed_time(end) for start, end in events]
            values[name] = {"calls": len(events), "milliseconds": sum(durations), "individual_ms": durations}
        return values

    def close(self):
        if self.vae is not None and self.decode is not None:
            self.vae.decode = self.decode
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def request(pipe, timer, args, size, label, capture=False):
    timer.events.clear()
    latents = []

    def callback(pipeline, step, timestep, kwargs):
        latents.append(kwargs["latents"].detach().clone())
        return kwargs

    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    started_epoch = time.time()
    started = time.perf_counter()
    image = pipe(
        prompt=args.prompt,
        height=size,
        width=size,
        num_inference_steps=4,
        guidance_scale=1.0,
        max_sequence_length=512,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
        callback_on_step_end=callback if capture else None,
    ).images[0]
    torch.npu.synchronize()
    result = {
        "size": size,
        "label": label,
        "start_epoch": started_epoch,
        "seconds": time.perf_counter() - started,
        "phases": timer.results(),
        "peak_allocated_bytes": torch.npu.max_memory_allocated(),
        "peak_reserved_bytes": torch.npu.max_memory_reserved(),
        "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "image_size": list(image.size),
        "rgb_bytes": len(image.tobytes()),
    }
    assert image.size == (size, size), "Unexpected image dimensions"
    image_path = args.output_dir / f"{label}-{size}.png"
    image.save(image_path)
    result["png_bytes"] = image_path.stat().st_size
    if capture:
        cpu_latents = [value.cpu() for value in latents]
        assert len(cpu_latents) == 4, "Expected all four denoising steps"
        result["finite"] = all(torch.isfinite(value).all().item() for value in cpu_latents)
        torch.save(cpu_latents, args.output_dir / f"{label}-{size}-latents.pt")
    logger.info("REQUEST %s", json.dumps(result))
    return result


def tensor_metrics(reference, actual):
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        raise AssertionError("Shape/dtype mismatch in latent comparison")
    if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
        raise AssertionError("Non-finite latent")
    difference = reference.float() - actual.float()
    norm = reference.float().norm().item()
    delta_norm = difference.norm().item()
    relative_l2 = delta_norm / norm if norm else (0.0 if delta_norm == 0.0 else None)
    bit_equal = torch.equal(
        reference.contiguous().view(torch.uint8),
        actual.contiguous().view(torch.uint8),
    )
    return {
        "bit_equal": bit_equal,
        "max_abs": difference.abs().max().item(),
        "relative_l2": relative_l2,
    }


def compare_captures(args, size, runs):
    names = ("eager-repeat0", "eager-repeat1", "on-repeat0", "on-repeat1")
    latents = [torch.load(args.output_dir / f"{name}-{size}-latents.pt", weights_only=True) for name in names]
    if any(len(values) != 4 for values in latents):
        raise AssertionError("Incomplete denoising evidence")
    result = {}
    for name, left, right in (("eager_repeat", 0, 1), ("candidate_repeat", 2, 3), ("cross", 0, 2)):
        result[name] = [tensor_metrics(x, y) for x, y in zip(latents[left], latents[right])]
    hashes = {run["label"]: run["image_sha256"] for run in runs if run["size"] == size}
    result["image_repeat_equal"] = all(hashes[names[i]] == hashes[names[i + 1]] for i in (0, 2))
    result["image_cross_equal"] = hashes[names[0]] == hashes[names[2]]
    result["l1_pass"] = result["image_repeat_equal"] and result["image_cross_equal"]
    result["l1_pass"] = result["l1_pass"] and all(
        item["bit_equal"] for name in ("eager_repeat", "candidate_repeat", "cross") for item in result[name]
    )
    write_json(args.output_dir / f"accuracy-{size}.json", result)
    return result


def summarize(runs, size, blocks, accuracy):
    arms = {
        arm: [run for run in runs if run["size"] == size and run["label"].startswith(f"{arm}-block")]
        for arm in ("eager", "on")
    }
    if any(len(values) != 2 * blocks for values in arms.values()):
        raise AssertionError("Incomplete ABBA blocks")
    summary = {}
    for arm, values in arms.items():
        summary[arm] = {
            "samples": len(values),
            "mean_seconds": statistics.mean(run["seconds"] for run in values),
            "median_seconds": statistics.median(run["seconds"] for run in values),
            "stdev_seconds": statistics.stdev(run["seconds"] for run in values),
            "transformer_ms": statistics.mean(run["phases"]["transformer"]["milliseconds"] for run in values),
            "first_transformer_ms": statistics.mean(run["phases"]["transformer"]["individual_ms"][0] for run in values),
            "image_hashes": sorted({run["image_sha256"] for run in values}),
        }
    differences = []
    for block in range(blocks):
        values = {
            arm: [run["seconds"] for run in arms[arm] if run["label"].startswith(f"{arm}-block{block}-")]
            for arm in arms
        }
        differences.append(statistics.mean(values["eager"]) - statistics.mean(values["on"]))
    summary["block_savings_seconds"] = differences
    summary["candidate_faster_blocks"] = sum(value > 0 for value in differences)
    summary["latency_ratio"] = summary["eager"]["mean_seconds"] / summary["on"]["mean_seconds"]
    summary["l1_pass"] = accuracy["l1_pass"]
    summary["scope"] = "one prompt/seed; latency ratio is diagnostic when l1_pass is false"
    return summary


def run_case(pipe, timer, args, size, eager, compiled, state):
    for arm, target in (("eager", eager), ("on", compiled)):
        pipe.transformer.forward = target
        for index in range(2):
            state["runs"].append(request(pipe, timer, args, size, f"{arm}-repeat{index}", capture=True))
            write_json(args.output_dir / "results.json", state)
    accuracy = compare_captures(args, size, state["runs"])
    for arm, target in (("eager", eager), ("on", compiled)):
        pipe.transformer.forward = target
        for index in range(args.warmup):
            state["runs"].append(request(pipe, timer, args, size, f"{arm}-warmup{index}"))
            write_json(args.output_dir / "results.json", state)
    for block in range(args.blocks):
        for position, arm in enumerate(("eager", "on", "on", "eager")):
            pipe.transformer.forward = eager if arm == "eager" else compiled
            state["runs"].append(request(pipe, timer, args, size, f"{arm}-block{block}-{position}"))
            write_json(args.output_dir / "results.json", state)
    state["summary"][str(size)] = summarize(state["runs"], size, args.blocks, accuracy)
    write_json(args.output_dir / "results.json", state)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing evidence is preserved")
    parser.add_argument("--candidate", choices=("fusion", "aclgraph"), default="fusion")
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 1024))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    args = parser.parse_args()
    if args.warmup < 3 or args.blocks < 8:
        parser.error("Use at least three warmup requests and eight ABBA blocks")
    if any(size <= 0 or size % 16 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        parser.error("Sizes must be unique positive multiples of 16")
    args.model_path = args.model_path.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    return args


def metadata(args, pipe):
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "torch-npu", "diffusers", "transformers", "triton-ascend")
    }
    return {
        "packages": versions,
        "model_path": str(args.model_path),
        "candidate": args.candidate,
        "transformer_config": dict(pipe.transformer.config),
        "seed": args.seed,
        "prompt": args.prompt,
        "num_inference_steps": 4,
        "max_sequence_length": 512,
        "guidance_scale": 1.0,
        "dtype": "bfloat16",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sizes": args.sizes,
        "device": args.device,
        "warmup_requests_per_arm": args.warmup,
        "abba_blocks": args.blocks,
        "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH"),
        "torch_source": torch.__file__,
        "e2e_scope": "prompt encode + four denoising steps + VAE decode + PIL conversion; excludes PNG writes",
    }


def main():
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if not torch_npu.npu.is_available():
        raise RuntimeError("Ascend NPU is required")
    torch.npu.set_device(args.device)
    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, local_files_only=True).to(
        f"npu:{args.device}"
    )
    pipe.set_progress_bar_config(disable=True)
    state = {"status": "running", "metadata": metadata(args, pipe), "runs": [], "summary": {}}
    write_json(args.output_dir / "results.json", state)
    eager = pipe.transformer.forward
    timer = None
    try:
        EvidenceBackend.output_dir = args.output_dir
        EvidenceBackend.records = []
        CompilationConfig.aclgraph_only = args.candidate == "aclgraph"
        CompilationConfig.aclgraph_lazy_capture = args.candidate == "aclgraph"
        compiled = torch.compile(eager, backend=EvidenceBackend(), dynamic=False)
        timer = PhaseTimer(pipe)
        for size in args.sizes:
            run_case(pipe, timer, args, size, eager, compiled, state)
        state["status"] = "complete"
    except Exception as error:
        state["status"] = "failed"
        state["error"] = str(error)
        raise
    finally:
        pipe.transformer.forward = eager
        if timer is not None:
            timer.close()
        write_json(args.output_dir / "results.json", state)
    logger.info("EXPERIMENT_COMPLETE %s", json.dumps(state["summary"]))


if __name__ == "__main__":
    main()

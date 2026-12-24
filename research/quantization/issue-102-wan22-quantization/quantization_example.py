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

"""Minimal Wan2.2 MindIE-SD online/offline quantization entry point."""

import argparse
import gc
import importlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

DEFAULT_PROMPT = "a red kite over a mountain lake"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", required=True, help="Local Wan2.2 diffusers config directory")
    parser.add_argument("--mode", choices=("bf16", "online", "offline"), required=True)
    offload = parser.add_mutually_exclusive_group()
    offload.add_argument("--cpu-offload", action="store_true", help="Offload inactive pipeline models to CPU")
    offload.add_argument("--disk-offload", help="Parent directory for fresh disk-offload weights")
    parser.add_argument("--quant-description", help="Description for the high-noise transformer")
    parser.add_argument("--quant-description-2", help="Description for the low-noise transformer")
    parser.add_argument(
        "--output-type",
        choices=("latent", "np"),
        default=None,
        help="Pipeline output type (defaults to 'np' when --save-frames is set, otherwise 'latent')",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=102)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=5)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Generate this many videos per call by repeating --prompt, to measure batched throughput",
    )
    parser.add_argument("--save-frames", help="Write generated frames to this .npz path")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of measured forwards; the first one is cold, the last is reported as warm",
    )
    args = parser.parse_args()
    if args.height <= 0 or args.width <= 0 or args.height % 16 or args.width % 16:
        parser.error("--height and --width must be positive multiples of 16")
    if args.num_frames <= 0 or (args.num_frames - 1) % 4:
        parser.error("--num-frames must satisfy num_frames % 4 == 1 (for example 5, 9 or 17)")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.save_frames:
        if args.output_type == "latent":
            parser.error("--save-frames requires pixel output (--output-type np), not --output-type latent")
        if args.output_type is None:
            args.output_type = "np"
    elif args.output_type is None:
        args.output_type = "latent"
    if args.mode == "offline":
        for path in (args.quant_description, args.quant_description_2):
            if not path or not Path(path).is_file():
                parser.error("Offline mode requires two existing quantization descriptions")
    return args


def quantize_disk_component(model):
    from mindiesd import quantize
    from mindiesd.quantization.config import OnlineQuantConfig
    from mindiesd.quantization.layer import W8A8OnlineQuantLinear
    from mindiesd.quantization.mode import QuantAlgorithm

    config = OnlineQuantConfig(
        quant_type=QuantAlgorithm.W8A8_DYNAMIC,
        fallback_layers={"*time_embedder*": QuantAlgorithm.W16A16},
    )
    quantize(model, online_config=config, dtype=torch.bfloat16)
    # Accelerate keeps nonpersistent buffers resident. Persist only the example's
    # quantized weights so disk offload can stream them without changing library defaults.
    for module in model.modules():
        if isinstance(module, W8A8OnlineQuantLinear):
            for name, value in module.named_buffers(recurse=False):
                module.register_buffer(name, value, persistent=True)
    model.to("cpu")


def _load_sibling_ptq_export():
    """Import sibling ptq_export.py cleanly whether run as a script or imported as a module."""
    sibling_path = (Path(__file__).resolve().parent / "ptq_export.py").resolve()
    for module in list(sys.modules.values()):
        module_file = getattr(module, "__file__", None)
        if module_file and Path(module_file).resolve() == sibling_path:
            return module
    if __package__:
        try:
            module = importlib.import_module(f"{__package__}.ptq_export")
            module_file = getattr(module, "__file__", None)
            if module_file and Path(module_file).resolve() == sibling_path:
                return module
        except ModuleNotFoundError:
            pass
    module_name = "ptq_export" if "ptq_export" not in sys.modules else "_wan22_archive_ptq_export"
    spec = importlib.util.spec_from_file_location(module_name, sibling_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load sibling ptq_export from {sibling_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_disk_offloaded_pipeline(root, offload_root, mode="bf16", device="npu:0", descriptions=None):
    from accelerate import disk_offload
    from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    if mode not in ("bf16", "online", "offline"):
        raise ValueError("Disk offload supports only bf16, online and offline")
    if mode == "offline" and (
        not descriptions or len(descriptions) != 2 or any(not path or not Path(path).is_file() for path in descriptions)
    ):
        raise ValueError("Offline loading requires two existing quantization descriptions")
    Path(offload_root).mkdir(parents=True, exist_ok=True)
    # Accelerate reuses existing indexes without checking their checkpoint identity.
    # A unique directory prevents stale, partial or differently quantized weights.
    offload_root = Path(tempfile.mkdtemp(prefix=mode + "-", dir=offload_root))
    print(f"Offload weights: {offload_root}", file=sys.stderr, flush=True)
    components = {}
    for name, model_type in (
        ("transformer", WanTransformer3DModel),
        ("transformer_2", WanTransformer3DModel),
        ("text_encoder", UMT5EncoderModel),
        ("vae", AutoencoderKLWan),
    ):
        if mode == "offline" and name.startswith("transformer"):
            load_offline_transformer = _load_sibling_ptq_export().load_offline_transformer

            description = descriptions[0 if name == "transformer" else 1]
            components[name] = load_offline_transformer(
                Path(root) / name, description, device, offload_root / name
            )
            print(f"Mapped offline {name}", file=sys.stderr, flush=True)
            continue
        model = model_type.from_pretrained(
            root,
            subfolder=name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        if mode == "online" and name.startswith("transformer"):
            quantize_disk_component(model)
        disk_offload(
            model,
            offload_root / name,
            execution_device=torch.device(device),
            offload_buffers=True,
        )
        components[name] = model
        gc.collect()
        print(f"Disk-offloaded {name}", file=sys.stderr, flush=True)
    return WanPipeline.from_pretrained(root, local_files_only=True, **components)


def quantize_pipeline(pipe, args):
    if args.mode == "bf16":
        return pipe
    if args.mode not in ("online", "offline"):
        raise ValueError("--mode must be bf16, online or offline")
    from mindiesd import QuantConfig, quantize
    from mindiesd.quantization.config import OnlineQuantConfig
    from mindiesd.quantization.mode import QuantAlgorithm

    if args.mode == "offline":
        descriptions = (args.quant_description, getattr(args, "quant_description_2", None))
        if not all(descriptions):
            raise ValueError("--quant-description and --quant-description-2 are required for offline mode")
        missing = [path for path in descriptions if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"Quantization description not found: {missing[0]}")
        for transformer, description in zip((pipe.transformer, pipe.transformer_2), descriptions):
            config = QuantConfig(quant_des_path=description, dtype=torch.bfloat16)
            quantize(transformer, quant_config=config)
            if getattr(args, "cpu_offload", False):
                transformer.to("cpu")
    else:
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W8A8_DYNAMIC,
            fallback_layers={"*time_embedder*": QuantAlgorithm.W16A16},
        )
        for transformer in (pipe.transformer, pipe.transformer_2):
            quantize(transformer, online_config=config, dtype=torch.bfloat16)
            if getattr(args, "cpu_offload", False):
                transformer.to("cpu")
    return pipe


def save_frames(path, frames, args):
    """Persist the generated frames so an external evaluator can score them.

    Diffusers returns `frames` as a float array of shape (batch, frames, height,
    width, channels) in [0, 1] for `--output-type np`. They are stored
    uncompressed-content but deflated, next to the run metadata that determines
    the pixels, so the evaluation input can be traced back to its configuration.
    """
    array = np.asarray(frames)
    if array.ndim != 5 or array.shape[-1] != 3:
        raise ValueError(
            f"save_frames expects RGB pixel frames with shape (B, T, H, W, 3), got {array.shape}"
        )
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=array.astype(np.float32),
        prompt=np.asarray(args.prompt),
        seed=np.asarray(args.seed),
        steps=np.asarray(args.steps),
        mode=np.asarray(args.mode),
        batch_size=np.asarray(getattr(args, "batch_size", 1)),
    )
    return list(array.shape)


def generate(pipe, args, generator):
    prompt = getattr(args, "prompt", DEFAULT_PROMPT)
    batch_size = getattr(args, "batch_size", 1)
    if batch_size > 1:
        # 复制同一个 prompt 凑批：批量吞吐对比只应改变 batch，其余条件保持一致
        prompt = [prompt] * batch_size
    with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
        return pipe(
            prompt=prompt,
            height=getattr(args, "height", 256),
            width=getattr(args, "width", 256),
            num_frames=getattr(args, "num_frames", 5),
            num_inference_steps=args.steps,
            guidance_scale=1.0,
            output_type=args.output_type,
            generator=generator,
        )


def main():
    args = parse_args()
    batch_size = getattr(args, "batch_size", 1)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if batch_size < 1:
        raise ValueError("--batch-size must be positive")
    save_frames_path = getattr(args, "save_frames", None)
    if save_frames_path and args.output_type == "latent":
        raise ValueError("--save-frames requires pixel output (--output-type np), not latent")
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise RuntimeError("Wan2.2 quantization example requires an Ascend NPU")
    torch.npu.set_device(args.device)
    from diffusers import WanPipeline

    if args.disk_offload:
        offline_options = {}
        if args.mode == "offline":
            offline_options["descriptions"] = (args.quant_description, args.quant_description_2)
        pipe = load_disk_offloaded_pipeline(
            args.model_config, args.disk_offload, args.mode, args.device, **offline_options
        )
    else:
        pipe = WanPipeline.from_pretrained(args.model_config, torch_dtype=torch.bfloat16, local_files_only=True)
        # Convert before NPU placement; two unquantized 14B models exceed 32 GiB HBM.
        pipe = quantize_pipeline(pipe, args)
        if args.cpu_offload:
            pipe.enable_model_cpu_offload(device=args.device)
        else:
            pipe.to(args.device)
    generator_device = "cpu" if args.disk_offload else args.device
    repeat = getattr(args, "repeat", 1)
    latencies_ms = []
    result = None
    for attempt in range(repeat):
        # Reset RNG state before every timed attempt so repeated forwards receive
        # identical noise and any saved frames remain replayable from args.seed alone.
        generator = torch.Generator(device=generator_device).manual_seed(args.seed)
        # The first forward includes residual lazy init of the offloaded weights, so
        # it is reported separately instead of being averaged into the warm number.
        torch.npu.reset_peak_memory_stats()
        torch.npu.synchronize()
        started = time.perf_counter_ns()
        result = generate(pipe, args, generator)
        torch.npu.synchronize()
        latencies_ms.append((time.perf_counter_ns() - started) / 1e6)
        # Progress goes to stderr so stdout stays a single JSON report.
        print(f"[wan22-quant] attempt {attempt + 1}/{repeat} latency_ms={latencies_ms[-1]:.2f}",
              file=sys.stderr, flush=True)
    report = {
        "mode": args.mode,
        "cpu_offload": args.cpu_offload,
        "disk_offload": args.disk_offload,
        "steps": args.steps,
        "seed": args.seed,
        "prompt": getattr(args, "prompt", DEFAULT_PROMPT),
        "height": getattr(args, "height", 256),
        "width": getattr(args, "width", 256),
        "num_frames": getattr(args, "num_frames", 5),
        "repeat": repeat,
        "batch_size": batch_size,
        "latency_ms": latencies_ms[-1],
        "cold_latency_ms": latencies_ms[0],
        "latency_ms_per_attempt": latencies_ms,
        # 批处理吞吐对比看的是摊到单条视频上的时间；batch=1 时与前一行相同
        "latency_ms_per_video": latencies_ms[-1] / batch_size,
        "peak_allocated_mb": torch.npu.max_memory_allocated() / 2**20,
        "peak_reserved_mb": torch.npu.max_memory_reserved() / 2**20,
        "output_shape": list(result.frames.shape),
    }
    if save_frames_path:
        report["saved_frames"] = save_frames_path
        report["saved_shape"] = save_frames(save_frames_path, result.frames, args)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

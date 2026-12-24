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
"""Issue #140: Wan2.1-T2V-1.3B 端到端 memory/latency trace（细粒度 offload 对照）。

`research/optimization/issue-140-cpu-offload/issue-140-fine-grained-cpu-offload.md`
记录验收仍缺 "a Wan2.2 end-to-end memory/latency trace ... to validate peak memory and latency
impact"。本脚本在真实 Wan 模型上把三条臂跑成同一份数据：

* `none`  —— 不 offload，作为延迟基线；
* `block` —— `enable_offload(model, blocks, min_reserved_blocks_count=N)`，块级；
* `unit`  —— `enable_fine_grained_offload(model, units, min_reserved_units_count=K)`，
             把每个 block 拆成 norm/attention/ffn 子模块，粒度更细。

三条臂**各起一个进程**（`--arm`）：offload API 会把参数 storage resize 到 0 并把副本
放到 pinned CPU，臂之间互相污染的话数字没法解释，进程隔离最稳妥。

判读：`unit` 臂的峰值显存应当低于 `block` 臂（同样保留 2 个 block 的驻留量），
延迟不应显著变差；三条臂的隐空间输出必须逐位一致（offload 只搬数据，不改数值）。

单臂用法：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python research/optimization/issue-140-cpu-offload/benchmark_wan_offload.py \
        --arm block --json .local/out-block.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu

MODEL = Path(
    "/workspace/shared_assets/models/Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
)
PROMPT = "a red kite over a mountain lake"
NEGATIVE_PROMPT = "low quality, blurry"
SEED = 140
STEPS = 4
HEIGHT = 256
WIDTH = 256
NUM_FRAMES = 5
WARMUPS = 1
SAMPLES = 3
BLOCKS_RESERVED = 2
# 每个 block 6 个单元，保留 2 个 block 的等价驻留量
BLOCK_UNITS_PER_BLOCK = 6
RESERVED_UNITS = BLOCKS_RESERVED * BLOCK_UNITS_PER_BLOCK


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=("none", "block", "unit"))
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--json", help="把结果写到这个路径")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--warmups", type=int, default=WARMUPS)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--reserved-blocks", type=int, default=BLOCKS_RESERVED,
                        help="`block` 臂保留在 NPU 上的 block 数")
    parser.add_argument("--reserved-units", type=int, default=RESERVED_UNITS,
                        help="`unit` 臂保留在 NPU 上的 unit 数")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be a positive integer (> 0)")
    if args.warmups < 0:
        parser.error("--warmups must be a non-negative integer (>= 0)")
    if args.steps <= 0:
        parser.error("--steps must be a positive integer (> 0)")
    if args.reserved_blocks < 0:
        parser.error("--reserved-blocks must be a non-negative integer (>= 0)")
    if args.reserved_units < 0:
        parser.error("--reserved-units must be a non-negative integer (>= 0)")
    return args


def build_units(transformer):
    """按前向消费顺序把每个 block 拆成子模块，block 之间保持原顺序。

    这个顺序**必须**等于 `WanTransformerBlock.forward` 里真正的调用顺序
    （`norm1 -> attn1 -> norm2 -> attn2 -> norm3 -> ffn`，见
    `diffusers/models/transformers/transformer_wan.py`）。`enable_fine_grained_offload`
    的预取按 list 下标算（`next_index = index + min_reserved_units_count`），
    顺序写错会让某些 unit 在自己的 pre-hook 之前就被读，K=1 时每个 block 的
    norm2 / norm3 直接读到还未搬运的 0 字节 storage 并报错。
    """
    units = []
    for block in transformer.blocks:
        for name in ("norm1", "attn1", "norm2", "attn2", "norm3", "ffn"):
            module = getattr(block, name, None)
            if module is None or isinstance(module, torch.nn.Identity):
                continue
            units.append(module)
    return units


def _import_fine_grained_offload():
    try:
        from mindiesd.offload import enable_fine_grained_offload
    except ImportError as exc:
        raise RuntimeError(
            "`--arm unit` requires `mindiesd.offload.enable_fine_grained_offload`, "
            "which is not present on unpatched `experimental`; apply the core changes "
            "from PR !616 (commit e4f3534e8d) before running the `unit` arm."
        ) from exc
    return enable_fine_grained_offload


def tensor_raw_sha256(tensor: torch.Tensor) -> str:
    """Compute SHA-256 over the exact contiguous raw representation bytes of a tensor."""
    cpu_tensor = tensor.detach().cpu().contiguous()
    raw_bytes = cpu_tensor.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def measure_parameter_residency(module: torch.nn.Module) -> dict[str, int]:
    """Separate logical parameter elements from actual deduplicated NPU storage bytes."""
    total_param_elements = 0
    resident_npu_param_elements = 0
    seen_storages: set[tuple[str, int]] = set()
    resident_npu_storage_bytes = 0
    for param in module.parameters():
        total_param_elements += param.numel()
        storage = param.untyped_storage()
        nbytes = storage.nbytes()
        if param.device.type == "npu" and nbytes > 0:
            resident_npu_param_elements += param.numel()
            key = (str(param.device), storage.data_ptr())
            if key not in seen_storages:
                seen_storages.add(key)
                resident_npu_storage_bytes += nbytes
    return {
        "total_param_elements": total_param_elements,
        "resident_npu_param_elements": resident_npu_param_elements,
        "resident_npu_storage_bytes": resident_npu_storage_bytes,
    }


def install_arm(arm, transformer, blocks, reserved_blocks=BLOCKS_RESERVED,
                reserved_units=RESERVED_UNITS):
    """返回 (说明, 驻留单位数)。arms 互斥，调用方保证一个进程只用一条臂。

    `blocks` 只用来数数量；`enable_offload` 要的是 `transformer.blocks` 这个 ModuleList。
    """
    if arm == "none":
        return "no offload; every weight stays on the NPU", 0
    if arm == "block":
        from mindiesd.offload import enable_offload

        # enable_offload 要求 blocks 是 nn.ModuleList，不能传普通 list
        enable_offload(transformer, transformer.blocks,
                       min_reserved_blocks_count=reserved_blocks)
        return f"block-level offload, {reserved_blocks} blocks resident", len(blocks)
    enable_fine_grained_offload = _import_fine_grained_offload()
    units = build_units(transformer)
    if reserved_units >= len(units):
        raise ValueError(f"units 太少（{len(units)}），无法保留 {reserved_units} 个")
    enable_fine_grained_offload(transformer, units, min_reserved_units_count=reserved_units)
    return (f"fine-grained offload, {reserved_units}/{len(units)} units resident "
            f"({BLOCK_UNITS_PER_BLOCK} units per block x {reserved_units // BLOCK_UNITS_PER_BLOCK} blocks)"), len(units)


def main():
    args = parse_args()
    if args.arm == "unit":
        # Fail fast on unpatched experimental before spending time loading the checkpoint.
        _import_fine_grained_offload()
    torch.npu.set_device(0)
    torch.manual_seed(SEED)

    from diffusers import WanPipeline

    dtype = torch.bfloat16
    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe.to("npu:0")
    transformer = pipe.transformer
    blocks = list(transformer.blocks)

    # 文本侧只算一次，三臂共用同一份 embeds：文本编码器不参与 offload 对照
    with torch.no_grad():
        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            do_classifier_free_guidance=True,
            num_videos_per_prompt=1,
            max_sequence_length=226,
            device="npu:0",
            dtype=dtype,
        )
    del pipe.text_encoder
    torch.npu.empty_cache()

    # 固定初噪：三臂传同一份 latents，避免 generator 各自采样带来的差异
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    latents = torch.randn(
        (1, transformer.config.in_channels, (NUM_FRAMES - 1) // 4 + 1, HEIGHT // 8, WIDTH // 8),
        generator=generator, dtype=torch.float32,
    ).to("npu:0", dtype)

    note, unit_count = install_arm(args.arm, transformer, blocks,
                                   reserved_blocks=args.reserved_blocks,
                                   reserved_units=args.reserved_units)
    residency = measure_parameter_residency(transformer)
    print(f"[arm {args.arm}] {note}", flush=True)

    def run_once():
        with torch.no_grad():
            return pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                height=HEIGHT, width=WIDTH, num_frames=NUM_FRAMES,
                num_inference_steps=args.steps,
                guidance_scale=5.0,
                latents=latents.clone(),
                output_type="latent",
                return_dict=False,
            )[0]

    for _ in range(args.warmups):
        run_once()
    torch.npu.synchronize()

    samples, peaks_alloc, peaks_reserved = [], [], []
    ref_out_cpu = None
    ref_sha256 = None
    sample_sha256s = []
    sample_abs_sums = []
    for sample_idx in range(args.samples):
        torch.npu.reset_peak_memory_stats()
        torch.npu.synchronize()
        start = time.perf_counter()
        out = run_once()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
        peaks_alloc.append(torch.npu.max_memory_allocated() / 1024**2)
        peaks_reserved.append(torch.npu.max_memory_reserved() / 1024**2)

        # Outside the timed region: verify finiteness, raw-byte SHA-256, and bitwise equality
        # across EVERY sample so intermittent NaNs or numerical drift cannot be masked.
        out_cpu = out.detach().cpu().contiguous()
        if not torch.isfinite(out_cpu).all():
            raise RuntimeError(
                f"Sample {sample_idx} produced non-finite latent output on arm {args.arm!r}"
            )
        cur_sha256 = tensor_raw_sha256(out_cpu)
        cur_abs_sum = float(out_cpu.float().abs().sum().item())
        sample_sha256s.append(cur_sha256)
        sample_abs_sums.append(cur_abs_sum)
        if ref_out_cpu is None:
            ref_out_cpu = out_cpu
            ref_sha256 = cur_sha256
        else:
            bitwise_equal = (
                out_cpu.shape == ref_out_cpu.shape
                and out_cpu.dtype == ref_out_cpu.dtype
                and torch.equal(out_cpu.view(torch.uint8), ref_out_cpu.view(torch.uint8))
            )
            if not bitwise_equal or cur_sha256 != ref_sha256:
                raise RuntimeError(
                    f"Sample {sample_idx} diverged from sample 0 on arm {args.arm!r}: "
                    f"sha256={cur_sha256} != {ref_sha256}, "
                    f"abs_sum={cur_abs_sum} vs {sample_abs_sums[0]}"
                )

    checksum = sample_abs_sums[0]
    result = {
        "arm": args.arm,
        "note": note,
        "model": args.model,
        "prompt": PROMPT,
        "seed": SEED,
        "steps": args.steps,
        "height": HEIGHT,
        "width": WIDTH,
        "num_frames": NUM_FRAMES,
        "guidance_scale": 5.0,
        "warmups": args.warmups,
        "samples": args.samples,
        "latency_ms": samples,
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "peak_allocated_mb": max(peaks_alloc),
        "peak_reserved_mb": max(peaks_reserved),
        "offload_units": unit_count,
        "reserved_blocks": args.reserved_blocks,
        "reserved_units": args.reserved_units,
        "total_param_elements": residency["total_param_elements"],
        "resident_npu_param_elements": residency["resident_npu_param_elements"],
        "resident_npu_storage_bytes": residency["resident_npu_storage_bytes"],
        "latent_abs_sum": checksum,
        "latent_abs_sums": sample_abs_sums,
        "latent_sha256": ref_sha256,
        "latent_sha256_per_sample": sample_sha256s,
        "all_samples_bitwise_identical": True,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(0),
    }
    print(f"[arm {args.arm}] median={result['median_ms']:.1f}ms "
          f"peak_alloc={result['peak_allocated_mb']:.1f}MiB "
          f"peak_reserved={result['peak_reserved_mb']:.1f}MiB "
          f"latent_abs_sum={checksum:.4f} sha256={ref_sha256[:12]}", flush=True)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    print("RESULT " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

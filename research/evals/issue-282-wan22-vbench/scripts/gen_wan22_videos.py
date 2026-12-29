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
"""Issue #282: 用 Wan2.2 生成 VBench 评测所需的视频（本机 1x910B4 / 32 GiB cgroup）。

只做一件事：按固定配置跑 Wan2.2-T2V-A14B-Diffusers，把去噪后的帧**原样**存成
`.npz`（uint8 RGB，形状 (T,H,W,3)），并把每次请求的延迟 / 峰值显存 / 形状追加到
`results.jsonl`。

为什么输出 `.npz` 而不是直接 mp4：本机 `.venv311` 里没有 OpenCV、也没有 ffmpeg，
而 282 的生成跑一次要几十分钟，不该在最后一步因为编码器缺失而整跑失败。mp4 由
`pack_videos.py` 在评测环境里单独打包（那台环境有 OpenCV）。原始帧留档也便于复核。

为什么必须 offload：两个 BF16 transformer 参数合计约 53.2 GiB，而本容器
cgroup `memory.limit_in_bytes` 是 32 GiB（`/sys/fs/cgroup/memory/memory.limit_in_bytes`），
HBM 也只有 32 GB。所以按组件逐个 `from_pretrained` 之后立刻 `disk_offload`，
保证任一时刻只有一份 14B 权重驻留内存。该配方来自 issue #102 已实测通过的路径。

用法见同目录 `run_vbench_baseline.sh`。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-config", required=True, help="本地 Wan2.2 diffusers 配置目录")
    parser.add_argument("--offload-root", required=True, help="disk offload 刷写目录的父目录")
    parser.add_argument("--out-dir", required=True, help="npz + results.jsonl 的输出目录")
    parser.add_argument("--prompts-file", required=True, help="JSON: [{\"name\":..., \"prompt\":..., \"seed\":...}, ...]")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=17)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--fps", type=int, default=8, help="写进 results.jsonl，供 pack_videos.py 使用")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个 prompt（0 = 全部）")
    parser.add_argument("--offload-dir", default=None,
                        help="直接使用这个 offload 目录。给了就复用它（不会再写 67 GiB 权重）；"
                             "只有前后两次的 checkpoint 与精度完全一致时才可以用。"
                             "不给则每次在 --offload-root 下开一个全新目录。")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cgroup_memory_limit() -> int | str:
    """读取 cgroup v1/v2 内存上限；不可用时回退为 'unknown'，不阻断生成。"""
    for path in (
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        Path("/sys/fs/cgroup/memory.max"),
    ):
        if not path.is_file():
            continue
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not raw:
            continue
        try:
            return int(raw)
        except ValueError:
            return raw
    return "unknown"


def count_calls(pipe, counters):
    """给每个子模型的 forward 挂一个计数钩子，用于记录各组件实际被调用了多少次。"""
    def make_hook(name):
        def hook(module, args, kwargs):
            counters[name] = counters.get(name, 0) + 1
        return hook

    for name, module in (
        ("text_encoder", pipe.text_encoder),
        ("transformer", pipe.transformer),
        ("transformer_2", pipe.transformer_2),
        ("vae", pipe.vae),
    ):
        if module is not None:
            module.register_forward_pre_hook(make_hook(name), with_kwargs=True)


def build_disk_offloaded_pipeline(root: str, offload_root: str, device: str, offload_dir_arg: str | None):
    """逐组件加载并立刻 disk_offload，绕开 53.2 GiB > 32 GiB 的硬约束。"""
    from accelerate import disk_offload
    from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    import tempfile

    if offload_dir_arg:
        # accelerate 直接复用已存在的 index 且不校验 checkpoint 身份，所以只有确认
        # 前后两次用的是同一个 checkpoint + 同一精度时才允许复用。
        offload_dir = Path(offload_dir_arg)
        offload_dir.mkdir(parents=True, exist_ok=True)
        print(f"[offload] 复用 {offload_dir}", flush=True)
    else:
        Path(offload_root).mkdir(parents=True, exist_ok=True)
        offload_dir = Path(tempfile.mkdtemp(prefix="vbench-", dir=offload_root))
        print(f"[offload] 新建 {offload_dir}", flush=True)

    components = {}
    for name, model_type in (
        ("transformer", WanTransformer3DModel),
        ("transformer_2", WanTransformer3DModel),
        ("text_encoder", UMT5EncoderModel),
        ("vae", AutoencoderKLWan),
    ):
        model = model_type.from_pretrained(
            root,
            subfolder=name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        disk_offload(
            model,
            offload_dir / name,
            execution_device=torch.device(device),
            offload_buffers=True,
        )
        components[name] = model
        gc.collect()
        print(f"[offload] {name} 就绪", flush=True)

    return WanPipeline.from_pretrained(root, local_files_only=True, **components), str(offload_dir)


def main():
    args = parse_args()
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        raise RuntimeError("本脚本需要昇腾 NPU")
    torch.npu.set_device(args.device)

    out_dir = Path(args.out_dir)
    records_path = out_dir / "results.jsonl"
    if records_path.exists() and records_path.stat().st_size > 0:
        raise FileExistsError(
            f"{records_path} 已存在且非空；为避免历史记录与本轮视频混入同一评测清单，"
            "请指定新的 --out-dir，或先手动清空旧输出目录后再运行。"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dir = out_dir / "npz"
    npz_dir.mkdir(exist_ok=True)

    prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    model_index = Path(args.model_config) / "model_index.json"
    run_meta = {
        "model_config": str(Path(args.model_config).resolve()),
        "model_index_sha256": sha256_file(model_index) if model_index.is_file() else None,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "fps": args.fps,
        "dtype": "bfloat16",
        "device": args.device,
        "cgroup_memory_limit_bytes": read_cgroup_memory_limit(),
        "offload": "accelerate.disk_offload (per-component, offload_buffers=True)",
    }

    print("[build] 开始加载 Wan2.2（disk offload，需要几分钟）", flush=True)
    started = time.perf_counter()
    pipe, offload_dir = build_disk_offloaded_pipeline(
        args.model_config, args.offload_root, args.device, args.offload_dir
    )
    build_s = time.perf_counter() - started
    run_meta["offload_dir"] = offload_dir
    run_meta["pipeline_build_s"] = round(build_s, 2)
    print(f"[build] 完成，用时 {build_s:.1f}s", flush=True)

    counters: dict[str, int] = {}
    count_calls(pipe, counters)

    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, ensure_ascii=False, indent=2)

    for index, item in enumerate(prompts):
        name = item["name"]
        prompt = item["prompt"]
        seed = int(item.get("seed", 282))
        counters.clear()
        # CPU generator：disk offload 下 latent 在 CPU 上采样，与 issue #102 的路径一致。
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.npu.reset_peak_memory_stats()
        torch.npu.synchronize()
        began = time.perf_counter()
        with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
            result = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                output_type="np",
                generator=generator,
            )
        torch.npu.synchronize()
        latency_ms = (time.perf_counter() - began) * 1e3

        frames = np.asarray(result.frames, dtype=np.float32)  # [1, T, H, W, 3]，值域约 [0,1]
        if frames.ndim != 5 or frames.shape[0] != 1:
            raise RuntimeError(f"意外的输出形状 {frames.shape}")
        video = frames[0]
        video_u8 = np.clip(video * 255.0, 0, 255).astype(np.uint8)
        npz_path = npz_dir / f"{name}.npz"
        np.savez_compressed(npz_path, frames=video_u8)

        record = {
            "index": index,
            "name": name,
            "prompt": prompt,
            "seed": seed,
            "latency_ms": round(latency_ms, 2),
            "peak_allocated_mb": round(torch.npu.max_memory_allocated() / 2**20, 2),
            "peak_reserved_mb": round(torch.npu.max_memory_reserved() / 2**20, 2),
            "frames_shape_thwc": list(video_u8.shape),
            "float_range": [round(float(video.min()), 6), round(float(video.max()), 6)],
            "model_calls": dict(sorted(counters.items())),
            "npz": str(npz_path.relative_to(out_dir)),
            "npz_bytes": npz_path.stat().st_size,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with open(records_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[gen] {name}: {latency_ms / 1000:.1f}s  peak={record['peak_allocated_mb']:.0f}MB  "
              f"shape={list(video_u8.shape)}  calls={record['model_calls']}", flush=True)

    print(f"[done] 记录写入 {records_path}", flush=True)


if __name__ == "__main__":
    main()

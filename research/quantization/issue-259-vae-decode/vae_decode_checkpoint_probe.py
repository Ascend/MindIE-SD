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
"""Issue 259 真实 VAE Decode 探针（Wan2.2 T2V A14B 的 AutoencoderKLWan）。

`research/quantization/issue-259-vae-decode/test_vae_decode_chain.py` 覆盖的是"合成 decode 子链路"
(upsample -> Conv2D+bias -> SiLU -> clamp)，即那条测试里的 PSNR/SSIM 不是完整
VAE 重建指标。本探针补上真实检查点：真实的 AutoencoderKLWan 权重、真实的 latent
反归一化 (WanPipeline.decode 同式)，给出图像质量 (PSNR/SSIM/最大绝对误差) 与同步
性能 (延迟分布 / 峰值显存) 数据。

运行（约数分钟，含 CPU fp32 参考解码）：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python research/quantization/issue-259-vae-decode/vae_decode_checkpoint_probe.py

默认只跑 256x256/384x384 三个小用例；`--cases all` 追加 512x512x9 帧的大用例
（CPU fp32 参考解码耗时显著更长）。结果 JSON 与对照图默认写到本仓库
`.local/issue259-vae/`，可用 `ISSUE259_OUT_DIR` 覆盖；权重目录用 `WAN22_CONFIG`
覆盖。

输入构造严格对齐产品路径 (diffusers/pipelines/wan/pipeline_wan.py:658-667):
    latents = latents * vae.config.latents_std + vae.config.latents_mean
    video   = vae.decode(latents, return_dict=False)[0]

注意：这是"真实 VAE + 固定 seed 随机 latent"的质量/性能证据，不是端到端
文生视频质量证据（未经过 14B transformer 采样）。
"""
import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from PIL import Image

import os

WAN_DIR = Path(
    os.environ.get(
        "WAN22_CONFIG",
        "/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master",
    )
)
# research/quantization/issue-259-vae-decode/<this file> -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(os.environ.get("ISSUE259_OUT_DIR", REPO_ROOT / ".local" / "issue259-vae"))

# (标签, 帧数 T, 潜空间 H, 潜空间 W) —— 空间 8x、时间 (T-1)*4+1
CASES = [
    ("t1_32x32_latent", 1, 32, 32),   # -> 1 帧 256x256
    ("t3_32x32_latent", 3, 32, 32),   # -> 9 帧 256x256
    ("t1_48x48_latent", 1, 48, 48),   # -> 1 帧 384x384
    ("t3_64x64_latent", 3, 64, 64),   # -> 9 帧 512x512
]
LARGE_CASES = ("t3_64x64_latent",)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", choices=("small", "all"), default="small",
                        help="small = 256x256/384x384; all = 追加 512x512x9 帧大用例")
    parser.add_argument("--seed", type=int, default=259)
    return parser.parse_args()

TIMED = {"small": 10, "large": 5}
WARMUP = {"small": 3, "large": 2}


def patch_cuda_calls():
    """diffusers 内部零星使用 torch.cuda.*，NPU 上需要重定向。"""
    import torch.cuda as cuda

    @torch._dynamo.allow_in_graph
    def npu_set_device(device):
        torch.npu.set_device(device if isinstance(device, int) else device.index)

    cuda.set_device = npu_set_device
    cuda.current_device = torch.npu.current_device
    cuda.nvtx.range = lambda *args, **kwargs: contextlib.nullcontext()


def load_vae(dtype):
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        str(WAN_DIR), subfolder="vae", torch_dtype=dtype
    )
    return vae.eval()


def make_latents(z_dim, frames, height, width, latents_mean, latents_std, seed):
    """固定 seed 的噪声按 WanPipeline.decode 同式反归一化，得到解码器输入。"""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(1, z_dim, frames, height, width, generator=gen, dtype=torch.float32)
    mean = torch.tensor(latents_mean, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(latents_std, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    return noise * std + mean


def fold_frames(video):
    """[B,C,T,H,W] -> [B*T,C,H,W]，把时间维折进 batch，便于逐帧算 PSNR/SSIM。"""
    b, c, t, h, w = video.shape
    return video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).contiguous()


def _gaussian_window(size, sigma, dtype):
    coords = torch.arange(size, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def ssim(reference, candidate, data_range=2.0, size=11, sigma=1.5):
    """标准 SSIM：11x11 高斯窗(sigma=1.5)、valid 卷积、逐通道后取均值。

    reference/candidate: [B,C,H,W] float64，取值域 [-1,1] -> data_range=2.0。
    """
    dtype = reference.dtype
    win = _gaussian_window(size, sigma, dtype)
    kx = win.view(1, 1, -1, 1).repeat(reference.shape[1], 1, 1, 1)
    ky = win.view(1, 1, 1, -1).repeat(reference.shape[1], 1, 1, 1)
    groups = reference.shape[1]

    def filt(x):
        x = F.conv2d(x, kx, groups=groups)
        return F.conv2d(x, ky, groups=groups)

    mu_a = filt(reference)
    mu_b = filt(candidate)
    sigma_a2 = filt(reference * reference) - mu_a * mu_a
    sigma_b2 = filt(candidate * candidate) - mu_b * mu_b
    sigma_ab = filt(reference * candidate) - mu_a * mu_b

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    return (numerator / denominator).mean().item()


def psnr(reference, candidate, data_range=2.0):
    mse = (reference - candidate).pow(2).mean().item()
    if mse == 0:
        return float("inf")
    return 10 * np.log10(data_range**2 / mse)


def decode_on(model, latents, device, dtype):
    with torch.no_grad():
        video = model.decode(
            latents.to(device=device, dtype=dtype), return_dict=False
        )[0]
    return video


def timed_decode(model, latents, device, dtype, warmup, repeats):
    """同步计时：每次 decode 前后 synchronize，排除输入生成与搬运。"""
    moved = latents.to(device=device, dtype=dtype)
    for _ in range(warmup):
        decode_on(model, moved, device, dtype)
    torch.npu.synchronize()

    samples = []
    for _ in range(repeats):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        decode_on(model, moved, device, dtype)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)

    return {
        "repeats": repeats,
        "warmup": warmup,
        "min_ms": min(samples),
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def to_uint8_image(video):
    """[B,C,T,H,W] float -> 第 0 帧 [H,W,C] uint8。"""
    frame = video[0, :, 0].float().cpu()
    frame = ((frame + 1.0) / 2.0).clamp(0, 1)
    return (frame.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def side_by_side(reference, candidate, path):
    ref_img = to_uint8_image(reference)
    img = to_uint8_image(candidate)
    gap = np.full((ref_img.shape[0], 4, 3), 255, dtype=np.uint8)
    Image.fromarray(np.concatenate([ref_img, gap, img], axis=1)).save(path)


def dump_results(results, path):
    """每跑完一个用例就落盘一次：512x512 用例很重，中途失败时前面的结果不能一起丢。"""
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    args = parse_args()
    selected = CASES if args.cases == "all" else [c for c in CASES if c[0] not in LARGE_CASES]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patch_cuda_calls()
    torch.npu.set_device(0)

    print("=== 环境 ===", flush=True)
    print(json.dumps({
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "diffusers": __import__("diffusers").__version__,
        "device": torch.npu.get_device_name(0),
    }, sort_keys=True), flush=True)

    t0 = time.time()
    vae_fp32 = load_vae(torch.float32)
    print(f"载入 Wan2.2 VAE (fp32, CPU 参考) {time.time() - t0:.1f}s"
          f" 参数 {sum(p.numel() for p in vae_fp32.parameters()) / 1e6:.1f}M", flush=True)

    cfg = vae_fp32.config
    z_dim = cfg.z_dim
    results = {
        "checkpoint": str(WAN_DIR / "vae"),
        "vae_class": "AutoencoderKLWan",
        "vae_params_millions": round(sum(p.numel() for p in vae_fp32.parameters()) / 1e6, 2),
        "z_dim": z_dim,
        "spatial_compression_factor": 8,
        "temporal_compression_factor": 4,
        "cases": [],
        "selected_cases": [c[0] for c in selected],
        "seed": args.seed,
    }

    vae_npu = {}
    for dtype_name, dtype in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        model = load_vae(dtype).to("npu:0")
        vae_npu[dtype_name] = model
        allocated = torch.npu.memory_allocated() / 1024**3
        print(f"构建 NPU {dtype_name} VAE 完成，当前 alloc={allocated:.2f}GiB", flush=True)

    max_peak_bytes = torch.npu.max_memory_allocated()

    for label, frames, height, width, in selected:
        seed = args.seed
        latents = make_latents(
            z_dim, frames, height, width, cfg.latents_mean, cfg.latents_std, seed
        )
        out_frames = (frames - 1) * 4 + 1

        t0 = time.time()
        with torch.no_grad():
            ref = vae_fp32.decode(latents, return_dict=False)[0]
        cpu_seconds = time.time() - t0
        ref64 = fold_frames(ref.to(torch.float64))

        entry = {
            "case": label,
            "seed": seed,
            "latent_shape": list(latents.shape),
            "output_shape": list(ref.shape),
            "output_frames": out_frames,
            "spatial_output": f"{height * 8}x{width * 8}",
            "cpu_fp32_reference_seconds": round(cpu_seconds, 3),
            "output_range": [ref.min().item(), ref.max().item()],
            "dtypes": {},
        }

        size_class = "large" if width >= 64 else "small"
        artifact = None
        for dtype_name, model in vae_npu.items():
            torch.npu.synchronize()
            max_peak_bytes = max(max_peak_bytes, torch.npu.max_memory_allocated())
            torch.npu.reset_peak_memory_stats()
            out = decode_on(model, latents, "npu:0", model.dtype)
            torch.npu.synchronize()
            peak_bytes = torch.npu.max_memory_allocated()
            max_peak_bytes = max(max_peak_bytes, peak_bytes)
            peak = peak_bytes / 1024**3

            # 注意：NPU 不支持 float64，在 NPU 上 .to(torch.float64) 会被静默降级为
            # float32（"Device do not support double dtype"）。必须先搬到 CPU 再升精度。
            cand64 = fold_frames(out.cpu().to(torch.float64))
            finite = bool(torch.isfinite(cand64).all())
            diff = (cand64 - ref64).abs()

            timing = timed_decode(
                model,
                latents,
                "npu:0",
                model.dtype,
                WARMUP[size_class],
                TIMED[size_class],
            )
            max_peak_bytes = max(max_peak_bytes, torch.npu.max_memory_allocated())
            entry["dtypes"][dtype_name] = {
                "finite": finite,
                "psnr_db": round(psnr(ref64, cand64), 4),
                "ssim": round(ssim(ref64, cand64), 6),
                "max_abs_error": diff.max().item(),
                "mean_abs_error": diff.mean().item(),
                "rmse": diff.pow(2).mean().sqrt().item(),
                "peak_alloc_gib": round(peak, 4),
                "decode_latency": timing,
                "eager_e2e_ms": timing["median_ms"],
            }
            if dtype_name == "bfloat16":
                artifact = out
            print(
                f"[{label}] {dtype_name}: PSNR={entry['dtypes'][dtype_name]['psnr_db']}dB "
                f"SSIM={entry['dtypes'][dtype_name]['ssim']} "
                f"median={timing['median_ms']:.1f}ms peak={peak:.2f}GiB",
                flush=True,
            )

        png = OUT_DIR / f"issue259-vae-decode-{label}.png"
        side_by_side(ref, artifact, png)
        entry["artifact_png"] = str(png)
        entry["artifact_note"] = "左=CPU fp32 参考，右=NPU bfloat16"
        results["cases"].append(entry)
        dump_results(results, OUT_DIR / "issue259-vae-decode-results.json")
        del ref64, artifact
        torch.npu.empty_cache()

    max_peak_bytes = max(max_peak_bytes, torch.npu.max_memory_allocated())
    results["peak_npu_alloc_gib_all"] = round(max_peak_bytes / 1024**3, 4)
    out_json = OUT_DIR / "issue259-vae-decode-results.json"
    dump_results(results, out_json)
    print("\nRESULT " + json.dumps(results, ensure_ascii=False), flush=True)
    print(f"\n结果已写入 {out_json}", flush=True)


if __name__ == "__main__":
    main()

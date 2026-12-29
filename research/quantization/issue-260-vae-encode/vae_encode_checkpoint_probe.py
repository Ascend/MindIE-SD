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
"""Issue 260 真实 VAE Encode + 往返重建探针（Wan2.2 T2V A14B 的 AutoencoderKLWan）。

`research/quantization/issue-260-vae-encode/test_vae_encode_chain.py` 覆盖的是"合成 encode 子链路"
(Conv2D stride=2 + bias -> SiLU)，那条测试里的数值不是完整 VAE 的重建指标。
本探针补上真实检查点与真实重建质量：

运行（CPU fp32 参考编解码占大头，17 帧约数分钟）：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python research/quantization/issue-260-vae-encode/vae_encode_checkpoint_probe.py

输入用 issue #102 全流水线真实生成的帧，默认取本仓库
`.local/vbench-frames/bf16/frames.npz`（`--input` 或 `ISSUE260_INPUT` 可换，
同时支持 `.npz` 键 `frames` 与裸 `.npy`）。结果 JSON 与对照图默认写到本仓库
`.local/issue260-vae/`，可用 `ISSUE260_OUT_DIR` 覆盖；权重目录用 `WAN22_CONFIG`
覆盖。

  * 输入不是合成图，而是 issue102 全流水线在 910B4 上真实生成的 Wan2.2 帧序列
    （默认 `.local/vbench-frames/bf16/frames.npz`，shape `[1,17,256,256,3]`）。
  * encode/decode 均用真实 AutoencoderKLWan 权重（126.9M 参数）。
  * latent 归一化取自 diffusers WanPipeline.decode 自身的约定（该类为 T2V-only，
    没有 encode 方法）：
        decode 输入 = latent * vae.config.latents_std + vae.config.latents_mean
    往返即用同一式子还原，保证自洽。
  * 报告 latent 统计量、latent 数值一致性、重建质量 (PSNR/SSIM vs 原始输入帧)
    与同步延迟、峰值显存。

注意：输入是 256x256、17 帧的真实生成序列，不是 VBench 端到端质量证据。
"""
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

import argparse
import os

WAN_DIR = Path(
    os.environ.get(
        "WAN22_CONFIG",
        "/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master",
    )
)
# research/quantization/issue-260-vae-encode/<this file> -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
INPUT_NPY = Path(os.environ.get(
    "ISSUE260_INPUT", REPO_ROOT / ".local" / "vbench-frames" / "bf16" / "frames.npz"
))
OUT_DIR = Path(os.environ.get("ISSUE260_OUT_DIR", REPO_ROOT / ".local" / "issue260-vae"))


def parse_args():
    global INPUT_NPY, OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="真实生成帧，.npz（键 frames）或 .npy，[1,T,H,W,3] float in [0,1]")
    parser.add_argument("--out-dir", help="结果 JSON 与对照图输出目录")
    args = parser.parse_args()
    if args.input:
        INPUT_NPY = Path(args.input)
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    return args

WARMUP = 2
TIMED = 5
SEED = 260


def patch_cuda_calls():
    import torch.cuda as cuda

    @torch._dynamo.allow_in_graph
    def npu_set_device(device):
        torch.npu.set_device(device if isinstance(device, int) else device.index)

    cuda.set_device = npu_set_device
    cuda.current_device = torch.npu.current_device
    cuda.nvtx.range = lambda *args, **kwargs: contextlib.nullcontext()


def load_vae(dtype):
    from diffusers import AutoencoderKLWan

    return AutoencoderKLWan.from_pretrained(
        str(WAN_DIR), subfolder="vae", torch_dtype=dtype
    ).eval()


def load_real_frames():
    """issue102 真实生成的帧 [1,T,H,W,3] float32 in [0,1] -> [1,3,T,H,W] in [-1,1]。"""
    loaded = np.load(INPUT_NPY)
    # 既接受本仓库示例落下的 .npz（键 frames），也接受裸 .npy
    if hasattr(loaded, "files"):
        with loaded:
            frames = np.ascontiguousarray(loaded["frames"])
    else:
        frames = np.ascontiguousarray(loaded)
    video = torch.from_numpy(frames).float()
    if video.ndim != 5:
        raise ValueError(f"预期 [B,T,H,W,C]，实际 {tuple(video.shape)}")
    video = video.permute(0, 4, 1, 2, 3)
    return (video * 2.0 - 1.0).contiguous()


def fold_frames(video):
    """[B,C,T,H,W] -> [B*T,C,H,W]。"""
    b, c, t, h, w = video.shape
    return video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).contiguous()


def to_cpu64(x):
    """NPU 不支持 float64，.to(float64) 在 NPU 上会被静默降级为 float32。"""
    return x.detach().cpu().to(torch.float64)


def _gaussian_window(size, sigma, dtype):
    coords = torch.arange(size, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def ssim(reference, candidate, data_range=2.0, size=11, sigma=1.5):
    """11x11 高斯窗(sigma=1.5) valid 卷积，逐通道后取均值。

    输入 [B,C,H,W] float64；latent 是 [B,C,T,H,W]，先按帧折成 [B*T,C,H,W] 再算，
    否则 2D 卷积窗会直接撞上 5D 张量。
    """
    if reference.dim() == 5:
        reference = fold_frames(reference)
        candidate = fold_frames(candidate)
    dtype = reference.dtype
    win = _gaussian_window(size, sigma, dtype)
    groups = reference.shape[1]
    kx = win.view(1, 1, -1, 1).repeat(groups, 1, 1, 1)
    ky = win.view(1, 1, 1, -1).repeat(groups, 1, 1, 1)

    def filt(x):
        return F.conv2d(F.conv2d(x, kx, groups=groups), ky, groups=groups)

    mu_a, mu_b = filt(reference), filt(candidate)
    sa2 = filt(reference * reference) - mu_a * mu_a
    sb2 = filt(candidate * candidate) - mu_b * mu_b
    sab = filt(reference * candidate) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sa2 + sb2 + c2)
    return (num / den).mean().item()


def psnr(reference, candidate, data_range=2.0):
    mse = (reference - candidate).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * np.log10(data_range**2 / mse)


def diff_stats(reference64, candidate64, compute_ssim: bool = True):
    diff = (candidate64 - reference64).abs()
    stats = {
        "psnr_db": round(psnr(reference64, candidate64), 4),
    }
    if compute_ssim:
        stats["ssim"] = round(ssim(reference64, candidate64), 6)
    stats.update({
        "max_abs_error": diff.max().item(),
        "mean_abs_error": diff.mean().item(),
        "rmse": diff.pow(2).mean().sqrt().item(),
    })
    return stats


def timed(fn, warmup=WARMUP, repeats=TIMED):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    samples = []
    with torch.no_grad():
        for _ in range(repeats):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.npu.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    return {
        "warmup": warmup,
        "repeats": repeats,
        "min_ms": min(samples),
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "max_ms": max(samples),
    }


def to_uint8(video, frame=0):
    f = video[0, :, frame].float().cpu()
    f = ((f + 1.0) / 2.0).clamp(0, 1)
    return (f.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def strip(images, path):
    gap = np.full((images[0].shape[0], 4, 3), 255, dtype=np.uint8)
    parts = []
    for i, im in enumerate(images):
        if i:
            parts.append(gap)
        parts.append(im)
    Image.fromarray(np.concatenate(parts, axis=1)).save(path)


def main():
    parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patch_cuda_calls()
    torch.npu.set_device(0)
    torch.manual_seed(SEED)

    print("=== 环境 ===", flush=True)
    print(json.dumps({
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "diffusers": __import__("diffusers").__version__,
        "device": torch.npu.get_device_name(0),
    }, sort_keys=True), flush=True)

    vae_fp32 = load_vae(torch.float32)
    params_m = sum(p.numel() for p in vae_fp32.parameters()) / 1e6
    video = load_real_frames()
    print(f"VAE {params_m:.1f}M 参数；输入真实生成帧 {tuple(video.shape)}"
          f" 范围 [{video.min():.3f}, {video.max():.3f}]", flush=True)

    results = {
        "checkpoint": str(WAN_DIR / "vae"),
        "vae_class": "AutoencoderKLWan",
        "vae_params_millions": round(params_m, 2),
        "input_source": str(INPUT_NPY),
        "input_note": "issue102 全流水线在 910B4 上真实生成的 Wan2.2 帧序列",
        "input_shape_bcthw": list(video.shape),
        "input_range": [video.min().item(), video.max().item()],
        "seed": SEED,
        "dtypes": {},
    }

    # ---- fp32 CPU 参考（既是 latent 基准，也是重建质量上限） ----
    with torch.no_grad():
        t0 = time.perf_counter()
        # encode(return_dict=False) 返回的是 (DiagonalGaussianDistribution,)，不是张量；
        # 取后验均值 .mode() 做确定性编码：探针对比的是精度，不该引入采样随机性。
        latent_ref = vae_fp32.encode(video, return_dict=False)[0].mode()
        cpu_encode_s = time.perf_counter() - t0
        recon_ref = vae_fp32.decode(
            latent_ref * torch.tensor(vae_fp32.config.latents_std).view(1, -1, 1, 1, 1)
            + torch.tensor(vae_fp32.config.latents_mean).view(1, -1, 1, 1, 1),
            return_dict=False,
        )[0]

    latent_ref64 = to_cpu64(latent_ref)
    recon_ref64 = fold_frames(to_cpu64(recon_ref))
    input64 = fold_frames(to_cpu64(video))

    results["latent_shape"] = list(latent_ref.shape)
    results["latent_statistics"] = {
        "mean": latent_ref64.mean().item(),
        "std": latent_ref64.std().item(),
        "min": latent_ref64.min().item(),
        "max": latent_ref64.max().item(),
    }
    results["cpu_fp32_encode_seconds"] = round(cpu_encode_s, 3)
    results["cpu_fp32_roundtrip_reconstruction"] = diff_stats(input64, recon_ref64)
    print("CPU fp32 往返重建:", json.dumps(
        results["cpu_fp32_roundtrip_reconstruction"]), flush=True)

    mean = torch.tensor(vae_fp32.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae_fp32.config.latents_std).view(1, -1, 1, 1, 1)

    recon_frames = {}
    for name, dtype in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        model = load_vae(dtype).to("npu:0")
        img = video.to("npu:0", dtype)
        mean_d = mean.to("npu:0", dtype)
        std_d = std.to("npu:0", dtype)

        torch.npu.reset_peak_memory_stats()
        with torch.no_grad():
            latent = model.encode(img, return_dict=False)[0].mode()
            recon = model.decode(latent * std_d + mean_d, return_dict=False)[0]
        torch.npu.synchronize()
        peak = torch.npu.max_memory_allocated() / 1024**3

        latent64 = to_cpu64(latent)
        recon64 = fold_frames(to_cpu64(recon))
        recon_frames[name] = to_uint8(recon)

        encode_timing = timed(lambda: model.encode(img, return_dict=False))
        roundtrip_timing = timed(
            lambda: model.decode(
                model.encode(img, return_dict=False)[0].mode() * std_d + mean_d,
                return_dict=False,
            )
        )

        results["dtypes"][name] = {
            "finite": bool(torch.isfinite(latent64).all() and torch.isfinite(recon64).all()),
            "latent_consistency": diff_stats(latent_ref64, latent64, compute_ssim=False),
            "roundtrip_reconstruction": diff_stats(input64, recon64),
            "encode_latency": encode_timing,
            "roundtrip_latency": roundtrip_timing,
            "peak_alloc_gib": round(peak, 4),
            "downsample_ratio_spatial": video.shape[-1] // latent.shape[-2],
            "downsample_ratio_temporal": video.shape[2] / latent.shape[2],
        }
        print(f"[{name}] latent maxerr={results['dtypes'][name]['latent_consistency']['max_abs_error']:.5f} "
              f"重建PSNR={results['dtypes'][name]['roundtrip_reconstruction']['psnr_db']}dB "
              f"encode中位={encode_timing['median_ms']:.1f}ms "
              f"往返中位={roundtrip_timing['median_ms']:.1f}ms "
              f"peak={peak:.2f}GiB", flush=True)

        del model, img, mean_d, std_d, latent, recon
        torch.npu.synchronize()
        torch.npu.empty_cache()

    png = OUT_DIR / "issue260-vae-roundtrip.png"
    strip([to_uint8(video), to_uint8(recon_ref), recon_frames["bfloat16"],
           recon_frames["float16"]], png)
    results["artifact_png"] = str(png)
    results["artifact_note"] = ("从左到右: 原始真实生成帧 | CPU fp32 往返 | "
                                "NPU bfloat16 往返 | NPU float16 往返（均为第 0 帧）")

    out_json = OUT_DIR / "issue260-vae-encode-results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRESULT " + json.dumps(results, ensure_ascii=False), flush=True)
    print(f"\n结果已写入 {out_json}", flush=True)


if __name__ == "__main__":
    main()

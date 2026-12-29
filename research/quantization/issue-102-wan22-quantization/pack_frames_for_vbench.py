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
"""Issue #102: 把 `research/quantization/issue-102-wan22-quantization/quantization_example.py --save-frames`
落下的 `.npz` 适配成 issue #282 评测 harness 的输入格式，便于两种量化模式做同条件 VBench 对比。

* 输入：本示例产出的 `.npz`（`frames` 为 float32 `(B, T, H, W, C)`、取值 [0,1]，
  外加 prompt / seed / steps / mode 等来源信息）。
* 输出：`<out-dir>/results.jsonl` 与 `<out-dir>/<name>_frames.npz`（uint8 帧），
  即 `evals/vbench/scripts/pack_videos.py` 期望的目录布局。

mp4 编码、`prompts.json`、帧数/分辨率回读校验都交给 issue #282 的 `pack_videos.py`
完成，评测本身交给 `run_vbench_eval.py`，本脚本只做格式适配，不重复实现打包与评分。
`--fps` 为本适配脚本统一指定的输出视频编码帧率参数，不代表源推理配置一致。

用法：

    python research/quantization/issue-102-wan22-quantization/pack_frames_for_vbench.py \\
        --run bf16:.local/vbench-frames/bf16/frames.npz \\
        --run online:.local/vbench-frames/online/frames.npz \\
        --out-dir .local/vbench-102
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME:NPZ",
                        help="模式名与 --save-frames 产出的 npz 路径，可重复")
    parser.add_argument("--out-dir", required=True, help="适配后的目录（pack_videos.py 的 --run-dir）")
    parser.add_argument("--fps", type=int, default=8,
                        help="统一指定的输出视频编码帧率参数（非源推理配置校验字段）")
    return parser.parse_args()


def load_run(spec, fps):
    name, sep, path = spec.partition(":")
    if not sep or not name or not path:
        raise ValueError(f"--run 需要 NAME:NPZ 形式，收到 {spec!r}")
    if Path(name).name != name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"--run 名称必须为单个安全文件名片段，收到 {name!r}")
    with np.load(path) as data:
        frames = np.array(data["frames"])
        prompt = str(data["prompt"])
        seed = int(np.asarray(data["seed"]).reshape(-1)[0])
        steps = int(np.asarray(data["steps"]).reshape(-1)[0])
        mode = str(np.asarray(data["mode"]).reshape(-1)[0])
    if frames.ndim != 5 or frames.shape[-1] != 3:
        raise ValueError(f"{path} 的 frames 形状异常：{frames.shape}")
    if not np.isfinite(frames).all():
        raise ValueError(f"{path} 的 frames 含非有限值")
    if frames.min() < 0.0 or frames.max() > 1.0:
        raise ValueError(f"{path} 的 frames 取值越界：[{frames.min()}, {frames.max()}]")
    if frames.shape[0] != 1:
        raise ValueError(f"{path} 的 batch 不为 1：{frames.shape}")
    # VBench 只看像素，且要求 uint8；四舍五入到 8bit 是本适配唯一的信息损失
    pixels = np.rint(frames[0] * 255.0).astype(np.uint8)
    record = {
        "name": name,
        "npz": f"{name}_frames.npz",
        "prompt": prompt,
        "seed": seed,
        "steps": steps,
        "mode": mode,
        # fps 为外部统一指定的输出视频编码参数，不用于证明源推理配置一致
        "fps": fps,
        "frames": int(pixels.shape[0]),
        "resolution": [int(pixels.shape[2]), int(pixels.shape[1])],
        "source_npz": str(Path(path).resolve()),
        # pack_videos.py 的 manifest 会带这两个字段；真实时序数据由示例自己的
        # JSON 报告给出（本适配脚本不重复测量），这里不填。
        "latency_ms": None,
        "peak_allocated_mb": None,
    }
    return record, pixels


def adapt_runs(run_specs, out_dir, fps):
    if fps <= 0:
        raise ValueError(f"--fps 必须为正整数，收到 {fps}")
    out_dir = Path(out_dir)

    loaded = []
    seen_names = set()
    seen_targets = set()
    for spec in run_specs:
        record, pixels = load_run(spec, fps)
        target_path = (out_dir / record["npz"]).resolve()
        if record["name"] in seen_names or target_path in seen_targets:
            raise ValueError(f"重复的运行名称或目标文件：{record['name']!r} -> {record['npz']}")
        seen_names.add(record["name"])
        seen_targets.add(target_path)
        loaded.append((record, pixels, out_dir / record["npz"]))

    # 同一个 prompt/seed/steps/帧数/分辨率（H, W）才能支撑"同条件对比"；
    # fps 为统一指定的输出编码参数，不纳入源配置一致性判断。
    # 所有输入及跨运行校验均在写入任何目标文件之前完成。
    keys = {
        (r["prompt"], r["seed"], r["steps"], r["frames"], (r["resolution"][1], r["resolution"][0]))
        for r, _, _ in loaded
    }
    if len(keys) != 1:
        raise SystemExit(f"各模式的条件不一致，不能作为同条件对比：{sorted(keys)}")

    manifest_path = out_dir / "results.jsonl"
    existing_outputs = [p for p in [manifest_path, *(t for _, _, t in loaded)] if p.exists()]
    if existing_outputs:
        raise FileExistsError(
            f"输出目录已存在评测文件，请使用独立目录以避免覆盖：{existing_outputs[0]}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for record, pixels, target_path in loaded:
        np.savez_compressed(target_path, frames=pixels)
        records.append(record)
        print(
            f"[adapt] {record['name']}: {pixels.shape[0]}f "
            f"{record['resolution'][0]}x{record['resolution'][1]} "
            f"prompt={record['prompt']!r} seed={record['seed']} steps={record['steps']}",
            flush=True,
        )

    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[done] {len(records)} 个模式 -> {manifest_path}", flush=True)
    return records


def main():
    args = parse_args()
    adapt_runs(args.run, args.out_dir, args.fps)


if __name__ == "__main__":
    main()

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
"""Issue #282: 把 `gen_wan22_videos.py` 落下的 `.npz` 原始帧打包成 VBench 能读的 mp4。

单独一步的原因：生成跑在 `.venv311`（有 torch_npu，没有 OpenCV/ffmpeg），
VBench 跑在 `.local/vbench-env`（有 OpenCV）。原始帧留 `.npz` 让两边解耦，
也便于复核像素值。

顺带产出 `prompts.json`：VBench `custom_input` 模式下 `--prompt_file` 需要的
`{"<文件名>": "<prompt>"}` 映射。

打包后会**回读校验**帧数是否与源一致，不一致就报错。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="gen_wan22_videos.py 的 --out-dir")
    parser.add_argument("--videos-dir", required=True, help="mp4 输出目录")
    parser.add_argument("--fps", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    videos_dir = Path(args.videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    prompt_map = {}
    summary = []

    for record in records:
        npz_path = run_dir / record["npz"]
        with np.load(npz_path) as data:
            frames = data["frames"]
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise RuntimeError(f"{npz_path} 形状/类型异常：{frames.shape} {frames.dtype}")

        fps = int(record.get("fps", args.fps))
        height, width = int(frames.shape[1]), int(frames.shape[2])
        out_path = videos_dir / f"{record['name']}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV 打不开 mp4v 编码器，无法写 {out_path}")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

        # 回读校验：确认编码没有丢帧、尺寸没被改写
        reader = cv2.VideoCapture(str(out_path))
        read_back = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        rb_w = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        rb_h = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reader.release()
        if read_back != frames.shape[0] or (rb_w, rb_h) != (width, height):
            raise RuntimeError(
                f"{out_path} 回读不一致：写了 {frames.shape[0]} 帧 {width}x{height}，"
                f"读回 {read_back} 帧 {rb_w}x{rb_h}"
            )

        prompt_map[out_path.name] = record["prompt"]
        summary.append({
            "name": record["name"],
            "mp4": out_path.name,
            "mp4_bytes": out_path.stat().st_size,
            "frames": int(frames.shape[0]),
            "resolution": [width, height],
            "fps": fps,
            "duration_s": round(frames.shape[0] / fps, 3),
            "latency_ms": record["latency_ms"],
            "peak_allocated_mb": record["peak_allocated_mb"],
            "seed": record["seed"],
            "prompt": record["prompt"],
        })
        print(f"[pack] {out_path.name}  {frames.shape[0]}f {width}x{height} @{fps}fps "
              f"{out_path.stat().st_size / 1e6:.2f}MB  (回读 {read_back} 帧 OK)", flush=True)

    (videos_dir / "prompts.json").write_text(
        json.dumps(prompt_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (videos_dir / "videos_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] {len(summary)} 个 mp4 -> {videos_dir}", flush=True)


if __name__ == "__main__":
    main()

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
"""Issue #282: 跑 VBench 0.1.5 的 `custom_input` 评测。

**为什么不直接用官方 CLI**：`vbench/cli/vbench.py evaluate` 会去调
`vbench/launch/evaluate.py`，而后者第 118 行把设备写死成 `torch.device("cuda")`。
本机没有 CUDA（NPU 不被 torch.cuda 识别），走官方 CLI 必然在第一步就抛
`Torch not compiled with CUDA enabled`。所以这里绕开 `launch/`，直接调用库的
公开入口 `vbench.VBench(...).evaluate(...)`，把 device 传成 `cpu`。

各维度实现里只用 `.to(device)`，没有 `cuda()` 硬编码，所以 CPU 跑得通
（唯一的例外是 `motion_smoothness.py:94` 的 `if self.device == 'cuda'` 显存检查，
device 为 cpu 时本来就会跳过）。

评测输入是 `pack_videos.py` 产出的 mp4。VBench 读 mp4 走 `decord`，而 aarch64
没有 decord wheel，因此需要 `PYTHONPATH` 指向本仓库的
`research/evals/issue-282-wan22-vbench/compat`
（那里有一个基于 OpenCV 的 decord 兼容层）。运行方式见 `run_vbench_eval.sh`。
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos-path", required=True, help="含 mp4 的目录")
    parser.add_argument("--output-path", required=True, help="VBench 结果输出目录")
    parser.add_argument("--prompt-file", default=None,
                        help='JSON: {"<文件名>.mp4": "<prompt>", ...}；不给则用文件名当 prompt')
    parser.add_argument("--dimension", nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imaging-quality-preprocessing-mode", default="longer")
    parser.add_argument("--full-json-dir", default=None,
                        help="VBench_full_info.json；custom_input 模式下不读，留空即可")
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    from vbench import VBench

    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    prompt_list = {}
    if args.prompt_file:
        prompt_list = json.loads(Path(args.prompt_file).read_text(encoding="utf-8"))

    full_info_dir = args.full_json_dir or str(
        Path(torch.__file__).resolve().parent.parent / "vbench" / "VBench_full_info.json"
    )

    name = f"wan22_{datetime.now().strftime('%Y-%m-%d-%H%M%S')}"
    print(f"[vbench] device={args.device} dimensions={args.dimension}", flush=True)
    print(f"[vbench] videos={args.videos_path}", flush=True)
    print(f"[vbench] output={output_path} name={name}", flush=True)

    bench = VBench(torch.device(args.device), full_info_dir, str(output_path))
    started = time.perf_counter()
    bench.evaluate(
        videos_path=args.videos_path,
        name=name,
        prompt_list=prompt_list,
        dimension_list=args.dimension,
        local=True,               # True = 只读 VBENCH_CACHE_DIR 里的离线权重，不去线上下载
        read_frame=False,
        mode="custom_input",
        imaging_quality_preprocessing_mode=args.imaging_quality_preprocessing_mode,
    )
    elapsed = time.perf_counter() - started
    results_path = output_path / f"{name}_eval_results.json"
    print(f"[vbench] 用时 {elapsed:.1f}s -> {results_path}", flush=True)
    if not results_path.is_file():
        raise FileNotFoundError(f"VBench 未产出预期结果文件: {results_path}")
    results_data = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results_data, dict):
        raise ValueError(f"VBench 结果 JSON 结构异常（需为对象）: {results_path}")
    missing_dims = [dim for dim in args.dimension if dim not in results_data]
    if missing_dims:
        raise ValueError(f"VBench 结果缺少预期维度 {missing_dims}: {results_path}")

    summary = {
        "name": name,
        "device": args.device,
        "dimensions": args.dimension,
        "videos_path": str(Path(args.videos_path).resolve()),
        "results_file": str(results_path.resolve()),
        "elapsed_s": round(elapsed, 1),
        "results": results_data,
    }
    (output_path / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: (v[0] if isinstance(v, list) and v else v)
                      for k, v in results_data.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

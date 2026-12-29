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
"""Issue #130: HunyuanImage 3.0 真实权重层 probe（RoPE 融合命中与数值一致性）。

`research/optimization/issue-130-hunyuanimage30-fusion/issue-130-hunyuanimage30-fusion.md`
里的真实层结论由本脚本产出，提交它是为了让那些数字可以被复现，而不是只留一段结论。

做法：用社区 checkpoint（本地 `models/HunyuanImage-3.0`）第 0 层的真实 bf16 权重，
喂给 dummy 构建器造出的同一个 block 模块，在 eager 与 `MindieSDBackend` 编译两条
路径上跑同一次前向，比较：

* pattern 替换次数与命中的 `mindiesd`/`npu_*` 目标（证明 `enable_hunyuan_rope`
  在真实图上真的命中，而不是只在单算子 pattern 单测里）；
* eager / compiled 的最大绝对误差、RMSE、余弦相似度；
* 重复编译前向是否逐位一致；
* 峰值 NPU 显存。

这是**单层**的真实图/数值证据。完整 32 层的成图质量与端到端性能不在这里声称：
transformer 权重 168.5 GB，而本机 CPU cgroup 上限 32 GiB、单卡 910B4 HBM 32 GB，
单层就要 9.77 GiB，整栈放不下。

单次调用的耗时和共享卡上的运行间波动同量级, 所以计时统一走 `--warmups`/`--samples`:
预热若干次后连采若干次, 只报中位数; `eager_seconds` / `compiled_first_seconds` 仍然是
首调耗时, 不当性能数字用。

`--disable` 关掉指定的融合开关(其余保持默认)再编译一次, 用来把收益归因到本 issue:
本 issue 的开关是 `enable_hunyuan_rope`(后缀即 `hunyuan_rope`)。pattern 注册在进程内
只发生一次, 所以必须在第一次编译之前改。

用法（注意：复现 `enable_hunyuan_rope` 融合命中及 `--disable hunyuan_rope` 对照
需先合入原 PR `!618` / commit `43db9a3b45` 的核心模式注册改动）：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python research/optimization/issue-130-hunyuanimage30-fusion/hunyuan_image3_real_layer_probe.py \
        --layer 0 --json .local/issue130-probe-l0.json

`--layer` 选择要探的真实层（权重按 `model.layers.<i>.` 前缀从 checkpoint 里取），
`--num-layers` 决定 dummy 构建器造几层（层数越多构建越慢、显存越高，默认只造被探的
那一层的下一层，与构建器默认一致）。
"""
from __future__ import annotations

import argparse
import statistics
import contextlib
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.cuda as cuda
import torch_npu
from safetensors import safe_open

# 本文件在 <repo>/research/optimization/issue-130-hunyuanimage30-fusion/ 下，
# parents[3] 为仓库根，确保 examples/dummy_run 下的 `model` 包可正常导入。
REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(os.environ.get(
    "HUNYUAN_IMAGE3_DIR", "/workspace/user_data/MindIE-SD/models/HunyuanImage-3.0"
))
SEQ_LEN = 16
HIDDEN = 4096


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layer", type=int, default=0, help="要探的真实层号")
    parser.add_argument("--num-layers", type=int, default=1,
                        help="dummy 构建器造几层（至少要 > --layer）")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--seed", type=int, default=130)
    parser.add_argument("--warmups", type=int, default=1,
                        help="计时前的预热次数")
    parser.add_argument("--samples", type=int, default=3,
                        help="稳态计时采样次数, 报告其中位数")
    parser.add_argument("--disable", default="",
                        help="逗号分隔的融合开关后缀(见 compiliation_config.py), 用于对照实验")
    parser.add_argument("--json", help="把结果写到这个路径")
    args = parser.parse_args()
    if args.layer < 0:
        parser.error("--layer must be a non-negative integer (>= 0)")
    if args.num_layers <= args.layer:
        parser.error(f"--num-layers ({args.num_layers}) must be greater than --layer ({args.layer})")
    if args.samples <= 0:
        parser.error("--samples must be a positive integer (> 0)")
    if args.warmups < 0:
        parser.error("--warmups must be a non-negative integer (>= 0)")
    args.disable = [item for item in args.disable.split(",") if item]
    return args


def timed_median(fn, warmups, samples):
    """稳态计时：预热 warmups 次, 再采 samples 次, 返回 (中位数, 全部样本秒数)。

    单次调用的耗时和运行间波动同量级(共享卡), 不采样就没有可比的数字。
    """
    for _ in range(warmups):
        fn()
    torch.npu.synchronize()
    seconds = []
    for _ in range(samples):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        seconds.append(time.perf_counter() - t0)
    return statistics.median(seconds), seconds


def patch_cuda_calls():
    """Hunyuan 的远程代码按 cuda 取设备/NVTX range，这里映射到 NPU。"""

    @torch._dynamo.allow_in_graph
    def npu_set_device(device):
        torch.npu.set_device(device if isinstance(device, int) else device.index)

    cuda.set_device = npu_set_device
    cuda.current_device = torch.npu.current_device
    cuda.nvtx.range = lambda *args, **kwargs: contextlib.nullcontext()


def load_real_layer(layer, model_dir, layer_index):
    """按 `model.layers.<i>.` 前缀装载真实权重，并双向核对索引键与目标层必需参数。"""
    prefix = f"model.layers.{layer_index}."
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    expected = {key for key in weight_map if key.startswith(prefix)}
    if not expected:
        raise RuntimeError(f"checkpoint 里没有 {prefix} 前缀的权重")

    param_map = dict(layer.named_parameters(remove_duplicate=False))
    tensors = dict(param_map)
    tensors.update(dict(layer.named_buffers(remove_duplicate=False)))
    loaded = set()

    with torch.no_grad():
        for shard in sorted({weight_map[key] for key in expected}):
            with safe_open(model_dir / shard, framework="pt", device="cpu") as source:
                for key in source.keys():
                    if key not in expected:
                        continue
                    local_key = key.removeprefix(prefix)
                    if local_key not in tensors:
                        raise KeyError(f"Checkpoint key has no layer target: {key}")
                    value = source.get_tensor(key)
                    target = tensors[local_key]
                    if tuple(value.shape) != tuple(target.shape):
                        raise ValueError(
                            f"Shape mismatch for {key}: {tuple(value.shape)} != {tuple(target.shape)}"
                        )
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                    loaded.add(key)
                    del value

    if loaded != expected:
        raise RuntimeError(f"Layer load incomplete: missing={sorted(expected - loaded)}")

    # 校验目标层中所有必需参数均已从 checkpoint 加载；显式豁免非参数缓冲区
    # （如位置编码/掩码缓存）以及与已加载参数共享同一底层存储的 tied 参数别名。
    loaded_local = {key.removeprefix(prefix) for key in loaded}
    loaded_param_ptrs = {
        param_map[name].data_ptr() for name in loaded_local if name in param_map
    }
    missing_required_params = sorted(
        name
        for name, param in layer.named_parameters()
        if name not in loaded_local and param.data_ptr() not in loaded_param_ptrs
    )
    if missing_required_params:
        raise RuntimeError(
            "Target layer has required parameters missing from checkpoint index: "
            f"{missing_required_params}"
        )

    elements = sum(tensors[key.removeprefix(prefix)].numel() for key in loaded)
    return len(loaded), elements


def make_inputs():
    hidden_states = torch.randn(1, SEQ_LEN, HIDDEN, device="npu", dtype=torch.bfloat16)
    angles = torch.randn(1, SEQ_LEN, 64, device="npu", dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    return hidden_states, {"custom_pos_emb": (angles.cos(), angles.sin()), "mode": "gen_image"}


def call(module, hidden_states, kwargs):
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(
        [torch.nn.attention.SDPBackend.MATH]
    ):
        return module(hidden_states, **kwargs)[0]


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)

    # 让 examples/dummy_run 与 mindiesd 都从本仓库里取，避免依赖某个临时目录
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "examples" / "dummy_run"))

    from mindiesd.compilation import MindieSDBackend
    from mindiesd.compilation.compiliation_config import CompilationConfig
    from mindiesd.compilation.passes.register_pattern_to_pass import patterns

    # 尽早校验融合开关：避免构建并加载单层权重后才因未注册开关失败。
    fusion = CompilationConfig.fusion_patterns
    for suffix in args.disable:
        key = f"enable_{suffix}"
        if not hasattr(fusion, key):
            raise SystemExit(
                f"未知的融合开关: {key}（当前未打补丁的 experimental 分支尚未注册该开关；"
                "复现 Issue #130 对照实验需先合入原 PR !618 / commit 43db9a3b45 的核心注册改动）"
            )
    for suffix in args.disable:
        key = f"enable_{suffix}"
        setattr(fusion, key, False)
        print(f"[{time.strftime('%H:%M:%S')}] 已关闭 {key}", flush=True)

    patch_cuda_calls()
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    torch._dynamo.config.capture_scalar_outputs = True

    from model.hunyuan_image3_model import build_hunyuan_image3_model

    build_start = time.perf_counter()
    model = build_hunyuan_image3_model(str(model_dir), num_layers=args.num_layers,
                                       device="npu:0")
    layer = model.model.layers[args.layer].eval()
    del model
    gc.collect()
    torch.npu.empty_cache()

    loaded_count, loaded_elements = load_real_layer(layer, model_dir, args.layer)
    torch.npu.synchronize()
    build_and_load_seconds = time.perf_counter() - build_start

    hidden_states, kwargs = make_inputs()
    torch.npu.synchronize()
    eager_start = time.perf_counter()
    eager = call(layer, hidden_states, kwargs)
    torch.npu.synchronize()
    eager_seconds = time.perf_counter() - eager_start
    eager_median, eager_samples = timed_median(
        lambda: call(layer, hidden_states, kwargs), args.warmups, args.samples
    )
    print("EAGER_RESULT", json.dumps(
        {
            "layer": args.layer,
            "loaded_tensors": loaded_count,
            "loaded_elements": loaded_elements,
            "seconds": eager_seconds,
            "median_seconds": eager_median,
            "samples_seconds": eager_samples,
            "shape": list(eager.shape),
            "dtype": str(eager.dtype),
            "finite": bool(torch.isfinite(eager).all()),
        }, sort_keys=True), flush=True)

    class CaptureBackend(MindieSDBackend):
        targets = []

        @classmethod
        def apply_pattern_match_passes(cls, graph, inputs):
            super().apply_pattern_match_passes(graph, inputs)
            cls.targets.extend(str(node.target) for node in graph.graph.nodes)

    pattern_counts = []
    original_apply = patterns.pattern_pass.apply

    def counted_apply(graph):
        count = original_apply(graph)
        pattern_counts.append(count)
        return count

    patterns.pattern_pass.apply = counted_apply
    try:
        compiled = torch.compile(layer, backend=CaptureBackend(), fullgraph=False)
        torch.npu.synchronize()
        compile_start = time.perf_counter()
        actual = call(compiled, hidden_states, kwargs)
        torch.npu.synchronize()
        first_seconds = time.perf_counter() - compile_start
        compiled_median, compiled_samples = timed_median(
            lambda: call(compiled, hidden_states, kwargs), args.warmups, args.samples
        )
        torch.npu.synchronize()
        repeat_start = time.perf_counter()
        repeat = call(compiled, hidden_states, kwargs)
        torch.npu.synchronize()
        repeat_seconds = time.perf_counter() - repeat_start
    finally:
        patterns.pattern_pass.apply = original_apply

    difference = actual.float() - eager.float()
    result = {
        "layer": args.layer,
        "build_and_load_seconds": build_and_load_seconds,
        "loaded_tensors": loaded_count,
        "loaded_elements": loaded_elements,
        "eager_seconds": eager_seconds,
        "eager_median_seconds": eager_median,
        "eager_samples_seconds": eager_samples,
        "compiled_first_seconds": first_seconds,
        "compiled_median_seconds": compiled_median,
        "compiled_samples_seconds": compiled_samples,
        "compiled_repeat_seconds": repeat_seconds,
        "warmups": args.warmups,
        "samples": args.samples,
        "disabled_switches": args.disable,
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "finite": bool(torch.isfinite(actual).all()),
        "max_abs_error": difference.abs().max().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "cosine": torch.cosine_similarity(
            actual.float().flatten(), eager.float().flatten(), dim=0
        ).item(),
        "repeat_max_abs_error": (repeat.float() - actual.float()).abs().max().item(),
        "pattern_apply_counts": pattern_counts,
        "pattern_replacements": sum(pattern_counts),
        "mindiesd_targets": dict(
            Counter(target for target in CaptureBackend.targets
                    if "mindiesd" in target or "rotary_mul" in target)
        ),
        "peak_npu_gib": torch.npu.max_memory_allocated() / 1024**3,
    }
    print("RESULT " + json.dumps(result, sort_keys=True, ensure_ascii=False), flush=True)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                             encoding="utf-8")


if __name__ == "__main__":
    main()

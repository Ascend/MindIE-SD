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
"""Issue #127: HunyuanVideo 1.5 真实权重截层 forward（融合 pattern 命中与数值一致性）。

`research/optimization/issue-127-hunyuanvideo15-fusion/issue-127-hunyuanvideo15-fusion.md`
里"模型级还没跑过"的结论由本脚本收口：用真实的 480p_t2v 权重构造一个截断到前 N 个 double-stream block 的
`HunyuanVideo_1_5_DiffusionTransformer`，在 eager 与 `MindieSDBackend` 编译两条路径上
跑**同一个真实 forward**，比较融合命中数与数值一致性。

两处适配（都属于外部 hyvideo 代码在本机环境下的必要差异，不是模型改动）：

* `hyvideo/commons/parallel_states.py` 的 `build_mesh` 硬编码 `"cuda"`，NPU 上必须换成
  `"npu"`，否则在 `torch._C._cuda_setDevice` 上直接失败；本脚本在导入后 monkeypatch，
  不改动第三方代码。
* `MMDoubleStreamBlock.__init__` 无条件 `int(os.getenv("ENABLE_ASYNC_COMMUNICATION"))`，
  未设该变量时抛 `TypeError`；本脚本默认设为 `0`（单卡没有异步通信可开）。

这是"真实权重 + 截层"的契约/数值证据。**不是**完整 pipeline 的成图质量或端到端性能
证据——完整 54 层 transformer 是 33.3 GiB bf16，加上 text_encoder/vision_encoder 远超
本机 32 GiB cgroup 与单卡 32 GB HBM，且本地快照不含 pipeline 组件。

替换目标直方图只能说明"图里有哪些融合算子", 说明不了是哪个 pattern 命中的(
`npu_rms_norm`/`npu_rotary_mul` 各有 4 个 pattern 会产出)。`--disable` 用来做对照实验:
关掉指定融合开关后重跑, 对比直方图差异, 即可把命中归因到具体 pattern。

单次调用的耗时和共享卡上的运行间波动同量级, 所以计时统一走 `--warmups`/`--samples`:
预热若干次后连采若干次, 只报中位数; `eager_seconds` / `compiled_first_seconds` 仍然是
首调耗时(编译路径的首调包含编译), 不当性能数字用。

用法（注意：`--disable hunyuanvideo_qk_rope,hunyuanvideo_rmsnorm` 需先合入原
PR `!617` / commit `dc125a3702` 的核心模式注册改动，未打补丁的 `experimental`
分支上不存在这两个融合开关）：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    mkdir -p .local
    python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
        --blocks 1 --json .local/issue127-block1.json
    python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
        --blocks 1 --disable hunyuanvideo_qk_rope,hunyuanvideo_rmsnorm \
        --json .local/issue127-block1-no127patterns.json

    # 稳态 A/B(多 block, 每点 3 次取中位数)
    python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
        --blocks 8 --samples 3 --json .local/issue127-block8.json
    python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
        --blocks 8 --samples 3 --disable hunyuanvideo_qk_rope,hunyuanvideo_rmsnorm \
        --json .local/issue127-block8-no127patterns.json
"""
from __future__ import annotations

import argparse
import statistics
import gc
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

CODE_ROOT = os.environ.get(
    "HYVIDEO_CODE_ROOT", "/workspace/user_data/MindIE-SD/code/HunyuanVideo-1.5"
)
MODEL_ROOT = os.environ.get(
    "HYVIDEO_MODEL_ROOT", "/workspace/user_data/MindIE-SD/models/HunyuanVideo-1.5"
)
VARIANT = "480p_t2v_distilled"
CONFIG_VARIANT = "480p_t2v"

os.environ.setdefault("ENABLE_ASYNC_COMMUNICATION", "0")
sys.path.insert(0, CODE_ROOT)

import torch  # noqa: E402
import torch_npu  # noqa: E402
from safetensors import safe_open  # noqa: E402


def patch_parallel_state():
    """hyvideo 的 build_mesh 只认 cuda，NPU 上必须换成 npu。"""
    from hyvideo.commons import parallel_states

    original = parallel_states.ParallelDims.build_mesh

    def build_mesh(self, device_type):
        return original(self, "npu")

    parallel_states.ParallelDims.build_mesh = build_mesh


def load_real_weights(model, path):
    """按名字加载截断模型所需权重，允许 checkpoint 中多出已截断层键，但禁止必需参数缺失。"""
    wanted = dict(model.state_dict())
    required_params = {k for k, _ in model.named_parameters()}
    buffer_keys = {k for k, _ in model.named_buffers()}
    loaded = 0
    missing = []
    shape_mismatches = []
    elements = 0
    with safe_open(path, framework="pt") as handle:
        checkpoint_keys = set(handle.keys())
        for name, tensor in wanted.items():
            if name not in checkpoint_keys:
                missing.append(name)
                continue
            value = handle.get_tensor(name)
            if tuple(value.shape) != tuple(tensor.shape):
                shape_mismatches.append(
                    f"{name}: checkpoint {tuple(value.shape)} != model {tuple(tensor.shape)}"
                )
                continue
            tensor.copy_(value.to(tensor.dtype))
            loaded += 1
            elements += tensor.numel()
        unmatched = len(checkpoint_keys - set(wanted))

    missing_required_params = sorted(k for k in missing if k in required_params)
    exempted_missing_buffers = sorted(k for k in missing if k in buffer_keys and k not in required_params)
    missing_other = sorted(set(missing) - set(missing_required_params) - set(exempted_missing_buffers))
    return {
        "loaded_tensors": loaded,
        "loaded_elements": elements,
        "missing": sorted(missing),
        "missing_required_params": missing_required_params,
        "exempted_missing_buffers": exempted_missing_buffers,
        "missing_other": missing_other,
        "shape_mismatches": shape_mismatches,
        "checkpoint_keys_not_in_truncated_model": unmatched,
    }


def make_inputs(model, batch=1, frames=1, height=16, width=16, text_len=16, byt5_len=256):
    in_channels = int(model.img_in.proj.weight.shape[1])
    hidden = int(model.txt_in.input_embedder.weight.shape[1])
    byt5_hidden = int(model.byt5_in.fc1.weight.shape[1])
    generator = torch.Generator(device="cpu").manual_seed(127)
    latents = torch.randn(
        batch, in_channels, frames, height, width, generator=generator, dtype=torch.float32
    )
    text_states = torch.randn(
        batch, text_len, hidden, generator=generator, dtype=torch.float32
    )
    byt5_states = torch.randn(
        batch, byt5_len, byt5_hidden, generator=generator, dtype=torch.float32
    )
    mask = torch.ones(batch, text_len, dtype=torch.float32)
    byt5_mask = torch.ones(batch, byt5_len, dtype=torch.float32)
    timestep = torch.tensor([500], dtype=torch.int64)
    return {
        "hidden_states": latents.to("npu", torch.bfloat16),
        "timestep": timestep.to("npu"),
        "text_states": text_states.to("npu", torch.bfloat16),
        "text_states_2": None,
        "encoder_attention_mask": mask.to("npu", torch.bfloat16),
        "extra_kwargs": {
            "byt5_text_states": byt5_states.to("npu", torch.bfloat16),
            "byt5_text_mask": byt5_mask.to("npu", torch.bfloat16),
        },
    }, {
        "latents": list(latents.shape),
        "text_states": list(text_states.shape),
        "byt5_text_states": list(byt5_states.shape),
        "in_channels": in_channels,
        "text_hidden": hidden,
        "byt5_hidden": byt5_hidden,
    }


def run(model, inputs):
    with torch.no_grad():
        out = model(
            inputs["hidden_states"],
            inputs["timestep"],
            inputs["text_states"],
            inputs["text_states_2"],
            inputs["encoder_attention_mask"],
            return_dict=False,
            extra_kwargs=inputs["extra_kwargs"],
        )
    return out[0]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=1,
                        help="截断到的 double-stream block 数（每块约 0.6 GiB bf16）")
    parser.add_argument("--json", help="把结果 JSON 写到该路径")
    parser.add_argument("--disable", default="",
                        help="逗号分隔的融合开关后缀(见 compiliation_config.py), 用于对照实验")
    parser.add_argument("--warmups", type=int, default=1,
                        help="计时前的预热次数")
    parser.add_argument("--samples", type=int, default=3,
                        help="稳态计时采样次数, 报告其中位数")
    args = parser.parse_args()
    if args.blocks <= 0:
        parser.error("--blocks must be a positive integer (> 0)")
    if args.samples <= 0:
        parser.error("--samples must be a positive integer (> 0)")
    if args.warmups < 0:
        parser.error("--warmups must be a non-negative integer (>= 0)")
    args.disable = [s for s in args.disable.split(",") if s]

    from mindiesd.compilation import MindieSDBackend
    from mindiesd.compilation.compiliation_config import CompilationConfig
    from mindiesd.compilation.passes.register_pattern_to_pass import patterns

    # 尽早校验融合开关：避免加载权重和跑完 eager 后才因未注册开关退出。
    fusion = CompilationConfig.fusion_patterns
    for suffix in args.disable:
        key = f"enable_{suffix}"
        if not hasattr(fusion, key):
            raise SystemExit(
                f"未知的融合开关: {key}（当前未打补丁的 experimental 分支尚未在 "
                "CompilationConfig.fusion_patterns 中注册该开关；复现 Issue #127 "
                "对照实验需先合入原 PR !617 / commit dc125a3702 的核心注册改动）"
            )
    for suffix in args.disable:
        key = f"enable_{suffix}"
        setattr(fusion, key, False)
        print(f"[{time.strftime('%H:%M:%S')}] 已关闭 {key}", flush=True)

    patch_parallel_state()
    if torch.npu.is_available():
        torch.npu.set_device(0)

    from hyvideo.models.transformers.hunyuanvideo_1_5_transformer import (
        HunyuanVideo_1_5_DiffusionTransformer,
    )

    config_path = Path(MODEL_ROOT) / "transformer" / CONFIG_VARIANT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("_class_name", None)
    config.pop("_diffusers_version", None)
    config["mm_double_blocks_depth"] = args.blocks
    config["mm_single_blocks_depth"] = 0

    t0 = time.perf_counter()
    model = HunyuanVideo_1_5_DiffusionTransformer(**config)
    build_seconds = time.perf_counter() - t0
    print(f"[{time.strftime('%H:%M:%S')}] 模型构建完成 {build_seconds:.1f}s", flush=True)

    weight_path = Path(MODEL_ROOT) / "transformer" / VARIANT / "diffusion_pytorch_model.safetensors"
    info = load_real_weights(model, weight_path)
    print("LOAD " + json.dumps(
        {k: v for k, v in info.items() if k != "missing"}, sort_keys=True), flush=True)
    if (
        info["missing_required_params"]
        or info["shape_mismatches"]
        or info["missing_other"]
    ):
        raise RuntimeError(
            "截断模型必需权重加载不完整，终止对照实验: "
            f"missing_required_params={info['missing_required_params']}, "
            f"shape_mismatches={info['shape_mismatches']}, "
            f"missing_other={info['missing_other']}"
        )

    model = model.to("npu", torch.bfloat16).eval()
    torch.npu.synchronize()

    inputs, shapes = make_inputs(model)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    eager = run(model, inputs)
    torch.npu.synchronize()
    eager_seconds = time.perf_counter() - t0
    eager_median, eager_samples = timed_median(
        lambda: run(model, inputs), args.warmups, args.samples
    )
    print("EAGER " + json.dumps({
        "seconds": eager_seconds,
        "median_seconds": eager_median,
        "samples_seconds": eager_samples,
        "shape": list(eager.shape),
        "dtype": str(eager.dtype),
        "finite": bool(torch.isfinite(eager.float()).all()),
    }, sort_keys=True), flush=True)

    # 融合 pattern 是在编译图里替换节点的; 统计 residual_gate_add 走 triton 内核还是
    # 退化成 eager 逐元素实现, 用来判断本次修复的实际影响面。
    residual_gate_add_module = importlib.import_module("mindiesd.layers.residual_gate_add")
    op_calls = Counter()

    def count_op(label, attribute):
        original = getattr(residual_gate_add_module, attribute)

        def counted(*args, **kwargs):
            op_calls[label] += 1
            return original(*args, **kwargs)

        setattr(residual_gate_add_module, attribute, counted)

    count_op("triton", "_residual_gate_add_triton")
    count_op("fallback", "_residual_gate_add_fallback")

    class CaptureBackend(MindieSDBackend):
        targets = []

        @classmethod
        def apply_pattern_match_passes(cls, graph, inputs_):
            super().apply_pattern_match_passes(graph, inputs_)
            cls.targets.extend(str(node.target) for node in graph.graph.nodes)

    pattern_counts = []
    original_apply = patterns.pattern_pass.apply

    def counted_apply(graph):
        count = original_apply(graph)
        pattern_counts.append(count)
        return count

    patterns.pattern_pass.apply = counted_apply
    compiled_seconds = repeat_seconds = None
    try:
        compiled = torch.compile(model, backend=CaptureBackend(), fullgraph=False)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        actual = run(compiled, inputs)
        torch.npu.synchronize()
        compiled_seconds = time.perf_counter() - t0
        compiled_median, compiled_samples = timed_median(
            lambda: run(compiled, inputs), args.warmups, args.samples
        )
        torch.npu.synchronize()
        t_repeat = time.perf_counter()
        repeat = run(compiled, inputs)
        torch.npu.synchronize()
        repeat_seconds = time.perf_counter() - t_repeat
    finally:
        patterns.pattern_pass.apply = original_apply

    diff = actual.float() - eager.float()
    result = {
        "blocks": args.blocks,
        "variant": VARIANT,
        "config_variant": CONFIG_VARIANT,
        "build_seconds": build_seconds,
        "loaded_tensors": info["loaded_tensors"],
        "loaded_elements": info["loaded_elements"],
        "missing": info["missing"],
        "checkpoint_keys_not_in_truncated_model": info["checkpoint_keys_not_in_truncated_model"],
        "input_shapes": shapes,
        "eager_seconds": eager_seconds,
        "eager_median_seconds": eager_median,
        "eager_samples_seconds": eager_samples,
        "compiled_first_seconds": compiled_seconds,
        "compiled_median_seconds": compiled_median,
        "compiled_samples_seconds": compiled_samples,
        "compiled_repeat_seconds": repeat_seconds,
        "warmups": args.warmups,
        "samples": args.samples,
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "finite": bool(torch.isfinite(actual.float()).all()),
        "max_abs_error": diff.abs().max().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "cosine": torch.cosine_similarity(
            actual.float().flatten(), eager.float().flatten(), dim=0
        ).item(),
        "repeat_max_abs_error": (repeat.float() - actual.float()).abs().max().item(),
        "pattern_apply_counts": pattern_counts,
        "pattern_replacements": sum(pattern_counts),
        "disabled_patterns": args.disable,
        "residual_gate_op_calls": dict(op_calls),
        "mindiesd_targets": dict(
            Counter(t for t in CaptureBackend.targets
                    if "mindiesd" in t or "npu_rms_norm" in t or "rotary" in t)
        ),
        "peak_npu_gib": torch.npu.max_memory_allocated() / 1024**3,
    }
    print("RESULT " + json.dumps(result, sort_keys=True, ensure_ascii=False), flush=True)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    del compiled, model
    gc.collect()
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()

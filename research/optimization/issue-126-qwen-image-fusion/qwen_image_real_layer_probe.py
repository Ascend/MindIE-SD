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
"""Issue #126: Qwen-Image 真实权重最小层 probe（融合 pattern 命中与数值一致性）。

`research/optimization/issue-126-qwen-image-fusion/issue-126-qwen-image-fusion.md`
里的真实权重结论由本脚本产出，提交它是为了让那些数字可以被复现，而不是只留一段结论。

做法：用 Qwen-Image 的**真实 bfloat16 权重**构造一个截断到前 N 层的
`QwenImageTransformer2DModel`，把 checkpoint 里能对上的键全部加载进去，然后
在 eager 与 `MindieSDBackend` 编译两条路径上跑同一次前向，比较：

* pattern 替换次数与命中的 `mindiesd`/`npu_*` 目标（证明融合算子真的被使能，而
  不是在单算子单测里才有）；
* eager / compiled 的最大绝对误差、RMSE、余弦相似度（融合只应等价改写计算图）；
* 重复编译前向是否逐位一致（图的确定性）；
* 峰值 NPU 显存。

这是"真实权重 + 截断层"的契约/数值证据。**不是**完整 60 层 pipeline 的成图质量或
端到端性能证据——Qwen-Image 的 DiT 有 40.86 GB（204 亿 bf16 参数），本机 32 GiB
cgroup 与单卡 32 GB HBM 都放不下，全模型结论不在这里声称。

用法：

    umask 027
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python research/optimization/issue-126-qwen-image-fusion/qwen_image_real_layer_probe.py \
        --num-layers 1 --json .local/issue126-probe-k1.json

`--num-layers` 用来扩层数（每层约 0.68 GB bf16）：K=1 验证单层契约，K=8 用来确认
pattern 命中数随层数线性增长、且编译路径在多块图上仍然稳定。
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
from types import SimpleNamespace

import torch
import torch.cuda as cuda
import torch_npu
from safetensors import safe_open

# 本文件在 <repo>/research/optimization/issue-126-qwen-image-fusion/ 下，
# parents[3] 为仓库根，确保 examples/dummy_run 下的 `model` 包可正常导入。
REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(os.environ.get("QWEN_IMAGE_DIR",
                                "/workspace/user_data/MindIE-SD/models/Qwen-Image"))
SEQ_IMG = 256          # 对应 img_shapes 的 1*16*16
SEQ_TXT = 64
IMG_SHAPES = [[(1, 16, 16)]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-layers", type=int, default=1, help="截断到前 N 层")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--seed", type=int, default=126)
    parser.add_argument("--warmups", type=int, default=1,
                        help="计时前的预热次数")
    parser.add_argument("--samples", type=int, default=3,
                        help="稳态计时采样次数, 报告其中位数")
    parser.add_argument("--json", help="把结果写到这个路径")
    parser.add_argument(
        "--disable-qwen-fusions",
        action="store_true",
        help="对照组: 关掉本 issue 依赖的 enable_qwen_rope / enable_norm_out_adaln, "
             "其余 pattern 保持默认(rope 站点会退回通用残差门 pattern, 即修复前的行为)",
    )
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be a positive integer (> 0)")
    if args.warmups < 0:
        parser.error("--warmups must be a non-negative integer (>= 0)")
    if args.num_layers <= 0:
        parser.error("--num-layers must be a positive integer (> 0)")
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
    """diffusers 内部按 cuda 调用取设备/NVTX range，这里映射到 NPU。"""

    @torch._dynamo.allow_in_graph
    def npu_set_device(device):
        torch.npu.set_device(device if isinstance(device, int) else device.index)

    cuda.set_device = npu_set_device
    cuda.current_device = torch.npu.current_device
    cuda.nvtx.range = lambda *args, **kwargs: contextlib.nullcontext()


def build_transformer(model_dir, num_layers):
    from diffusers import QwenImageTransformer2DModel

    cfg = QwenImageTransformer2DModel.load_config(str(model_dir), subfolder="transformer")
    cfg["num_layers"] = num_layers
    model = QwenImageTransformer2DModel.from_config(cfg, torch_dtype=torch.bfloat16)
    model.to(torch.device("npu:0"))
    return model


def load_real_weights(model, model_dir):
    """把 checkpoint 中所有能对上的键加载进截断模型，并校验截断模型必需参数完整加载。"""
    index = json.loads(
        (model_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text(
            encoding="utf-8"
        )
    )
    weight_map = index["weight_map"]
    state = model.state_dict()
    required_params = {k for k, _ in model.named_parameters()}
    buffer_keys = {k for k, _ in model.named_buffers()}
    targets = {k: v for k, v in state.items() if k in weight_map}
    skipped = sorted(k for k in state if k not in weight_map)

    shards = sorted({weight_map[k] for k in targets})
    loaded = set()
    elements = 0
    with torch.no_grad():
        for shard in shards:
            with safe_open(model_dir / "transformer" / shard, framework="pt",
                           device="cpu") as source:
                for key in source.keys():
                    if key not in targets:
                        continue
                    value = source.get_tensor(key)
                    target = targets[key]
                    if tuple(value.shape) != tuple(target.shape):
                        raise ValueError(
                            f"形状不匹配 {key}: {tuple(value.shape)} != {tuple(target.shape)}"
                        )
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                    loaded.add(key)
                    elements += target.numel()
                    del value
    missing = sorted(set(targets) - loaded)
    # 仅允许非参数缓冲区（如动态构造的 pos/rope buffer）不在 checkpoint 索引中；
    # 截断模型中任何必需参数缺失或索引键未能从分片加载都必须报错终止。
    unmatched_required = sorted(k for k in skipped if k in required_params)
    exempted_buffers = sorted(k for k in skipped if k in buffer_keys and k not in required_params)
    unexpected_unmatched = sorted(set(skipped) - set(unmatched_required) - set(exempted_buffers))
    return {
        "loaded_tensors": len(loaded),
        "loaded_elements": elements,
        "expected_tensors": len(targets),
        "missing": missing,
        "unmatched_model_keys": skipped,
        "unmatched_required_params": unmatched_required,
        "exempted_buffer_keys": exempted_buffers,
        "unexpected_unmatched_keys": unexpected_unmatched,
    }


def make_inputs():
    return dict(
        hidden_states=torch.randn(1, SEQ_IMG, 64, device="npu", dtype=torch.bfloat16),
        encoder_hidden_states=torch.randn(1, SEQ_TXT, 3584, device="npu", dtype=torch.bfloat16),
        # 传 None: diffusers 会把 mask 变成 [B,1,1,320] 的广播型, NPU 融合注意力
        # (aclnnFlashAttentionScore) 只接受 [B,N,Sq,Skv] 等显式形状。单层数值 probe
        # 两侧输入一致, 不依赖 mask 语义。
        encoder_hidden_states_mask=None,
        timestep=torch.tensor([500.0], device="npu"),
        img_shapes=IMG_SHAPES,
        guidance=None,
        return_dict=False,
    )


def run(model, inputs):
    # NPU 融合注意力不接受 [1,1,1,S] 的广播型 atten_mask；沿用本仓库 probe 的 MATH
    # 后端做法，聚焦 AdaLayerNorm/RoPE 路径。
    with torch.no_grad(), torch.nn.attention.sdpa_kernel(
        [torch.nn.attention.SDPBackend.MATH]
    ):
        out = model(**inputs)
    torch.npu.synchronize()
    return out[0] if isinstance(out, (tuple, list)) else out


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    # 让 examples/dummy_run 与 mindiesd 都从本仓库里取，避免依赖某个临时目录
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "examples" / "dummy_run"))
    if args.disable_qwen_fusions:
        # pattern 注册在进程内只发生一次, 必须在第一次编译之前改
        from mindiesd.compilation.compiliation_config import CompilationConfig

        CompilationConfig.fusion_patterns.enable_qwen_rope = False
        CompilationConfig.fusion_patterns.enable_norm_out_adaln = False
        print("对照组: enable_qwen_rope / enable_norm_out_adaln 已关闭", flush=True)

    patch_cuda_calls()
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)

    t_build = time.time()
    model = build_transformer(model_dir, args.num_layers).eval()
    print(f"[{time.strftime('%H:%M:%S')}] 模型构建完成 {time.time() - t_build:.1f}s", flush=True)

    info = load_real_weights(model, model_dir)
    torch.npu.synchronize()
    print("LOAD", json.dumps(info, sort_keys=True, ensure_ascii=False), flush=True)
    if (
        info["missing"]
        or info["unmatched_required_params"]
        or info["unexpected_unmatched_keys"]
    ):
        raise RuntimeError(
            "截断模型必需权重加载不完整，拒绝在随机初始化参数上继续运行: "
            f"missing={info['missing']}, "
            f"unmatched_required_params={info['unmatched_required_params']}, "
            f"unexpected_unmatched_keys={info['unexpected_unmatched_keys']}"
        )

    # 对齐 issue126 的 bf16 计算精度处理（消除 fp32 island）。
    # apply_compute_precision 需要带 .transformer 属性的对象，因此包一层。
    from model.common import apply_compute_precision, replace_zero_dropout

    apply_compute_precision(SimpleNamespace(transformer=model), "bf16")
    replace_zero_dropout(model)

    # 注意：ROPE_PER_DEVICE 的修补已下沉到仓库的
    # model/common/precision.py::_rewrite_apply_rotary_emb_qwen，此处不再本地打补丁，
    # 以便验证仓库修复本身是否足够。
    print("已应用 apply_compute_precision(bf16) + replace_zero_dropout", flush=True)

    inputs = make_inputs()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    eager = run(model, inputs)
    torch.npu.synchronize()
    eager_s = time.perf_counter() - t0
    eager_median, eager_samples = timed_median(
        lambda: run(model, inputs), args.warmups, args.samples
    )
    print("EAGER", json.dumps(
        {
            "seconds": eager_s,
            "median_seconds": eager_median,
            "samples_seconds": eager_samples,
            "shape": list(eager.shape),
            "dtype": str(eager.dtype),
            "finite": bool(torch.isfinite(eager).all()),
        }, sort_keys=True), flush=True)

    from mindiesd.compilation import MindieSDBackend
    from mindiesd.compilation.passes.register_pattern_to_pass import patterns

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
    compiled_seconds = None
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
        "num_layers": args.num_layers,
        "qwen_fusions_enabled": not args.disable_qwen_fusions,
        "eager_median_seconds": eager_median,
        "eager_samples_seconds": eager_samples,
        "compiled_median_seconds": compiled_median,
        "compiled_samples_seconds": compiled_samples,
        "warmups": args.warmups,
        "samples": args.samples,
        "loaded_tensors": info["loaded_tensors"],
        "loaded_elements": info["loaded_elements"],
        "missing": info["missing"],
        "unmatched_model_keys": info["unmatched_model_keys"],
        "eager_seconds": eager_s,
        "compiled_first_seconds": compiled_seconds,
        "compiled_repeat_seconds": repeat_seconds,
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "finite": bool(torch.isfinite(actual).all()),
        "max_abs_error": diff.abs().max().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "cosine": torch.cosine_similarity(
            actual.float().flatten(), eager.float().flatten(), dim=0
        ).item(),
        "repeat_max_abs_error": (repeat.float() - actual.float()).abs().max().item(),
        "pattern_apply_counts": pattern_counts,
        "pattern_replacements": sum(pattern_counts),
        "mindiesd_targets": dict(
            Counter(t for t in CaptureBackend.targets if "mindiesd" in t or "rotary_mul" in t)
        ),
        "peak_npu_gib": torch.npu.max_memory_allocated() / 1024**3,
    }
    print("RESULT " + json.dumps(result, sort_keys=True, ensure_ascii=False), flush=True)
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    del compiled
    gc.collect()
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()

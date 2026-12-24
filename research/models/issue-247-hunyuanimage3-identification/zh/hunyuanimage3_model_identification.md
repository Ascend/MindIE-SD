# HunyuanImage-3.0 模型识别

对应 [Issue #247](https://gitcode.com/Ascend/MindIE-SD/issues/247)。
参考任务为 [Issue #130](https://gitcode.com/Ascend/MindIE-SD/issues/130)。

## 结论与范围

HunyuanImage-3.0 在同一主干中处理文本 token 和图像 token。
文本生成使用自回归路径。
图像生成使用多步潜在张量去噪，再由 VAE 解码。

本报告核对官方配置、推理入口、注意力、MoE 和仓库接入点。
缩小的官方解码层完成 CPU/NPU 对比和探索采集。
完整预训练图像生成与融合收益仍待验证。

官方源码快照为 `tencent/HunyuanImage-3.0`，
版本 `36f21fe74b65614451cc50ffd8a35a5f662dac70`。
官方说明给出 80B 总参数、每 token 激活约 13B 参数。
这些是模型发布方的规格，本轮未测完整模型。

## 输入如何变成图像

以 1024×1024 文生图为例。
下列尺寸来自配置与源码推导。

| 阶段 | 张量尺寸或内容 | 作用 |
| --- | --- | --- |
| Tokenizer | 文本、尺寸、时间步与图像占位 token | 构造联合序列及各段索引 |
| 图像潜在输入 | `[B,32,64,64]` | 空间压缩为 16 |
| 时间条件与 patch embedding | 图像段 `[B,4096,4096]` | patch 为 1×1，映射为主干隐藏维度 |
| 联合主干 | `[B,L,4096]` | 文本、元信息、图像段共同计算 |
| 图像输出头 | `[B,32,64,64]` | 输出调度器所需的预测 |
| 调度器 | 同形状潜在张量 | 根据预测重复更新 |
| VAE 解码输入 | `[B,32,1,64,64]` | 补充长度为 1 的时间轴 |
| 图像像素 | `[B,3,1,1024,1024]` | 后处理去掉时间轴 |

`B` 为批量大小。
`L` 包含文本、元信息和图像 token。
token 表示序列中的一个位置。
VAE 使用 32 个潜在通道。
图像 token 数为 `(H/16)*(W/16)`，此例为 4096。

`generate_image` 可先执行 think/recaption 文本生成。
当 `image_size="auto"` 时，入口还会生成宽高比 token。
随后入口切换到 `mode="gen_image"`。
固定尺寸直接提供尺寸条件。

首个去噪步在完整序列中填充时间步与图像占位 token。
后续去噪步只构造时间步与图像特征，并更新位置与 KV cache。
KV cache 保存已计算的 Key/Value。
优化需要保持首步、后续步骤和条件图像的缓存语义。

## 主要模块与关键尺寸

| 模块 | 官方配置或源码行为 |
| --- | --- |
| 主干 | 32 层，隐藏维度 4096 |
| 注意力 | 32 个 Q 头、8 个 KV 头，每头 128；属于分组查询注意力 |
| Q/K/V | Q 为 `[B,32,L,128]`；K/V 为 `[B,8,L,128]` |
| QKV 投影 | 合并输出宽度 `(32+2*8)*128=6144` |
| Q/K RMSNorm | RoPE 之后按每头 128 归一化；主干也有隐藏维度 RMSNorm |
| RoPE | 混合文本位置与二维图像位置，采用 `rotate_half` |
| MoE | 每层 64 个路由专家，每 token 选择 8 个，另有 1 个共享专家 |
| 路由 logits | 将 `[B,L,4096]` 展平后，得到 `[B*L,64]` |
| 专家 FFN | 中间宽度 3072，SwiGLU，合并投影宽度 6144 |
| VAE | 因果 3D 卷积，图像运行时使用时间长度 1 |
| 条件图像 | VAE 与 SigLIP2 ViT 两条编码路径；主干生成仍包含图像条件索引 |

RMSNorm 按均方根归一化。
RoPE 是旋转位置编码。
MoE 根据路由分数选择少量专家执行前馈计算。
共享专家对全部 token 执行，与 top-k 路由专家分开处理。

原始 eager MoE 先生成 `[N,E,C]` 的分发与合并掩码。
`N=B*L`，`E` 是专家数，`C` 是单个专家容量。
代码用 `bincount` 和 `max(...).item()` 求容量。
随后代码逐专家执行投影，再合并结果。
这些结构可能产生额外搬运、host 同步和多次算子下发。

## 已有任务如何复用

| 材料 | 状态 | 可复用内容与边界 |
| --- | --- | --- |
| [Issue #130](https://gitcode.com/Ascend/MindIE-SD/issues/130) | DONE / closed | 维护者说明按 !618 的分析结论闭环；它不是当前模型的端到端验收证据 |
| [PR !618](https://gitcode.com/Ascend/MindIE-SD/merge_requests/618) | closed，未合并 | `rotated_half` RoPE、融合注册顺序、真实 layer-0 探测方法 |
| [PR !278](https://gitcode.com/Ascend/MindIE-SD/merge_requests/278) | 已合并 | HunyuanImage-3.0 dummy 入口与构造器 |
| [PR !317](https://gitcode.com/Ascend/MindIE-SD/merge_requests/317) | 已合并 | dummy 配置下载与运行修复 |
| 当前目标分支 | 本报告基线 | 已有 `fused_moe`、归一化、RoPE、编译接口；没有 !618 所述的专用 `hunyuan_rope_pattern.py` |

历史 PR 的数值和测试结果属于其作者证据。
本报告不把这些数字作为当前源码的验证结果。
`--skip-vae` 选择 latent 输出，仍需核对模型构造阶段的 VAE 内存。
仅裁剪层数也会保留词表、专家宽度和部分组件。

## 探索采集与下一步建议

本轮运行一个官方 `HunyuanImage3DecoderLayer`。
配置缩小为 `D=128`、4 个 Q 头、2 个 KV 头、每头 32、
4 个路由专家、top-k=2、1 个共享专家、专家中间宽度 96。
输入为 `[1,20,128]`，包含 4 个文本位置与 4×4 图像网格。
测试采用 FP32、完整可见的 attention mask，并关闭 KV cache。
它不覆盖真实生成的 mask 与 cache 协议。

5 次预热在采集窗口外，显式 schedule 采集 1 次前向。
设置为 `Level1`、`PipeUtilization`。

| 算子类型 | 次数 | kernel 耗时总和占比 |
| --- | ---: | ---: |
| Transpose | 13 | 19.19% |
| Mul | 21 | 12.86% |
| Bincount | 1 | 10.19% |
| MaskedFill | 2 | 9.33% |
| Cumsum | 1 | 6.42% |
| Slice | 17 | 4.91% |
| MatMulV2 | 13 | 4.19% |

共 159 条 kernel 记录，所有流的 `Duration(us)` 总和为 841.16 微秒。
采集产物通过六项检查。
该小输入突出路由和搬运开销，未据此判定完整 80B 模型的热点占比。

| 优先项 | 接入关系 | 验证要求 |
| --- | --- | --- |
| 专家分发与计算 | 可评估 MindIE-SD `fused_moe` | 保留 softmax top-k、归一化、共享专家和权重布局 |
| 权重格式 | 原始合并权重为 `[6144,4096]`，接口要求 `[E,4096,6144]` | 核对转置及两半投影的顺序 |
| SwiGLU | 原始计算是 `x1*SiLU(x2)` | 核对哪一半是 gate，避免只按名字拼接权重 |
| Q/K 与主干 RMSNorm | 已有归一化与编译能力 | 保持 epsilon、归一化轴、FP32 计算边界 |
| 全维度 RoPE | 参考 !618 的分析与现有 RoPE API | 核对 `rotated_half`、头布局、dtype 和注册顺序 |
| 分组查询注意力 | 当前源码 `repeat_kv` 将 KV 头重复 4 倍 | 评估目标后端的分组查询支持，保持 mask/cache |
| 图像 VAE / 条件 ViT | 现有卷积、归一化和注意力能力 | 分别采集真实组件后再决定优化范围 |

当前 `fused_moe` 的 `use_fused_op=True` 会回退到非融合算子路径。
函数名不代表当前所有阶段都由单个融合算子完成。
本轮没有调用该接口或测量接入收益。
官方配置的 top-k 归一化分支会忽略 routed scaling 乘法。
接入时应按该分支核对参数。

## 运行记录与复现

环境：Linux aarch64/openEuler、Ascend910B3 64 GB、CANN 9.1.0、
Python 3.11.6、torch/torch_npu 2.9.0、torchvision 0.24.0、
diffusers 0.35.1、transformers 4.56.2、accelerate 1.10.1。
MindIE-SD 基线为 `44fbd543133ea8ced34b63c7579e78776c236108`。
日期为 2026-10-04。

运行输出为 `[1,20,128]`，CPU/NPU 最大绝对误差为 `3.5762787e-7`。
`rtol=0.002, atol=0.002` 对比通过。
重复 NPU 输出最大绝对误差为 0。

在可访问模型文件的环境中，获取固定版本的源码和配置。
这条命令不下载权重。
首次执行需要阅读并确认固定版本的自定义代码。

```shell
hf download tencent/HunyuanImage-3.0 \
  --revision 36f21fe74b65614451cc50ffd8a35a5f662dac70 \
  --include '*.py' config.json --local-dir sources
```

加载目标 CANN 的 `set_env.sh` 后，在 `sources/` 的上级目录执行以下代码。
示例仅替换 CUDA 设备选择和 NVTX 标记。
外层代码已显式选择 NPU 0。
官方层的注意力、RoPE、MoE、归一化计算保持原实现。

```python
import copy
import contextlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

source = Path("sources").resolve()
sys.path.insert(0, str(source.parent))
from sources.configuration_hunyuan import HunyuanImage3Config
from sources.hunyuan import HunyuanImage3DecoderLayer, build_batch_2d_rope

torch.set_num_threads(4)
torch.manual_seed(247)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
config = HunyuanImage3Config.from_dict(json.loads((source / "config.json").read_text()))
config.hidden_size = 128
config.num_attention_heads = 4
config.num_key_value_heads = 2
config.attention_head_dim = 32
config.intermediate_size = 96
config.moe_intermediate_size = 96
config.num_experts = 4
config.moe_topk = 2
config.num_shared_expert = 1
config._attn_implementation = "sdpa"
config.moe_impl = "eager"
cpu = HunyuanImage3DecoderLayer(config, layer_idx=0).eval()
npu = copy.deepcopy(cpu).to("npu:0")
hidden = torch.randn(1, 20, 128)
cos, sin = build_batch_2d_rope(seq_len=20, n_elem=32,
                              image_infos=[[(slice(4, 20), (4, 4))]],
                              device="cpu", base=config.rope_theta)
attention_mask = torch.ones(1, 1, 20, 20, dtype=torch.bool)
with torch.inference_mode(), patch("torch.cuda.set_device", lambda *args: None), \
        patch("torch.cuda.nvtx.range", lambda *args: contextlib.nullcontext()):
    golden = cpu(hidden, attention_mask=attention_mask, custom_pos_emb=(cos, sin))[0]
    values = dict(attention_mask=attention_mask.to("npu:0"),
                  custom_pos_emb=(cos.to("npu:0"), sin.to("npu:0")))
    actual = npu(hidden.to("npu:0"), **values)[0]
    repeated = npu(hidden.to("npu:0"), **values)[0]
    torch.npu.synchronize()
    actual, repeated = actual.cpu(), repeated.cpu()
    assert actual.shape == golden.shape == hidden.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
    print(json.dumps({"shape": list(actual.shape),
                      "max_abs_error": (actual - golden).abs().max().item(),
                      "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                      "passed": True}))
```

### 探索采集复现步骤

如需复现上文统计的探索采集结果（窗口外执行 5 次预热，显式单步 schedule 在
`ProfilerLevel.Level1` 与 `AiCMetrics.PipeUtilization` 下采集 1 次前向，并对
`ASCEND_PROFILER_OUTPUT/kernel_details.csv` 按算子 `Type` 汇总跨流 `Duration(us)`
与占比），可在上述验证脚本末尾复用同一组 `npu`、`hidden` 和 `values` 追加以下代码：

```python
from collections import defaultdict
import csv
from torch_npu.profiler import (
    AiCMetrics,
    ProfilerActivity,
    ProfilerLevel,
    _ExperimentalConfig,
    profile,
    schedule,
    tensorboard_trace_handler,
)

profile_dir = Path("profile_hunyuanimage3")
hidden_npu = hidden.to("npu:0")
with torch.inference_mode(), patch("torch.cuda.set_device", lambda *args: None), \
        patch("torch.cuda.nvtx.range", lambda *args: contextlib.nullcontext()):
    for _ in range(5):
        _ = npu(hidden_npu, **values)[0]
    torch.npu.synchronize()
    exp_config = _ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=exp_config,
        on_trace_ready=tensorboard_trace_handler(
            str(profile_dir), worker_name="hunyuanimage3_layer0", analyse_flag=True
        ),
        schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
    ) as prof:
        _ = npu(hidden_npu, **values)[0]
        torch.npu.synchronize()
        prof.step()

kernel_csvs = sorted(profile_dir.glob("**/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
assert len(kernel_csvs) == 1, kernel_csvs
with kernel_csvs[0].open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
by_type = defaultdict(lambda: {"calls": 0, "duration_us": 0.0})
for row in rows:
    entry = by_type[row["Type"]]
    entry["calls"] += 1
    entry["duration_us"] += float(row["Duration(us)"])
total_us = sum(item["duration_us"] for item in by_type.values())
summary = [
    {
        "type": op_type,
        "calls": item["calls"],
        "duration_us": round(item["duration_us"], 2),
        "share_percent": round(100.0 * item["duration_us"] / total_us, 2),
    }
    for op_type, item in sorted(
        by_type.items(), key=lambda pair: pair[1]["duration_us"], reverse=True
    )
]
print(json.dumps({
    "kernel_rows": len(rows),
    "summed_duration_us": round(total_us, 2),
    "top_operator_types": summary[:7],
}, indent=2))
```

## 限制与失败记录

- 完整 80B 权重未加载；单卡 64 GB 验证使用缩小配置。
- 没有 tokenizer、文本自回归、真实图片条件、调度器循环或 VAE 解码的运行结果。
- 缩小层的完整可见 mask 不代表真实生成的掩码与 cache 协议。
- 首次导入缺少 torchvision；任务环境补齐 0.24.0 后通过。
- 远端 Hugging Face 连接被重置，镜像接口返回 HTTP 403。
- 固定版本参考文件随后从本机官方接口读取，再通过连接中心传入远端。
- 完整模型质量、性能和编译融合收益仍待验证。

## 依据

- [官方源码快照](https://huggingface.co/tencent/HunyuanImage-3.0/tree/36f21fe74b65614451cc50ffd8a35a5f662dac70)
- 快照文件：`config.json`、`hunyuan.py`、`hunyuan_image_3_pipeline.py`、`tokenizer_wrapper.py`
- 仓库：`examples/dummy_run/hunyuan_image3_infer.py`、`examples/dummy_run/model/hunyuan_image3_model.py`
- [MindIE-SD fused_moe](../../../../docs/zh/features/fused_moe.md)与[核心接口](../../../../docs/zh/features/core_layers.md)

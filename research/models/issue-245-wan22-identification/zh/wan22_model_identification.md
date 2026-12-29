# Wan2.2 模型识别

对应 [Issue #245](https://gitcode.com/Ascend/MindIE-SD/issues/245)。

## 结论与范围

Wan2.2 的主要计算链路是文本编码、视频潜在张量去噪和 VAE 解码。
潜在张量是 VAE 使用的压缩视频表示。
本报告区分 TI2V-5B 的单模型与 A14B 的双专家路由。

本轮完成缩小随机权重模型的 CPU/NPU 对比。
TI2V-5B 的前两层真实权重完成 NPU 前向和探索采集。
完整提示词到视频、图像条件、生成质量和融合收益仍待验证。

## 输入如何变成视频

以 TI2V-5B 的 81 帧、704 高、1280 宽为例。
下列尺寸来自配置与源码推导。

| 阶段 | 张量尺寸 | 作用 |
| --- | --- | --- |
| 文本编码 | `[B,512,4096]` | 提供文本条件 |
| 视频潜在输入 | `[B,48,21,44,80]` | 承载带噪视频 |
| `Conv3d` patch embedding | `[B,18480,3072]` | 按 `(1,2,2)` 切分并展开 |
| 30 层 Transformer | `[B,18480,3072]` | 视频自注意力、文本交叉注意力、前馈计算 |
| 输出投影与恢复 | `[B,48,21,44,80]` | 输出调度器所需的预测 |
| VAE 解码 | `[B,3,81,704,1280]` | 恢复视频像素 |

`B` 为批量大小，`S` 为视频 token 数，`D` 为隐藏维度。
token 表示一个展开后的视频位置。
TI2V-5B 的 VAE 时间压缩为 4，空间压缩为 16。
因此 `T_lat=(F-1)//4+1`，`S=T_lat*(H_lat/2)*(W_lat/2)`。
此例中 `S=21*22*40=18480`。
调度器根据每步预测更新潜在张量，再重复去噪。

TI2V-5B 使用 24 个注意力头，每头 128，前馈中间维度 14336。
输出投影权重为 `[192,3072]`。
192 对应 `48*1*2*2`，恢复后仍是 48 个潜在通道。

## 版本与执行边界

| 对象 | 已核实的行为 |
| --- | --- |
| TI2V-5B | 单个稠密 Transformer。潜在通道 48，30 层，`D=3072`。 |
| T2V/I2V-A14B | 高噪声与低噪声专家按时间步切换。 |
| 仓库 dummy 入口 | `examples/dummy_run/wan_infer.py` 默认使用 `Wan-AI/Wan2.2-T2V-A14B-Diffusers`。 |
| 本轮真实 checkpoint | `Wan-AI/Wan2.2-TI2V-5B` 的原始 Wan 格式，FP32 权重。不是默认样例的 Diffusers 组件目录。 |
| 缩小模型 | 两个独立专家，各 2 层，`D=128`，潜在通道 16。VAE 空间压缩为 8。 |

缩小模型验证框架链路。
真实权重裁剪验证 TI2V-5B 的形状。
两类证据使用不同配置，分别记录。

## 注意力、时间与 VAE

真实权重验证输入为 `[1,48,3,8,8]`，对应 `S=48`。

| 位置 | 尺寸 | 依据 |
| --- | --- | --- |
| 层内视频 / 文本 | `[1,48,3072]` / `[1,512,3072]` | NPU 前向钩子 |
| 自注意力 Q/K/V | `[B,S,24,128]` | 源码；执行布局可换为 `[B,24,S,128]` |
| 交叉注意力 Q / K/V | `[B,S,24,128]` / `[B,512,24,128]` | 源码 |
| RoPE cos/sin | `[1,48,1,128]` | NPU 前向钩子 |
| 统一时间步调制 / 门控 | `[1,6,3072]` / `[1,1,3072]` | NPU 前向钩子 |
| 逐 token 时间步调制 / 门控 | `[1,48,6,3072]` / `[1,48,3072]` | NPU 前向钩子 |

RMSNorm 按均方根归一化。
Wan 在拆分注意力头之前，沿完整 `D` 对 Q/K 做 RMSNorm。
RoPE 是旋转位置编码。
视频自注意力使用时间、高、宽的 RoPE 分区。
文本交叉注意力不走这条 RoPE 路径。

VAE 使用因果卷积和时间特征缓存。
首块与后续时间块采用不同缓存路径。
卷积融合和搬运优化需要保持这些缓存语义。
Diffusers 0.35.1 将非法帧数调整为 `(F//4)*4+1`。
例如 8 帧调整为 9 帧。
本轮只测试合法的 5 帧和 9 帧。

## 探索采集与接入候选

以下数据为探索结果。
对象是 TI2V-5B 两层、`S=48`、BF16、未编译前向。
5 次预热在窗口外，窗口采集 1 次前向。
使用 `Level1`、`PipeUtilization` 和显式单步 schedule。

| 算子类型 | 次数 | kernel 耗时总和占比 |
| --- | ---: | ---: |
| MatMulV2 | 26 | 35.32% |
| Transpose | 19 | 9.86% |
| Cast | 82 | 8.78% |
| Mul | 44 | 8.65% |
| StridedSlice | 32 | 7.40% |
| ViewCopy | 8 | 7.21% |
| FlashAttentionScore | 4 | 3.17% |

共 338 条 kernel 记录。
分母是所有流的 `Duration(us)` 总和，3841.08 微秒。
kernel 时间区间并集为 3841.0 微秒，设备窗口为 12509.0 微秒。
这不是完整模型延迟或加速比。
长序列注意力需要在实际视频尺寸下重新采集。

| 位置 | MindIE-SD 已有能力 | 下一步 |
| --- | --- | --- |
| Q/K RMSNorm | `enable_wan_rmsnorm` | 核对完整 `D` 归一化与编译图命中 |
| 视频 RoPE | `enable_wan_rope` | 保留三轴分区和交错旋转语义 |
| LayerNorm 后乘加 | `enable_wan_adalayernorm` | 验证逐 token 调制的形状与 dtype |
| 门控残差 `x+y*gate` | `enable_wan_residual_gate` | 现有谓词接受 `[B,1,D]`，拒绝实测 `[B,S,D]`；评估形状泛化 |
| Cast / Transpose / ViewCopy | 采集中存在搬运与转换 | 验证布局与 FP32 边界，再减少冗余操作 |
| VAE 卷积、归一化、上采样 | 缩小 VAE 已解码 | 完整 VAE 独立采集并保持因果缓存 |
| 长序列注意力 | 注意力、量化、稀疏能力 | 核对硬件与布局，配套生成质量验证 |

四个 Wan 融合开关已默认开启。
它们是现有能力。
本轮未运行 `MindieSDBackend`，也未验证完整编译图替换。
门控结论来自独立形状谓词检查，测试张量均为 FP32。

## 运行记录与复现

环境：Linux aarch64/openEuler，Ascend910B3 64 GB，CANN 9.1.0，
Python 3.11.6，torch/torch_npu 2.9.0，diffusers 0.35.1，
transformers 4.56.2，accelerate 1.10.1。
MindIE-SD 基线为 `44fbd543133ea8ced34b63c7579e78776c236108`。
日期为 2026-10-04。

| 验证 | 结果 |
| --- | --- |
| 缩小模型，5 帧 | 输出 `[1,5,3,64,64]`；CPU/NPU 最大绝对误差 `1.5497208e-6` |
| 缩小模型，9 帧 | 输出 `[1,9,3,64,64]`；CPU/NPU 最大绝对误差 `1.6689301e-6` |
| 专家路由 | 每个案例高噪声调用 1 次，低噪声调用 2 次 |
| 重复 NPU 前向 | 两个视频案例最大绝对误差均为 0 |
| TI2V-5B 两层权重 | 69 个张量严格加载，417400000 参数；两种时间步输入输出有限 |
| 逐 token 重复前向 | 最大绝对误差为 0 |
| 采集产物 | 执行序、利用率、列值、行数、新鲜度等六项检查通过 |

真实权重采用 Diffusers 的 `convert_wan_transformer_to_diffusers` 转换。
只保留 block 0、1 及输入、条件、输出权重。
统一时间步与逐 token 时间步输出差值为 `0.0234375`。
该值只做记录，尚未作为等价精度验收结果。

在上述运行环境中，先加载目标 CANN 的 `set_env.sh`。
将下列代码放入独立任务目录的 `smoke.py`，再执行 `python smoke.py`。
代码使用初始化随机权重、合成文本特征和显式潜在输入。
它不下载预训练权重。

```python
import copy
import json

import torch
import torch_npu
from diffusers import (
    AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,
    WanPipeline, WanTransformer3DModel,
)

torch.set_num_threads(4)
torch.manual_seed(245)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
config = dict(num_attention_heads=4, attention_head_dim=32,
              in_channels=16, out_channels=16, text_dim=64,
              freq_dim=64, ffn_dim=512, num_layers=2,
              rope_max_seq_len=64)
high = WanTransformer3DModel(**config).eval()
low = WanTransformer3DModel(**config).eval()
vae = AutoencoderKLWan(base_dim=16, z_dim=16, num_res_blocks=1).eval()
scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
cpu = WanPipeline(tokenizer=None, text_encoder=None, transformer=high,
                  transformer_2=low, vae=vae, scheduler=scheduler,
                  boundary_ratio=0.875)
cpu.set_progress_bar_config(disable=True)
npu = copy.deepcopy(cpu).to("npu:0")
torch.manual_seed(245)
prompt = torch.randn(1, 16, 64)
def count_calls(counter, key):
    def hook(*_args):
        counter[key] += 1
    return hook


with torch.inference_mode():
    for frames in (5, 9):
        latents = torch.randn(1, 16, (frames - 1) // 4 + 1, 8, 8)
        outputs = []
        for pipe, device in ((cpu, "cpu"), (npu, "npu:0"), (npu, "npu:0")):
            expert_calls = {"high": 0, "low": 0}
            handles = [
                pipe.transformer.register_forward_hook(count_calls(expert_calls, "high")),
                pipe.transformer_2.register_forward_hook(count_calls(expert_calls, "low")),
            ]
            try:
                output = pipe(prompt_embeds=prompt.to(device),
                              latents=latents.to(device).clone(),
                              height=64, width=64, num_frames=frames,
                              num_inference_steps=3, guidance_scale=1.0,
                              output_type="pt").frames
            finally:
                for handle in handles:
                    handle.remove()
            if device != "cpu":
                torch.npu.synchronize()
            assert expert_calls == {"high": 1, "low": 2}, expert_calls
            assert tuple(output.shape) == (1, frames, 3, 64, 64)
            assert torch.isfinite(output).all()
            outputs.append(output.cpu())
        golden, actual, repeated = outputs
        torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        print(json.dumps({"frames": frames, "shape": list(actual.shape),
                          "expert_calls": expert_calls,
                          "max_abs_error": (actual - golden).abs().max().item(),
                          "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                          "passed": True}))
```

## 限制与后续验证

- 原始 TI2V-5B checkpoint 尚未组装成完整 Diffusers Pipeline。
- 本轮 tokenizer 文件下载未完成，因此采用合成文本特征。
- 真实权重测试裁去第 2 至第 29 层，并省略文本编码器和真实 VAE。
- 图像条件、首帧编码与时间步掩码尚未运行。
- 共享设备上的单次小输入采集仅用于探索。
- 完整性能、融合收益和 VBench 质量仍待验证。
- 首次运行遇到 `AF_UNIX path too long`；使用短 `TMPDIR` 后通过。
- 首次默认 schedule 采集出现结束状态警告；显式 schedule 补采集通过六项检查。

## 依据

- [Wan2.2 官方模型](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- Diffusers 0.35.1：`transformer_wan.py`、`autoencoder_kl_wan.py`、`pipeline_wan.py`、`single_file_utils.py`
- 仓库：`examples/dummy_run/model/wan_model.py`、`mindiesd/compilation/patterns/wan_*_pattern.py`
- [接口说明](../../../../docs/zh/features/core_layers.md)与[性能采集方法](../../../../docs/zh/developer_guide/benchmark_and_profiling.md)

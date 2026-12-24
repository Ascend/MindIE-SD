# HunyuanVideo 模型识别

对应 [Issue #246](https://gitcode.com/Ascend/MindIE-SD/issues/246)。

## 结论与版本范围

原版 HunyuanVideo 使用文本编码器、双流与单流 Transformer、视频 VAE。
双流层分别维护视频和文本特征，再联合计算注意力。
单流层共享注意力与前馈投影。

本报告以 Diffusers 0.35.1 的原版 `HunyuanVideoTransformer3DModel` 为对象。
模型配置来自 `hunyuanvideo-community/HunyuanVideo`，
版本为 `e8c2aaa66fe3742a32c11a6766aecbf07c56e773`。
Issue 中尚未确认原版与 1.5 的范围。
本报告不将两者的层数、接口或融合结论混用。

## 从文本到视频

以 129 帧、720 高、1280 宽为例。
下列尺寸由配置和压缩规则推导，未运行该完整尺寸。

| 阶段 | 尺寸 | 作用 |
| --- | --- | --- |
| Llama 文本特征 | `[B,T_text,4096]` | token 级文本条件，默认最大文本长度 256 |
| CLIP pooled 特征 | `[B,768]` | 提供整体文本条件 |
| 视频潜在输入 | `[B,16,33,90,160]` | VAE 压缩后的带噪视频 |
| `Conv3d` patch embedding | `[B,118800,3072]` | patch 为 `(1,2,2)` |
| 20 个双流层 | 视频 `[B,S_v,3072]`，文本 `[B,T_text,3072]` | 独立调制与前馈，联合注意力 |
| 40 个单流层 | 联合长度 `S_v+T_text` | 共享注意力与前馈投影 |
| 输出恢复 | `[B,16,33,90,160]` | 调度器用预测更新潜在张量 |
| 视频 VAE 解码 | `[B,3,129,720,1280]` | 恢复像素 |

`B` 为批量大小，`T_text` 为文本 token 数，`S_v` 为视频 token 数。
token 表示一个展开后的序列位置。
VAE 时间压缩为 4，空间压缩为 8。
因此 `T_lat=(F-1)//4+1`，`S_v=T_lat*(H/16)*(W/16)`。
此例中 `S_v=33*45*80=118800`。

Transformer 使用 24 个注意力头，每头 128。
双流层视频与文本 Q/K/V 按序列轴拼接。
联合注意力长度为 `S_v+T_text`。
文本 padding mask 需要保留。
输出阶段只恢复视频 token。

## 核心模块与依赖

| 模块 | 识别结果 | 核对点 |
| --- | --- | --- |
| 文本编码 | LlamaModel，隐藏维度 4096；CLIPTextModel，隐藏维度 768 | 提示词模板、裁剪位置、padding mask |
| Token refiner | 2 层，先把文本映射为模型维度 | 时间条件与文本 mask |
| 条件编码 | 时间步、pooled 文本、guidance embedding | guidance embedding 与 `true_cfg_scale` 的 CFG 分支是不同机制 |
| 双流层 | 两路 AdaLayerNorm、联合注意力、两路 FFN | 保留各路门控、调制与残差 |
| 单流层 | 拼接两路特征，注意力与 MLP 结果拼接后投影 | 核对拼接轴与切分边界 |
| Q/K RMSNorm | 拆分注意力头后沿每头 128 归一化 | 与 Wan 的完整隐藏维度归一化区分 |
| 三轴 RoPE | 时间、高、宽分区为 `(16,56,56)` | 视频 token 使用旋转编码，文本分支保留原值 |
| VAE | 16 潜在通道，因果 3D 卷积、归一化、上下采样 | 时间边界、tiling、解码后输出轴顺序 |

RMSNorm 按均方根归一化。
RoPE 是旋转位置编码。
本次小模型仅覆盖 Transformer 前向。
文本编码器、调度器循环和 VAE 解码未执行。

复现环境使用 Python 3.11.6、torch/torch_npu 2.9.0、
diffusers 0.35.1、transformers 4.56.2、accelerate 1.10.1。
原版的模型配置目录与 HunyuanVideo-1.5 的官方 `hyvideo` 入口分别管理。
仓库支持矩阵中的 1.5 条目不代表本报告验证了 1.5。

## 探索采集与优化候选

采集对象是初始化随机权重的小模型。
配置为 2 个双流层、2 个单流层、1 个 refiner 层、`D=128`、FP32。
输入为 `[1,16,3,8,8]`，视频 token 数 48，文本 token 数 16。
5 次预热在窗口外，显式 schedule 采集 1 次前向。
设置为 `Level1` 和 `PipeUtilization`。

| 算子类型 | 次数 | kernel 耗时总和占比 |
| --- | ---: | ---: |
| Transpose | 30 | 16.66% |
| Mul | 55 | 12.04% |
| MatMulV2 | 60 | 10.11% |
| RmsNorm | 12 | 7.71% |
| LayerNormV3 | 13 | 6.34% |
| ConcatD | 26 | 6.26% |
| FlashAttentionScore | 5 | 5.84% |

共 429 条 kernel 记录，所有流的 `Duration(us)` 总和为 2000.96 微秒。
产物通过六项检查，包括执行序、利用率、列值、行数和新鲜度。
本次占比只描述小模型，未测完整模型延迟或加速比。

| 候选 | 可复用能力 | 下一步 |
| --- | --- | --- |
| Q/K RMSNorm | torch_npu RMSNorm、MindIE-SD 归一化接口 | 当前 eager 采集已含原生 RmsNorm，先确认是否仍有分解子图 |
| 三轴 RoPE | MindIE-SD RoPE 接口 | 核对交错旋转、维度分区、布局和 dtype |
| AdaLayerNorm 与门控残差 | MindIE-SD `layernorm_scale_shift` 与编译能力 | 分别核对视频/文本调制和广播形状 |
| Transpose / Concat / Slice | 现有图编译路径 | 保留双流与单流的语义，再减少布局搬运 |
| 长序列联合注意力 | MindIE-SD attention、并行能力 | 在真实长度与 mask 下验证显存、正确性和性能 |
| 视频 VAE | 卷积与归一化能力 | 独立采集真实 VAE 后选择优化范围 |

[PR !617](https://gitcode.com/Ascend/MindIE-SD/merge_requests/617)
讨论过 HunyuanVideo-1.5 的 RoPE 与 Q/K RMSNorm。
该 PR 已关闭，未合并。
其分析可以参考，代码可用性仍以当前目标分支为准。
本轮未测试 `MindieSDBackend` 的融合命中或收益。

## 可复现验证

环境为 Linux aarch64/openEuler、Ascend910B3 64 GB、CANN 9.1.0。
MindIE-SD 基线为 `44fbd543133ea8ced34b63c7579e78776c236108`。
日期为 2026-10-04。

| 潜在帧数 | 输出 | CPU/NPU 最大绝对误差 | 重复 NPU 最大绝对误差 |
| ---: | --- | ---: | ---: |
| 2 | `[1,16,2,8,8]` | 0.0003108978 | 0 |
| 3 | `[1,16,3,8,8]` | 0.0002762824 | 0 |

阈值为 `rtol=0.002, atol=0.002`。
输入包含 4 个被 mask 的文本位置。
潜在帧数 2 和 3 对应常规压缩规则下的 5 帧和 9 帧。
本轮没有执行像素视频解码。

本环境的 Diffusers RMSNorm 会在 CPU 输入上调用 NPU 算子。
示例仅在 CPU 基线中使用 PyTorch 的 `rms_norm`。
NPU 前向继续使用原生 NPU RMSNorm。

原始 NPU 前向拒绝 `[B,1,1,K]` 的广播注意力 mask。
示例将 query 轴展开为 `[B,1,Q,K]`，保留 padding 语义。
该展开仅用于小输入。
完整长序列需要专门管理 mask，避免二次方显存开销。
两次失败日志已保留，修正后的两组对比通过。

加载目标 CANN 的 `set_env.sh` 后，在独立目录执行以下代码。

```python
import copy
import json
from unittest.mock import patch

import torch
import torch_npu
from diffusers import HunyuanVideoTransformer3DModel

base_sdpa = torch.nn.functional.scaled_dot_product_attention


def sdpa_with_expanded_mask(query, key, value, attn_mask=None, **kwargs):
    if attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[-2] == 1:
        attn_mask = attn_mask.expand(-1, -1, query.shape[-2], -1).contiguous()
    return base_sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

torch.set_num_threads(4)
torch.manual_seed(246)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
config = dict(in_channels=16, out_channels=16, num_attention_heads=4,
              attention_head_dim=32, num_layers=2, num_single_layers=2,
              num_refiner_layers=1, mlp_ratio=4, patch_size=2,
              patch_size_t=1, qk_norm="rms_norm", guidance_embeds=True,
              text_embed_dim=64, pooled_projection_dim=32,
              rope_axes_dim=(8, 12, 12))
cpu = HunyuanVideoTransformer3DModel(**config).eval()
npu = copy.deepcopy(cpu).to("npu:0")
torch.manual_seed(246)
text = torch.randn(1, 16, 64)
pooled = torch.randn(1, 32)
mask = torch.ones(1, 16, dtype=torch.bool)
mask[:, -4:] = False
inputs = dict(timestep=torch.tensor([500.0]), encoder_hidden_states=text,
              encoder_attention_mask=mask, pooled_projections=pooled,
              guidance=torch.tensor([6000.0]), return_dict=False)
with torch.inference_mode():
    for latent_frames in (2, 3):
        hidden = torch.randn(1, 16, latent_frames, 8, 8)
        with patch("torch_npu.npu_rms_norm",
                   lambda x, weight, epsilon: (torch.nn.functional.rms_norm(
                       x, (x.shape[-1],), weight, epsilon), None)):
            golden = cpu(hidden_states=hidden, **inputs)[0]
        npu_inputs = {key: value.to("npu:0") if isinstance(value, torch.Tensor)
                      else value for key, value in inputs.items()}
        with patch("torch.nn.functional.scaled_dot_product_attention", sdpa_with_expanded_mask):
            actual = npu(hidden_states=hidden.to("npu:0"), **npu_inputs)[0]
            repeated = npu(hidden_states=hidden.to("npu:0"), **npu_inputs)[0]
        torch.npu.synchronize()
        actual, repeated = actual.cpu(), repeated.cpu()
        assert actual.shape == golden.shape == hidden.shape
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        print(json.dumps({"latent_frames": latent_frames,
                          "shape": list(actual.shape),
                          "max_abs_error": (actual - golden).abs().max().item(),
                          "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                          "passed": True}))
```

## 限制与后续

- 原版与 1.5 的任务范围仍待社区确认。
- 本轮使用随机权重、合成文本与 pooled 特征。
- 没有完整预训练模型、真实提示词或 VAE 解码的验收结果。
- 小输入的掩码展开不是完整模型的性能方案。
- 完整性能、生成质量和融合命中仍需独立验证。

## 依据

- [原版配置快照](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773)
- [HunyuanVideo 官方代码](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- [HunyuanVideo-1.5 官方代码](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- Diffusers 0.35.1：`transformer_hunyuan_video.py`、`pipeline_hunyuan_video.py`、`autoencoder_kl_hunyuan_video.py`
- [MindIE-SD 接口](../../../../docs/zh/features/core_layers.md)与[支持矩阵](../../../../docs/zh/features/supported_matrix.md)

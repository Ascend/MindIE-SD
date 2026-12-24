# Qwen-Image-Edit-2509 模型识别

本文对应 [Issue #243](https://gitcode.com/Ascend/MindIE-SD/issues/243)。

## 来源和版本

- 模型：`Qwen/Qwen-Image-Edit-2509`
- 固定 revision：`d3968ef930e841f4c73640fb8afa3b306a78167e`
- 推理 Pipeline：`QwenImageEditPlusPipeline`
- Diffusers 参考版本：`v0.36.0`

本次识别只下载配置、分词器和处理器文件。没有下载完整权重。
配置来源：[固定模型版本](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)。推理源码来源：[Diffusers 固定提交](https://github.com/huggingface/diffusers/tree/9380e58821092ad05e618fa8a259030136ba43c0/src/diffusers/pipelines/qwenimage)。

## 推理链路

1. `Qwen2VLProcessor` 处理提示词和一张或多张参考图像。
2. `Qwen2_5_VLForConditionalGeneration` 生成最后一层隐藏状态。图像占位符会进入文本模板。
3. `AutoencoderKLQwenImage` 把参考图像编码为 16 通道 latent。Pipeline 对 latent 做标准化，再按 2×2 patch 打包。
4. `QwenImageTransformer2DModel` 接收文本条件和拼接后的图像 latent。模型使用双流联合注意力。
5. `FlowMatchEulerDiscreteScheduler` 更新去噪 latent。
6. Pipeline 只保留当前生成图像对应的输出 token，解包后调用 VAE 解码。

当输入图像为 1024×1024 时，VAE latent 的空间尺寸由配置和下采样路径决定。Transformer 的输入通道为 64，等于 16 个 latent 通道经过 2×2 打包后的 4 倍。配置的 `out_channels=16` 指解包后的通道数。`proj_out` 输出 `2 × 2 × 16 = 64` 个数，对应 `[B, S, 64]`。1024×1024 输出图像对应 `[B, 16, 1, 128, 128]` 的 VAE latent，以及 4096 个打包 token。参考图像 token 追加在生成图像 token 之后。

## 关键模块和张量

| 模块 | 配置或张量 | 关键操作 |
| --- | --- | --- |
| Processor | 图像最小像素 3136，最大像素 12845056，patch size 14，merge size 2 | 图像预处理和视觉 token 对齐 |
| Text encoder | hidden size 3584，28 层，28 heads，4 KV heads | masked hidden state、padding、条件拼接 |
| Transformer | 60 层，24 heads，head dim 128，联合条件 3584 | QKV、QK RMSNorm、RoPE、联合注意力、AdaLN 调制 |
| VAE | latent 16 通道，`base_dim=96`，2 个 residual blocks | latent 标准化、编码、解码 |
| Scheduler | 1000 train timesteps，动态 shift，最大图像序列 8192 | flow-matching 时间步和 latent 更新 |

Transformer 的内部宽度为 `24 × 128 = 3072`。双流注意力先分别计算文本流和图像流的 QKV，再按 `[text, image]` 顺序拼接，执行联合注意力，最后拆回两个流。

## MindIE-SD 接入和优化点

以下是基于源码识别的接入候选。当前组件脚本建立原始 Diffusers 的数值参考，尚未使能这些 MindIE-SD 特性。每项使能后都应重新比较输出、检查图匹配计数，并采集实际 NPU kernel。

1. **联合注意力后端**。Diffusers 的 `QwenDoubleStreamAttnProcessor2_0` 调用 `dispatch_attention_fn`。MindIE-SD 已有 `mindiesd.layers.flash_attn` 和 `FLASH_ATTN` 后端。验证点是联合序列的 mask、head layout、文本/图像拆分和 NPU kernel 命中。
2. **Qwen RoPE 融合**。参考 `mindiesd/compilation/patterns/qwen_rope_pattern.py`。原始实现使用 complex RoPE。MindIE-SD 将其重写为实数域计算，再接入 `npu_rotary_mul`。验证点是 pair-interleaved 顺序、`cos/sin` 的半维到全维扩展和输入 dtype。
3. **残差 gate 融合**。Transformer block 使用 `x + gate * branch`。参考 `mindiesd/compilation/patterns/qwen_residual_gate_pattern.py`。验证点是 gate 的 `[B, 1, D]` 广播和图模式匹配，避免误匹配 RoPE 的乘加链。
4. **计算精度和量化**。`examples/dummy_run/qwen_image_infer.py` 已提供 BF16 和 W8A8 的计算精度路径。2509 可研究复用该路径，并分别检查文本编码器、Transformer 和 VAE 的 dtype 边界。BF16 和 W8A8 会改变数值行为，需要单独验证图像质量。
5. **缓存和并行**。当 `true_cfg_scale > 1` 且提供负向条件时，Pipeline 执行条件和无条件两次 Transformer 调用。后续可以在 `cache_context("cond")`、`cache_context("uncond")` 和 Ulysses/CFG 路径验证复用边界。

## 最小组件验证

仓库在 `research/models/issue-243-qwen-edit2509-identification/qwen_image_edit_2509_transformer_smoke.py` 提供缩小模型、随机权重的组件脚本。脚本需要 Diffusers 0.36.0。脚本保留真实 Diffusers Transformer 结构，将模型缩小为 2 层、4 heads、每头维度 32、联合条件维度 32 及 RoPE 配置 `(8, 12, 12)`。脚本覆盖一张和两张参考图像的 `img_shapes`。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python research/models/issue-243-qwen-edit2509-identification/qwen_image_edit_2509_transformer_smoke.py
```

脚本检查以下条件：

- CPU 参考输出和 NPU 输出的形状一致。
- 两种参考图像数量下输出均为有限值。
- CPU/NPU 最大绝对误差小于 `0.002`。
- 同一 NPU 输入重复运行的误差为 `0`。

CPU 参考路径把 Diffusers 在 CPU 上错误调用的 NPU RMSNorm 替换为等价的 `torch.nn.functional.rms_norm`。这只用于建立 CPU 参考，不改变 NPU 路径。

## 已验证结果

在 openEuler aarch64、910B3、CANN 9.1.0、Python 3.11.6、torch/torch_npu 2.9.0、Diffusers 0.36.0 环境中，缩小组件测试通过：

| 参考图像数 | Transformer 输入 | CPU/NPU 最大绝对误差 | 重复 NPU 误差 |
| ---: | --- | ---: | ---: |
| 1 | `[1, 32, 64]` | `9.54e-7` | `0` |
| 2 | `[1, 44, 64]` | `7.15e-7` | `0` |

这项结果只证明缩小 Transformer 组件的结构和数据流可以运行。它没有覆盖完整权重、文本编码器、VAE 解码、scheduler 长循环、真实图像质量或完整模型性能。

该脚本使用随机参考图像 latent 和合成文本条件，未调用视觉处理器。文本 mask 全部可见；变长 padding mask、不同 batch 图像布局和完整 true CFG 路径仍待验证。

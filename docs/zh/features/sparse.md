# 稀疏

本文档介绍稀疏注意力特性，通过sparse_attention接口提供rf_v2、rf_v3和ada_bsa三种稀疏方案及参数说明，适用于在昇腾NPU上优化图像和视频生成模型推理性能的用户。

## 稀疏注意力概述

注意力机制是 DiT 类模型的核心计算瓶颈。在推理过程中，Q 和 K 的注意力分数矩阵中有大量冗余计算——部分 Token 对之间的相关性极低，对生成结果几乎没有贡献。稀疏注意力的基本思想是：跳过这些不重要的计算，只保留关键 Token 对之间的注意力交互，从而减少计算量，降低推理延迟。

实现稀疏注意力的核心挑战有两个：

1. **如何判断哪些计算可以跳过**——即稀疏掩码的生成方式。
2. **如何让跳过计算带来真实的硬件加速**——即稀疏模式是否与硬件计算单元对齐。

## 技术特点

本仓库通过 `sparse_attention` 接口提供以下稀疏方案。

### rf_v2（RainFusion2.0）

RainFusion2.0 是一种在线自适应的块稀疏注意力方案，通过以下三项技术解决上述挑战：

**块代表 Token 预测**（解决“如何判断”）

不计算完整的注意力分数矩阵来生成稀疏掩码，而是将 Q/K 按空间形状分块，取每块的均值作为代表 Token，通过代表 Token 间的相似度预测稀疏掩码，大幅降低掩码预测开销。

**空时感知 Token 重排**（解决“如何对齐”）

视频中相邻帧的相同空间位置的 Token 高度相似，但按光栅顺序展平后相距很远，破坏了分块自相似性。RainFusion2.0 将 Token 按 `[t, h, w]` 三维窗口重排，使块内 Token 更相似，提升稀疏掩码的命中率和硬件效率。

#### 首帧 Sink 机制

视频生成模型中，首帧 Token 对最终生成质量有决定性影响（类似 LLM 中的 attention sink 现象）。RainFusion2.0 强制首帧参与全注意力计算，在 80% 稀疏率下保持生成质量基本无损。

以上三项技术共同使 RainFusion2.0 在昇腾 NPU 上达到 80% 稀疏率下 1.5–1.8× 端到端加速，生成质量指标与全注意力基本持平。

详细技术说明请参见 [RainFusion2.0 技术报告](../../tech_report/RainFusion2.0.pdf)。

<!-- npu="950" id1 -->
### rf_v3（RainFusion3.0 / BSA）

面向 Ascend 950PR&950DT系列产品的块稀疏注意力方案。掩码生成与空时重排复用 rf_v2 的策略（代表 Token 预测、空时感知重排、首帧保护），算子侧通过 `aclnnBlockSparseAttention` 系列 Kernel 执行块稀疏计算，加载时自动探测 V3→V2→V1 并降级。`precision` 参数接受以下六个值。显式指定 `bsa_backend="eagle"` 时，仅支持 `bf16`、`fp16` 和 `mix`。

- `"bf16"`（默认）：不量化，纯 BF16 稀疏注意力。
- `"fp16"`：FP16 输入走非量化路径。
- `"mix"`：EagleQBSA 混合精度（Q/K 分块 INT8 + V 逐通道 FP8）。
- `"fp8"`：Q/K 先做 Hadamard 旋转打散离群值，再对 Q/K/V 做 FP8 块量化（依赖 V2 及以上版本 kernel）。
- `"mxfp8"`：Q/K 旋转后，将 Q/K/V 按序列块量化为 FP8 E4M3。每块使用一个 FP32 缩放因子，其值为 2 的整数次幂。此路径仅支持 Ascend 950PR/950DT。分布式接口另有[原生 MXFP8 路径](usp.md)。
- `"mxfp4"`：走 `aclnnBlockSparseAttentionV3` 的 MXFP4 通路——保留 Q/K 的 Hadamard 旋转后量化为 FP4 E2M1 数据 + E8M0 缩放（Q/K 沿头维、V 沿序列维按 32 元素分组）。`mxfp4_dst_type_max` 选择量程策略：`0` 为 OCP（quantMode=2，floor），正值（常用 6~12）为 CX（quantMode=3，ceil，量程标定推荐 7.25）。仅 Ascend 950PR&950DT系列产品支持。

接口参数与调用示例参见[核心加速API中的 sparse_attention 章节](core_layers.md#sparse_attention)。
<!-- end id1 -->

### RainFusion 分组查询和可选 LSE

输入单条已裁去填充的非因果 BF16 自注意力序列。支持 BSND 和 BNSD，头维为 128，块大小为 128 × 128。Q 头数必须是 K/V 头数的整数倍。不传入注意力掩码或预重排张量。

在 `video_spans` 中单独列出需要稀疏的参考视频。参考图通过 `image_spans` 与 `image_sparsity` 独立选块。未列出的参考输入保持稠密。

- A2/A3 指定 `precision="bf16"` 和 `inner_precise=0`。省略 `bsa_backend`，`rf_v2`、`rf_v3` 均使用 CANN BlockSparseAttention。`rf_v3` 也支持显式指定 `bsa_backend="cann"`。未请求上述扩展的等头调用保持原路径。
- Ascend 950 自动选择 Eagle EQBSA，指定 `sparse_type="rf_v3"`、`precision="mix"` 和 `inner_precise=4` 保留原近似。Q/K 按 64 分组量化为 INT8，V 按通道量化为 E4M3。选用 6（双乘）需配套插件、Host 库和内核。

以下 A2/A3 示例中 Q 形状为 `[1, 653, 8, 128]`，K/V 形状为 `[1, 653, 1, 128]`。

```python
from mindiesd import sparse_attention

options = dict(
    input_layout="BSND", head_num=8, num_key_value_heads=1,
    sparse_type="rf_v2", precision="bf16", inner_precise=0,
)
out, lse = sparse_attention(
    q, k, v, **options, return_lse=True, sparsity=0.8,
    video_spans=[{"start": 7, "latent_shape": [5, 8, 16]}],
)
dense = sparse_attention(q, k, v, **options, sparsity=0.0)
```

传入 `video_spans` 时，掩码在行和列上都保护上下文、首帧和混合块。分组查询分别池化 Q 和 K，每次调用按 Q 头动态选块，再恢复两个输出的 token 原序。要跳过重排和选块，设置 `sparsity=0` 并省略视频区间和网格。指定布局后，即使稀疏率为零也保留 RF 重排。

### ada_bsa（自适应块稀疏）

通过 CDF 阈值动态估计稀疏块集合，适用于需要灵活调节稀疏粒度的场景。

**推荐方案：**

- **优先使用 rf_v2（RainFusion2.0）**：端到端加速 1.5–1.8×，质量基本无损，覆盖图像和视频模型。
<!-- npu="950" id2 -->
- **Ascend 950PR&950DT系列产品使用 rf_v3**：rf_v2 在 Ascend 950PR&950DT系列产品上自动路由到 rf_v3。需要量化加速时可选 `precision="fp8"` 或 `"mxfp4"`。
<!-- end id2 -->
- **ada_bsa 备选**：当 rf_v2 不满足模型兼容性要求时尝试。
- **默认 sparsity 建议**：图像任务从 0.6 起步，视频任务从 0.8 起步，根据生成质量微调。

## 接口说明

稀疏注意力通过 `sparse_attention` 接口对外提供，完整参数说明请参见[核心加速API中的 sparse_attention 章节](core_layers.md#sparse_attention)。

本文两个图像示例均使用单帧 64 × 64 网格，共 4096 个 token。在原生 `rf_v2` 路径上，默认块大小为 128，首帧保护会保留每个注意力头的全部 32 × 32 个块对，即使设置 `sparsity=0.8` 或 `0.6` 也是如此。

```python
from mindiesd import sparse_attention

out = sparse_attention(q, k, v, head_num=24, input_layout="BNSD", sparse_type="rf_v2", sparsity=0.8, latent_shape_q=[1, 64, 64], latent_shape_k=[1, 64, 64])
```

### 常用参数速查

| 参数 | 必选 | 说明 |
|------|------|------|
| sparse_type | 否 | 稀疏策略：`None`（全注意力）、`"rf_v2"`、`"rf_v3"`、`"ada_bsa"` |
| sparsity | 否 | RainFusion 的 top-k KV 块选择目标丢弃比例，取值范围为 `[0, 1)`。设置为 `0` 时保留全部视频块，参考图受 `image_sparsity` 单独控制。文本块和受保护的首帧块会额外保持稠密，实际丢弃比例可能更低 |
| video_spans | 条件必填 | 视频区间列表，每项含 `start` 和 `latent_shape=[T, H, W]`。GQA、显式设置 `num_key_value_heads` 或 LSE 时，若 `sparsity > 0` 则必须提供此参数，零稀疏率下省略可保留原序。传入区间时禁用两个网格，保持 `txt_len=0`。 H 或 W 小于 8 时无法组成完整的 8×8 图块，区间内保留原始顺序。 |
| image_spans | 否 | 参考图区间列表，每项为 `{"start": int, "latent_shape": [H, W]}`，需同时提供 `video_spans` 和 `image_sparsity` |
| image_sparsity | 否 | 参考图独立稀疏率，范围 `[0, 1]`；`0` 表示保留全部参考图块，默认 `None` |
| txt_len | 否 | 文本 Token 长度，仅用于 `rf_v2` 或 `rf_v3` 的单视频布局 |
| latent_shape_q | 条件必填 | 传统 `rf_v2`、`rf_v3` 单视频布局不传 `video_spans` 时使用的网格 `[t, h, w]`，乘积仅计视频 token。GQA、显式设置 `num_key_value_heads` 或 LSE 时禁止传入此网格。 |
| latent_shape_k | 否 | 传统单视频布局的可选 Key 网格。原生 `rf_v2` 始终使用 `latent_shape_q`，传统 `rf_v3` 默认取该值。GQA、显式设置 `num_key_value_heads` 或 LSE 时禁止传入此网格。 |
| keep_sink | 否 | 是否保留 Sink Token，仅在 `sparse_type="ada_bsa"` 时生效 |
| keep_recent | 否 | 是否保留 Recent Token，仅在 `sparse_type="ada_bsa"` 时生效 |
| cdf_threshold | 否 | CDF 阈值，仅在 `sparse_type="ada_bsa"` 时生效 |
| precision | 否 | rf_v3 执行精度，默认 `"bf16"`。取值及后端约束见上文 rf_v3 小节。 |

### 使用示例

图像模型：

```python
import torch
from mindiesd import sparse_attention

q = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
k = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
v = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)

out = sparse_attention(q, k, v, head_num=24, input_layout="BNSD", sparse_type="rf_v2", sparsity=0.6, latent_shape_q=[1, 64, 64], latent_shape_k=[1, 64, 64])
```

视频模型示例使用 4 帧、每帧 32 × 32 个潜空间 token，序列中不含文本 token。

```python
import torch
from mindiesd import sparse_attention

t, h, w = 4, 32, 32
q = torch.randn(1, 24, t * h * w, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

out = sparse_attention(
    q, k, v,
    head_num=24,
    input_layout="BNSD",
    sparse_type="rf_v2",
    sparsity=0.8,
    latent_shape_q=[t, h, w],
    latent_shape_k=[t, h, w],
)
```

### 多视频与参考图配置

`rf_v2`、`rf_v3` 支持通过 `video_spans` 描述拼接序列中的视频片段，并通过 `image_spans`、`image_sparsity` 对参考图单独设置稀疏率；`sparsity` 仍控制视频稀疏率。

- `start` 为原始 Q/K/V 序列中的 Token 偏移，区间长度为潜空间形状各维的乘积。区间须按起点排序、互不重叠，并位于未填充的有效序列内。
- 提供 `video_spans` 时，不再设置 `txt_len`、`latent_shape_q`、`latent_shape_k`，适用于 Q/K/V 等长的自注意力。
- `image_spans` 与 `image_sparsity` 必须同时提供或同时省略（均默认 `None`）。支持 GQA。未单独配置的非视频 token 保持全注意力。
- 参考图稀疏作用于视频 Query 对参考图 Key 块的访问，保留首帧保护，每张参考图至少保留一个块。

例如，有效序列依次包含 256 个文本 Token、256 个参考图 Token 和 1024 个视频 Token：

```python
out = sparse_attention(
    q, k, v,  # Q/K/V 序列长度均为 1536
    head_num=24,
    input_layout="BNSD",
    sparse_type="rf_v2",
    sparsity=0.8,
    video_spans=[{"start": 512, "latent_shape": [4, 16, 16]}],
    image_spans=[{"start": 256, "latent_shape": [16, 16]}],
    image_sparsity=0.5,
)
```

### 注意事项

- 稀疏率的取值需要在加速比和生成质量间权衡。参考实验数据：`sparsity=0.8` 时端到端加速 1.5–1.8×，质量指标与全注意力基本持平。建议图像任务从 0.6 开始调试，视频任务从 0.8 开始调试。
- `block_size` 参数当前仅支持 128。
- 本接口仅提供前向推理，不支持反向梯度计算。

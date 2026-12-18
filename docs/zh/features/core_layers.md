# 核心加速API

本文档描述 `mindiesd` 包通过 `layers` 模块对外暴露的接口。所有接口均可通过 `from mindiesd import <接口名>` 直接导入使用。

## FA 系列

FA（Flash Attention）系列接口提供昇腾亲和的注意力计算能力，涵盖标准注意力、变长序列注意力和稀疏注意力场景。

| 接口名 | 类型 | 功能描述 |
|--------|------|----------|
| attention_forward | 函数 | 标准注意力前向计算，支持自动算子寻优 |
| block_causal_attention | 函数 | 在因果序列中对指定区间计算双向自注意力 |
| attention_forward_varlen | 函数 | 变长序列注意力前向计算 |
| sparse_attention | 函数 | 稀疏注意力前向计算，支持 rf_v2 / ada_bsa 稀疏策略 |

### attention_forward

标准注意力前向计算接口，支持多种底层算子（PFA、FASCore、LaserAttention 等）和自动寻优。

```python
from mindiesd import attention_forward
```

#### 函数签名

```python
attention_forward(
    query, key, value,
    attn_mask=None,
    scale=None,
    fused=True,
    head_first=False,
    **kwargs
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|query| `torch.Tensor` | 是 | - | 查询张量，4D，布局为 `[B,S,N,D]` 或 `[B,N,S,D]` |
|key| `torch.Tensor` | 是 | - | 键张量，4D，布局与 query 一致 |
|value| `torch.Tensor` | 是 | - | 值张量，4D，布局与 query 一致 |
|attn_mask| `torch.Tensor` | 否 | `None` | 注意力掩码 |
|scale| `float` | 否 | `None` | 缩放因子，为 `None` 时自动取 `head_dim ** -0.5` |
|fused| `bool` | 否 | `True` | 是否使用融合算子，`False` 时回退到原生计算 |
|head_first| `bool` | 否 | `False` | 头维度是否在序列维度之前，`True` 表示 `[B,N,S,D]`，`False` 表示 `[B,S,N,D]` |
|kwargs.opt_mode| `str` | 否 | `"runtime"` | 算子调度模式，支持 `"runtime"`、`"static"`、`"manual"` |
|kwargs.op_type| `str` | 否 | `"fused_attn_score"` | 算子类型，仅在 `opt_mode="manual"` 时生效，支持 `"prompt_flash_attn"`、`"fused_attn_score"`、`"ascend_laser_attention"` |
|kwargs.layout| `str` | 否 | `"BNSD"` | 算子布局，仅在 `opt_mode="manual"` 时生效，支持 `"BNSD"`、`"BSND"`、`"BSH"` |

#### 返回值

`torch.Tensor`：注意力计算结果，布局与输入一致。

#### 使用示例

```python
import torch
from mindiesd import attention_forward

query = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
key = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
value = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)

out = attention_forward(query, key, value)
```

#### 迁移指南

- 从 `torch.nn.functional.scaled_dot_product_attention` 迁移时，输入布局需从 `[B,N,S,D]` 调整为 `[B,S,N,D]`，并去掉 `transpose` 操作。
- 从 `flash_attn.flash_attn_func` 迁移时，输入布局已为 `[B,S,N,D]`，可直接替换。
- 本接口仅提供前向推理，不支持反向梯度计算，迁移时需去掉 `dropout` 并将输入张量的 `requires_grad` 设为 `False`。

### block_causal_attention

适用于单卡上无 padding 且 Q/K/V 形状相同的自注意力 Prefill。每个 token 可以看见自身、此前的所有 token 和所在 span 的全部 token。`spans` 是整个 batch 共用、按升序排列且互不重叠的左闭右开区间。传入 `spans=[]` 表示纯因果注意力。

```python
from mindiesd import block_causal_attention

block_causal_attention(
    query, key, value, *, spans, backend="piecewise", scale=None, fused=True, head_first=False
) -> torch.Tensor
```

输入和输出默认使用 BSND 布局，BNSD 布局请指定 `head_first=True`。缩放因子默认取 `head_dim ** -0.5`。默认后端 `"piecewise"` 使用分段 FA Score，也可以在该后端设置 `fused=False` 使用 PyTorch 运算。

```python
spans = [(8, 72), (80, 144)]
with torch.inference_mode():
    out = block_causal_attention(query, key, value, spans=spans)
    out = block_causal_attention(query, key, value, spans=spans, backend="auto")
    out = block_causal_attention(query, key, value, spans=spans, backend="flex")
```

在 Ascend 950PR&950DT系列产品上 eager 推理中，auto 在**序列长度至少 28,000 且分段调用至少 8 次**时尝试 Flex。每个 span 和每个非空因果间隔各算一次，包括首尾间隔。该阈值由 950PR 的 BF16 数据标定。Flex 支持头维 128 的 FP16 和 BF16，auto 在条件不满足或缺少匹配的包内执行器时走 piecewise。显式指定 flex 会跳过性能阈值，输入不支持或缺少执行器时报错。推理时只加载预编译内核，算子执行错误会传给调用方。

### attention_forward_varlen

变长序列注意力前向计算接口，适用于同一 batch 内序列长度不一致的场景。

```python
from mindiesd import attention_forward_varlen
```

#### 函数签名

```python
attention_forward_varlen(
    q, k, v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=None,
    alibi_slopes=None,
    deterministic=None,
    return_attn_probs=None,
    block_table=None
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|q| `torch.Tensor` | 是 | - | 查询张量，3D，布局为 `[T, N, D]`（T 为所有序列 token 总数） |
|k| `torch.Tensor` | 是 | - | 键张量，3D，布局为 `[T, N, D]` |
|v| `torch.Tensor` | 是 | - | 值张量，3D，布局为 `[T, N, D]` |
|cu_seqlens_q| `torch.Tensor` | 是 | - | 查询序列的累积长度，1D 张量，形状为 `(batch_size + 1,)`，dtype 为 `torch.int32` |
|cu_seqlens_k| `torch.Tensor` | 是 | - | 键序列的累积长度，1D 张量，形状为 `(batch_size + 1,)`，dtype 为 `torch.int32` |
|max_seqlen_q| `int` | 否 | `None` | 预留参数 |
|max_seqlen_k| `int` | 否 | `None` | 预留参数 |
|dropout_p| `float` | 否 | `0.0` | Dropout 概率，当前仅支持 `0.0` |
|softmax_scale| `float` | 否 | `None` | 缩放因子，为 `None` 时自动取 `head_dim ** -0.5` |
|causal| `bool` | 否 | `False` | 是否使用因果注意力掩码 |
|window_size| `int` | 否 | `None` | 预留参数 |
|softcap| `float` | 否 | `None` | 预留参数 |
|alibi_slopes| `torch.Tensor` | 否 | `None` | 预留参数 |
|deterministic| `bool` | 否 | `None` | 预留参数 |
|return_attn_probs| `bool` | 否 | `None` | 预留参数 |
|block_table| `torch.Tensor` | 否 | `None` | 预留参数 |

#### 返回值

`torch.Tensor`：注意力计算结果，形状为 `(total, nheads, headdim)`。

#### 使用示例

```python
import torch
from mindiesd import attention_forward_varlen

q = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
k = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
v = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
cu_seqlens_q = torch.tensor([0, 2048, 4096, 6144, 8192], dtype=torch.int32, device="npu")
cu_seqlens_k = torch.tensor([0, 2048, 4096, 6144, 8192], dtype=torch.int32, device="npu")

out = attention_forward_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, causal=False)
```

#### 迁移指南

- 从 `flash_attn.flash_attn_varlen_func` 迁移时，接口参数基本一致，可直接替换调用。

### sparse_attention

稀疏注意力前向计算接口，支持 RainFusion（rf_v2 / rf_v3）和自适应块稀疏（ada_bsa）两种稀疏策略。

```python
from mindiesd import sparse_attention
```

#### 函数签名

```python
sparse_attention(
    q, k, v,
    attn_mask=None,
    scale=None,
    is_causal=False,
    head_num=1,
    input_layout="BNSD",
    inner_precise=0,
    sparse_type=None,
    txt_len=0,
    block_size=128,
    latent_shape_q=None,
    latent_shape_k=None,
    keep_sink=True,
    keep_recent=True,
    cdf_threshold=1.0,
    sparsity=0.0,
    precision="bf16",
    **kwargs
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|q| `torch.Tensor` | 是 | - | 查询张量，4D，布局由 `input_layout` 决定 |
|k| `torch.Tensor` | 是 | - | 键张量，4D，布局由 `input_layout` 决定 |
|v| `torch.Tensor` | 是 | - | 值张量，4D，布局由 `input_layout` 决定 |
|attn_mask| `torch.Tensor` | 否 | `None` | 注意力掩码，预留参数 |
|scale| `float` | 否 | `None` | 缩放因子，为 `None` 时自动取 `head_dim ** -0.5` |
|is_causal| `bool` | 否 | `False` | 是否使用因果注意力掩码 |
|head_num| `int` | 否 | `1` | 注意力头数量 |
|input_layout| `str` | 否 | `"BNSD"` | 张量布局，支持 `"BNSD"` 或 `"BSND"` |
|inner_precise| `int` | 否 | `0` | 计算精度模式：`0` 为高精度，`1` 为高性能。在Ascend 950PR&950DT系列产品上，`sparse_type`="rf_v3"需要`4`（在入口强制执行）。 |
|sparse_type| `str` | 否 | `None` | 稀疏类型，支持 `None`、`"rf_v2"`、`"rf_v3"`、`"ada_bsa"` |
|txt_len| `int` | 否 | `0` | 文本序列长度，仅在 `sparse_type`=`"rf_v2"`或`"rf_v3"` 时生效 |
|block_size| `int` | 否 | `128` | 块大小，当前仅支持 `128` |
|latent_shape_q| `list` | 否 | `None` | 查询的潜空间形状 `[t, h, w]`，`t*h*w = qseqlen`，仅在 `sparse_type`=`"rf_v2"`或`"rf_v3"` 时生效 |
|latent_shape_k| `list` | 否 | `None` | 键的潜空间形状 `[t, h, w]`，`t*h*w = kseqlen`，仅在 `sparse_type`=`"rf_v2"`或`"rf_v3"` 时生效 |
|keep_sink| `bool` | 否 | `True` | 是否保留 sink token，仅在 `sparse_type="ada_bsa"` 时生效 |
|keep_recent| `bool` | 否 | `True` | 是否保留 recent token，仅在 `sparse_type="ada_bsa"` 时生效 |
|cdf_threshold| `float` | 否 | `1.0` | CDF 阈值，仅在 `sparse_type="ada_bsa"` 时生效 |
|sparsity| `float` | 否 | `0.0` | 稀疏率，取值范围 `[0, 1]`，`0` 表示不使用稀疏算法 |
|precision| `str` | 否 | `"bf16"` | `sparse_type="rf_v3"` 的内核精度模式：`"bf16"`（默认）不量化，纯 BF16 稀疏注意力；`"mix"` EagleQBSA 混合精度（Q/K 分块 INT8 + V 逐通道 FP8）；`"fp8"` BSA FP8 路径（Hadamard 旋转 + 完整 FP8 块量化） |

#### 返回值

`torch.Tensor`：注意力计算结果，布局与输入一致。

#### 使用示例

```python
import torch
from mindiesd import sparse_attention

q = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
k = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
v = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)

out = sparse_attention(
    q, k, v,
    head_num=24,
    input_layout="BNSD",
    sparse_type="ada_bsa",
    sparsity=0.5
)
```

## 融合算子

融合算子系列接口提供昇腾高性能融合算子，涵盖位置编码、归一化和激活函数等基础计算。

| 接口名 | 类型 | 功能描述 |
|--------|------|----------|
| rotary_position_embedding | 函数 | 旋转位置编码（RoPE）融合算子 |
| apply_rotary_pos_emb | 函数 | 复用 PTA，融合并原地更新 query 和 key 的 RoPE 算子 |
| add_layer_norm | 函数 | 残差 Add 与 LayerNorm 融合算子 |
| add_rms_norm | 函数 | 残差 Add 与 RMSNorm 融合算子 |
| RMSNorm | 类 | RMS 归一化融合算子 |
| group_norm_silu | 函数 | GroupNorm 与 SiLU 融合算子 |
| fast_layernorm | 函数 | 高性能 LayerNorm 融合算子 |
| layernorm_scale_shift | 函数 | 自适应 LayerNorm（AdaLayerNorm）融合算子 |
| rms_norm_indexed_scale_shift_dynamic_mx_quant | 函数 | RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子 |
| indexed_gate_rms_norm_scale_shift_dynamic_mx_quant | 函数 | 索引门控残差 RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子 |
| split_qkv_norm_rope_concat | 函数 | Split QKV、Q/K RMSNorm、Partial RoPE 与可选 V 拷贝融合算子 |
| get_activation_layer | 函数 | 获取激活函数实例（含 NPU 加速版本） |
| transpose_dynamic_quant | 函数 | 转置 + 动态量化融合算子（FP8 输出，量化轴可配置） |

### rotary_position_embedding

旋转位置编码（RoPE）融合算子，将位置信息通过旋转矩阵注入到查询和键张量中。

```python
from mindiesd import rotary_position_embedding
```

#### 函数签名

```python
rotary_position_embedding(
    x, cos, sin,
    rotated_mode="rotated_half",
    head_first=False,
    fused=True
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|x| `torch.Tensor` | 是 | - | 查询或键张量，4D，支持布局 `[B,N,S,D]`、`[B,S,N,D]`、`[S,B,N,D]` |
|cos| `torch.Tensor` | 是 | - | 预计算的余弦频率张量，2D `[S,D]` 或 4D `[1,1,S,D]`/`[1,S,1,D]`/`[S,1,1,D]` |
|sin| `torch.Tensor` | 是 | - | 预计算的正弦频率张量，维度与 `cos` 一致 |
|rotated_mode| `str` | 否 | `"rotated_half"` | 旋转模式：`"rotated_half"` 为半旋转，`"rotated_interleaved"` 为交错旋转 |
|head_first| `bool` | 否 | `False` | 头维度是否在序列维度之前 |
|fused| `bool` | 否 | `True` | 是否使用融合算子 |

#### 返回值

`torch.Tensor`：应用了旋转位置编码的张量，形状与输入 `x` 一致。

#### 使用示例

```python
import torch
from mindiesd import rotary_position_embedding

x = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
cos = torch.randn(1, 4096, 1, 128, device="npu", dtype=torch.float16)
sin = torch.randn(1, 4096, 1, 128, device="npu", dtype=torch.float16)

out = rotary_position_embedding(x, cos, sin, rotated_mode="rotated_half", head_first=False, fused=True)
```

#### 旋转模式说明

- **rotated_half**：适用于 OpenSoraPlan、Stable Audio 等模型，将 `x` 拆分为前后两半进行旋转。
- **rotated_interleaved**：适用于 HunyuanDiT、OpenSora、Flux、CogVideoX 等模型，将 `x` 按相邻元素交错进行旋转。

### apply_rotary_pos_emb

将 query 和 key 两路 RoPE 计算融合，并原地更新这两个张量。此接口直接封装 `torch_npu.npu_apply_rotary_pos_emb`，不再单独注册 MindIE SD C++ 算子。

```python
from mindiesd import apply_rotary_pos_emb
```

也可以从 `mindiesd.layers` 导入同一个函数。

#### 函数签名

```python
apply_rotary_pos_emb(
    query, key, cos, sin,
    layout="BSND",
    rotary_mode="half"
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|query| `torch.Tensor` | 是 | - | NPU 查询张量，调用后原地覆盖 |
|key| `torch.Tensor` | 是 | - | NPU 键张量，调用后原地覆盖；注意力头数可与 query 不同 |
|cos| `torch.Tensor` | 是 | - | NPU 余弦缓存，形状需与所选布局兼容 |
|sin| `torch.Tensor` | 是 | - | NPU 正弦缓存，形状和数据类型与 `cos` 相同 |
|layout| `str` | 否 | `"BSND"` | `BSND`、`SBND`、`BNSD`、`TND` 之一，实际支持情况取决于设备和后端 |
|rotary_mode| `str` | 否 | `"half"` | `half`、`interleave`、`quarter` 之一，实际支持情况取决于设备和后端 |

各张量应位于同一 NPU，并使用相同数据类型。支持的浮点类型取决于设备和后端，见下方约束说明。包装层显式向 TorchNPU 传递 `layout`：本接口默认值是 `BSND`，不是 TorchNPU 的 `BSH`；本接口不接受 `BSH`。

`B` 表示批大小，`S` 表示序列长度，`Nq`/`Nk` 表示查询/键的注意力头数，`D` 表示每个头的维度（不是总隐藏维度），`T` 表示打包布局中的 token 数。query 和 key 除头数外的维度一致。不使用批维广播时，缓存形状如下：

| 布局 | query 形状 | key 形状 | `cos` / `sin` 形状 |
|------|------|------|------|
|BSND| `[B,S,Nq,D]` | `[B,S,Nk,D]` | `[B,S,1,D]` |
|SBND| `[S,B,Nq,D]` | `[S,B,Nk,D]` | `[S,B,1,D]` |
|BNSD| `[B,Nq,S,D]` | `[B,Nk,S,D]` | `[B,1,S,D]` |
|TND| `[T,Nq,D]` | `[T,Nk,D]` | `[T,1,D]` |

缓存的头维度为 1，沿注意力头广播。Ascend 950PR&950DT系列产品上缓存的批维度也可以为 1；Atlas 800I A2推理服务器/Atlas 800I A3超节点服务器上必须与输入批大小一致。与 `rotary_position_embedding` 不同，本接口不会自动把二维 `[S,D]` 缓存转换成所需形状。

#### 旋转模式

对 query 和 key 分别计算 `x * cos + rotate(x) * sin`。以下操作均沿最后一维进行：

- `half`：将 `x` 等分为两段 `[x1, x2]`，`rotate(x) = [-x2, x1]`。
- `interleave`：将每对相邻元素 `[a, b]` 旋转为 `[-b, a]`。
- `quarter`：将 `x` 等分为四段 `[x1, x2, x3, x4]`，`rotate(x) = [-x2, x1, -x4, x3]`。

`half` 和 `interleave` 要求 `D` 为偶数；`quarter` 要求 `D` 能被 4 整除。缓存的坐标配对方式必须与旋转模式及模型配置一致，同时仍须满足后端的形状和对齐限制。

#### 返回值与原地更新

`tuple[torch.Tensor, torch.Tensor]`：依次返回旋转后的 query 和 key。各输出的形状、数据类型、设备与对应输入相同，并且**与对应输入共享存储，不是独立副本**。

**调用会覆盖传入的 query 和 key。** 指向相同存储的别名或视图也会观察到更新。如果后续还需要未旋转的值，应在调用前克隆 query 和 key，或者把克隆后的张量传给此函数。对同一组张量再次调用，会再次施加 RoPE。

#### 设备与版本约束

本接口**仅支持 NPU**，没有 `fused` 开关，也没有 CPU/原生参考回退路径。安装的 `torch_npu` 必须提供 `npu_apply_rotary_pos_emb`，否则包装层抛出带升级提示的 `RuntimeError`。非法布局或模式名称会抛出 `ParametersInvalid`；张量及设备相关限制交由 TorchNPU/CANN 检查。

下表摘录 [CANN ApplyRotaryPosEmbV2 约束](https://gitcode.com/cann/ops-transformer/blob/master/posembedding/apply_rotary_pos_emb/docs/aclnnApplyRotaryPosEmbV2.md)中Atlas 800I A2推理服务器/Atlas 800I A3超节点服务器和Ascend 950PR&950DT系列产品的支持范围。这些是后端能力，不代表每个 TorchNPU/CANN 版本都已开放所有组合。

| 产品 | 布局 | 旋转模式 | 每头维度 `D` | 数据类型 |
|------|------|------|------|------|
| Atlas 800I A2推理服务器/Atlas 800I A3超节点服务器 | `BSND`、`TND` | `half` | 64 或 128 | `float16`、`bfloat16`、`float32` |
| Ascend 950PR&950DT系列产品 | `BSND`、`SBND`、`BNSD`、`TND` | `half`、`interleave`、`quarter` | 不超过 1024，且满足模式和后端限制 | `float16`、`bfloat16`、`float32` |

上表Atlas 800I A2推理服务器/Atlas 800I A3超节点服务器范围不包含 Atlas 200I/500 A2 推理产品，引用的 CANN 接口不支持这些产品。其他产品及版本差异请查阅 [TorchNPU接口文档](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-apply_rotary_pos_emb.md)与安装版本对应的 CANN 文档。通过 Python 包装层的布局/模式校验，不代表可以绕过上述限制。

当前 RoPE 回归用例已在 Ascend 950PR、`TorchNPU 2.9.0.post4`、CANN 9.1 上验证；这不代表已覆盖所有设备、版本、每头维度或布局/模式/数据类型组合。

#### 与 rotary_position_embedding 的区别

| 对比项 | `rotary_position_embedding` | `apply_rotary_pos_emb` |
|------|------|------|
| 输入与输出 | 一个 `x`，返回一个结果张量 | 同时输入 query 和 key，返回两个结果张量 |
| 输入修改 | 返回新结果，不覆盖 `x` | 原地覆盖 query/key，输出与输入共享存储 |
| TorchNPU 融合接口 | `torch_npu.npu_rotary_mul` | `torch_npu.npu_apply_rotary_pos_emb` |
| 模式参数 | `rotated_mode`：`rotated_half`、`rotated_interleaved` | `rotary_mode`：`half`、`interleave`、`quarter` |
| 布局处理 | 四维输入配合 `head_first`；自动调整支持的二维缓存 | 显式 `layout`，包括三维 `TND`；不自动调整缓存形状 |
| 参考实现 | 可通过 `fused=False` 使用 | 无，仅 NPU |

两者不能直接相互替换。迁移时除 RoPE 数学公式外，还必须核对输入是否修改、缓存形状、模式名称和设备支持范围。

#### 使用示例

示例使用 `BSND`、FP16 和 `D=64`。实际模型应使用其位置编码配置生成的余弦/正弦缓存。

```python
import torch
import torch_npu
from mindiesd import apply_rotary_pos_emb

query = torch.randn(2, 8, 6, 64, device="npu", dtype=torch.float16)
key = torch.randn(2, 8, 2, 64, device="npu", dtype=torch.float16)
angles = torch.randn(2, 8, 1, 32, device="npu", dtype=torch.float16)
angles = torch.cat((angles, angles), dim=-1)
cos, sin = angles.cos(), angles.sin()

query_out, key_out = apply_rotary_pos_emb(
    query, key, cos, sin, layout="BSND", rotary_mode="half"
)
assert query_out.data_ptr() == query.data_ptr()
assert key_out.data_ptr() == key.data_ptr()
```

### norm_rope_concat

融合 Q/K 归一化、RoPE 和可选 encoder 序列拼接；V 只参与拼接与布局转换。
通过 `from mindiesd import norm_rope_concat` 调用，仅支持同设备、同 dtype 的 NPU FP16/BF16/FP32 张量。
Q/K/V 为四维张量，B/N/D 一致，K/V 序列长度一致；D 为偶数且不超过 1024。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `input_layout` | `"BSND"` | Q/K/V 与非空 encoder 输入共用的布局，支持 BSND/BNSD |
| `output_layout` | `"BSND"` | 前三个输出的布局，支持 BSND/BNSD |
| `norm_type` | `0` | 0：无；1：LayerNorm；2：affine LayerNorm；3：RMSNorm；4：affine RMSNorm |
| `norm_added_type` | `0` | encoder Q/K 的归一化类型，取值同 `norm_type` |
| `rope_type` | `0` | 0：无；1：相邻通道配对；2：前后半区配对 |
| `concat_order` | `0` | 0：主分支在 encoder 前；1：主分支在 encoder 后 |
| `eps` | `1e-5` | 有限正数 |
| `is_training` | `False` | 是否写出适用的归一化统计量 |

`encoder_query/key/value` 可省略，其中 encoder K/V 必须成对提供。
主分支使用 `norm_query/key_weight/bias`，encoder 使用 `norm_added_query/key_weight/bias`，形状均为 `[D]`。
affine 模式要求对应 weight，affine LayerNorm 还要求 bias。
`rope_sin/cos` 必须成对提供，启用 RoPE 时必填，形状为 `[S_rope,D]`，只旋转拼接序列的前 S_rope 个位置。

```python
import torch
from mindiesd import norm_rope_concat

q = torch.randn(1, 17, 2, 128, device="npu", dtype=torch.bfloat16)
weight = torch.ones(128, device=q.device, dtype=q.dtype)
outputs = norm_rope_concat(
    q, q, q, norm_type=4,
    norm_query_weight=weight, norm_key_weight=weight,
    input_layout="BSND", output_layout="BNSD",
)
query_out, key_out, value_out = outputs[:3]
```

返回 11 个张量：前三个为 Q/K/V，随后为主 Q、主 K、encoder Q、encoder K 的 mean/rstd 各一对。
BSND 输出为 BNSD 存储上的转置视图，可能不连续；八个统计输出的布局不随 `output_layout` 改变，
仅在对应训练和归一化模式下保证数值有效。输入在接口内部转为连续 BSND，不改变 kernel 的布局契约。
非法参数抛出 `ParametersInvalid`，底层执行错误原样传播。

迁移旧版 BSND 输入、BNSD 输出调用时，显式指定 `output_layout="BNSD"`。
省略两个 layout 参数时，输入和输出均按 BSND 解释。

### split_qkv_norm_rope_concat

将 packed QKV 拆分、Q/K 逐 head RMSNorm、partial NeoX RoPE、尾段拼接和可选 V 拷贝融合到单个 Triton kernel。Q/K 归一化与旋转使用 FP32 计算，最终按输入 dtype 写回。

```python
from mindiesd import split_qkv_norm_rope_concat
```

该接口也可从 `mindiesd.layers` 导入。`torch.ops.mindiesd.split_qkv_norm_rope_concat` 返回新分配的 Q/K/V，并提供 fake/meta 实现；Python 封装保留可选 `v_out` 的零额外拷贝语义。

```python
split_qkv_norm_rope_concat(
    qkv, q_weight, k_weight, cos_sin_cache, positions,
    *, num_heads, head_dim, rope_dim, eps=1e-5, validate_values=False, v_out=None, out_dtype=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
```

- `qkv`: `[T, 3*N*D]`；`q_weight`/`k_weight`: `[D]`；`cos_sin_cache`: `[maxPos, R]`，行为 `concat(cos, sin)`；`positions`: int32 `[T]`。
- `N in [1,128]`；`D in [96,256]` 且为 8 的倍数；`R` 为偶数且 `R <= D`；`T=0` 合法。
- 所有张量必须同设备；`qkv`、权重、cache 和 `v_out` 连续，`positions` 为连续 int32。仅支持 bf16/fp16 和 Ascend NPU。
- 返回 `(q_out, k_out, v_out)`，形状均为 `[T,N,D]`；`v_out=None` 时第三项为 `None`。
- 默认 `validate_values=False`，仅执行元数据校验；调试或边界检查时显式设为 `True`，避免热路径扫描完整张量并触发 host 同步。
- A5 参考验证栈为 CANN 9.2.1、torch_npu 2.10.0.post7、triton-ascend 3.6.0.post2；A6 依赖可用的 Ascend 960DT。

---

### add_layer_norm

融合残差加法与 LayerNorm，并同时返回归一化结果和残差加法结果。

```python
from mindiesd import add_layer_norm
```

#### 函数签名

```python
add_layer_norm(
    x, residual, weight, bias,
    eps=1e-5,
    fused=True
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|x| `torch.Tensor` | 是 | - | 输入张量，维度范围为 2~8 |
|residual| `torch.Tensor` | 是 | - | 残差张量，形状、数据类型和设备与 `x` 一致 |
|weight| `torch.Tensor` | 是 | - | 一维权重，长度等于 `x` 的最后一维 |
|bias| `torch.Tensor` | 是 | - | 一维偏置，形状与 `weight` 一致 |
|eps| `float` | 否 | `1e-5` | 有限正数，用于保证数值稳定性 |
|fused| `bool` | 否 | `True` | `True` 时使用 NPU 融合算子；`False` 时使用 PyTorch 参考实现 |

`x`、`residual`、`weight` 和 `bias` 支持 `float16`、`bfloat16` 和 `float32`。融合模式仅支持 NPU 张量。

#### 返回值

`tuple[torch.Tensor, torch.Tensor]`：依次返回归一化结果和 `x + residual`，两个张量的形状、数据类型和设备均与 `x` 一致。

#### 使用示例

```python
import torch
from mindiesd import add_layer_norm

x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
residual = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float16)
bias = torch.zeros(1024, device="npu", dtype=torch.float16)
out, residual_out = add_layer_norm(x, residual, weight, bias)
```

### add_rms_norm

融合残差加法与 RMSNorm，并同时返回归一化结果和残差加法结果。

```python
from mindiesd import add_rms_norm
```

#### 函数签名

```python
add_rms_norm(
    x, residual, weight,
    eps=1e-6,
    fused=True
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|x| `torch.Tensor` | 是 | - | 输入张量，维度范围为 2~8 |
|residual| `torch.Tensor` | 是 | - | 残差张量，形状、数据类型和设备与 `x` 一致 |
|weight| `torch.Tensor` | 是 | - | 一维权重，长度等于 `x` 的最后一维 |
|eps| `float` | 否 | `1e-6` | 有限正数，用于保证数值稳定性 |
|fused| `bool` | 否 | `True` | `True` 时使用 NPU 融合算子；`False` 时使用 PyTorch 参考实现 |

`x`、`residual` 和 `weight` 支持 `float16`、`bfloat16` 和 `float32`。融合模式仅支持 NPU 张量。

#### 返回值

`tuple[torch.Tensor, torch.Tensor]`：依次返回归一化结果和 `x + residual`，两个张量的形状、数据类型和设备均与 `x` 一致。

#### 使用示例

```python
import torch
from mindiesd import add_rms_norm

x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
residual = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float16)
out, residual_out = add_rms_norm(x, residual, weight)
```

### RMSNorm

RMS 归一化融合算子，等效于 T5LayerNorm，不涉及均值计算，专注于输入张量的根均方值。

```python
from mindiesd import RMSNorm
```

#### 类签名

```python
RMSNorm(hidden_size, eps=1e-6)
```

#### 构造参数

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|hidden_size| `int` | 是 | - | 隐藏层维度大小 |
|eps| `float` | 否 | `1e-6` | 数值稳定性参数 |

#### forward 方法

```python
forward(hidden_states, if_fused=True) -> torch.Tensor
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|hidden_states| `torch.Tensor` | 是 | - | 输入张量，维度范围为 2~8 |
|if_fused| `bool` | 否 | `True` | 是否使用 NPU 融合算子 |

#### 使用示例

```python
import torch
from mindiesd import RMSNorm

norm = RMSNorm(1024, eps=1e-6)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
out = norm(x)
```

### group_norm_silu

将 GroupNorm 和 SiLU 合并为一次 TorchNPU 融合算子调用，适用于 NCHW 等 channel-first 张量。

```python
from mindiesd import group_norm_silu
```

#### 函数签名

```python
group_norm_silu(input, weight, bias, group, eps=1e-5) -> torch.Tensor
```

`weight` 和 `bias` 可传入 `None`。输入维度须为 2~8，通道数（第 1 维）须能被 `group` 整除。算子支持的数据类型和设备范围由安装的 TorchNPU/CANN 版本决定。本接口仅支持 NPU，不提供 CPU 回退。

#### 使用示例

```python
import torch
from mindiesd import group_norm_silu

x = torch.randn(2, 320, 32, 32, device="npu", dtype=torch.float16)
weight = torch.ones(320, device="npu", dtype=x.dtype)
bias = torch.zeros(320, device="npu", dtype=x.dtype)
out = group_norm_silu(x, weight, bias, group=32, eps=1e-5)
```

在使用 `torch.compile(..., backend=MindieSDBackend())` 时，编译后端会自动融合支持的 `GroupNorm → SiLU` 图模式。

### fast_layernorm

高性能 LayerNorm 融合算子，支持多种计算精度模式。

```python
from mindiesd import fast_layernorm
```

#### 函数签名

```python
fast_layernorm(
    norm, x,
    impl_mode=0,
    fused=True
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|norm| `torch.nn.LayerNorm` | 是 | - | PyTorch LayerNorm 实例 |
|x| `torch.Tensor` | 是 | - | 输入张量，3D，布局为 `[B,S,H]` |
|impl_mode| `int` | 否 | `0` | 计算模式：`0`为高精度、`1`为高性能、`2`为float16 模式（仅当所有输入均为 float16 时可用） |
|fused| `bool` | 否 | `True` | 是否使用融合算子，`False` 时回退到标准 `torch.nn.LayerNorm` 计算 |

#### 返回值

`torch.Tensor`：LayerNorm 计算结果，形状与输入 `x` 一致。

#### 使用示例

```python
import torch
import torch.nn as nn
from mindiesd import fast_layernorm

norm = nn.LayerNorm(1024, eps=1e-5)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)

out = fast_layernorm(norm, x, impl_mode=0, fused=True)
```

### layernorm_scale_shift

自适应 LayerNorm（AdaLayerNorm）融合算子，在 LayerNorm 基础上添加自适应缩放和偏移。

计算公式：`out = layernorm(x) * (1 + scale) + shift`

```python
from mindiesd import layernorm_scale_shift
```

#### 函数签名

```python
layernorm_scale_shift(
    layernorm, x, scale, shift,
    fused=True
) -> torch.Tensor
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|layernorm| `torch.nn.LayerNorm` | 是 | - | PyTorch LayerNorm 实例 |
|x| `torch.Tensor` | 是 | - | 输入张量，3D，布局为 `[B,S,H]` |
|scale| `torch.Tensor` | 是 | - | 自适应缩放参数，2D `[B,H]` 或 3D `[B,1,H]` |
|shift| `torch.Tensor` | 是 | - | 自适应偏移参数，2D `[B,H]` 或 3D `[B,1,H]` |
|fused| `bool` | 否 | `True` | 是否使用融合算子 |

#### 返回值

`torch.Tensor`：AdaLayerNorm 计算结果，形状与输入 `x` 一致。

#### 使用示例

```python
import torch
import torch.nn as nn
from mindiesd import layernorm_scale_shift

norm = nn.LayerNorm(1024, eps=1e-5)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
scale = torch.randn(2, 1024, device="npu", dtype=torch.float16)
shift = torch.randn(2, 1024, device="npu", dtype=torch.float16)

out = layernorm_scale_shift(norm, x, scale, shift, fused=True)
```

#### 约束条件

- `x` 的最后一维必须与 `scale`、`shift` 的最后一维相等。
- 若 `scale` 或 `shift` 为 3D 张量，则第二维必须为 1 或与 `x` 的第二维（序列长度）相等。

### rms_norm_indexed_scale_shift_dynamic_mx_quant

融合 RMSNorm、索引 AdaLN 仿射与动态 MX（Microscaling）量化（DynamicMxQuant），将 AdaLN 块内“归一化 → 自适应调制 → 量化”三步合并为一次调用，直接产出量化激活与块缩放。

计算公式：

1. `x_norm = rms_norm(x, weight, eps)`
2. `fused = x_norm * (1 + scale[indices]) + shift[indices]`
3. `y, mxscale = dynamic_mx_quant(fused, dst_type, block_size=32)`

走单 kernel 路径时，调制结果直接在寄存器内参与量化。走两段执行路径时，先把调制结果写回 HBM 临时张量，再由量化算子读入。两条路径均返回量化值 `y` 和块缩放 `mxscale`。若调用方还需要 AdaLN 的浮点激活，应使用 `rms_norm_indexed_scale_shift`。

```python
from mindiesd import rms_norm_indexed_scale_shift_dynamic_mx_quant
```

#### 函数签名

```python
rms_norm_indexed_scale_shift_dynamic_mx_quant(
    x, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn"
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| `x` | `torch.Tensor` | 是 | - | 输入激活，2D `[rows, hidden]`，支持 `bfloat16` 与 `float16` |
| `weight` | `torch.Tensor` | 是 | - | RMSNorm 权重，1D `[hidden]`，dtype 与 `x` 一致 |
| `shift` | `torch.Tensor` | 是 | - | 索引 AdaLN 偏移，2D `[conditions, hidden]`，dtype 与 `x` 一致 |
| `scale` | `torch.Tensor` | 是 | - | 索引 AdaLN 缩放，2D `[conditions, hidden]`，dtype 与 `x` 一致 |
| `indices` | `torch.Tensor` | 是 | - | 每行对应的条件索引，1D `[rows]`，`int32` 或 `int64` |
| `eps` | `float` | 否 | `1e-6` | RMSNorm 方差中使用的有限正数 |
| `dst_type` | `str` | 否 | `"float8_e4m3fn"` | MX 输出类型，支持 `"float8_e4m3fn"`、`"float8_e5m2"`、`"float4_e2m1fn_x2"`、`"float4_e1m2fn_x2"`，同时接受别名 `"float4_e2m1"` 与 `"float4_e1m2"` |

#### 返回值

返回二元组 `(y, mxscale)`：

| 返回值 | 类型 | 说明 |
|--------|------|------|
| `y` | `torch.Tensor` | 量化结果。FP8 输出为 `[rows, hidden]`；FP4 输出为 `[rows, hidden // 2]` 的打包 `uint8` |
| `mxscale` | `torch.Tensor` | `float8_e8m0fnu` 的 32 元素块缩放，形状 `[rows, ceil(groups / 2), 2]` |

#### 使用示例

```python
import torch
from mindiesd import rms_norm_indexed_scale_shift_dynamic_mx_quant

rows, hidden, conditions = 1024, 2048, 8
x = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
weight = torch.randn(hidden, device="npu", dtype=torch.bfloat16)
shift = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
scale = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
indices = torch.randint(0, conditions, (rows,), device="npu", dtype=torch.int32)

y, mxscale = rms_norm_indexed_scale_shift_dynamic_mx_quant(
    x, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
)
```

#### 约束条件

- `x` 必须为 2D，`weight` 必须为 1D 且长度等于 `hidden`，`shift` 与 `scale` 形状必须同为 `[conditions, hidden]`，且 `conditions > 0`。
- `x`、`weight`、`shift`、`scale` 的 dtype 必须一致，仅支持 `bfloat16` 与 `float16`；`indices` 支持 `int32`/`int64`，形状必须严格为 `[rows]`，每个索引必须满足 `0 <= index < conditions`。
- 非法索引会在设备侧被拦截，并在后续 NPU 同步时报告设备错误；算子不会为索引范围检查执行主机同步。
- 所有输入必须位于同一 device。
- `dst_type` 必须为上述四种取值之一；MXFP4 输出要求 `hidden` 为偶数。
- 需要在支持 Triton 的昇腾 NPU 环境运行。

### indexed_gate_rms_norm_scale_shift_dynamic_mx_quant

融合索引门控残差、RMSNorm、索引 AdaLN 仿射与动态 MX（Microscaling）量化（DynamicMxQuant），将“门控残差 → 归一化 → 自适应调制 → 量化”合并为一次调用。

计算公式：

1. `updated = residual + gate[indices] * branch`
2. `modulated = rms_norm(updated, weight, eps) * (1 + scale[indices]) + shift[indices]`
3. `y, mxscale = dynamic_mx_quant(modulated, dst_type, block_size=32)`

```python
from mindiesd import indexed_gate_rms_norm_scale_shift_dynamic_mx_quant
```

#### 函数签名

```python
indexed_gate_rms_norm_scale_shift_dynamic_mx_quant(
    residual, gate, branch, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| `residual` | `torch.Tensor` | 是 | - | 输入残差，2D `[rows, hidden]`，支持 `bfloat16` 或 `float16` |
| `gate` | `torch.Tensor` | 是 | - | 门控权重，2D `[conditions, hidden]`，dtype 与 `residual` 一致 |
| `branch` | `torch.Tensor` | 是 | - | 分支激活，2D `[rows, hidden]`，dtype 与 `residual` 一致 |
| `weight` | `torch.Tensor` | 是 | - | RMSNorm 权重，1D `[hidden]`，dtype 与 `residual` 一致 |
| `shift` | `torch.Tensor` | 是 | - | 索引 AdaLN 偏移，2D `[conditions, hidden]`，dtype 与 `residual` 一致 |
| `scale` | `torch.Tensor` | 是 | - | 索引 AdaLN 缩放，2D `[conditions, hidden]`，dtype 与 `residual` 一致 |
| `indices` | `torch.Tensor` | 是 | - | 每行对应的条件索引，1D `[rows]`，`int32` 或 `int64` |
| `eps` | `float` | 否 | `1e-6` | RMSNorm 方差中使用的有限正数 |
| `dst_type` | `str` | 否 | `"float8_e4m3fn"` | MX 输出类型，支持 `"float8_e4m3fn"`、`"float8_e5m2"`、`"float4_e2m1fn_x2"`、`"float4_e1m2fn_x2"`，同时接受别名 `"float4_e2m1"`、`"float4_e2m1fn"`、`"float4_e1m2"` 与 `"float4_e1m2fn"` |

#### 返回值

返回二元组 `(y, mxscale)`：

| 返回值 | 类型 | 说明 |
|--------|------|------|
| `y` | `torch.Tensor` | 量化结果。FP8 输出为 `[rows, hidden]`；FP4 输出为 `[rows, hidden // 2]` 的打包 `uint8` |
| `mxscale` | `torch.Tensor` | `float8_e8m0fnu` 的 32 元素块缩放，形状 `[rows, ceil(groups / 2), 2]` |

#### 使用示例

```python
import torch
from mindiesd import indexed_gate_rms_norm_scale_shift_dynamic_mx_quant

rows, hidden, conditions = 1024, 2048, 8
residual = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
gate = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
branch = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
weight = torch.randn(hidden, device="npu", dtype=torch.bfloat16)
shift = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
scale = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
indices = torch.randint(0, conditions, (rows,), device="npu", dtype=torch.int32)

y, mxscale = indexed_gate_rms_norm_scale_shift_dynamic_mx_quant(
    residual, gate, branch, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
)
```

#### 约束条件

- `residual` 与 `branch` 形状一致且必须为 2D `[rows, hidden]`；`gate`、`shift`、`scale` 形状一致且为 2D `[conditions, hidden]`；`weight` 为 1D 且长度等于 `hidden`。
- `residual`、`gate`、`branch`、`weight`、`shift`、`scale` 的 dtype 必须一致，支持 `bfloat16` 或 `float16`；`indices` 支持 `int32`/`int64`，元素个数必须等于 `rows`。
- 所有输入必须位于同一 device。
- `dst_type` 必须为上述取值之一；MXFP4 输出要求 `hidden` 为偶数。
- 需要在支持 Triton 的昇腾 NPU 环境运行。
- 算子内部按输入形状选择“单 kernel 融合实现”或“Triton 调制 kernel + `npu_dynamic_mx_quant` 链式实现”，两条实现路径结果逐字节一致。待 Triton 支持 AscendC 量化指令后统一走融合实现。

### get_activation_layer

获取指定类型的激活函数实例，部分激活函数提供 NPU 加速版本。

```python
from mindiesd import get_activation_layer
```

#### 函数签名

```python
get_activation_layer(act_type: str) -> nn.Module
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|act_type| `str` | 是 | - | 激活函数名称，不区分大小写 |

#### 支持的激活函数

| 名称 | 对应实现 | 说明 |
|------|----------|------|
|"swish"| `nn.SiLU` | Swish 激活函数 |
|"silu"| `nn.SiLU` | SiLU 激活函数（与 swish 等价） |
|"mish"| `nn.Mish` | Mish 激活函数 |
|"gelu"| `GELU` | 标准 GELU |
|"relu"| `nn.ReLU` | ReLU 激活函数 |
|"gelu-tanh"| `GELU(approximate="tanh")` | tanh 近似 GELU |
|"gelu-fast"| `GELU(approximate="fast")` | 快速 GELU，使用 NPU 的 `npu_fast_gelu` 算子加速 |

#### 返回值

`nn.Module`：对应激活函数的实例。

#### 使用示例

```python
from mindiesd import get_activation_layer

act = get_activation_layer("gelu-fast")
out = act(hidden_states)
```

### transpose_dynamic_quant

融合转置与动态量化的算子，等价于 `Transpose + DynamicQuantV2 + Transpose` 小算子链：沿量化轴按组对称动态量化，输出 FP8 量化结果与每组缩放系数。两次转置折叠进索引寻址，无额外转置拷贝。

```python
from mindiesd import transpose_dynamic_quant
```

#### 函数签名

```python
transpose_dynamic_quant(
    x, smooth_scales, axis
) -> tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| x | `torch.Tensor` | 是 | - | 输入张量，ND，`float16` 或 `bfloat16`，至少 2 维 |
| smooth_scales | `torch.Tensor` | 否 | `None` | 平滑缩放系数，`None` 表示不使用；1-D 且长度等于量化轴长 `x.shape[axis]`，沿量化轴逐元素乘（对齐官方 `aclnnDynamicQuantV2` 的 `smoothScalesOptional` 约束），dtype 与 `x` 一致，且与 `x` 位于同一设备 |
| axis | `int` | 是 | - | 量化轴（组内求 max 的轴），任意轴均支持（含负轴） |

#### 返回值

`tuple[torch.Tensor, torch.Tensor]`：

- `y`：量化输出，`float8_e4m3fn`，形状与布局均与 `x` 一致
- `scale`：每组缩放系数，`float32`，形状为 `x` 去掉 `axis` 维

#### 使用示例

```python
import torch
from mindiesd import transpose_dynamic_quant

x = torch.randn(14, 224905, 128, device="npu", dtype=torch.bfloat16)
y, scale = transpose_dynamic_quant(x, None, 1)
# y: [14, 224905, 128] float8_e4m3fn（与 x 同布局）
# scale: [14, 128] float32
```

#### 约束说明

- 输入张量须位于昇腾 NPU，元素数不超过 2^31 - 1（int32 索引上限）
- `smooth_scales` 与 `x` 必须位于同一设备
- 量化公式：`scale = max(|x * smooth|) / 448`，`y = fp8_rn(x * smooth / scale)`；乘积在 fp32 域完成、商单次 RN 舍入到 fp8_e4m3fn，与 `aclnnDynamicQuantV2` 逐位一致；全零组输出 `scale = 0`、`y = 0`
- 算子依赖 Triton-Ascend；环境不可用时调用直接抛出 `RuntimeError`，无 CPU 回退实现

#### 语义说明

`smooth_scales` 为 1-D、长度等于量化轴长（`x.shape[axis]`），沿量化轴逐元素乘——与官方 `aclnnDynamicQuantV2` 文档对 `smoothScalesOptional` 的约束一致（1-D，shape 与 DQ 输入的最后一维相同，融合链中该维即原输入的量化轴）。组内每个元素乘以各自的 smooth 系数后再取绝对值最大值得到 `scale`，因此 smooth 系数随量化轴下标变化；该约定对任意 `axis` 取值一致，无需按轴区分。

### Linear

自定义线性层，与 PyTorch 的 `nn.Linear` 用法一致，但新增 `op_type` 参数用于选择底层算子实现。

```python
from mindiesd import Linear
```

#### 构造参数

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|in_features| `int` | 是 | - | 输入特征维度 |
|out_features| `int` | 是 | - | 输出特征维度 |
|bias| `bool` | 否 | `True` | 是否使用偏置 |
|device| `str` | 否 | `None` | 权重存储设备 |
|dtype| `torch.dtype` | 否 | `None` | 权重数据类型 |
|op_type| `str` | 否 | `"matmulv2"` | 算子类型，支持 `"matmulv2"`、`"batchmatmulv2"`、`"batchmatmulv3"` |

#### forward

```python
forward(input) -> torch.Tensor
```

| 参数 | 类型 | 必选 | 说明 |
|------|------|------|------|
|input| `torch.Tensor` | 是 | 输入张量，最后一维须等于 `in_features` |

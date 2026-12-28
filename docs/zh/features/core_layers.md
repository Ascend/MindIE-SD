<!-- markdownlint-configure-file { "MD024": { "siblings_only": true } } -->
# 核心加速API

本文档描述 `mindiesd` 包通过 `layers` 模块对外暴露的接口。除单独说明导入路径的接口外，可通过 `from mindiesd import <接口名>` 直接导入使用。

## FA 系列

FA（Flash Attention）系列接口提供昇腾亲和的注意力计算能力，涵盖标准注意力、变长序列注意力和稀疏注意力场景。

| 接口名 | 类型 | 功能描述 |
|--------|------|----------|
| attention_forward | 函数 | 标准注意力前向计算，支持自动算子寻优 |
| block_causal_attention | 函数 | 在因果序列中对指定区间计算双向自注意力 |
| attention_forward_varlen | 函数 | 变长序列注意力前向计算 |
| sparse_attention | 函数 | 稀疏注意力前向计算，支持 rf_v2 / rf_v3 / ada_bsa 稀疏策略 |
| sol_attn | 函数 | 在 KV 块上结合精确与近似计算的非因果 BF16 自注意力 |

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
    *,
    fused_preprocess=False,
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
|fused_preprocess| `bool` | 否 | `False` | 仅限关键字传参。选中 LaserAttention 时，设为 `True` 可尝试复用原生 `la_preprocess` 融合 BSND 输入的布局转换和序列补齐：默认支持头维 128 的 FP16 输入；当已安装的原生 `la_preprocess` 支持显式输出类型时，同时支持 BF16（保留 Q/K 为 BF16、仅转 V 为 FP16）及头维 256（BF16 且头维 256 时头数需不超过 122）。均要求输入连续、存储偏移量为单个 token 的元素数（`N × D`）的整数倍（含 0）、无需梯度且未处于图捕获状态；不满足条件时沿用原预处理。该参数不改变算子选择规则。 |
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
|cu_seqlens_q| `list[int]` | 是 | - | 查询序列的累积边界，长度为 `batch_size + 1`，首项为 0 |
|cu_seqlens_k| `list[int]` | 是 | - | 键序列的累积边界，长度为 `batch_size + 1`，首项为 0 |
|max_seqlen_q| `int` | 否 | `None` | 预留，必须为 `None` |
|max_seqlen_k| `int` | 否 | `None` | 预留，必须为 `None` |
|dropout_p| `float` | 否 | `0.0` | Dropout 概率，当前仅支持 `0.0` |
|softmax_scale| `float` | 否 | `None` | 缩放因子，为 `None` 时自动取 `head_dim ** -0.5` |
|causal| `bool` | 否 | `False` | 是否使用因果注意力掩码 |
|window_size| `int` | 否 | `None` | 预留，必须为 `None` |
|softcap| `float` | 否 | `None` | 预留，必须为 `None` |
|alibi_slopes| `torch.Tensor` | 否 | `None` | 预留，必须为 `None` |
|deterministic| `bool` | 否 | `None` | 预留，必须为 `None` |
|return_attn_probs| `bool` | 否 | `None` | 预留，必须为 `None` |
|block_table| `torch.Tensor` | 否 | `None` | 预留，必须为 `None` |

#### 返回值

`torch.Tensor`：注意力计算结果，形状为 `(total, nheads, headdim)`。

#### 使用示例

```python
import torch
from mindiesd import attention_forward_varlen

q = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
k = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
v = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
cu_seqlens_q = [0, 2048, 4096, 6144, 8192]
cu_seqlens_k = [0, 2048, 4096, 6144, 8192]

out = attention_forward_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, causal=False)
```

#### 迁移指南

- 从 `flash_attn.flash_attn_varlen_func` 迁移时，累积长度张量需转为 Python 整数列表；包括 `max_seqlen_q`、`max_seqlen_k` 在内的预留参数须省略或传 `None`。

### sparse_attention

稀疏注意力前向计算接口，支持 RainFusion（rf_v2 / rf_v3）和自适应块稀疏（ada_bsa）两种稀疏策略。

选择 Eagle 后端（`bsa_backend="eagle"` 或 `exec_kernel="eagle_bsa"`）时，精度仅支持 `bf16`、`fp16`、`mix`。各精度的含义和硬件要求见[稀疏注意力指南](sparse.md)。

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
    video_spans=None,
    keep_sink=True,
    keep_recent=True,
    cdf_threshold=1.0,
    sparsity=0.0,
    precision="bf16",
    mxfp4_dst_type_max=0.0,
    mxfp4_scale_alg=None,
    bsa_backend=None,
    exec_kernel=None,
    pre_rearranged=False,
    image_spans=None,
    image_sparsity=None,
    *,
    num_key_value_heads=None,
    return_lse=False,
    **kwargs
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

#### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|q| `torch.Tensor` | 是 | - | 查询张量，4D，布局由 `input_layout` 决定 |
|k| `torch.Tensor` | 是 | - | 键张量，4D，布局由 `input_layout` 决定 |
|v| `torch.Tensor` | 是 | - | 值张量，4D，布局由 `input_layout` 决定 |
|attn_mask| `torch.Tensor` | 否 | `None` | 注意力掩码，预留参数 |
|scale| `float` | 否 | `None` | 缩放因子，为 `None` 时自动取 `head_dim ** -0.5` |
|is_causal| `bool` | 否 | `False` | 是否使用因果注意力掩码，仅在 `ada_bsa` 时生效 |
|head_num| `int` | 否 | `1` | 注意力头数量 |
|input_layout| `str` | 否 | `"BNSD"` | 张量布局，支持 `"BNSD"` 或 `"BSND"` |
|inner_precise| `int` | 否 | `0` | `0` 为高精度，`1` 为高性能。Ascend 950 的 RF-v3 使用 `4`，配套算子支持时 Eagle INT8 Q/K 也可选 `6`。 |
|sparse_type| `str` | 否 | `None` | 稀疏类型，支持 `None`、`"rf_v2"`、`"rf_v3"`、`"ada_bsa"` |
|txt_len| `int` | 否 | `0` | `rf_v2` 或 `rf_v3` 的文本前缀长度。提供 `video_spans` 时必须为 `0` |
|block_size| `int` | 否 | `128` | 块大小，当前仅支持 `128` |
|latent_shape_q| `list` | 条件必填 | `None` | 传统 `rf_v2`、`rf_v3` 单视频布局不传 `video_spans` 时使用的网格 `[t, h, w]`，乘积仅计视频 token。GQA、显式设置 `num_key_value_heads` 或 LSE 时禁止传入此网格。 |
|latent_shape_k| `list` | 否 | `None` | 传统单视频布局的可选 Key 网格。原生 `rf_v2` 始终使用 `latent_shape_q`，传统 `rf_v3` 默认取该值。GQA、显式设置 `num_key_value_heads` 或 LSE 时禁止传入此网格。 |
|video_spans| `list` | 条件必填 | `None` | 视频区间列表，每项含 `start` 和 `latent_shape=[T, H, W]`。GQA、显式设置 `num_key_value_heads` 或 LSE 时，若 `sparsity > 0` 则必须提供此参数，零稀疏率下省略可保留原序。传入区间时禁用两个网格，保持 `txt_len=0`。 |
|image_spans| `list` | 否 | `None` | 参考图区间，需同时提供 `video_spans` 和 `image_sparsity`。支持 GQA。 |
|image_sparsity| `float` | 否 | `None` | 参考图独立稀疏率，范围为 `[0, 1]`，需同时提供 `image_spans`。 |
|keep_sink| `bool` | 否 | `True` | 是否保留 sink token，仅在 `sparse_type="ada_bsa"` 时生效 |
|keep_recent| `bool` | 否 | `True` | 是否保留 recent token，仅在 `sparse_type="ada_bsa"` 时生效 |
|cdf_threshold| `float` | 否 | `1.0` | CDF 阈值，仅在 `sparse_type="ada_bsa"` 时生效 |
|sparsity| `float` | 否 | `0.0` | RainFusion 的 top-k KV 块选择目标丢弃比例，取值范围为 `[0, 1)`。设置为 `0` 时保留全部视频块，参考图受 `image_sparsity` 单独控制。文本块和受保护的首帧块会额外保持稠密，实际丢弃比例可能更低 |
|precision| `str` | 否 | `"bf16"` | RF-v3 的执行精度，可选 `bf16`、`fp16`、`mix`、`fp8`、`mxfp8`、`mxfp4` |
|bsa_backend| `str` | 否 | `None` | 可选的 RF-v3 后端。省略时由 MindIE SD 选择。使用 GQA、显式 K/V 头数、LSE 或无布局 RF-v3 时，A2/A3 的 BF16 使用 CANN BSA，950 的 mix 使用 Eagle EQBSA。显式指定冲突后端会报错。旧调用的选择规则保持不变。 |
|num_key_value_heads| `int` | 否 | `None` | RainFusion 的 K/V 头数。默认从 K 推断，必须整除 `head_num`。 |
|return_lse| `bool` | 否 | `False` | 请求同一次 BSA 计算产生的 FP32 对数归一化因子。 |

在 Ascend 950 上直接调用 `torch.ops.mindiesd.eagle_quant_block_sparse_attention` 时，若 Q、K 为 INT8 且 V 为 FP8 E4M3，可通过 `inner_precise` 选择写入 PV 的概率编码。
默认值 `4` 保留原有近似计算。`6` 采用两次 FP16 乘法，保留零和次正规数，中点远离零。
两档共用相同的行和与 LSE 计算。`sparse_attention` 的参数限制保持不变。

#### 返回值

默认返回与 Q 布局相同的单个张量。指定 `return_lse=True` 时返回 `(out, lse)`。FP32 张量 `lse[1, Hq, T]` 为各查询行在相同可见键上的指数和的自然对数。两个结果均按原 token 顺序返回。适用条件和示例见 [RainFusion](sparse.md)。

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

#### EQBSA 算子的可学习 Sink

在 Ascend 950 上，可向底层算子 `torch.ops.mindiesd.eagle_quant_block_sparse_attention` 传入可选的 `learnable_sink`。这个参数为每个 Query 头提供一个额外的 softmax logit，其对应的 Value 为零。它与 `sparse_attention` 中保留已有 token 的 `keep_sink` 相互独立。

- 使用 QMode1、BNSD、D128、INT8 Q/K、FP8 E4M3 V、BF16 输出，设置 `inner_precise=4` 和 `softmax_lse_flag=0`。插件和算子需配套构建。
- `learnable_sink` 是与 Query 同设备的 FP32 张量，形状为 `[Hq]`。在 GQA 中，共享同一 KV 头的各 Query 头可使用不同的 logit。传入全零张量仍会改变归一化分母。省略或传入 `None` 保留原有计算。
- 算子在最后一个 KV 块更新分母。对同一掩码下的原始输出和自然对数 LSE，融合结果等价于 `out * sigmoid(lse - learnable_sink[None, :, None, None])`。只读取第一个返回值，无需再次缩放。关闭 LSE 时，第二个返回值不含有效数据。

### sol_attn

在使用 CANN 9 或更高版本的 Ascend 910B 和 950 上，Sol-Attn 接收同一张 NPU 上的连续 BF16 张量 `q`、`k`、`v`，三者均为 BSND 布局，形状为 `[B, T, H, 128]`。算子对选中的 64 token KV 块执行精确注意力，对其余块使用块摘要。

准备和注意力计算在一次 kernel 下发内完成，路由数据存放在内部 workspace。

`scale` 默认为 `128**-0.5`。`tau` 默认为 `1.0`，控制基于对角统计量的路由阈值。`sink_tokens` 默认为零，取正值时，与指定 token 区间相交的 KV 块均参与精确计算。`sink_start` 指定该区间的起点，默认为 `T - sink_tokens`。

输出的形状和数据类型与 `q` 一致。设置 `return_lse=True` 时，同时返回形状为 `[B, H, T]` 的 FP32 以 2 为底的 log-sum-exp。

```python
from mindiesd import sol_attn

out, lse = sol_attn(q, k, v, return_lse=True)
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
| channel_rms_norm_act | 函数 | 沿通道归一化，可选融合 SiLU 或 ReLU |
| group_norm_silu | 函数 | GroupNorm 与 SiLU 融合算子 |
| dist_group_norm | 函数 | 跨空间分片的 VAE GroupNorm，支持融合 SiLU |
| fast_layernorm | 函数 | 高性能 LayerNorm 融合算子 |
| layernorm_scale_shift | 函数 | 自适应 LayerNorm（AdaLayerNorm）融合算子 |
| rms_norm_indexed_scale_shift_dynamic_mx_quant | 函数 | RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子 |
| indexed_gate_rms_norm_scale_shift_dynamic_mx_quant | 函数 | 索引门控残差 RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子 |
| split_qkv_norm_rope_concat | 函数 | Split QKV、Q/K RMSNorm、Partial RoPE 与可选 V 拷贝融合算子 |
| get_activation_layer | 函数 | 获取激活函数实例（含 NPU 加速版本） |
| transpose_dynamic_quant | 函数 | 转置 + 动态量化融合算子（FP8 输出，量化轴可配置） |
| [mla_prolog_no_absorb_mc2](#mla_prolog_no_absorb_mc2) | 函数 | 双卡融合 MLA 投影、RMSNorm、RoPE 和压缩 KV 的 AllGather |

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

norm = RMSNorm(1024, eps=1e-6).to(device="npu", dtype=torch.float16)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
out = norm(x)
```

### channel_rms_norm_act

对非空视频张量 `[N, C, T, H, W]` 的每个时空位置沿通道维计算 RMSNorm，不含仿射参数。
先用 FP32 计算通道均方值，再将输入乘以均方值加 `eps` 后的平方根倒数。
结果先舍入到输入类型，再执行可选的激活函数。

```python
import torch
from mindiesd import channel_rms_norm_act, is_channel_rms_norm_act_supported

x = torch.randn(1, 128, 3, 16, 16, dtype=torch.bfloat16, device="npu")
with torch.no_grad():
    supported = is_channel_rms_norm_act_supported(x, 1e-8, "silu")
    y = channel_rms_norm_act(x, eps=1e-8, activation="silu", fused=None)
```

- `x` 支持 BF16、FP16 和 FP32。输出的形状、类型、设备与输入一致。
- `eps` 默认为 `1e-8`，取 FP32 范围内的有限正浮点数。
  `activation` 可选 `None`（默认）、`"silu"`、`"relu"`。
- `fused=None` 时自动选择实现。Triton-Ascend 融合路径要求关闭梯度、使用即时执行模式、
  输入为 NPU 上的 BF16 张量，通道数为 64、128、256 或 512，每个样本的元素数小于 2³¹。
  融合前会将非连续输入转为连续布局。其他合法输入使用 PyTorch。
- `fused=True` 强制融合，条件不满足时报错。`fused=False` 强制使用 PyTorch。
  内核执行错误会直接抛出。

### dist_group_norm

对图像或视频 VAE 的空间分片执行全局 GroupNorm。每个 rank 只交换每样本、每组的 FP32 均值、中心平方和和元素数，通过一次 all-gather 按实际元素数合并统计量。各 rank 返回自己的归一化分片。

#### 函数签名

```python
def dist_group_norm(
    x, num_groups, weight, bias, eps, activation="identity",
    device_group=None, local_only=False, layout="NHWC", output_dtype=None,
    *, communication_guard=contextlib.nullcontext, activation_dtype=None,
) -> torch.Tensor: ...
```

| 参数 | 说明 |
| --- | --- |
| `x`、`layout` | 非空输入，支持 BF16、FP16、FP32。布局为 `NCHW`、`NCTHW` 或 `NHWC`，默认 `NHWC`。 |
| `num_groups`、`eps` | 正整数分组数，须整除通道数。使用对应 GroupNorm 层的 `eps`。 |
| `weight`、`bias` | 可分别设为 `None`。传入时须为与输入同设备、形状为 `[C]` 的 BF16、FP16 或 FP32 张量。 |
| `device_group` | 空间分片的进程组。默认使用全局进程组。与其他并行方式组合时，显式传入对应的空间组。 |
| `local_only` | 为 `True` 时只使用本地统计量，适用于独立 tile。分布式未初始化或进程组只有一个 rank 时也使用本地统计量。 |
| `activation`、`activation_dtype` | `"identity"` 只做 GroupNorm。`"swish"` 在仿射之后执行 SiLU。在 SiLU 之前可按 `activation_dtype` 舍入，默认保留 FP32。要对齐 VAE 中 BF16 GroupNorm 后接 SiLU 的舍入顺序，传入 `activation_dtype=x.dtype`。 |
| `output_dtype` | 输出类型，默认与输入相同。可指定 BF16、FP16 或 FP32。输出的形状、布局和设备与本地输入相同。 |
| `communication_guard` | 可选上下文管理器工厂，接收阶段名 `"group norm statistics"` 并包裹 all-gather。 |

同一组内的所有 rank 必须按相同顺序调用，并持有同一批样本的全部通道，样本顺序和分组方式须一致。空间分片可以大小不同，须互不重叠且覆盖需要归一化的完整空间域。调用前排除填充和卷积 halo。

该接口用于推理。在可用的 Ascend Triton 环境下，NPU 使用 Triton 实现，CPU 使用 PyTorch 实现。共用 Triton 路径覆盖 Ascend 910B3 和 950DT。符合条件的双卡 Ascend 950 BF16 NCHW 中小分片会在 apply 内合并跨 rank 统计量。

#### 使用示例

将以下脚本保存为 `distgn_example.py`，使用 `torchrun --standalone --nproc-per-node=2 distgn_example.py` 在同一台服务器的两张可见 NPU 上运行。两个 rank 分别处理 4 行和 3 行。

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from mindiesd import dist_group_norm

rank = int(os.environ["LOCAL_RANK"])
torch_npu.npu.set_device(rank)
device = torch.device("npu", rank)
dist.init_process_group("hccl")

try:
    generator = torch.Generator().manual_seed(42)
    full = torch.randn(1, 128, 7, 16, generator=generator)
    x = full.tensor_split(2, dim=2)[rank].contiguous().to(device, torch.bfloat16)
    weight = torch.ones(128, device=device, dtype=x.dtype)
    bias = torch.zeros_like(weight)
    with torch.inference_mode():
        out = dist_group_norm(
            x, 32, weight, bias, 1e-6,
            layout="NCHW", device_group=dist.group.WORLD,
            activation="swish", activation_dtype=x.dtype,
        )
finally:
    dist.destroy_process_group()
```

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

norm = nn.LayerNorm(1024, eps=1e-5).to(device="npu", dtype=torch.float16)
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

norm = nn.LayerNorm(1024, eps=1e-5).to(device="npu", dtype=torch.float16)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
scale = torch.randn(2, 1024, device="npu", dtype=torch.float16)
shift = torch.randn(2, 1024, device="npu", dtype=torch.float16)

out = layernorm_scale_shift(norm, x, scale, shift, fused=True)
```

#### 约束条件

- `x` 的最后一维必须与 `scale`、`shift` 的最后一维相等。
- 若 `scale` 或 `shift` 为 3D 张量，则第二维必须为 1 或与 `x` 的第二维（序列长度）相等。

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
| smooth_scales | `torch.Tensor` / `None` | 是 | - | 平滑缩放系数，`None` 表示不使用；1-D 且长度等于量化轴长 `x.shape[axis]`，沿量化轴逐元素乘（对齐官方 `aclnnDynamicQuantV2` 的 `smoothScalesOptional` 约束），dtype 与 `x` 一致，且与 `x` 位于同一设备 |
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

当前版本的 `mindiesd` 未导出 `Linear`。普通线性层使用 `torch.nn.Linear`，它不接受 `op_type` 参数。

### mla_prolog_no_absorb_mc2

在 Atlas A2/A3 双卡上下文并行（CP2）推理中，为非吸收式多头潜在注意力（MLA）生成本地 Q 和全局 K/V。两张卡只交换每行 576 个 BF16 元素的压缩 KV，各自在本地展开全局 K/V。

算子融合 Q 和 KV 的 A/B 投影、RMSNorm、交错式 RoPE、压缩 KV 的 AllGather，以及前缀 K/V 的拼接。调用方负责输入归一化、位置表生成、缓存管理和下游注意力计算（包括所需的布局转换）。

#### 函数签名

```python
def mla_prolog_no_absorb_mc2(
    hidden, cos, sin,
    weight_kv_a, gamma_kv, weight_kv_b,
    weight_q_a, weight_q_b, gamma_q,
    *, group, prefix_len, prefix_k=None, prefix_v=None,
): ...
```

#### 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `hidden` | 输入 | 本卡输入归一化后的隐藏状态，每行对应一个 token | BF16 | ND |
| `cos` | 输入 | 交错式 RoPE 的余弦表，行顺序与 `hidden` 一致 | FP32 | ND |
| `sin` | 输入 | 与 `cos` 配对的正弦表 | FP32 | ND |
| `weight_kv_a` | 输入 | KV 降维投影权重，生成 KV 潜向量和共享的 K 旋转分量 | BF16 | ND |
| `gamma_kv` | 输入 | KV RMSNorm 缩放系数，仅作用于潜向量 | BF16 | ND |
| `weight_kv_b` | 输入 | KV 升维投影权重，生成各头的 K 内容分量和 V | BF16 | ND |
| `weight_q_a` | 输入 | Q 降维投影权重 | BF16 | ND |
| `weight_q_b` | 输入 | Q 升维投影权重，生成各头的 Q 内容分量和旋转分量 | BF16 | ND |
| `gamma_q` | 输入 | Q 两次投影之间的 RMSNorm 缩放系数 | BF16 | ND |
| `group` | 必选属性 | 用于 AllGather 的双卡 HCCL 通信组 | `torch.distributed.ProcessGroup` | - |
| `prefix_len` | 必选属性 | 全局有效前缀长度，不含填充行 | `int` | - |
| `prefix_k` | 可选输入 | 全局前缀 K 缓存，默认为 `None` | BF16 | ND |
| `prefix_v` | 可选输入 | 全局前缀 V 缓存，默认为 `None`，与 `prefix_k` 同时传入或同时省略 | BF16 | ND |
| `q` | 输出 | 本地 Q，保留输入行顺序及可能的填充行 | BF16 | ND |
| `k` | 输出 | 全局 K，按有效前缀、rank 0 新增行、rank 1 新增行的顺序排列 | BF16 | ND |
| `v` | 输出 | 全局 V，行顺序与 `k` 一致 | BF16 | ND |

#### 返回值

按 `(q, k, v)` 顺序返回三个 `torch.Tensor`，逻辑布局均为 BSND（批次、序列、注意力头、头维）。

#### 约束说明

- **运行环境** 仅支持 Atlas A2/A3 双卡 HCCL 通信组的 Eager 推理。所有张量须位于当前 rank 的同一张 NPU 上。Python 封装会在调用原生算子前将输入转换为连续 ND 格式。
- **固定维度** 当前实现仅支持批次大小 1、隐藏维度 2048、20 个注意力头。每头 Q/K 的 256 个通道由 192 个内容通道和 64 个旋转通道组成，V 的头维为 256。Q 降维后为 768 维。KV 降维投影输出 576 维，其中 512 维是 KV 潜向量，另外 64 维是各头共享的 K 旋转分量。
- **固定权重形状** 投影权重按 `[输出维度, 输入维度]` 排列。下表列出当前实现要求的精确形状。

| 投影路径 | 降维权重 | RMSNorm 缩放系数 | 升维权重 |
| --- | --- | --- | --- |
| Q | `weight_q_a` 为 `[768, 2048]` | `gamma_q` 为 `[768]` | `weight_q_b` 为 `[5120, 768]` |
| KV | `weight_kv_a` 为 `[576, 2048]` | `gamma_kv` 为 `[512]` | `weight_kv_b` 为 `[8960, 512]` |

**序列长度可变**。全局前缀长度 `P = prefix_len` 的取值范围为 1 至 1024，每卡新增 token 数 `T` 的取值范围为 1 至 8192。两卡必须使用相同的 P、T、缓存模式和集合通信顺序。

| 调用模式 | 每卡输入行数 R | 输入要求 |
| --- | --- | --- |
| 首步（joint） | `(P + 1) // 2 + T` | 两个缓存参数均为 `None`。每卡先放本地前缀分片，再放新增行。按 rank 顺序切分前缀，P 为奇数时在 rank 1 的前缀末尾补一行，位置表也要保留对应行。 |
| 后续步骤（cached） | `T` | 两卡传入相同的完整前缀 K/V 缓存，每个缓存为三维张量，按序列、注意力头、头维排列，共 P 行。只投影新增行，输出中的缓存前缀保持逐位不变。 |

`hidden`、`cos` 和 `sin` 均为二维张量，行数均为 R。`hidden` 每行包含 2048 个元素，两个位置表每行各包含 32 个元素，对应 32 对旋转通道。输出 `q` 的序列长度为 R，`k` 和 `v` 的序列长度均为 `P + 2*T`。

#### Torch golden 计算流示意

下图按数据依赖展示 Torch 参考实现，省略设备上的通信与计算重叠。

```text
每个 rank 的输入归一化结果（算子输入 hidden）
  │
  ├─ ① 本地 Q
  │     Q-A GEMM → Q RMSNorm → Q-B GEMM → 按头拆分
  │     ├─ q_content → 保持不变
  │     └─ q_rot → FP32 → interleaved RoPE → BF16
  │     拼接 q_content 和旋转后的 q_rot → 本地 Q
  │
  └─ ② 本地压缩 KV
        KV-A GEMM → 拆分
        ├─ kv_latent → 保持不变
        └─ k_rot → FP32 → interleaved RoPE → BF16
        拼接 kv_latent 和旋转后的 k_rot
          ↓
     ③ AllGather → 恢复全局 token 顺序 → 去除前缀 padding → 拆分
        ├─ kv_latent → KV RMSNorm → KV-B GEMM → 按头拆分
        │                                      ├─ k_content
        │                                      └─ V
        └─ 旋转后的 k_rot → 广播到各个注意力头
        拼接 k_content 和广播后的 k_rot → K
          ↓
     ④ 准备全局 K/V
        ├─ 首步 joint → 先输出前缀 K/V，再输出新增 token 的 K/V
        └─ 后续 cached → 在新增 token K/V 前拼接已缓存的前缀 K/V
          ↓
算子输出 → 本地 Q、全局 K/V
          ↓
下游 FA 读取 Q/K/V（算子范围外）
```

[双卡参考实现](../../../tests/ops/plugin/mla_prolog_no_absorb_mc2_cp2.py) 用 `gather_logical` 对两个 rank 的输入做切片和拼接，模拟 AllGather 后的逻辑顺序。设备实现先对本地 512 维潜向量执行 KV RMSNorm，再与旋转后的 64 维 K 拼接并通信。RMSNorm 逐行计算，不依赖其他行，因此与图中先聚合再归一化的结果等价。两条 RMSNorm 路径的 `eps` 均为 `1e-6`。

#### 使用示例

默认构建不包含此算子。按[构建说明](../../../csrc/ops/mla_prolog_no_absorb_mc2/README.md#build)准备 CATLASS 头文件后，可将 `ASCEND_COMPUTE_UNIT` 设为 `ascend910b;ascend910_93`，在同一包内生成 A2 和 A3 的内核。若缺少 CATLASS 头文件，`ASCEND_OP_NAME` 设为 `ALL` 或 `all` 时会告警并跳过此算子，显式指定 `mla_prolog_no_absorb_mc2` 时则报错。

以下示例假设两卡均已初始化 HCCL 通信组 `cp_group` 并加载相同权重。前缀共 40 行，每卡新增 2048 行。

```python
import torch
from mindiesd.layers.mla_prolog_no_absorb_mc2 import (
    is_available,
    mla_prolog_no_absorb_mc2,
    supports_weights,
)

weights = (weight_kv_a, gamma_kv, weight_kv_b, weight_q_a, weight_q_b, gamma_q)
if not is_available() or not supports_weights(
    *weights, num_heads=20, nope_dim=192, rope_dim=64, value_dim=256
):
    raise RuntimeError("MC2 operator or compatible weights unavailable")

with torch.inference_mode():
    # 首步每卡输入 20 行前缀和 2048 行新增 token。
    q, k, v = mla_prolog_no_absorb_mc2(
        hidden, cos, sin, *weights, group=cp_group, prefix_len=40
    )
    prefix_k, prefix_v = k[0, :40].clone(), v[0, :40].clone()

    # 后续每卡只输入 2048 行，复用完整的 40 行前缀。
    q, k, v = mla_prolog_no_absorb_mc2(
        new_hidden, new_cos, new_sin, *weights,
        group=cp_group, prefix_len=40, prefix_k=prefix_k, prefix_v=prefix_v,
    )
```

需要在分派前回退时，可在加载权重后先用 `supports_weights` 校验权重，再调用同模块的 `try_mla_prolog_no_absorb_mc2`，额外传入 `local_tokens=T`。该接口在缺少算子、通信组不支持、启用梯度或正在捕获计算图等情况下返回 `None`。两卡必须一致选择融合或回退路径。集合通信提交后发生异常时，应停止两端任务，禁止单侧重试。

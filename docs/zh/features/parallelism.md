# 多卡并行

MindIE SD 提供多种并行策略来解决单卡显存不足和推理速度瓶颈的问题，不同策略从不同维度对计算和显存进行拆分：

- **张量并行（Tensor Parallel）**：沿权重矩阵的行或列切分，将矩阵计算分布到多卡，适合隐藏层维度较大的模型。
- **环状序列并行（Ring Sequence Parallel）**：沿序列维度切分 Q，以环状通信在设备间传递 KV，通过计算掩盖通信开销。
- **Ulysses 序列并行（Ulysses Sequence Parallel）**：沿序列维度切分输入，通过 AlltoAll 在注意力头维度重组，各卡并行计算不同注意力头。
- **CFG 并行（CFG Parallel）**：将正样本和负样本推理分发到不同设备并行执行，适合使用 Classifier-Free Guidance 的扩散模型。

各策略可以独立使用，也可以组合叠加，具体支持情况请参见 [模型/框架支持介绍](supported_matrix.md)。

**推荐方案：**

- **张量并行（TP）**：可以有效降低显存，但通信开销较大，不推荐优先使用。
- **Ulysses 序列并行（USP）**：通信开销小，推荐优先使用。约束：FA 的注意力头数必须能被 Ulysses 并行度整除。
- **环状序列并行（RSP）**：可与 Ulysses 组合来扩大序列并行的总并行度。组合时，注意力头数仍须能被 Ulysses 组大小整除。
- **CFG 并行**：通信开销小，当模型的 CFG 大于 1 时，推荐使用。

## Tensor Parallel

随着模型规模的扩大，单卡显存容量无法满足大模型的需求。张量并行会将模型的张量计算（如矩阵乘法、卷积等）分散到多个设备上并行执行，从而降低单个设备的内存和计算负载。本章节以一次矩阵乘法为例，介绍张量并行的原理。

假如输入数据为X，参数为W，X的维度 = (b, s, h)，W的维度 = (h, h')，一次矩阵乘法如下图所示。其中：

- b：batch_size，表示批次大小。
- s：sequence_length，表示输入序列的长度。
- h：hidden_size，表示每个token向量的维度。
- h'：参数W的hidden_size。

![张量并行矩阵乘法示意图：输入X维度(b,s,h)与权重W维度(h,h')相乘得到输出矩阵](../../figures/tensor_parallel_image_1.png)

优化方法分为以下两种：

- 按行切分：按照权重W的行切分，以N = 2为例，将矩阵按照虚线切分。

    ![按行切分权重W示意图：W沿行方向按N=2用虚线切分为两块，各设备持有一部分行](../../figures/tensor_parallel_image_2.png)

    下图展示了切分后的结果，从一个矩阵乘转换为两个矩阵乘，分别在不同的NPU上运算，通过卡间通信将各个结果进行加法运算得到完整结果。

    ![按行切分后的结果：一次矩阵乘拆为两个NPU上的局部矩阵乘，结果经卡间通信求和得完整输出](../../figures/tensor_parallel_image_3.png)

- 按列切分：按照权重W的列切分，以N = 2为例，将矩阵按照虚线切分。

    ![按列切分权重W示意图：W沿列方向按N=2用虚线切分为两块，各设备持有一部分列](../../figures/tensor_parallel_image_4.png)

    下图展示了切分后的结果，从一个矩阵乘转换为两个矩阵乘，分别在不同的NPU上运算，通过卡间通信将各个结果进行拼接得到完整结果。

    ![按列切分后的结果：两个NPU分别完成局部矩阵乘，结果经卡间通信拼接得完整输出](../../figures/tensor_parallel_image_5.png)

### 使用示例

以下示例展示了分布式初始化及张量并行的基本用法。PyTorch 的 `Linear.weight` 为 `[out_features, in_features]`，与上图 `W` 的存储方向相反：

```python
import os
import torch
import torch.distributed as dist
import torch_npu

# 1. 初始化分布式环境
torch.npu.set_device(f"npu:{os.environ['LOCAL_RANK']}")
dist.init_process_group(backend="hccl")

# 2. 定义原始线性层
linear = torch.nn.Linear(4096, 4096).npu()
x = torch.randn(1, 256, 4096, device="npu")

# 3. 按列切分：每个 rank 持有一个输出特征分片
#    前向后通过 all-gather 通信拼接结果
world_size = dist.get_world_size()
rank = dist.get_rank()

with torch.no_grad():
    for tensor in (x, linear.weight, linear.bias):
        dist.broadcast(tensor, src=0)
    if linear.out_features % world_size:
        raise ValueError("out_features must be divisible by WORLD_SIZE")
    # 沿 PyTorch 权重的输出特征轴切分
    w_chunk = linear.weight.data.chunk(world_size, dim=0)[rank]
    # 本地矩阵乘
    local_out = x @ w_chunk.T + linear.bias.chunk(world_size)[rank]
    # all-gather 后拼接输出特征分片
    output_list = [torch.empty_like(local_out) for _ in range(world_size)]
    dist.all_gather(output_list, local_out)
    full_out = torch.cat(output_list, dim=-1)

print(f"Rank {rank} output shape: {full_out.shape}")
```

### 通信方式

上图 W 按列切分时，各设备计算输出特征分片，通过 all-gather 拼接完整输出；按行切分时，通过 all-reduce 对部分积求和，归约后加一次完整 bias。通信量与 hidden_size 成正比，设备间带宽充足时通信开销占比随模型增大而降低。

### 适用场景

适合隐藏层维度（hidden_size）较大的模型，当单卡显存不足以容纳完整权重矩阵时尤为有效。TP 依赖高带宽卡间通信（如 HCCS），建议仅在单机多卡范围内使用，TP degree 不应超过单机 NPU 数量。

## Ring Sequence Parallel

### 原理

将 Q 切分到各设备，计算时各设备计算完当前 KV 对后，将持有的 KV 对发送给下一设备，并继续接收前一设备的 KV 对，形成一个环状的通信结构。当卡间通信时间 ≤ 计算时间时，通信开销可被计算掩盖。

![环状序列并行原理图：Q切分到各设备后，KV对在设备间依次环形传递形成环状通信结构](../../figures/ring.png)

### 通信方式

采用 P2P（点对点）通信。设备 i 完成当前步的注意力计算后，将自己的 KV 发送给设备 i+1，同时从设备 i-1 接收新的 KV。计算本地 KV 并进行 N−1 轮交换后，所有设备完成全部序列位置的注意力计算。当计算耗时大于通信耗时（即序列较长、head_dim 较大）时，通信开销可被计算完全掩盖。

### 适用场景

适用于序列长度远大于 head_dim 的长序列场景。当设备间 P2P 带宽充裕（如同机 NPU）时效果最佳。不适用于短序列场景，此时通信开销占比过高。

### 使用示例

以下是等长分块、无 mask 注意力的伪代码，张量采用 `[B,H,S,D]`。所有 KV 块共享同一组 softmax 统计量：

```text
q: [B, H, S_local, D]
k, v: [B, H, S_kv_local, D], initially the local rank's KV block
m = -infinity                       # running maximum per query
l = 0                               # running sum of exponentials per query
a = 0                               # running weighted sum of V per query

for step in range(group_size):
    s = (q @ transpose_last_two_dims(k)) / sqrt(D)
    m_new = maximum(m, max_over_kv_tokens(s))
    p = exp(s - m_new)
    l = exp(m - m_new) * l + sum_over_kv_tokens(p)
    a = exp(m - m_new) * a + p @ v
    m = m_new
    if step + 1 < group_size:
        k, v = exchange_with_ring_neighbors(k, v)

output = a / l
```

## Ulysses Sequence Parallel

### 原理

把每个样本在序列维度上进行分割，分配给不同设备。在进行注意力计算之前，对分割后的Q、K和V进行AlltoAll。各设备和其他所有设备交换信息，每个设备都能收到注意力头的非重叠子集。各设备并行计算不同注意力头，计算后再通过AlltoAll收集计算结果。

![Ulysses序列并行原理图：序列切分后Q、K、V经AlltoAll交换，各设备并行计算不同注意力头](../../figures/ulysses.png)

### 通信方式

核心采用 AlltoAll 集体通信。每个设备在注意力计算前将自己的序列分块发送给所有其他设备，同时接收其他设备的序列分块，在注意力头维度完成数据重组。计算完成后再次通过 AlltoAll 将结果按序列维度收集回来。当序列长度和设备数同比例增加时，单设备通信量保持恒定（理论分析见 DeepSpeed Ulysses 论文）。

在 `rf_v2` / `rf_v3` 的 BF16/FP16 纯 Ulysses 单流执行中，关闭
`overlap_comm` 和 `optimize_attention_pipeline` 后仍保留 token/block 与重排映射缓存。
缓存仅包含不可变几何信息，按形状、布局和设备匹配，最多保留四组；执行链仍逐次重建。
这不会开启双流、RF 重排前移、通信预打包、Q/K 独立池化或反向 A2A 公共缓冲区优化。
CP 组合及 `mix` / `mxfp8` 的缓存策略不变。

### 适用场景

适合注意力头数较多、AlltoAll 带宽充裕的场景。相比 RSP，Ulysses 在短序列多头场景下效率更高，特别适用于序列长度与 hidden_size 均较大的情况。

- 未使用Ulysses Sequence Parallel样例：

    ```python
    import torch
    import torch_npu
    from mindiesd import attention_forward
    torch.npu.set_device(0)
    batch, seqlen, hiddensize = 1, 4096, 512
    head = 8
    x = torch.randn(batch, seqlen, hiddensize, dtype=torch.float16).npu()
    x = x.reshape(batch, seqlen, head, -1)
    out = attention_forward(x, x, x, opt_mode="manual", op_type="prompt_flash_attn", layout="BSND")
    x = out.reshape(batch, seqlen, hiddensize)
    ```

- 使用Ulysses Sequence Parallel样例：

    ```python
    import os
    import torch
    import torch.distributed as dist
    import torch_npu
    from mindiesd import attention_forward

    batch, seqlen, hiddensize = 1, 4096, 512
    head = 8

    def init_distributed(
        world_size: int = -1,
        rank: int = -1,
        distributed_init_method: str = "env://",
        local_rank: int = -1,
        backend: str = "hccl"
    ):
        torch.npu.set_device(f"npu:{os.environ['LOCAL_RANK']}")
        dist.init_process_group(
            backend=backend,
            init_method=distributed_init_method,
            world_size=world_size,
            rank=rank,
        )
    # 1、初始化分布式环境
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    init_distributed(world_size, rank)
    if seqlen % world_size or head % world_size:
        raise ValueError("Sequence length and heads must be divisible by WORLD_SIZE")
    x = torch.randn(batch, seqlen, hiddensize, dtype=torch.float16).npu()
    dist.broadcast(x, src=0)

    # 2、对seqlen维度按照world_size进行切分
    x = torch.chunk(x, world_size, dim=1)[rank] # 序列切分
    seqlen_chunk = x.shape[1]
    x = x.reshape(batch, seqlen_chunk, head, -1)

    # 3、调用all_to_all使能ulysses并行
    in_list =  [t.contiguous() for t in torch.tensor_split(x, world_size, 2)]
    output_list = [torch.empty_like(in_list[0]) for _ in range(world_size)]
    dist.all_to_all(output_list, in_list)
    x = torch.cat(output_list, dim=1).contiguous()
    att_out = attention_forward(x, x, x, opt_mode="manual", op_type="prompt_flash_attn", layout="BSND")
    in_list =  [t.contiguous() for t in torch.tensor_split(att_out, world_size, 1)]
    output_list = [torch.empty_like(in_list[0]) for _ in range(world_size)]
    dist.all_to_all(output_list, in_list)
    x = torch.cat(output_list, dim=2).contiguous()
    x = x.reshape(batch, seqlen_chunk, hiddensize)

    # 4、对seqlen维度进行all_gather操作
    output_list = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(output_list, x)
    x = torch.cat(output_list, dim=1)
    ```

## FA_Power_Cap 技术

`FA_Power_Cap` 技术可以通过 `--comm_type 0/1/2` 在 baseline、插入通信和块级注意力三种路径之间切换。详细手动接入步骤请参见 [FA_Power_Cap 技术](./fa_power_cap.md)。

## CFG Parallel

### 原理

对于一个带噪声的图像和文本提示词，模型需要执行两次推理，分别计算正样本和负样本，该计算过程为串行过程，导致每个去噪步骤都需要两次前向传播，增加了推理时间。CFG 并行可以将正样本和负样本分别在不同的设备上计算，将两次串行计算合并为一次并行计算，显著提升推理速度。

![CFG并行原理图：正样本与负样本推理分发到不同设备并行计算，替代原两次串行前向传播](../../figures/cfg_parallel.png)

### 通信方式

在下方双 rank 示例中，rank 0 计算无条件预测，rank 1 计算有条件预测。两个预测就绪后，两个 rank 通过 `dist.all_gather` 交换结果，并各自按 CFG 公式合并。通信量取决于预测张量的大小。

### 适用场景

适用于使用 CFG（guidance_scale > 1）的扩散模型推理场景。示例使用两台设备，每个分支占用一台。加速比取决于分支耗时和交换预测结果的开销。如果设备紧张，优先将资源分配给 TP 或序列并行。

### 使用示例

```python
import os
import torch
import torch.distributed as dist
import torch_npu

torch.npu.set_device(f"npu:{os.environ['LOCAL_RANK']}")
dist.init_process_group(backend="hccl")

rank = dist.get_rank()
world_size = dist.get_world_size()
if world_size != 2:
    raise ValueError("This CFG example requires exactly two ranks")
guidance_scale = 7.5

# rank 0 算负样本（unconditioned），rank 1 算正样本（conditioned）
if rank == 0:
    noise_pred_uncond = model(latent, timestep, uncond_embed)
    output = noise_pred_uncond
elif rank == 1:
    noise_pred_cond = model(latent, timestep, cond_embed)
    output = noise_pred_cond

# all-gather 交换结果
output_list = [torch.empty_like(output) for _ in range(world_size)]
dist.all_gather(output_list, output)

# CFG 融合
noise_pred = output_list[0] + guidance_scale * (output_list[1] - output_list[0])
```

### 补充内容——CFG 融合

CFG 融合是另一种优化思路：不在设备间并行，而是在单设备内将正样本和负样本在 batch 维度拼接后送入模型，使一次前向计算同时产出两个结果，算子调用次数减半。

与 CFG 并行相比，CFG 融合不消耗额外的设备资源，适合设备数有限但希望降低单次推理延迟的场景。两者可根据硬件条件选择使用。

![CFG融合原理图：正负样本在batch维度拼接后单次前向同时产出两个结果，算子调用减半](../../figures/cfg_fusion.png)

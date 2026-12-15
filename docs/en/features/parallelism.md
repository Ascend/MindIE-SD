# Multi-Card Parallelism

MindIE SD provides multiple parallelism strategies to solve the problems of insufficient single-card memory and inference speed bottlenecks. Different strategies split computation and memory from different dimensions:

- **Tensor Parallelism (TP)**: Splits along the rows or columns of weight matrices, distributing matrix computation across multiple cards. Suitable for models with large hidden dimensions.
- **Ring Sequence Parallel (RSP)**: Splits Q along the sequence dimension, transfers KV between devices in a ring communication pattern, hiding communication overhead through computation.
- **Ulysses Sequence Parallel (USP)**: Splits input along the sequence dimension, reorganizes across attention head dimensions via AlltoAll, and computes different attention heads in parallel on each card.
- **CFG Parallel**: Distributes positive and negative sample inference to different devices for parallel execution. Suitable for diffusion models using Classifier-Free Guidance.

Each strategy can be used independently or combined. For specific support details, please refer to [Model/Framework Support Matrix](supported_matrix.md).

**Recommendations:**

- **Tensor Parallelism (TP)**: Can effectively reduce memory usage, but has significant communication overhead. Not recommended as a first choice.
- **Ulysses Sequence Parallel (USP)**: Low communication overhead. Recommended as a first choice. Constraint: The attention head count must be divisible by the Ulysses group size.
- **Ring Sequence Parallel (RSP)**: Combine Ring and Ulysses to increase the total sequence parallel degree while keeping the Ulysses group size a divisor of the attention head count.
- **CFG Parallel**: Low communication overhead. Recommended when the model's CFG > 1.

## Tensor Parallel

As model size increases, single-card memory capacity cannot meet the demands of large models. Tensor parallelism distributes the model's tensor computations (such as matrix multiplication, convolution, etc.) across multiple devices for parallel execution, thereby reducing the memory and computation load on individual devices. This section uses a single matrix multiplication as an example to introduce the principles of tensor parallelism.

Suppose the input data is X, the parameter is W, the dimensions of X = (b, s, h), and the dimensions of W = (h, h'). A single matrix multiplication is shown in the figure below. Where:

- b: batch_size, representing the batch size.
- s: sequence_length, representing the length of the input sequence.
- h: hidden_size, representing the dimension of each token vector.
- h': hidden_size of parameter W.

![Matrix multiplication of X (b, s, h) by W (h, h′), before splitting](../../figures/tensor_parallel_image_1.png)

There are two optimization methods:

- Row-wise splitting: Split along the rows of weight W. Taking N=2 as an example, the matrix is split along the dashed line.

    ![Row-wise split of W along the dashed line, N=2, each shard on one NPU](../../figures/tensor_parallel_image_2.png)

    The figure below shows the result after splitting, converting one matrix multiplication into two, each computed on a different NPU. The complete result is obtained by adding the individual results through inter-card communication.

    ![Row-wise split result: one matmul becomes two, partial sums added via all-reduce](../../figures/tensor_parallel_image_3.png)

- Column-wise splitting: Split along the columns of weight W. Taking N=2 as an example, the matrix is split along the dashed line.

    ![Column-wise split of W along the dashed line, N=2, each shard on one NPU](../../figures/tensor_parallel_image_4.png)

    The figure below shows the result after splitting, converting one matrix multiplication into two, each computed on a different NPU. The complete result is obtained by concatenating the individual results through inter-card communication.

    ![Column-wise split result: partial outputs concatenated via all-gather](../../figures/tensor_parallel_image_5.png)

### Code Example

The following example demonstrates the basic usage of distributed initialization and tensor parallelism. PyTorch stores `Linear.weight` as `[out_features, in_features]`, transposed relative to `W` above:

```python
import os
import torch
import torch.distributed as dist
import torch_npu

# 1. Initialize distributed environment
torch.npu.set_device(f"npu:{os.environ['LOCAL_RANK']}")
dist.init_process_group(backend="hccl")

# 2. Define the original linear layer
linear = torch.nn.Linear(4096, 4096).npu()
x = torch.randn(1, 256, 4096, device="npu")

# 3. Column-wise split: each rank holds a shard of the columns of W
#    Results are concatenated after all-gather communication
world_size = dist.get_world_size()
rank = dist.get_rank()

with torch.no_grad():
    for tensor in (x, linear.weight, linear.bias):
        dist.broadcast(tensor, src=0)
    if linear.out_features % world_size:
        raise ValueError("out_features must be divisible by WORLD_SIZE")
    # Split output features of the PyTorch weight
    w_chunk = linear.weight.data.chunk(world_size, dim=0)[rank]
    # Local matrix multiplication
    local_out = x @ w_chunk.T + linear.bias.chunk(world_size)[rank]
    # all-gather and concatenate output-feature shards
    output_list = [torch.empty_like(local_out) for _ in range(world_size)]
    dist.all_gather(output_list, local_out)
    full_out = torch.cat(output_list, dim=-1)

print(f"Rank {rank} output shape: {full_out.shape}")
```

### Communication Method

For column-wise splitting of W above, each device computes an output-feature shard, concatenated via all-gather. For row-wise splitting, each device computes partial products, summed via all-reduce; the full bias is added once after the reduction. Communication volume is proportional to hidden_size. When inter-device bandwidth is sufficient, the proportion of communication overhead decreases as the model grows larger.

### Applicable Scenarios

Suitable for models with large hidden dimensions (hidden_size). Particularly effective when single-card memory cannot accommodate the full weight matrix. TP relies on high-bandwidth inter-card communication (such as HCCS). It is recommended to use it only within a single-machine multi-card scope, and the TP degree should not exceed the number of NPUs in a single machine.

## Ring Sequence Parallel

### Principle

Q is split across devices. During computation, after each device computes the current KV pair, it sends its KV pair to the next device and continues to receive the KV pair from the previous device, forming a ring communication structure. When inter-card communication time ≤ computation time, the communication overhead can be hidden by computation.

![Ring sequence parallel: Q split across NPUs, KV pairs passed round in a ring](../../figures/ring.png)

### Communication Method

Uses P2P (point-to-point) communication. After device i completes the attention computation for the current step, it sends its KV to device i+1 while receiving new KV from device i-1. After computing the local KV block and N−1 exchanges, all devices complete attention computation for all sequence positions. When computation time exceeds communication time (i.e., long sequences, large head_dim), communication overhead can be completely hidden by computation.

### Applicable Scenarios

Suitable for long-sequence scenarios where sequence length is much larger than head_dim. Best results when inter-device P2P bandwidth is ample (e.g., same-machine NPUs). Not suitable for short-sequence scenarios where communication overhead becomes too high a proportion.

### Usage Example

Pseudocode for equal-sized blocks and unmasked attention, using `[B,H,S,D]`. Softmax statistics are shared across all KV blocks:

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

### Principle

Each sample is split along the sequence dimension and distributed to different devices. Before attention computation, AlltoAll is performed on the split Q, K, and V. Each device exchanges information with all other devices, and each device receives a non-overlapping subset of attention heads. Each device computes different attention heads in parallel, and after computation, the results are gathered via AlltoAll again.

![Ulysses parallel: Q/K/V regrouped across attention heads via AlltoAll](../../figures/ulysses.png)

### Communication Method

The core uses AlltoAll collective communication. Before attention computation, each device sends its sequence chunks to all other devices while receiving sequence chunks from other devices, completing data reorganization along the attention head dimension. After computation, results are gathered back along the sequence dimension via AlltoAll again. When sequence length and device count increase proportionally, the per-device communication volume remains constant (for theoretical analysis, see the DeepSpeed Ulysses paper).

### Applicable Scenarios

Suitable for scenarios with many attention heads and ample AlltoAll bandwidth. Compared to RSP, Ulysses is more efficient in short-sequence multi-head scenarios, especially when both sequence length and hidden_size are large.

For BF16/FP16 `rf_v2` / `rf_v3` pure Ulysses execution, disabling both
`overlap_comm` and `optimize_attention_pipeline` retains the token/block and
reorder mapping caches. They contain immutable geometry matched by layout,
shape and device, with at most four entries; execution chains are rebuilt on
each call. This does not enable communication overlap, RF reorder hoisting,
packet prepacking, separate Q/K pooling or shared reverse-A2A buffers.
CP combinations and `mix` / `mxfp8` cache policies are unchanged.

- Example without Ulysses Sequence Parallel:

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

- Example with Ulysses Sequence Parallel:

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
    # 1. Initialize distributed environment
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    init_distributed(world_size, rank)
    if seqlen % world_size or head % world_size:
        raise ValueError("Sequence length and heads must be divisible by WORLD_SIZE")
    x = torch.randn(batch, seqlen, hiddensize, dtype=torch.float16).npu()
    dist.broadcast(x, src=0)

    # 2. Split the seqlen dimension by world_size
    x = torch.chunk(x, world_size, dim=1)[rank] # Sequence split
    seqlen_chunk = x.shape[1]
    x = x.reshape(batch, seqlen_chunk, head, -1)

    # 3. Call all_to_all to enable Ulysses parallelism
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

    # 4. Perform all_gather on the seqlen dimension
    output_list = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(output_list, x)
    x = torch.cat(output_list, dim=1)
    ```

## FA_Power_Cap Technology

`FA_Power_Cap` technology can use `--comm_type 0/1/2` to switch between baseline, InsertComm, and BlockAttn paths. For the step-by-step manual integration guide, see [FA_Power_Cap Technology](./fa_power_cap.md).

## CFG Parallel

### Principle

For a noisy image and text prompt, the model needs to perform inference twice, computing positive and negative samples separately. This computation process is serial, causing each denoising step to require two forward passes, increasing inference time. CFG parallel can distribute positive and negative sample computation to different devices, merging two serial computations into one parallel computation, significantly improving inference speed.

![CFG parallel: positive and negative samples computed on separate NPUs, then merged](../../figures/cfg_parallel.png)

### Communication Method

In the two-rank example below, rank 0 computes the unconditional prediction and rank 1 computes the conditional prediction. Once both predictions are ready, the ranks exchange them with `dist.all_gather` and each applies the CFG formula. Communication volume depends on the prediction tensor size.

### Applicable Scenarios

Suitable for diffusion model inference using CFG (guidance_scale > 1). The example uses two devices, one per branch. Its speedup depends on the branch times and the cost of exchanging predictions. If devices are limited, prioritize allocating resources to TP or sequence parallelism.

### Usage Example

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

# rank 0 computes negative samples (unconditioned), rank 1 computes positive samples (conditioned)
if rank == 0:
    noise_pred_uncond = model(latent, timestep, uncond_embed)
    output = noise_pred_uncond
elif rank == 1:
    noise_pred_cond = model(latent, timestep, cond_embed)
    output = noise_pred_cond

# all-gather to exchange results
output_list = [torch.empty_like(output) for _ in range(world_size)]
dist.all_gather(output_list, output)

# CFG fusion
noise_pred = output_list[0] + guidance_scale * (output_list[1] - output_list[0])
```

### Supplementary Content — CFG Fusion

CFG fusion is another optimization approach: instead of parallelizing across devices, positive and negative samples are concatenated along the batch dimension within a single device and fed into the model, allowing a single forward computation to produce both results simultaneously, halving the number of operator calls.

Compared with CFG parallel, CFG fusion does not consume additional device resources and is suitable for scenarios with limited devices where reducing single-inference latency is desired. Both can be selected based on hardware conditions.

![CFG fusion: positive and negative samples concatenated on batch dim, one forward pass](../../figures/cfg_fusion_en.png)

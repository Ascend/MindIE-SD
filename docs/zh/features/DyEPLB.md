# 动态专家负载均衡

本文档介绍动态专家负载均衡方案，通过负载信息动态调整Rank上的专家权重实现专家负载均衡与模型推理加速，适用于DiT-MoE模型专家并行推理场景。

## 通用原理

随着视觉生成模型向 DiT 架构演进，引入 MoE 机制以突破 Scaling Law 已成为行业共识。然而，DiT-MoE 庞大的参数规模迫使我们采用专家并行（EP）策略。与 LLM 不同，视觉数据的强空间局部性极易诱发特定专家过载，导致严重的计算负载不均。更进一步，扩散模型的去噪过程中专家激活分布呈现出显著的时序动态变化，这意味着传统的静态负载均衡策略在面对这种时空双重异构性时彻底失效。

![动态专家负载均衡流程](../../figures/dyeplb_image_1.png)

## 技术特点

本方案通过负载信息动态调整 Rank 上的专家权重以达到专家负载均衡，实现模型推理加速。方案具备以下特点：

- **无侵入式设计**：全局同步点检查和权重更新位置可根据模型具体实现自行选择。
- **异步流水线处理**：算法计算和专家权重拼接使用额外的线程和进程处理，最小化对主推理流程的影响。
- **三种 EP 模式**：A2A（标准 all-to-all）、AG（all-gather）、EX（可控模式），通过 `mode` 参数选择。
- **与 CPU 卸载的互斥提醒**：涉及 H2D 数据传输，与 [CPU 卸载](cpu_offload.md) 同时使用时可能存在带宽争抢，需自行调整执行时机。

## 接口和使用

### 推荐方案

- **A2A 模式**：标准 all-to-all EP，通信均衡，推荐通用场景使用。
- **AG 模式**：all-gather EP，需要额外进行变换矩阵与专家 scores 的矩阵乘法，适合需全局同步的场景。
- **EX 模式**：可控模式，通过 `max_move` 限制专家布局改变规模，适合与 offload 共存时降低峰值显存。

### 适配流程

>[!NOTE] 说明
> 为了最大限度地减少对主推理的影响，算法和专家权重的拼接使用额外的线程和进程来处理。

1. 启动 EPLB 算法进程。启动参数如下：

   | 参数 | 默认值 | 说明 |
   |------|--------|------|
   | world_size | `8` | EP 数 |
   | expert_num | `32` | 全局专家数 |
   | block_num | `30` | MoE 层数 |
   | max_move | `5` | EX 模式下最大移动专家数量 |
   | redundant | `0` | 冗余专家数 |
   | mode | `"A2A"` | A2A / AG / EX |
   | `--host` | `localhost` | EPLB 调度器的监听地址。多机部署时配置为 worker 可访问的本机地址。 |
   | `--port` | `50001` | EPLB 调度器监听的 TCP 端口。 |
   | auth_key | 自动生成随机密钥 | 优先使用 `--auth_key`，其次使用 `EPLB_AUTH_KEY`，两者均未设置时自动生成随机密钥 |

   worker 的 `ip` 应指向调度器的监听地址，`port` 应与调度器的 `--port` 一致。连接方向和认证信息见[通信矩阵](../appendix/communication_matrix.md)。

   调度器和所有 worker 主机必须配置相同的非空密钥。例如，使用 `python -c "import secrets; print(secrets.token_hex(16))"` 生成密钥，并在所有主机上将 `EPLB_AUTH_KEY` 设置为该值。空字符串或仅含空白的密钥会被拒绝。调度器自动生成的密钥不会写入日志或分发给 worker。需要 worker 连接时请配置共享密钥。

   ```shell
   python -m mindiesd.eplb.eplb_scheduler \
       --world_size 2 \
       --host localhost \
       --port 50001 \
       --mode A2A
   ```

2. 引入负载采集器和调度器，初始化后启动 worker 线程。

   ```python
   import os

   from mindiesd.eplb.dispatcher import DynamicDispatcher
   from mindiesd.eplb.collector import ExpertLoadCollector
   from mindiesd.eplb.task_manager import construct_expert_info_transfer_pool

   model.init()

   model.moe_module.block.expert_load_collector = ExpertLoadCollector(expert_num, lb_interval)
   model.moe_module.block.dispatcher = DynamicDispatcher(expert_num, weight1, weight2, rank_in_group, ep_size)

   if eplb_enabled:
       auth_key = os.environ["EPLB_AUTH_KEY"]
       construct_expert_info_transfer_pool(
           module=model, rank_in_group=rank_in_group, device=device,
           ip=host, port=port, auth_key=auth_key
       )

   model.forward()
   ```

3. AG 模式下需额外进行变换矩阵乘法。

   ```python
   if EP_AG and self.dispatcher.update_flag:
       expert_trans_tensor = self.dispatcher.get_expert_trans_tensor()
       trans_scores = torch.matmul(scores, expert_trans_tensor)
   ```

4. 在 MoE 前向的 `npu_moe_init_routing` 之后、`npu_grouped_matmul_finalize_routing` 之前接入负载采集和权重替换。

   ```python
   import torch_npu

   expanded_tokens, expanded_row_idx, expanded_indices = torch_npu.npu_moe_init_routing(
       tokens, row_idx, indices, tokens.shape[0])

   self.expert_load_collector.collect_expert_load(expanded_indices)
   self.dispatcher.check_consistency()

   if self.dispatcher.update_flag:
       weight1, weight2, local_expert_num, device_indices_map, \
           local_expert_indices_map, local_expert_list = \
           self.dispatcher.update_module_weight_and_map()
       self.weight1 = weight1
       self.weight2 = weight2
       self.local_expert_num = local_expert_num

   # 后续沿用模型原有的 npu_grouped_matmul_finalize_routing 调用及其参数。
   ```

### 类说明

#### ExpertLoadCollector

```python
from mindiesd.eplb.collector import ExpertLoadCollector
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|routed_expert_num| `int` | 是 | - | 全局专家数 |
|lb_interval| `int` | 否 | `1` | EPLB 间隔步数 |

#### DynamicDispatcher

```python
from mindiesd.eplb.dispatcher import DynamicDispatcher
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|routed_expert_num| `int` | 是 | - | 全局专家数 |
|weight1| `Tensor` | 是 | - | UP 权重 |
|weight2| `Tensor` | 是 | - | DOWN 权重 |
|ep_rank| `int` | 是 | - | EP 通信组内编号 |
|ep_size| `int` | 是 | - | EP 数 |

#### construct_expert_info_transfer_pool

```python
from mindiesd.eplb.task_manager import construct_expert_info_transfer_pool
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
|module| `Module` | 是 | - | 初始化后的 model |
|rank_in_group| `int` | 是 | - | EP 通信组内编号 |
|device| `int` | 是 | - | rank 对应的 device 编号 |
|ip| `str` | 是 | - | 与服务端 ip 一致 |
|port| `int` | 是 | - | 与服务端 port 一致 |
|auth_key| `str` | 否 | 见说明 | 依次使用显式密钥、`EPLB_AUTH_KEY` 环境变量、自动生成的随机密钥。独立启动的 worker 与调度器须配置相同的非空密钥。 |

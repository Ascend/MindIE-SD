# CPU 卸载

本文档介绍DiT模型推理中的CPU卸载（offload）技术，说明异步offload的原理与实现机制，并给出enable_offload接口的函数签名、参数说明与使用示例，适用于在单卡显存不足时需要完成大模型推理的开发者。

## 通用原理

在 DiT 模型推理中，所有层（block）的权重需要常驻 NPU 显存。当模型规模超出单卡显存容量时，需要将部分层的权重暂时卸载到 CPU 内存，在计算到该层时再搬运回 NPU。这种技术称为 offload。

在同步 offload 模式中，NPU 计算完一层后，需要等待下一层权重从 CPU 搬运到 NPU 才能继续计算。等待期间 NPU 处于空闲状态。

## 技术特点

本仓库采用**异步 offload**方案来解决同步模式的效率问题。

执行第 N 个 block 前，前向预 Hook 会在目标索引有效时异步加载第 `N + min_reserved_blocks_count` 个 block 的权重。默认值为 `2`，因此可提前两个 block 搬运权重。计算流在使用本层权重前会等待传输完成。预取与计算重叠时，可掩盖部分或全部搬运耗时。

下图展示了同步 offload 和异步 offload 的流程对比：

![同步 offload 中计算流等待本层权重从 CPU 加载到 NPU](../../figures/offload_process_image.png) ![异步 offload 中后续 block 的权重传输可与当前 block 的计算重叠](../../figures/async_offload_image.png)

具体通过以下机制实现：

- **独立的拷贝流**：`h2d_stream`（Host 到 Device）和 `d2h_stream`（Device 到 Host）与计算流分离，实现拷贝与计算并行。
- **前向预 Hook**：按 `min_reserved_blocks_count` 指定的距离加载权重，距离为 `0` 时加载当前 block。
- **前向 Hook**：在 block 执行后，仅当索引大于或等于 `min_reserved_blocks_count` 时释放其显存。开头预留的 block 始终留在 NPU 上。
- **预留 block 数**：通过 `min_reserved_blocks_count` 参数控制始终保留在 NPU 上的 block 数量，其余 block 动态换入换出。

## 接口说明

```python
from mindiesd.offload import enable_offload
```

### 函数签名

```python
enable_offload(model, blocks, min_reserved_blocks_count=2)
```

### 参数说明

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| model | `torch.nn.Module` | 是 | - | 需要启用 offload 的目标模型 |
| blocks | `ModuleList` | 是 | - | 模型中按顺序排列的 block 列表 |
| min_reserved_blocks_count | `int` | 否 | `2` | 始终保留在 NPU 上的 block 数量 |

### 返回值

`None`：原地修改，不返回任何值。

### 使用示例

```python
from mindiesd.offload import enable_offload

# 创建模型
model = DiTModel(...)

# 启用 offload，保留 2 个 block 在 NPU
enable_offload(model, model.blocks, min_reserved_blocks_count=2)

# 将模型移动到 NPU
model.to("npu")

# 正常执行推理，框架自动管理权重的异步换入换出
with torch.no_grad():
    output = model(x)
```

### 注意事项

- 与 [动态专家负载均衡](DyEPLB.md) 同时使用时可能存在带宽争抢，需自行调整执行时机避免相互阻塞。

# 显存共享

- **核心问题**

  多实例场景下，在同一个NPU设备中，多个模型使用了相同的权重（如下图所示），可使用显存共享降低消耗。

    ![](../../figures/memory_share_image_1.png)
- **理论支撑**

  利用相同的NPU物理地址和偏移构建不同Tensor，可同时访问同一片内存。
- **设计思路**

  使用进程间共享的内存管理器管理内存，不同进程使用内存管理器分配的内存进行共享。
- **实现流程**

    ![](../../figures/memory_share_image_2.png)
  1. 进程0统计所需的内存大小offset，通过进程间共享的NPU Allocator申请内存。
  2. NPU Allocator将申请的物理内存地址data_ptr返回给进程0。
  3. 进程0将实际物理内存地址data_ptr通过进程间通信传给进程1。
  4. 进程0触发内存拷贝，将CPU的内存拷贝到实际NPU物理地址上。
  5. 进程0和进程1通过物理内存地址data_ptr和offset构建Tensor。

## 接口说明

```python
from mindiesd.share_memory import init_share_memory, share_memory
```

### init_share_memory

初始化进程间共享内存管理器。

```python
init_share_memory(instance_world_size, instance_id, master_addr="127.0.0.1", base_port=5555)
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| `instance_world_size` | `int` | 是 | - | 总实例数（`>= 1`） |
| `instance_id` | `int` | 是 | - | 当前实例 ID（0 为主实例，须在 `[0, instance_world_size)` 内） |
| `master_addr` | `str` | 否 | `"127.0.0.1"` | ZMQ 通信主地址（首尾空白会被去除） |
| `base_port` | `int` | 否 | `5555` | ZMQ 基础端口（须在 `(0, 65535]` 内，且推导端口不越界） |

参数非法、或主实例绑定的端口被占用时，抛出 `ParametersInvalid`。

### share_memory

将模型迁移到共享 NPU 显存。

```python
share_memory(module, device=None, dtype=None)
```

| 参数 | 类型 | 必选 | 默认值 | 说明 |
|------|------|------|--------|------|
| `module` | `torch.nn.Module` | 是 | - | 待迁移的模型实例 |
| `device` | `str` / `torch.device` | 否 | `None` | 目标设备，如 `"npu:0"` |
| `dtype` | `torch.dtype` | 否 | `None` | 目标数据类型（仅浮点/复数） |

**dtype 行为**：当模型已在目标 NPU 设备上时，若指定的 `dtype` 与模型当前 dtype 不一致，
将执行 dtype 转换（历史版本会静默忽略 `dtype`）；若一致（或未指定），保持原行为直接返回、
不进入共享路径。共享同一底层 storage 的参数（如 tie weights）在迁移后仍保持共享。
**去重单位是"相同源视图"**（不是"唯一 storage"）——只有 `storage` 地址、偏移、形状、
dtype、stride 以及共轭/取负标志**全部相同**才复用同一次迁移（每个唯一源视图共享/重建一次）；
任一项不同的视图（如转置、同一 storage 上不同偏移的等形切片、共轭视图）各自独立迁移。

非法参数（模块类型、dtype 类型）抛出 `ParametersInvalid`；同一 storage 的不同视图（形状/dtype/stride 不同）
各自独立迁移，不视为冲突；
子进程等待共享句柄超时抛出 `TimeoutError`。

### 使用示例

主实例（加载权重并共享）：

```python
from mindiesd.share_memory import init_share_memory, share_memory

init_share_memory(instance_world_size=2, instance_id=0)
model = ModelClass().to("npu")
model = share_memory(model, device="npu:0")
```

从实例（接收共享内存）：

```python
from mindiesd.share_memory import init_share_memory, share_memory

init_share_memory(instance_world_size=2, instance_id=1)
model = ModelClass()  # 不加载权重
model = share_memory(model, device="npu:0")  # 通过共享句柄构建 Tensor
```

主实例将权重所在 NPU 物理地址通过 ZMQ 广播给从实例，从实例通过同一物理地址构建 Tensor，实现多进程共享同一片显存。

**安全边界**：REQ 通道的实例号只做范围校验（`1..instance_world_size-1`），不是身份认证——
协议假定同一调度域内无恶意进程。若跨域部署，需在链路层自行隔离（端口可预测：`base_port + device_id + 100/101`）。

**同步开销**：每个**唯一源视图**（不是"唯一 storage"）需要若干轮 REQ/REP 往返（握手 + 确认），
随 `instance_world_size` 线性增长（ws=2 约 5 条消息/视图，ws=8 约 29 条）。
注意：同一底层 storage 上**不同偏移/步幅的视图会分别广播**，因此按"唯一 storage"统计会**低估**同步次数。
大规模模型（上千视图）在加载阶段会有可测量的额外耗时；如需极致加载速度，可考虑批量协议（当前实现以确定性优先）。

**失败语义**：共享迁移按 storage 逐个进行；若中途抛出 `TimeoutError`，此前的 storage 已迁移完成、
模块处于部分迁移状态（对象已被就地修改），调用方应丢弃该模块实例而非继续使用。
重试同一 `share_memory` 调用不安全（协议按调用推进序号），需重新初始化管理器后重来。

**失败后如何恢复**（R5-7）：各实例应先**协调**一致停下（旧会话是同步协议，单方重启会错位）；
**主实例须先关闭其旧管理器**（或统一换一组可用端口），否则主实例仍持有原监听端口，
新管理器在同一端口上绑定会再次失败；随后各实例用同一组参数重新 `init_share_memory` 并对**新模块**重新调用 `share_memory`。

**非连续参数**：去重判定会区分 stride 等视图属性（转置等视图各自独立迁移）；**主端共享前会把
非连续视图 `contiguous()` 化，从端也按连续布局重建**，因此两端布局始终一致（不再出现
"主端非连续、从端连续"导致的数值错位）。

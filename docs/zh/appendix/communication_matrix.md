# MindIE SD 通信矩阵

本表记录 MindIE SD 核心库按功能启用的网络连接，以及仓库内服务化样例与算子性能基准工具涉及的监听端口和进程间通信连接。表中的“源设备”是建立连接的一方；消息或数据的实际流向可能与建立连接方向相反。源端口由操作系统分配，不承诺固定的临时端口范围。

MindIE SD 默认单进程本地调用不监听网络端口；以下端口仅在显式启用对应特性、运行服务化样例、多卡分布式推理或算子性能基准工具时开启。

>[!NOTE] 说明
>datadist、HCCL、LCCL 和 ATB 相关通信矩阵请参考 [CANN 通信矩阵](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/maintenref/refdoc/refer001.html)。

## 核心特性按功能启用的通信

|源设备|源IP地址|源端口|目的设备|目的IP地址|目的端口（侦听）|协议|端口说明|侦听端口是否可更改|认证方式|加密方式|所属平面|版本|特殊场景|备注|
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
|显存共享从实例（`instance_id != 0`，ZMQ REQ）|从实例主机或容器 IP（默认 `127.0.0.1`）|系统分配|显存共享主实例（`instance_id == 0`，ZMQ REP）|`master_addr`（默认 `127.0.0.1`）|`base_port + device_id + 101`（默认 `5656 + device_id`）|TCP|ZeroMQ REQ/REP：从实例发送 `READY` 并接收主实例 `ACK`，用于协调共享句柄广播|是|无|无|内部接口|MindIE SD 3.0.0 及以上|启用 `mindiesd.share_memory.init_share_memory()` 时|见 [显存共享](../features/share_memory.md)；默认 `master_addr="127.0.0.1"`、`base_port=5555`；同机多卡启用时各组 `pub_port` 需间隔 ≥ 2（避免端口重叠）|
|显存共享从实例（`instance_id != 0`，ZMQ SUB）|从实例主机或容器 IP（默认 `127.0.0.1`）|系统分配|显存共享主实例（`instance_id == 0`，ZMQ PUB）|`master_addr`（默认 `127.0.0.1`）|`base_port + device_id + 100`（默认 `5655 + device_id`）|TCP|ZeroMQ PUB/SUB：主实例向从实例广播经白名单序列化（`safe_dumps`/`safe_loads`）的 NPU 显存共享句柄（数据由主实例流向从实例）|是|无|无|内部接口|MindIE SD 3.0.0 及以上|启用 `mindiesd.share_memory.init_share_memory()` 时|见 [显存共享](../features/share_memory.md)；默认 `master_addr="127.0.0.1"`、`base_port=5555`；仅传输共享句柄元数据|
|DyEPLB Worker 进程（各 EP Rank）|Worker 主机或容器 IP（单机默认 `localhost`）|系统分配|DyEPLB Scheduler 进程（`mindiesd.eplb.eplb_scheduler`）|`--host` 配置地址（默认 `localhost`）|默认 `50001`|TCP|Python `BaseManager`：Worker 经 `upload_queues` 上报专家负载，调度器经 `instruction_queues` 下发 `UPDATE_LAYOUT`，Worker 本地入队 `PROFILE`|是|`BaseManager` `authkey` 共享密钥认证（HMAC 挑战-响应）|无|管理面|MindIE SD 3.0.0 及以上|启用 DyEPLB 并启动 `mindiesd.eplb.eplb_scheduler` 时|见 [动态专家负载均衡](../features/DyEPLB.md)；通过 `--host`/`--port`/`--auth_key`、Worker `auth_key` 或 `EPLB_AUTH_KEY` 配置，多进程须配置相同非空密钥|

## 分布式并行与服务化样例通信

`mindiesd.parallel` / `mindiesd.layers.usp` / `mindiesd.layers.moe` 不新开监听端口，复用或经 `dist.new_group` 派生调用方进程组；以下端口用于多卡初始化与服务化样例。

|源设备|源IP地址|源端口|目的设备|目的IP地址|目的端口（侦听）|协议|端口说明|侦听端口是否可更改|认证方式|加密方式|所属平面|版本|特殊场景|备注|
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
|用户客户端|客户端 IP|系统分配|服务化样例服务端（`examples/service/server.py`）|服务端主机或容器 IP（默认侦听 `0.0.0.0`）|默认 `6000`|TCP|HTTP：`POST /generate` 推理请求|否（需修改样例脚本）|无|无|数据面|MindIE SD 3.0.0 及以上|运行 `examples/service/server.py` 服务化样例时|硬编码于 `examples/service/server.py`（`0.0.0.0:6000`），仅用于演示与测试，未提供鉴权与 TLS；内部使用本地 Ray 调度 Worker|
|非 0 号 Rank 推理 Worker 进程|Worker 主机或容器 IP（单机默认 `127.0.0.1`）|系统分配|0 号 Rank 主进程（PyTorch `c10d` `TCPStore`）|`MASTER_ADDR`（单机默认 `127.0.0.1`）|`MASTER_PORT`（默认 `29500`，可自定义）|TCP|`torch.distributed` 进程组握手建链与元数据交换（TP、Ulysses/CP、CFG、MoE EP 等）|是|无|无|数据面|MindIE SD 3.0.0 及以上|启用多卡或多机并行推理时|见 [多卡并行](../features/parallelism.md)；`examples/service/worker.py` 默认 `127.0.0.1:29500`；`torchrun` 通过 `--master_addr`/`--master_port` 或环境变量配置；建链后卡间通信归属 CANN HCCL|

## 开发与评测工具通信

以下端口仅在运行 `benchmarks/` 算子性能基准工具进行多卡或多节点评测时启用，非推理运行期端口。

|源设备|源IP地址|源端口|目的设备|目的IP地址|目的端口（侦听）|协议|端口说明|侦听端口是否可更改|认证方式|加密方式|所属平面|版本|特殊场景|备注|
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
|基准测试次节点进程（`node_rank != 0`）|次节点主机或容器 IP|系统分配|基准测试主节点进程（`node_rank == 0`）|`npu_launch.py --master_addr`（默认 `localhost`）|默认 `49372`（`--host_port`）|TCP|PyTorch `c10d` / Gloo：多节点算子基准测试 Host 侧同步（预留端口）|是|无|无|管理面|MindIE SD 3.2.0 及以上|运行 `benchmarks/xpu-perf-plugin/npu_launch.py` 且 `--node_world_size > 1` 时|仅 `npu_launch.py` 提供 `--host_port` 参数（上游 `xpu-perf` 预留，当前未触发）；`mindie_bench.py` 单机运行时不启用|
|基准测试多卡 Worker 子进程（非 0 号 Rank）|Worker 主机或容器 IP（单机默认 `localhost`）|系统分配|基准测试 0 号 Rank 主进程（`XCCLEngine` `TCPStore`）|`--master_addr`（默认 `localhost`）|默认 `49373`（`--device_port`）|TCP|PyTorch `c10d`：多卡 HCCL 集合通信建链与 Gloo 同步|是|无|无|数据面|MindIE SD 3.2.0 及以上|运行 `mindie_bench.py` 或 `npu_launch.py` 多卡评测（总卡数 > 1）时|`npu_launch.py` 通过 `--master_addr`/`--device_port` 配置，`mindie_bench.py` 使用内置默认值；`--server_port`（默认 `49371`）仅配置展示不监听；建链后卡间通信归属 CANN HCCL|

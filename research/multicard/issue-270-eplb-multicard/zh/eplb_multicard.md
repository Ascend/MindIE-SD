# EPLB 多卡集成验证

四组 BF16 真机短例通过：2 卡 A2A、AG、EX，以及 4 卡 A2A。每组执行两轮负载漂移与布局更新。这个结果验证 EPLB 组件与专家并行（EP）前向夹具的联调行为。

A2A、AG、EX 是 scheduler 的布局算法。本轮所有前向统一使用 `dist.all_to_all_single`。这些结果不代表完整模型测试，也不代表完整 AG all-gather 前向验证。

## 示例和生产链路

例如，2 卡 A2A 的第一轮输入集中访问专家 0 和 1。scheduler 更新布局后，4 个全局专家改变 owner rank。每张卡仍按同一个 global expert ID 读取对应权重。ON 和 OFF 输出逐位一致。

生产 EPLB 链路如下：

1. `ExpertLoadCollector.collect_expert_load` 接收排序后的 global expert ID。`npu_moe_compute_expert_tokens` 生成累计边界，collector 累积这些边界。
2. `ProfileTaskTransfer` 按 `lb_interval` 发出 profile task。`task_manager.expert_info_transfer_pool` 读取 task。`handle_profile_task` 读取 collector 的负载与当前 local expert list，并放入 upload queue。
3. `eplb_scheduler` 收齐同一层全部 rank 的 profile。scheduler 将累计边界还原为专家负载，再调用 `greedy_algorithm.py` 中对应的 A2A、AG 或 EX service。
4. scheduler 通过 manager instruction queue 返回新的 device map、local map、local expert list 与 expert transfer tensor。
5. `handle_update_layout_task` 从完整 CPU expert 权重中选取新布局。handler 在 transfer stream 上搬运 map 和权重，并调用 `DynamicDispatcher.copy_module_weight_and_map`。
6. 前向调用 `DynamicDispatcher.check_consistency` 做跨 rank 一致性检查。检查通过后，前向调用 `update_module_weight_and_map` 消费更新。之后 `get_device_indices` 决定 token 的 owner rank。

夹具直接调用生产 collector、worker pool、scheduler IPC 和 EPLB dispatcher。专家前向使用 `torch_npu.npu_grouped_matmul`。独立 reference 按 global expert ID 逐专家执行普通 matmul，不使用 EPLB map。

`mindiesd.eplb.dispatcher.DynamicDispatcher` 与 `mindiesd.layers.moe.token_dispatcher.DynamicDispatcher` 是不同类。普通 `fused_moe(dispatcher_type="dynamic")` 链路目前没有自动接入 EPLB collector、scheduler worker 和迁移更新。

## 固定配置与身份

基线提交为 `f56b2f4490f143021988553dd38918fd0e6271b3`。下表来自该基线加认证修复与新增测试的候选源码。它是格式化前的实验记录。最终提交源码需由主控重新验证。

参数为 8 experts、1 layer、hidden size 128、intermediate size 256、每 rank 128 tokens、top-k 2、BF16、seed 270。每臂 warmup 1 次，然后记录 3 次热样本。scheduler 使用 `max_move=2`、`redundant=0`、`block_num=1`。`sync_diagnostic=false`。

环境记录为 Python 3.12.13、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post6。启动脚本 source CANN 9.1.0 的 `set_env.sh`。实验机器和卡组由主控的资源记录标识。

模型身份为 `eplb-arbitrary-layout-fixture-v1`。每层的完整全局权重指纹为：

- `weight1_sha256=1cb0d5aa37112ffc6a9a3ef03e73c47df2ac79a906cbbf6af97823b6e40a62b9`
- `weight2_sha256=12325eec86209218191a790f427187570d482308ae490d6a3cda64b1253cbc32`

使用 `world_size + configuration_hash` 联合标识配置。当前 hash 不包含卡数，也不包含所有启动参数。联合标识还需配合源码与启动记录。2 卡和 4 卡 A2A 的 hash 相同。

| world_size | scheduler_algorithm | configuration_hash |
| --- | --- | --- |
| 2 | A2A | `241a65aae103edebfa4aa7af20bd2b5015e1b9a02db83fbc1bd9dfaa16e3e65d` |
| 2 | AG | `34003abbbbb24d6ffd76eb9560a56838832784dc535fe7002b8c6175974e89f4` |
| 2 | EX | `194072016212ee3f5fd3ca78bf834f490fac8b2176e0e76acde032f94c24496a` |
| 4 | A2A | `241a65aae103edebfa4aa7af20bd2b5015e1b9a02db83fbc1bd9dfaa16e3e65d` |

## 功能结果

下表中的 profile、update 和 dispatch 都是每个 rank 的计数。两轮 owner 改变数是全局计数。

| 卡数 | 调度算法 | dtype | 层数 | 两轮 owner 改变数 | 每 rank profile/update | 每 rank dispatch | ON/OFF | reference | 退出码 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | A2A | BF16 | 1 | 4/6 | 2 / 2 | 8 | PASS | PASS | 0 |
| 2 | AG | BF16 | 1 | 4/6 | 2 / 2 | 8 | PASS | PASS | 0 |
| 2 | EX | BF16 | 1 | 2/2 | 2 / 2 | 8 | PASS | PASS | 0 |
| 4 | A2A | BF16 | 1 | 6/5 | 2 / 2 | 8 | PASS | PASS | 0 |

每组的所有 rank 均通过以下检查：

- 两轮 profile 读取值与期望累计边界一致。
- 两轮 update 均被消费，且每轮至少一个 global expert 改变 owner。
- 迁移后的每个 local weight 与该 global expert 的完整原始权重逐位一致。
- device map、local map 与所有 rank 汇总的 layout 一致。
- 每轮 ON dispatcher 实际调用 `warmup + repeats = 4` 次。OFF 路径没有调用 dispatcher。
- ON/OFF 输出逐位一致。ON/reference 和 OFF/reference 均通过 `rtol=atol=0.01` 的 BF16 数值门。
- rank report、phase report 和 ON/OFF/reference tensor dump 已生成。

参考实现使用不同的 matmul 分组。数值门包含相对误差与绝对误差。单个最大绝对误差超过 0.01 不等于门失败。逐位一致的结论只用于 ON/OFF。

## CPU tensor IPC 认证修复

首次多卡运行中，worker 已通过 manager 认证。worker 读取 scheduler 返回的 tensor storage 时仍报 `AuthenticationError: digest received was wrong`。独立 CPU 子进程回归复现了该错误：1 failed、1 passed。

原因是 manager proxy 认证与 multiprocessing tensor storage 的 `resource_sharer` 认证使用不同入口。scheduler 设置了进程 authkey，独立 worker 仍使用默认进程 authkey。

修复位于 `mindiesd/eplb/task_manager.py` 的 `connect_to_schedule_manager`（保留于 `PR !724` / `6389499f9b`，本纯归档 `experimental` 分支未修改核心库文件）。manager 连接成功后，该函数先设置 `multiprocessing.current_process().authkey`，再取得 queue proxy。在合入 `PR !724` 修复的分支上，认证组合套件为 9 passed、14 subtests passed。日志另有 15 个警告，主要来自 PyTorch 弃用提示与多线程进程 fork 提示。该 CPU 回归不占用 NPU。

## 同窗性能与噪声

计时顺序是 OFF→ON→OFF。每个样本在前向前后同步 NPU。报告取所有 rank 的最大耗时。scheduler 等待单独记录，不计入 steady-layout forward。

令 `B1` 和 `B2` 为前后 OFF 均值。控制均值为 `(B1+B2)/2`。噪声地板取两侧 OFF 样本总体标准差与 `abs(B1-B2)/2` 的较大值。只有 `abs(ON-control) > 3*noise_floor`，夹具才写 `resolved`。

| 卡数 / 算法 | phase | 控制均值 | ON 均值 | 噪声地板 | ON－控制 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 / A2A | 0 | 4.3197 | 4.2575 | 0.4258 | -0.0621 | 噪声内 |
| 2 / A2A | 1 | 3.9873 | 4.1256 | 0.2406 | +0.1383 | 噪声内 |
| 2 / AG | 0 | 4.2691 | 4.7419 | 0.1861 | +0.4728 | 噪声内 |
| 2 / AG | 1 | 4.3023 | 4.3737 | 0.1378 | +0.0714 | 噪声内 |
| 2 / EX | 0 | 3.9904 | 4.0078 | 0.3210 | +0.0174 | 噪声内 |
| 2 / EX | 1 | 4.0742 | 4.3477 | 0.1708 | +0.2735 | 噪声内 |
| 4 / A2A | 0 | 5.1537 | 5.1912 | 0.3404 | +0.0375 | 噪声内 |
| 4 / A2A | 1 | 4.9473 | 5.1822 | 0.0776 | +0.2348 | 可分辨；ON 较慢 |

没有一轮证明 EPLB 带来性能收益。4 卡 A2A 第二轮的 ON 慢约 0.235 ms，略高于三倍噪声门限。它是历史短例的观测（采集于评审修复移除 ON 计时路径冗余 `owner_and_slot` 调用之前），仍需更多同窗重复；修复后的新采样应与上述历史记录分开统计。不同卡数组和不同调度模式的独立窗口不做绝对耗时比较。

<details>
<summary>三次热样本原始值，单位 ms</summary>

| world_size / mode | phase | off_before | on | off_after |
| --- | --- | --- | --- | --- |
| 2 / A2A | 0 | 4.5173, 3.9282, 3.8368 | 4.3626, 4.2304, 4.1796 | 5.1280, 4.2642, 4.2436 |
| 2 / A2A | 1 | 3.8465, 3.9504, 4.5198 | 4.1510, 4.1829, 4.0428 | 3.8483, 3.8726, 3.8863 |
| 2 / AG | 0 | 4.6433, 4.1359, 4.0731 | 4.8656, 4.6772, 4.6830 | 4.1928, 4.2332, 4.3363 |
| 2 / AG | 1 | 4.4984, 4.4284, 4.3762 | 4.3928, 4.3436, 4.3846 | 4.2027, 4.1439, 4.1640 |
| 2 / EX | 0 | 4.6105, 4.1707, 3.9474 | 4.1140, 3.9642, 3.9453 | 3.6912, 3.7118, 3.8107 |
| 2 / EX | 1 | 3.9239, 4.4245, 3.9034 | 4.7800, 4.1693, 4.0936 | 4.0678, 4.0536, 4.0719 |
| 4 / A2A | 0 | 5.8675, 5.0921, 4.8872 | 5.2259, 5.1782, 5.1695 | 4.8512, 5.2016, 5.0228 |
| 4 / A2A | 1 | 5.0275, 4.9189, 5.0220 | 5.1598, 5.2134, 5.1733 | 4.8542, 5.0147, 4.8468 |

</details>

## 复现命令

先 source 匹配的 CANN 环境并在仓库根目录执行。scheduler 和全部 worker 必须使用同一个非空 `EPLB_AUTH_KEY`。以下变量由运行者提供。输出目录应为该 run 的独立目录。（注：`../README_multicard.md` 另保留早期两卡三轮进程内队列原型的历史记录；当前归档的 `run_multicard_eplb.py` 执行下方两轮外部调度器 IPC 实验。）

~~~shell
source "$CANN_ROOT/set_env.sh"
export PYTHONPATH="$PWD"
export EPLB_AUTH_KEY="$KEY"
python -m mindiesd.eplb.eplb_scheduler \
  --world_size 2 --host 127.0.0.1 --port "$PORT" \
  --mode A2A --expert_num 8 --block_num 1 \
  --max_move 2 --redundant 0
~~~

scheduler 就绪后，在同环境运行：

~~~shell
torchrun --standalone --nproc_per_node=2 \
  research/multicard/issue-270-eplb-multicard/run_multicard_eplb.py \
  --mode A2A --layers 1 --dtype bfloat16 \
  --tokens-per-rank 128 --warmup 1 --repeats 3 \
  --scheduler-port "$PORT" --output-dir "$OUT"
~~~

测试脚本不会启动 scheduler。更换模式时，scheduler 与 fixture 的 `mode` 必须相同。更换卡数时，`world_size` 与 `nproc_per_node` 必须相同。长任务使用独立 tmux 会话。结束后只回收本 run 的 scheduler PID，并保留退出码与清理快照。

可在本归档分支直接单独运行的 CPU 辅助检查：

~~~shell
python -m unittest discover -s research/multicard/issue-270-eplb-multicard -p test_multicard_support.py -v
python research/multicard/issue-270-eplb-multicard/multicard_support.py --selftest
~~~

`research/multicard/issue-270-eplb-multicard/test_tensor_ipc_auth.py` 用于验证保留在 `PR !724`（`6389499f9b`）中的 `mindiesd/eplb/task_manager.py` `authkey` 修复，并依赖同属 `PR !724`、未随本 PR 归档的 `tests/eplb/test_scheduler_auth.py` 辅助模块。在未合入 `PR !724` 修复的分支上运行该用例预期会失败（缺少辅助模块或复现 `AuthenticationError: digest received was wrong`），应跳过或仅在合入 `PR !724` 修复后执行：

~~~shell
python -m unittest research/multicard/issue-270-eplb-multicard/test_tensor_ipc_auth.py -v
~~~

## 证据索引与限制

任务证据根目录为 `work-20261010-multicard-close/`。该目录属于运行材料，不作为包安装内容。

| 内容 | 相对任务根目录的路径 |
|---|---|
| 2 卡 A2A | `evidence/270/smoke-2-a2a-fixed/summary.json` |
| 2 卡 AG | `evidence/270/ag-2-fixed/summary.json` |
| 2 卡 EX | `evidence/270/ex-2-fixed/summary.json` |
| 4 卡 A2A | `evidence/270/a2a-4-fixed/summary.json` |
| 认证修复前后日志 | `logs/tensor-auth-baseline.log`、`logs/tensor-auth-fixed.log` |
| tensor dump | 各 run 目录的 `rank-*-phase-*-layer-*.pt` |

当前验证为 BF16 单层、8 个无冗余专家。4 卡 AG、4 卡 EX、更多层、FP16、冗余布局和完整模型仍未验证。

`task_handler.py` 在 transfer stream 上异步 H2D。接口目前没有向前向暴露完成 event。短例通过不替代该同步边界的独立验证。

功能 smoke、性能观测和生产模型接线是三个独立结论。本页记录前两项。生产模型接线仍需调用方实现。

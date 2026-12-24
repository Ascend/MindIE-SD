# EPLB 两卡组件测试报告

本页保留早期两卡三轮进程内调度原型实验的历史记录，并补充当前归档版外部调度器夹具的复现入口。
当前归档目录中的 `research/multicard/issue-270-eplb-multicard/run_multicard_eplb.py` 执行两轮负载漂移与外部 `eplb_scheduler` IPC 联调（见 [zh/eplb_multicard.md](zh/eplb_multicard.md) 与 [en/eplb_multicard.md](en/eplb_multicard.md)），无法直接复现下节记录的早期三轮进程内队列原型。

## 当前归档夹具复现步骤

在仓库根目录执行。先加载匹配的 CANN 环境并设置非空 `EPLB_AUTH_KEY`，再独立启动外部调度器（`PYTHON` 默认使用当前环境中的 `python`）：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONPATH="$PWD"
export EPLB_AUTH_KEY="${EPLB_AUTH_KEY:?must set non-empty EPLB_AUTH_KEY}"
PYTHON="${PYTHON:-python}"
"$PYTHON" -m mindiesd.eplb.eplb_scheduler \
    --world_size 2 --host 127.0.0.1 --port "${PORT:-29601}" \
    --mode A2A --expert_num 8 --block_num 1 \
    --max_move 2 --redundant 0
```

外部调度器就绪后，在同一环境中指定空闲两卡与独立输出目录运行归档脚本：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 \
    research/multicard/issue-270-eplb-multicard/run_multicard_eplb.py \
    --mode A2A --layers 1 --dtype bfloat16 \
    --tokens-per-rank 128 --warmup 1 --repeats 3 \
    --scheduler-port "${PORT:-29601}" --output-dir "${OUT:?must set output dir}"
```

本归档中的 CPU 辅助逻辑检查可直接运行 `test_multicard_support.py` 与 `multicard_support.py --selftest`；`test_tensor_ipc_auth.py` 用于验证保留在 `PR !724`（`6389499f9b`）中的 `mindiesd/eplb/task_manager.py` 认证修复（详见 [zh/eplb_multicard.md](zh/eplb_multicard.md)）。

## 历史记录：早期两卡三轮进程内调度原型

以下为早期版本（切换至外部 `eplb_scheduler` IPC 夹具前，基线 `f56b2f4490f143021988553dd38918fd0e6271b3`）的两卡测试记录：
真实两卡测试退出码为 0，A2A、AG、EX 各完成 3 次布局更新，所有更新后输出与关闭 EPLB 的专家前向一致，最大绝对误差为 0。

- 环境：openEuler 24.03 LTS-SP3，CANN 9.1.0，Python 3.12.13，PyTorch 2.10.0+cpu，Torch-NPU 2.10.0.post6，两张 910B4。
- 配置：8 个专家、每 rank 128 个 token、固定 seed=270；两个 rank 使用相同样本和输入，不覆盖 rank 间不同输入。

| 调度算法 | 更新次数 | rank 0 布局 | rank 1 布局 | max_abs |
| --- | ---: | --- | --- | ---: |
| A2A | 3 | [0,5,3,7] | [1,4,2,6] | 0 |
| AG | 3 | [0,5,3,7] | [1,4,2,6] | 0 |
| EX | 3 | [4,1,2,3] | [0,5,6,7] | 0 |

同配置重复前向和迁移权重逐位检查通过。三次更新的布局保持稳定。
跨布局对拍阈值为 rtol=1e-5、atol=1e-6；该历史轮次实测误差为 0。
collector 输出累积边界 `[80,112,116,120,124,128,128,128]`。
脚本用 `bincount.cumsum` 核对累积边界。
现有 `process_expert_num` 用 `numpy.diff` 还原计数 `[80,32,4,4,4,4,0,0]`。
该轮次没有修改产品负载算法。

原始日志为 `issue270/logs/multicard-final.log`，退出码文件为 `multicard-final.exit`。

## 历史原型验证范围

上述早期记录使用真实 EPLB 采集、调度和迁移组件，实际通信为 HCCL all-gather/all-reduce。
A2A、AG、EX 表示调度算法，不表示三种通信路径均已验收。
早期原型的调度报告通过进程内队列传递，未覆盖完整 manager IPC 集成（完整外部调度器 IPC 与 `all_to_all_single` 两轮联调见 [zh/eplb_multicard.md](zh/eplb_multicard.md)）。
完整模型因没有模型权重未运行。早期原型未覆盖 all-to-all 传输。
耗时包含预热，仅保留采样记录，不报告性能收益或模型加速。

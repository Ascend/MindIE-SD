# HiDream 类 MoE 多卡验证

本报告验证 `fused_moe` 的路由、专家计算和真实 HCCL 通信。测试使用精简结构层和随机权重。测试没有加载 HiDream checkpoint，也没有生成图像。结构层通过不代表完整模型质量或性能验收。

## 上游结构依据

依据 [HiDream-I1 固定提交](https://github.com/HiDream-ai/HiDream-I1/tree/5f92bab45f1dfb1e794ee357286a5b837eaf4400) 的公开源码：

- `hi_diffusers/models/moe.py`：softmax top-k 默认保留原始权重。MoE 输出包含 routed experts 和共享专家。
- `hi_diffusers/models/transformers/transformer_hidream_image.py`：构造默认值为 4 个 routed experts、top-k=2。默认隐藏宽度为 `20 * 128 = 2560`。
- `hi_diffusers/models/attention.py`：SwiGLU 中间宽度先取 `int(2 * hidden_dim / 3)`，再上取整到 256。上述默认值对应 routed 中间宽度 6912，共享专家中间宽度 3584。

这些字段来自上游源码的构造默认值。它们没有替代 checkpoint config 的核对结果。测试缩小隐藏宽度，同时保留专家路由和共享专家结构。

## 验证配置

| 配置 | 专家数 | top-k | 隐藏宽度 | routed 中间宽度 | shared 中间宽度 |
|------|--------|-------|----------|-----------------|-----------------|
| HiDream 源码默认精简层 | 4 | 2 | 128 | 512 | 256 |
| HiDream 类低扇出精简层 | 8 | 1 | 256 | 768 | 512 |

两种配置均覆盖 BF16 和 FP16。每种 dtype 覆盖 2 卡、4 卡的 EP static、EP dynamic、EP auto 和 TP static。输入分别使用完整的 7 个 token，以及每 rank 3 个 token 的等长分片。偏斜路由补充空专家和零通信 split。

`fused_moe` 一次只选择一种通信模式。有效 EP 优先于 TP。此矩阵没有宣称 TP×EP 混合并行。EP 沿专家维分片。TP 分别切分 SwiGLU gate/up 的中间维，再切分 down 的输入维。

HiDream 原始路由通过 `custom_routing_function` 传入。该函数保留 softmax top-k 权重。原生路由另行覆盖归一化 softmax、分组 sigmoid 和缩放系数。

## 精度判据

测试固定 seed=20261010。测试保留三个独立参考：CPU 分阶段 BF16/FP16、CPU FP32 和单卡 NPU 完整权重 static 前向。非并列的路由 IDs 严格相同。并列边界按合法 top-k 分数集合检查。padding 行按原始 token 数标为无效，不进入真实 token 统计。同配置重复前向记录 `torch.equal`，并保存冻结数值门下的误差。逐位一致和数值等价分别报告。

| dtype | rtol | atol |
|-------|------|------|
| BF16 | 0.03 | 0.002 |
| FP16 | 0.005 | 0.0005 |

跨卡规约使用上述数值门。报告分别保存三个参考的最大绝对误差和相对 L2。数值门通过不写成逐位等价。共享专家结果单独加入 routed 输出后再次对拍。

异常验证覆盖 dynamic 缺少 EP、top-k 越界、全局专家数与 EP 不整除、隐藏宽度不匹配、路由类型错误、分组约束错误和 dynamic 本地专家划分错误。各 rank 同步触发异常。测试检查异常分支没有进入 collective。

## 复现命令

入口为 `research/multicard/issue-265-hidream-moe/run_hidream_multicard.py`。`--plan-only` 不导入 torch，也不初始化设备。

```bash
python research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --plan-only
```

在同域空闲卡组中运行。先 source 对应 CANN 正式版本的 `set_env.sh`。测试进程应使用当前源码对应的 PTA 插件。

```bash
export OMP_NUM_THREADS=1 HCCL_EXEC_TIMEOUT=60
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --output-dir /TASK/evidence/265/run-2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc_per_node=4 research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --output-dir /TASK/evidence/265/run-4
```

`/TASK` 指独立任务目录。设备号指当前容器的逻辑设备。先核对逻辑设备与物理卡映射。两条命令串行运行。远端长任务放在 tmux 会话中。每 rank 保存独立 JSON、真实 collective 计数、split sizes、输出 SHA256 和判据。

## 本轮结果

2 卡和 4 卡真实 HCCL 全矩阵均通过冻结数值门。4 卡复验同时记录逐位重复结果，避免把数值等价写成逐位等价。

| 检查 | 状态 | 证据 |
|------|------|------|
| 2 卡真实 HCCL MoE 全矩阵 | PASS；每 rank 36 前向、4 路由、7 异常；退出码 0 | `evidence/265/run-2-v2/rank-{0,1}.json` |
| 4 卡真实 HCCL MoE 全矩阵 | PASS（L2 数值门）；每 rank 36 前向、4 路由、7 异常；退出码 0 | `evidence/265/run-4-v3/rank-{0,1,2,3}.json` |
| 4 卡重复前向逐位结果 | 144 个 rank-case 中 116 个 `torch.equal`；28 个 TP static 记录出现受控规约差异，但均通过对应 dtype 数值门 | 同上 `repeat_bitwise_equal`、`repeat_error` |
| MoE CPU 单独进程回归 | 41 passed、16 skipped、44 subtests | 主控已记录 |
| EPLB CPU 单独进程回归 | 20 passed、5 skipped、14 subtests | 主控已记录 |

4 卡 TP static 的重复前向差异来自多卡规约顺序。BF16 重复输出最大绝对差为 0.001953125。FP16 最大绝对差为 0.0001220703125。EP static、EP dynamic、EP auto 的重复前向均逐位一致。报告将 4 卡结论标为 L2 数值等价，不宣称全部 L1 逐位等价。

MoE 和 EPLB 回归使用独立进程。联合 collection 曾受到 EPLB fault-mode 测试的 `sys.modules` 替换影响。此现象单独记录，不作为 MoE 多卡实现缺陷的证据。

首轮 2 卡运行在 dynamic padding 行的 top-k 并列检查处失败。失败证据保留于 `run-2`。测试 oracle 随后修正合法并列集合规则。产品逻辑与冻结数值门保持原值。上述实测记录对应的脚本 SHA256 为 `ec0795ea586baa82b56311033c8ca641714308177b00ac4cdb2415fffe9dbff1`（后续评审修复增强了 FP32 参考路由精度、并列边界判据与偏斜零分片断言，需在 NPU 上重新复测）。

2 卡 routed+shared 对 CPU FP32 的最大绝对误差：BF16 为 0.0036001，FP16 为 0.0004042。4 卡对应最大绝对误差为 BF16 0.00532985、FP16 0.000551105。4 卡 routed+shared 对 CPU FP32 的最大相对 L2 为 BF16 0.00481366、FP16 0.000614895。全部逐元素断言通过冻结门限。

## 范围限制

本报告覆盖随机权重结构层。真实 checkpoint、完整 DiT、多步生成和图像质量仍属于后续验收。结构层耗时只用于核对运行稳定性。结构层耗时不外推完整 HiDream 加速比。

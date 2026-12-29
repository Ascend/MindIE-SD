# Issue #249 验证与验收映射

本交付提供 Wan FFN 残差门控融合原型，复用 CANN Addcmul。
原型通过显式示例启用。完整模型质量尚未验收。

## 验收对应

| Issue 要求 | 本交付 |
| --- | --- |
| 候选清单 | [design.md](design.md) 的五类视频/视觉链路候选 |
| 设计与原型 | [residual_gate.py](residual_gate.py) 的 FP32 计算与输出转换 |
| 精度与性能方法 | benchmark.py、contract_probe.py、summarize.py 和两个 UT 文件 |
| 模型功能与收益分析 | [评估报告](evidence/report.md) 的 Wan2.2 对照和 Profiler 分析 |

## 2026-10-21 评审修复与验证

源码分叉基线为 44fbd543133ea8ced34b63c7579e78776c236108。
本轮使用单卡 Ascend910B3 64 GB、CANN 9.1.0、Python 3.10.12、torch 2.9.0+cpu、
torch_npu 2.9.0 和 Diffusers 0.35.1。调用已安装的 CANN kernel，没有构建新的自定义 kernel。

gate 现在接受可广播到 [B,S,D] 的形状，并拒绝扩张输出。
旧的 [B,1,D] 限制来自逐样本时间嵌入布局；Wan2.2 的逐 token 时间嵌入实际产生 [B,S,D] gate。

- 旧实现运行新增广播测试：72 failed、55 passed。修复后两份专项 UT：134 passed。
- NPU 广播契约 84 项、随机 Wan 输入对照 21 项通过。
- 18 组独立抵消输入在 NPU 的 FP32 输出及 FP16/BF16 输出转换后逐位一致；CPU FP32 负对照检出 12 组差异。
- Wan2.2-TI2V-5B 的基线、融合各重复 2 次，两步 latent 与最终视频张量逐位一致。
- 每次模型推理命中 60 次 FFN 融合；两次精度运行的 120 次 FFN 输出与原表达式逐位一致。

上述结果只覆盖实际环境与输入，不是所有输入的等价证明。
模型的配置、计时边界、采样方法、数值和最小复现代码见 [评估报告](evidence/report.md)。
端到端中位耗时为 476.300→470.976 ms，两臂采样范围重叠，尚未证明稳定提速。

## 检查

全仓 pre-commit 在独立候选副本与纯基线副本执行，两侧均退出 1。
24 个 hook 的状态相同，其中 11 项失败，包含既有格式、静态检查问题和缺少 clang-tidy。
检查副本的自动格式修改没有带入交付源码。全仓失败保留为限制，不计为通过。
最终 11 个文件的全部适用 pre-commit hook、独立 Markdown 检查及 git diff --check 通过。

本轮未重跑全仓 UT，也未构建或验证 PTA 插件。
历史全仓 UT 曾因缺少 libPTAExtensionOPS.so 失败；该记录不计为本轮通过。

## 历史数据与采用边界

历史微基准在另一独立环境运行：Ascend910B3、CANN 9.1.0、Python 3.11.6、torch/torch_npu 2.9.0。
12 个形状与 dtype 组合逐位一致；时间汇总保留在评估报告中，与本轮模型结果分别标注。
历史抵消数据的 36 行含重复，2026-10-15 已修复为 18 组独立输入。
CSV、JSON、环境快照、原始 Profiler 和失败记录均保存在源码目录之外，不随 PR 提交。
历史同 dtype BF16 探针曾出现 kernel 时间 74.268→187.560 us 的退化。
该路径与 Wan FP32 路径分别评估，未作为真实 Wan 收益。

微基准复现见 [design.md](design.md)。每轮使用尚不存在的输出目录。
同 dtype 的低精度路径存在中间舍入差异。数学表达式相同不代表逐位等价。
常规分辨率、长视频、完整模型质量、训练、反向、compile 图命中、cold-cache 和 950 尚未验证。
Issue 的完成状态以维护者接受并合并 PR 为准。

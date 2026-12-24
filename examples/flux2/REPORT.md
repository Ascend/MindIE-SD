# FLUX.2-klein-4B 验证报告

## 结论

[Issue #278](https://gitcode.com/Ascend/MindIE-SD/issues/278) 允许验证相关 Flux 新版本。
本次使用官方 FLUX.2-klein-4B 蒸馏模型。
`flux-3-action-base` 面向动作预测，本次图像验证不使用该模型。

| 路径 | 结果 | 当前结论 |
| --- | --- | --- |
| Diffusers eager | 512、1024 完整 4 步运行成功 | 本环境可用；作为当前推荐基线 |
| 默认 MindIE-SD 融合 | 完整运行成功；真实触发 111 次图替换 | 同配置重复一致；跨配置逐位检查失败 |
| ACLGraph-only | 512 首次候选捕获以 107025 退出 | 本环境捕获失败；未获得候选性能样本 |

本轮没有采纳的无损加速方案。
默认融合的数值差异不等于已经证明图像质量不可接受。
本轮也没有通过多 prompt、多 seed 的质量验收。
结论仅覆盖下面的硬件、版本和输入。

## 配置与血缘

- 环境：[版本表](README.md#环境与权重)。单卡 910B3，CANN 正式版 9.1.0。
- MindIE-SD 基线：`44fbd543133ea8ced34b63c7579e78776c236108`。
- 官方模型 revision：`e7b7dc27f91deacad38e78976d1f2b499d76a294`。
- 固定镜像 revision：`a6e056113f18cb00eb3d9639b5c67fe60c32dd80`。
- 四个 safetensors 权重的 SHA256 均与官方一致。小文件另记录本地 SHA256。
- 模型结构：5 个双流层、20 个单流层、24 个注意力头、head_dim=128。
- 输入：batch=1，512×512 和 1024×1024，BF16，4 步，guidance=1，文本长度上限 512，seed=42。
- Prompt：`A red fox sitting in a snowy forest, soft morning sunlight, detailed photograph`。
- 归档运行期 benchmark 源码 SHA256：`f73611129308708146a19dd2cb663d6799fb6658fba452a12954455e192e671e`（评审后已就地加固原始字节 `uint8` 对比、初始化异常落盘与仓内 logger 规范）。
- 归档运行期采样源码 SHA256：`806f3eb521e8df8ca1f32f9e24786c3a2549a073db553108f50a4f2de99b0e9e`（评审后已同步 R02 版权年份）。

PTA 插件仅构建 `PTAExtensionOPS` target。
构建退出码为 0，插件实际加载成功。
匹配的 Python 开发文件放在独立任务目录。
Triton JIT 使用这些头文件。
`ldd` 在实际 Torch 动态库路径下全部解析成功。

本任务只读复用已有 Torch 环境，并单独安装上表的模型依赖。
既有 CANN 工具的 `pip check` 缺依赖仍有记录。
必要模块导入、插件加载和真实模型运行通过。
本报告不把这些结果扩大为整个 Python 环境的依赖检查通过。

## 完整请求读数

每档先做两次四步张量对拍，再做 3 次完整请求预热。
每个尺寸执行 8 个 ABBA 块。
每档均有 16 个热态样本。
墙钟包含文本编码、4 步去噪、VAE 解码和 PIL 图像转换。
墙钟排除模型加载、编译预热、张量保存和 PNG 写盘。

下表只登记最终同窗诊断读数，不登记为已采纳优化收益。
“正向块”表示该块的候选平均墙钟小于 eager。
Transformer 一列是四步 NPU 事件区间之和。
首步一列是每次热请求的第一个 Transformer 事件区间。

| 尺寸 | 路径 | 请求均值 / 标准差（ms） | Transformer 四步（ms） | 首步（ms） | 候选正向块 | L1 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 512 | eager | 472.853 / 20.993 | 320.687 | 82.604 | — | 基线 |
| 512 | 默认融合 | 472.354 / 32.183 | 314.119 | 85.817 | 2/8 | 失败 |
| 1024 | eager | 1200.800 / 32.196 | 944.019 | 233.838 | — | 基线 |
| 1024 | 默认融合 | 1150.009 / 9.416 | 914.149 | 227.755 | 8/8 | 失败 |

512 墙钟均值仅下降约 0.11%，方向混杂，效应未解析。
512 Transformer 四步区间也只有 6/8 块正向，首步均值上升。
1024 墙钟均值下降约 4.23%，四步区间下降约 3.16%。
1024 两项均为 8/8 块正向。
这些变化来自同一进程内的对照。
不同窗口的探索轮读数不与本表混用。
精度检查失败，因此两个尺寸均不作为无损优化采纳。

热态峰值 allocated memory 在 512 约为 15.33 GiB，在 1024 约为 16.46 GiB。
这是 Torch allocator 统计，包含常驻权重。
它不等于整卡 HBM 占用。

## 逐步一致性

L1 表示逐位一致性检查。
脚本比较每一步的 latent 张量，并检查最终 RGB 字节哈希。
历史归档轮次的 `bit_equal` 采用 `torch.equal` 并配合独立 uint8 视图复核，确认实际张量没有“数值相等但字节不同”的情况；当前归档的 `benchmark.py` 已改为在形状、类型与有限值检查后直接使用 `.contiguous().view(torch.uint8)` 比对原始字节，从而在脚本内直接拦截 +0.0 与 -0.0 差异。
下面的逐位结论包含该次独立字节复核。
两档各自重复的四步张量和图像均一致。
跨配置从第一步开始有差异。
下面的 relative L2 是误差张量范数除以 eager 张量范数。

| 步（从 0 开始） | 512 最大绝对差 | 512 relative L2 | 1024 最大绝对差 | 1024 relative L2 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.031250 | 0.001658 | 0.015625 | 0.001431 |
| 1 | 0.070313 | 0.004192 | 0.054688 | 0.003156 |
| 2 | 0.416504 | 0.013564 | 0.151367 | 0.008434 |
| 3 | 2.972656 | 0.069279 | 1.591797 | 0.043448 |

恢复 eager 后，热态图像哈希保持原基线。
控制臂未出现候选图像哈希。
1024 eager 图像内容检查符合狐狸、雪林和晨光的 prompt。
该内容检查只覆盖一组输入，不作为全模型质量门通过的证据。

## 算子采样与瓶颈

采样只覆盖真实 1024 输入的第一个 Transformer forward。
完整 25 层参与执行。
输入 latent 为 `[1,4096,128]`，文本特征为 `[1,512,7680]`。
每档在采样器外预热 12 次，再采集 1 次。
两档均通过采集门禁。

| 读数 | eager | 默认融合 |
| --- | ---: | ---: |
| kernel 调用数 | 1958 | 1544 |
| 逐 task duration 之和（ms） | 230.507 | 223.191 |
| 计算区间并集（ms） | 230.469 | 223.162 |
| 首末 kernel 跨度（ms） | 236.593 | 227.628 |
| 矩阵乘 duration 之和（ms） | 112.613 | 112.368 |
| 注意力 duration 之和（ms） | 45.951 | 45.956 |

矩阵乘约占逐 task 耗时的一半，注意力约占五分之一。
两类调用数保持一致：矩阵乘 109 次，注意力 25 次。
当前融合主要减少归一化和逐元素计算链。
它没有缩减完整模型层数或去噪步数。

每个完整融合图都有 111 次真实替换。
采样执行次数与图节点数对应：

| 图操作 | 次数 / forward | kernel 类型 | 本次聚合耗时（ms） |
| --- | ---: | --- | ---: |
| `npu.npu_rms_norm.default` | 60 | RmsNorm | 3.535 |
| `mindiesd.qwen_residual_gate_add.default` | 40 | residual_gate_add_kernel | 5.739 |
| `mindiesd.adaln.default` | 11 | AdaLayerNorm | 0.848 |

本轮记录到四张完整融合图，不表示每步重复四套替换。
本轮没有证据证明 RoPE 融合命中。
各融合子项没有独立性能对照，因此不拆分子项净收益。
表中的聚合耗时不是各子项的加速收益。

`Type` 的值为 MatMulV3、Mul 等算子类型。
`Accelerator Core` 的值为 AI_CORE、AI_VECTOR_CORE 等执行单元。
分析按列名和实际值域取数。
PMU 数值、参与行数和 duration 加权均值保存在分析 JSON 中。
PMU 加权均值不解释为整卡利用率。

采样与请求计时属于不同窗口。
单次 kernel 耗时不外推为稳定的端到端收益。
kernel CSV 与 op_summary CSV 同源。
计算区间并集去除重叠，逐 task 之和保留重叠。
step_trace 的 Computing 与逐 task 之和一致，Communication 为 0。
采样器提示没有 schedule warmup；本脚本已在采样器外完成 12 次预热。

## ACLGraph 阻塞与后续任务

最终命令见 [ACLGraph 对照](README.md#aclgraph-对照)。
命令保存 `status=failed`，退出码为 1。
首个候选请求没有完成，因此没有候选热态性能指标。

关键错误片段：

```text
AclmdlRICaptureEnd(...), error code is 107025
task_type=3 (EVENT_WAIT)
capture model contains a stream that was not joined to the original stream
```

错误发生在 capture_end。
具体根因仍需隔离 CANN、torch-npu 与 MindIE-SD 的流捕获交互。
该结果不代表其他软件栈也必然失败。

后续任务按以下顺序推进：

1. 隔离默认融合的数值变化。对 RMSNorm、residual gate 和 AdaLN 分别做单变量测试，并核对 epsilon、累计精度和运算顺序。通过 L1 后再测收益；若接受数值等价，则另设数值与图像质量门。
2. 提取 ACLGraph 流捕获最小复现。保留 EVENT_WAIT 的流关系，核对辅助流加入与事件依赖。修复后再测完整 4 步。
3. 对未命中的四轴 RoPE 做站点映射和边界验证。当前只登记候选，不声明已融合或预期收益。
4. 若继续做有损加速，优先研究占比较高的矩阵乘。910B3 的数据类型能力需现场核对，再设计多 prompt、多 seed 质量对照。
5. 若继续优化非 Transformer 段，单独分析文本编码与 VAE。当前四步模型的这两段有可见占比。

多卡、量化、稀疏、Cache 和减少步数未在本轮执行。
本任务交付兼容性验证与瓶颈报告，不声明已完成所有优化维度。

## 复现与证据索引

[README](README.md) 给出推理、采样、导出和分析命令。
原始材料归档在独立任务目录，避免把权重、图像和大 trace 放入仓库。
归档中的路径以任务目录为根：

| 材料 | 路径 |
| --- | --- |
| 权重与环境 | `evidence/weights-verified.json`、`evidence/environment.json` |
| 最终请求与精度 | `evidence/verified-fusion/results.json`、`evidence/verified-fusion/accuracy-512.json`、`evidence/verified-fusion/accuracy-1024.json` |
| 每步张量、图像与图 | `evidence/verified-fusion/` |
| 最终 ACLGraph 错误 | `evidence/verified-aclgraph/results.json`、`logs/aclgraph-verified.log` |
| 最终采样回执与原始数据 | `profiles/verified/receipt.json`、`profiles/verified/` |
| 导出门禁与分析 | `evidence/profile-verified-gate-*.json`、`evidence/profile-verified-summary.json` |
| 独立复核 | `agentic/evidence/20261005_issue278_flux2/S1/review.md` |

最终请求实验完成 84 次；ACLGraph 预期失败单独留痕。
采样和离线导出退出码均为 0。
本次新增文件的适用 pre-commit hooks 和 Markdown 专项检查另保存日志。
全仓检查在独立副本执行，退出码为 1。
既有文件存在格式、拼写和静态检查问题，环境也缺少 clang-tidy。
本次五个新增文件的适用 hooks 和 Markdown 专项检查通过。
日志分别保存在 `logs/precommit-all.log`、`logs/precommit-final.log` 和 `logs/markdownlint-final.log`。
本次 Python/Markdown 改动不触发 C++ 格式检查与算子内存插桩验证。

# LaPreprocess 单算子测试

在仓库根目录执行。先加载 CANN、PyTorch、torch_npu 并编译安装与待测版本一致的 MindIE SD 扩展和算子包。性能采集还需 `msprof`。算子注册在 910B 和 910_93，未注册 950。

## 小 shape 精度与接口

```bash
MINDIE_TEST_DEVICE_ID=1 python -m pytest --test-mode=NPU -s tests/ops/la_preprocess/test_la_preprocess.py
python -m pytest --test-mode=NPU -s tests/ops/la_preprocess --resume logs/la_preprocess/small_YYYYMMDD_HHMMSS
```

pytest 使用可见设备内的逻辑序号。30 条随机精度用例覆盖六个 key，每个 key 各测单 token 不补齐、单 token 补齐到 256、不同 Q/K/V 长度、跨 256 对齐边界、单 token 占满可用 UB 五种场景。小 shape 从实际 CPU 输入独立生成参考结果，逐位检查有效数据和补零区。另测特殊位模式、非法参数、编译与 Meta 推导及后续 Laser Attention 调用。注册算子的 Meta 和 NPU 入口均应拒绝 `head_dim=192`。

## 大 shape 场景

直接调用 `torch.ops.mindiesd.la_preprocess`。BSND 输入 Q 为 `[1,5280,24,D]`，K/V 为 `[1,8800,24,D]`。按 256 对齐后，BNSD 输出 Q 为 `[1,24,5376,D]`，K/V 为 `[1,24,8960,D]`。

| Tiling key | D | Q/K/V 输入 | Q/K 输出 | V 输出 | 精度与压测分布 |
| --- | --- | --- | --- | --- | --- |
| 0 | 128 | BF16 | FP16 | FP16 | 正态、均匀 |
| 1 | 128 | FP16 | FP16 | FP16 | 正态 |
| 2 | 256 | BF16 | FP16 | FP16 | 正态 |
| 3 | 256 | FP16 | FP16 | FP16 | 正态、均匀 |
| 4 | 128 | BF16 | BF16 | FP16 | 正态、均匀 |
| 5 | 256 | BF16 | BF16 | FP16 | 正态、均匀 |

精度和压测各 10 组。性能仅测注册算子，6 组正态输入 × 1 条 fused 路径，共 6 组。种子默认 `20260921`。均匀分布范围为 [-5,5]。正态分布按 Q、K、V 顺序独立抽取均值和标准差，范围分别为 [-5,5] 和 [0.1,2]，不裁剪。每轮重现同一组输入，日志记录实际采样参数和张量属性。

两个脚本在独立进程清除 `ASCEND_RT_VISIBLE_DEVICES`。请使用获分配的 910B 卡号或 A3 的 Chip Logic ID，A3 用 `npu-smi info -m` 核对 NPU ID 和 Chip ID。省略卡号时自动选择一张空闲卡，映射不唯一时需显式指定。用 `--help` 查看预设和筛选参数，`--dry-run` 只预览。大 shape 和性能均独立运行，不随 pytest 启动。

## 全局偏移和跨头搬运步长回归

重新编译并安装待测算子后，在空闲 NPU 上单独执行。各组用例串行运行，最大一组的输入和输出合计约 24.1 GiB，需额外预留运行时显存。

```bash
MINDIE_TEST_DEVICE_ID=0 python -m tests.ops.la_preprocess.check_la_preprocess_offsets
```

使用 key 2，Q 为 `[B,S,64,256]`，K/V 为 `[B,1,64,256]`，按 256 对齐。依次检查 `B=1,S=262400` 的输入偏移、`B=1,S=266497` 的最后一个 Head 补零偏移，以及 `B=3,S=131073` 的第三个 batch 输入输出偏移。每 4096 个 token 使用不同的标记值，逐 Head 比对 Q 的全部有效数据和补零位模式。三组均输出 `PASS` 即通过。

随后使用 key 3 的双头 FP16 输入验证跨头搬运步长，Q 为 `[1,8388608,2,256]`，K/V 各为 `[1,1,2,256]`。

- 按 256 对齐时，跨头字节间隔为 `2^32 - 512`，逐头检查输出与各自标记值一致。
- 改为按 257 对齐时，Q 补齐后超限，Host 应拒绝。
- 恢复按 256 对齐，分别让 Q、K、V 中的一个序列长度为 8388609，其余为 1，Host 应逐项拒绝。

## 大 shape 精度与稳定性

```bash
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --dry-run
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1 3 --mode accuracy
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1 --mode stress --stress-runs 1000
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --resume logs/la_preprocess/accuracy_YYYYMMDD_HHMMSS
```

默认 `--mode all` 先完成全部精度检查。大 shape 使用同卡实际输入，以 PyTorch 转置、必要的 BF16 → FP32 → FP16 转换及补零生成参考。各输出检查形状、类型、设备、连续性和有限值。有效区逐位差异数 `mismatches` 与补零区非零位模式数 `nonzero_padding` 均须为零。

转换输出另查 cosine ≥ 0.99、模长比在 [0.9,1.1] 内。FP16 混合容差要求 atol 和 rtol 均为 2⁻¹⁰，匹配率 ≥ 99%，最大绝对误差 ≤ max(0.1, 32 × 最大误差点的 FP16 ULP)。小 shape 强制检查混合容差，大 shape 记录该指标，保留逐位硬判定。

随后每组固定输入，独立保存一次基线，再重复 1000 轮。每轮同步后逐位比较全部输出并核对输入摘要。单跑压测只验证稳定性。多卡按整组分配，续跑可用 `--device-id 3 5` 重新分配未完成组。跨进程或跨卡累计的轮次按分段报告。

## 性能

```bash
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --dry-run
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1 --path fused --head-dim 256 --dtype bf16 --qk-dtype bf16
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1 --head-dim 128 --qk-dtype fp16
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --resume logs/la_preprocess/perf_YYYYMMDD_HHMMSS
```

默认运行全部 6 组，每组在同一卡独立采集 20 轮，可用 `--runs` 指定轮数。最长有效序列为 8800，每轮默认预热 20 次。`--warm-up` 优先于环境变量 `MSPROF_WARMUP`。续跑沿用原批次的采集轮数和预热次数。

每轮启动一个 Python 进程，仅调用一次目标算子，使用 `msprof op --kernel-name=LaPreprocess --launch-count=1 --kill=off`。若工具显示的核名为 `la_preprocess`，用 `--kernel-name la_preprocess` 另开批次。

仅取 Operator Basic Information 的 Task Duration(us)。`task_duration_summary.txt` 列出每轮、最小值及轮次、最大值和波动率。最小值仅表示本次条件下观测到的最佳耗时。若 (最大值 − 最小值) / 最小值超过 10%，可增加预热并在同一卡新建批次完整重测。

对比旧路径时，在基线版本 `49b4106` 与当前版本各自的构建环境中使用同一套测试脚本、卡号、种子、预热和轮数，分别执行上面的 D=128、Q/K 输出 FP16 命令。确认各自加载对应的扩展与算子包，用不同批次分别比较 key 0 和 1。默认输出路径保留四参数调用。

## 结果与恢复

默认目录为 `logs/la_preprocess/{small,accuracy,perf}_YYYYMMDD_HHMMSS/`。将命令中的时间戳替换为实际批次名。大 shape 可用 `--output` 指向新目录。精度日志为 `accuracy.log`，大 shape 另存 `worker_*.log`、基线和失败张量。性能日志为 `perf.log`，每轮的 `key*_normal/run_*/` 保留 `msprof.log`、`OpBasicInfo*.csv` 和 dump。

`plan.json` 与 `records/` 保存计划和逐单元记录。每批次的 `final_summary.txt` 汇总历史及新增结果，中断或失败标为 PARTIAL。仅显式 `--resume` 续跑，跳过已提交单元，沿用原配置并检查代码、环境和产物。小 shape 和性能需保持原卡。已保存的硬失败不会被覆盖，修复后请新开批次。

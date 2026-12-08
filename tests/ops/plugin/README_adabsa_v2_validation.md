# adaBSA v2 实机验证

## 常规测试入口

在 Ascend 910B 或 910C（A3）的 Linux 环境中加载 CANN，安装匹配的 PyTorch、torch-npu 和 pytest。`ALLOCATED_ORDINAL` 使用已分配健康卡在当前进程可见设备中的逻辑编号。已在源码树构建插件时，从仓库根目录执行以下命令。使用已安装的 wheel 时，请在该 Python 环境下将当前提交的 `tests/` 复制到独立目录，从该目录运行，以便 pytest 加载 wheel 内的插件。下文构建脚本生成的 `$RUN_DIR/runtime` 就是这样的目录。

| 入口 | 验证内容 |
| --- | --- |
| `test_ada_block_sparse_attention.py` | 30 项实卡回归，覆盖存量 BF16 对照、Bitmap/INT32 Index、空行、因果掩码、尾块、多 head 和公开接口 |
| `run_ada_block_sparse_attention_prod_accuracy.sh` | 对 8192 长序列做 CPU FP32 全输出精度对照；`--mode stress` 在相同输入上重复执行并逐轮校验 |
| `run_ada_block_sparse_attention_msprof_op.sh` | 在同卡上对照 Bitmap 和 Index，采集 NPU Event 和 MSProf 的 kernel Task Duration |

```bash
op_tests=tests/ops/plugin
device=${ALLOCATED_ORDINAL:?请指定已分配的逻辑卡号}
MINDIE_TEST_DEVICE_ID="$device" python -m pytest --test-mode=NPU -q "$op_tests/test_ada_block_sparse_attention.py"

bash "$op_tests/run_ada_block_sparse_attention_prod_accuracy.sh" --device-id "$device" --mode accuracy
bash "$op_tests/run_ada_block_sparse_attention_prod_accuracy.sh" --device-id "$device" --mode stress --stress-runs 1000

bash "$op_tests/run_ada_block_sparse_attention_msprof_op.sh" --device-id "$device" --runs 2
```

大 shape 精度和压测默认覆盖 FP16 和 Mixed（BF16 Q/K，FP16 V），以及 `legacy`、`sparse`、`dense` 三个场景。可用 `--case sparse --dtype fp16` 单独复测八头低保留率场景。压测复用每个场景的参考结果，遇到超差返回非零退出码。

MSProf 入口默认采集 24 条 Task Duration（2 种 dtype × 3 个场景 × 2 种编码 × 2 轮）。执行后，从脚本打印的 `EVIDENCE` 目录读取 `msprof-times.tsv` 和原始采集日志。可用 `--output-dir DIR` 指定这些结果的父目录。

## 独立构建与故障复现

需要从源码构建 wheel 并归档诊断日志时，使用以下命令。脚本从当前提交导出源码，在独立目录和 Python 环境执行 `setup.py bdist_wheel`，安装并校验 wheel，再逐项运行实卡 pytest。若通过 `ASCEND_OP_NAME` 指定算子，需同时包含 `ada_block_sparse_attention` 和 `sparse_block_estimate`。

```bash
export ASCEND_COMPUTE_UNIT=ascend910b  # 910C（A3）使用 ascend910_93
bash tests/ops/plugin/run_adabsa_v2_validation.sh --device-id "${ALLOCATED_ORDINAL:?}" --stage accuracy
```

要在同一 wheel 上复跑三个常规入口，将 `RUN_DIR` 设为脚本打印的目录并执行：

```bash
source "$RUN_DIR/venv/bin/activate"
export ASCEND_CUSTOM_OPP_PATH="$(cat "$RUN_DIR/wheel-vendor.txt")${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
cd "$RUN_DIR/runtime"
```

### 单独复测 910B Bitmap 空行写回与跨块调度

在已分配的 910B 上，从仓库根目录执行：

```bash
ASCEND_COMPUTE_UNIT=ascend910b bash tests/ops/plugin/run_adabsa_v2_validation.sh \
  --device-id "${ALLOCATED_ORDINAL:?}" --stage repro
```

`repro` 构建并安装当前提交的 wheel，打开 `ASCEND_LAUNCH_BLOCKING=1`，将现场复现异常的 BNSD 全空用例作为首次算子调用，然后依次验证仅一行非空、17/18 个有效块跨 inner tile、BNSD 单 token 空尾块、BSND 全空且尾块为 65 个 token。后两个场景均使用两个 batch、三个 head。所有空行逐元素检查精确零，非空行与 CPU FP32 参考比较。每项使用独立的 pytest 进程，首次失败即停止并归档日志。五项通过后，用脚本打印的目录作为 `--resume "$RUN_DIR"` 的参数，分别运行 `--stage accuracy` 和 `--stage perf`。

## 精度

### 八头低保留率回归

```bash
bash tests/ops/plugin/run_adabsa_v2_validation.sh \
  --device-id "${ALLOCATED_ORDINAL:?请指定已分配的逻辑卡号}" --stage sparse-repro
```

Bitmap 与 INT32 Index 各启动一个独立的 pytest 进程。两项使用性能脚本 `sparse` 场景的原始 FP16 输入，BNSD、Q/K/V 为 `[1,8,8192,128]`，seed 为 10。每项检查完整输出的形状、类型和有限值，并用 CPU FP32 参考逐 head 比较每个 128-token Q 块的首末行，共 1024 行。第三个独立进程只保留扁平 Q 块号 7、27、47、…、507 的原始位图行，在 20 个 AIC 上由同一个核连续处理 26 个任务。该项逐元素对照完整输出，并检查 62,208 个空 token 全零。三项均纳入 `accuracy` 阶段。

### 910B BSND、因果掩码和全 BF16 复测

```bash
ASCEND_COMPUTE_UNIT=ascend910b bash tests/ops/plugin/run_adabsa_v2_validation.sh \
  --device-id "${ALLOCATED_ORDINAL:?}" --stage bsnd-accuracy
```

该阶段运行 15 项回归，包括 BSND 单 head 空行、S=8192 全 BF16 位图，以及两种编码下的因果掩码和分组 head 寻址。每项各自启动独立的 pytest 进程并开启 `ASCEND_LAUNCH_BLOCKING=1`。单项失败后继续收集其余结果，最终返回非零退出码。可用本次打印的 `RUN_DIR` 在同一 wheel 上执行 `--resume "$RUN_DIR" --stage accuracy` 完成全量精度复测。

位图和索引共用以下边界输入。

- BNSD 的 17 个稀疏块跨越两个 inner tile，包含只有未来 KV 块的 Query 行，以及第 17 块上的因果对角线。未来块不可见的整行逐元素检查为零。
- BSND 使用两个 batch、四个 Q head 和两个 KV head。每个 batch、KV head 和 KV 块使用不同的 BF16 值（最小 131072），以区分按 head 寻址和 V 的数据类型，并检查有效 head 写回与相邻空行。
- FP16 BSND 序列长 321，最后一个块包含 65 个 token。两个 head 分别选择因果对角块和过去的完整块，验证不同 head 的可见范围。
- FP16 BSND 使用两个 batch、四个 Q head 和两个 KV head，Q 长 129、KV 长 256。每个 batch 将不同的 Q head 置空，检查分组 head 寻址和最后一个 token 的写回。

### 比较口径

- **原生接口**。用同一份 Q/K/V、块选择和 INT32 计数构造位图与升序 INT32 块索引。分别调用 `torch.ops.mindiesd.ada_block_sparse_attention`，与独立 CPU FP32 稀疏注意力参考比较。检查输出 shape、dtype，以及 `abs(actual − reference) / max(1, abs(reference))` 的最大值和均值。通过上限分别为 `2⁻⁶` 和 `2⁻⁷`。
- **公开入口**。`sparse_attention(..., sparse_type="ada_bsa")` 使用估算器产生 INT8 位图和 INT32 计数。该用例检验估算器到 attention 的完整调用。直接传入块索引的场景通过原生接口验证。
- **兼容性**。分别测试全 FP16、Q/K 为 BF16 且 V 为 FP16、Q/K/V 全 BF16 三种类型组合。S=8192 位图场景在全 FP16 和全 BF16 下各验证一次，逐元素检查三个空块共 384 行的输出为零。

## 性能

在同一张卡上固定随机种子 10，用完全相同的 Q/K/V 和保留块比较位图与索引。固定 BNSD、B=1、Sq=Skv=8192、D=128、块大小 128、非因果。单头、低保留率八头、高保留率八头分别记为 `legacy`、`sparse`、`dense`。保留块数和比例以每次输出为准。性能输入使用非空、偶数块计数，空行和尾块另由精度用例验证。

| 指标 | 采集口径 |
| --- | --- |
| 精度抽查 | 长序列每个 head 的首行、中间行和末行对照 CPU FP32，同时核对两种表示的整张输出 |
| NPU Event | 每条路径预热 100 次，测量两轮，每轮 20 次，交替路径顺序。保留逐次样本和均值，单位 μs |
| msprof op | 每个场景、每种表示各采两轮，每轮预热 100 次，采 1 个目标 kernel。保留原始 Task Duration 和输出目录 |

上述测量的稀疏表在计时前准备好。位图与索引的同卡差值反映两种输入表示的开销。若要在 PR 中报告相对 `dev` 的版本收益，应另外安装同卡构建的 `dev` wheel，在其独立环境中用同一份 `profile_adabsa_v2.py` 和 `adabsa_v2_cases.py` 运行相同的 FP16 位图场景。

## 结果回传

脚本会打印独立运行目录 `RUN_DIR`，并在退出时打印 `Evidence archive`。每种芯片请回传一个 `adabsa-evidence-*.tar.gz`。其中包含提交号、可用的 wheel 校验值、逐项退出码、编译和注册日志、精度结果、NPU Event 样本及 msprof 报告。构建或首调失败时也请回传该包。已安装成功时，可将下例中的 `RUN_DIR` 设为脚本打印的路径，复用同一 wheel 单独重测。

```bash
bash tests/ops/plugin/run_adabsa_v2_validation.sh --device-id "${ALLOCATED_ORDINAL:?}" \
  --resume "$RUN_DIR" --stage perf --dtype mixed
```

`registration-source.log` 记录编译清单中是否包含 `ada_block_sparse_attention_register.cpp`，`first-call.log` 记录安装该 wheel 后的首次算子调用。历史 910B 报告对应另一套 Kernel（`55e75ce`），应与当前提交的实机结果分列。

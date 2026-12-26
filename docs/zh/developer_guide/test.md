# 测试

MindIE SD 的测试套件支持在有或无昇腾 NPU 硬件的环境下运行。无 NPU 硬件时也可执行 CPU 兼容的测试。

## 测试环境说明

测试按是否依赖设备严格分为两类，分别放在两个目录下。

| 类型 | 说明 | 是否需要 NPU | 目录 |
|------|------|:---:|------|
| CPU 兼容测试（UT） | 配置解析、工具函数、量化参数校验、编译逻辑等 | 否 | `tests/UT/` |
| NPU 依赖测试（算子用例） | 自定义算子精度、Flash Attention、模型张量运算等 | 是 | `tests/ops/` |

直接调用 pytest 时，默认 CPU 模式启用 NPU mock 并排除 `tests/ops/`。NPU 模式需要在收集用例前成功初始化设备，设备不可用会报错。只有真正依赖设备的用例放在 `tests/ops/`，CPU 兼容用例放在 `tests/UT/`，由 CI 在提交 PR 时执行。

## 统一测试入口

使用 `tests/scripts/run_suites.py` 执行测试套件。该脚本按模式（`CPU` / `NPU`）分别拉起独立的子进程执行 pytest，再合并覆盖率结果。直接用 pytest 执行算子测试时，在仓库根目录指定 `--test-mode=NPU`。

在新的虚拟环境中按架构安装运行依赖。`-I` 让 Python 忽略 `PYTHONPATH` 和用户级包，避免 pip 将 CANN 环境脚本引入的工具包计入虚拟环境。

Linux x86_64 环境请使用 Bash，并确保 pip 未配置额外的包索引。先用 `-c requirements.txt` 按根清单的版本下限安装 CPU 版 `torch` 和配套的 `torch-npu`，再用 `pip freeze` 生成的约束保留已安装的版本，避免与 Triton-Ascend 的依赖冲突。

```bash
python -I -m pip install torch torch-npu -c requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --find-links https://pypi.org/simple/torch-npu/ \
    --only-binary=:all:

python -I -m pip install -r requirements.txt \
    -c <(python -I -m pip freeze) \
    --find-links https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/
```

Linux aarch64 使用以下命令。

```bash
python -I -m pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple --trusted-host triton-ascend.osinfra.cn
```

两种架构均需安装测试依赖并检查依赖是否兼容。

```bash
python -I -m pip install -r requirements-test.txt
python -I -m pip check
```

### 常用命令

| 场景 | 命令 |
|------|------|
| 全量测试（CPU + NPU） | `python tests/scripts/run_suites.py` |
| 仅 CPU 兼容测试（无 NPU 环境） | `python tests/scripts/run_suites.py --cpu_only` |
| 仅 NPU 依赖测试（需 NPU 环境） | `python tests/scripts/run_suites.py --npu_only` |
| 指定测试文件或目录 | `python tests/scripts/run_suites.py tests/UT/layers` |
| 只跑本次改动影响的用例 | `python tests/scripts/run_suites.py --incremental` |
| 先看增量选出了哪些用例 | `python tests/scripts/run_suites.py --incremental --dry-run` |

### 参数说明

| 参数 | 说明 |
|------|------|
| 无模式参数 | 依次执行 CPU 与 NPU 两套用例 |
|--cpu_only| 只执行 `tests/UT/`（CPU 模式） |
|--npu_only| 只执行 `tests/ops/`（NPU 模式），执行前会校验 `torch.npu.is_available()` |
|--all| 显式指定全量，与不传模式参数等价 |
|test_files ...| 位置参数，指定仓库内 `tests/` 下的文件或目录 |
|--incremental| 基于 git 改动与依赖关系自动选出受影响的用例 |
|--base-branch| 增量分析的基线分支，默认 `dev` |
| --no-staged / --no-unstaged | 增量分析时忽略已暂存 / 未暂存改动 |
|--dry-run| 只输出增量选中的用例，不执行（需与 `--incremental` 同用） |

### 测试设备选择

NPU 用例用 `MINDIE_TEST_DEVICE_ID` 指定设备：

- 不设置时使用当前设备（`torch_npu.npu.current_device()`）。
- 设置时按**逻辑序号**解释，即 `ASCEND_RT_VISIBLE_DEVICES` 生效后的序号；未设置可见性掩码时与物理卡号一致。
- 测试框架不会修改或清除 `ASCEND_RT_VISIBLE_DEVICES`，需要限制可见设备时由调用方自行设置。

例外：`tests/ops/eagle_quant_batch_matmul_swiglu/` 的检查点批次会把设备号写入检查点身份，要求 `MINDIE_TEST_DEVICE_ID` 为非负**物理**编号且不得设置 `ASCEND_RT_VISIBLE_DEVICES`，否则 pytest 在收集阶段报 `UsageError`。共享宿主机上请用容器的设备映射隔离，不要用可见性掩码。

在容器中运行 NPU 用例时，容器必须能初始化昇腾驱动。部分宿主机上非特权容器即使映射了 `/dev/davinciN`、`/dev/davinci_manager`、`/dev/hisi_hdc` 等节点，`aclInit` 仍会返回 507899 `Resource_Busy`、`torch_npu.npu.device_count()` 为 0；此时需要与宿主机上既有 NPU 业务容器一样以特权模式运行。

### 测试产物与覆盖率门禁

产物目录由环境变量 `MINDIE_TEST_RESULTS` 指定，未设置时位于系统临时目录下的 `mindiesd-test-results/`，每次运行生成一个 `run-*` 子目录，包含：

- `cpu.xml` / `npu.xml`：JUnit 报告
- `combined.coverage`、`coverage.json`：合并后的覆盖率数据。可在 `coverage.json` 的 `files` 中查看逐文件统计
- `diff-coverage.json`：执行 PR 增量检查时生成，记录当轮的覆盖率、未覆盖行和分支出口

仅目标分支为 `dev` 的 PR 在 CPU UT 成功后检查增量覆盖率。以预合并提交的第一父提交为基准，汇总整个 PR 在 `mindiesd/` 下新增或修改的 Python 可执行语句及其分支出口，排除构建生成的 `mindiesd/ops/vendors/`。命中比例达到 80% 即通过，无可执行增量时跳过。所有运行均保留覆盖率统计，不设逐文件最低比例。

`PR_COVERAGE_MODE` 默认为 `enforce`。精准选测成功但增量不足时，只追加一次全量 CPU UT，以复核结果为准。全量仍不足或增量报告无效时任务失败。设为 `shadow` 时仅记录结果，设为 `off` 时关闭增量检查。两种模式均不因覆盖率不足复跑。任何模式下，测试失败都会使任务失败。

### CI 专用入口

`tests/run_UT_test.sh` 是 CI 的全量 CPU UT 入口。它选择 Python 解释器，以 `--cpu_only tests/UT` 调用 `run_suites.py` 并传递退出码。本地测试请直接调用 `run_suites.py`。

```bash
bash tests/run_UT_test.sh   # 仅 CI 使用，等价于 run_suites.py --cpu_only tests/UT
```

## LA 单算子精度测试

本章节介绍 MindIE SD 仓中 LA 算子的精度自测方式。

1. 如需切换已安装版本，可先卸载当前 MindIE SD。

   ```bash
   python -m pip uninstall mindiesd
   ```

2. 修改 `tests/ops/plugin/la_acc_prof.py` 文件，选择 Option 1 或 Option 2，通过加载 `test_la.csv` 或 `enumerated_cases.csv` 文件，测试 LA 算子在所设置 shape 下的精度。

   - `tests/ops/plugin/test_la.csv`：设置了常用 SD 模型的输入 shape。
   - `enumerated_cases.csv`：枚举的各种 shape。

3. 完成修改后在仓库根目录执行以下命令：

   ```bash
   python tests/ops/plugin/la_acc_prof.py
   ```

运行成功后会在仓库目录下生成结果文件，记录 LA 和 FAScore 的相似度，可据此查看算子在目标 shape 下的精度表现。

## 测试编写规范

### 测试组织原则

测试按是否依赖设备分目录存放。

| 源码模块 | 对应 CPU 测试目录 | 对应 NPU 测试目录 |
|----------|-------------|-------------|
|mindiesd/layers/| `tests/UT/layers/` | `tests/ops/layers/` |
|mindiesd/cache/| `tests/UT/cache/` | — |
|mindiesd/compilation/| `tests/UT/compilation/` | — |
|mindiesd/quantization/| `tests/UT/quantization/` | `tests/ops/quantization/` |

新增代码时，检查对应测试目录是否已有测试文件，并在其中追加或新建测试覆盖新功能。判断标准只有一条：用例实际调用了 NPU 算子或设备接口时才放在 `tests/ops/`，否则放在 `tests/UT/`。算子用例还需要与设备型号对齐——只在特定设备上成立的用例按该设备标记，不得让其他型号设备借用同一条用例通过。

### 测试性能规范

- 单个测试文件运行超过 500 秒时，应拆分为多个文件。
- 优先复用已有的设备/模型加载，减少重复初始化开销。
- CPU 友好的测试提交前可用 `python tests/scripts/run_suites.py --cpu_only` 验证。

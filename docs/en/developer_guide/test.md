# Testing

The MindIE SD test suite supports running with or without Ascend NPU hardware. CPU-compatible tests can be executed even without NPU hardware.

## Test Environment Description

Tests are strictly split by whether they need a device, and live in two directories:

| Type | Description | Requires NPU | Directory |
| ------ | ------ | :---: | ------ |
| CPU-compatible tests (UT) | Configuration parsing, utility functions, quantization parameter validation, compilation logic, etc. | No | `tests/UT/` |
| NPU-dependent tests (operator cases) | Custom operator accuracy, Flash Attention, model tensor operations, etc. | Yes | `tests/ops/` |

Direct pytest invocations default to CPU mode, which enables the NPU mock and excludes `tests/ops/`. NPU mode checks for a working device before test collection and reports an error if no device is available. Place tests that require a real device under `tests/ops/` and CPU-compatible tests under `tests/UT/`. CI runs the CPU-compatible tests when a pull request is submitted.

## Unified Test Entry Point

Use `tests/scripts/run_suites.py` to run the test suites. It launches pytest in separate subprocesses for CPU and NPU modes and merges their coverage results. When invoking pytest directly for operator tests, pass `--test-mode=NPU` from the repository root.

Install the runtime dependencies for your architecture in a fresh virtual environment. The `-I` option ignores `PYTHONPATH` and user site packages so that pip excludes tools added by the CANN environment script.

On Linux x86_64, run these commands in Bash with no additional pip indexes configured. Use `-c requirements.txt` to enforce the minimum versions when installing the CPU build of `torch` and a compatible `torch-npu` package. Then use `pip freeze` to preserve the installed versions and avoid a Triton dependency conflict.

```bash
python -I -m pip install torch torch-npu -c requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --find-links https://pypi.org/simple/torch-npu/ \
    --only-binary=:all:

python -I -m pip install -r requirements.txt \
    -c <(python -I -m pip freeze) \
    --find-links https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/
```

On Linux aarch64, run the following command.

```bash
python -I -m pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple --trusted-host triton-ascend.osinfra.cn
```

On both architectures, install the test dependencies and check for conflicts.

```bash
python -I -m pip install -r requirements-test.txt
python -I -m pip check
```

### Common Commands

| Scenario | Command |
|------|------|
| Full run (CPU + NPU) | `python tests/scripts/run_suites.py` |
| CPU-compatible tests only (no NPU) | `python tests/scripts/run_suites.py --cpu_only` |
| NPU-dependent tests only (NPU required) | `python tests/scripts/run_suites.py --npu_only` |
| Specific files or directories | `python tests/scripts/run_suites.py tests/UT/layers` |
| Run only what the current changes affect | `python tests/scripts/run_suites.py --incremental` |
| Preview the incremental selection first | `python tests/scripts/run_suites.py --incremental --dry-run` |

### Options

| Option | Description |
| ------ | ------ |
| no mode flag | Runs the CPU and NPU suites in turn |
|--cpu_only| Runs only `tests/UT/` (CPU mode) |
|--npu_only| Runs only `tests/ops/` (NPU mode); verifies `torch.npu.is_available()` first |
|--all| Explicitly requests a full run; same as passing no mode flag |
|test_files ...| Positional: files or directories under `tests/` |
|--incremental| Picks the affected tests from the git changes and the dependency graph |
|--base-branch| Baseline branch for incremental analysis, default `dev` |
| --no-staged / --no-unstaged | Ignore staged / unstaged changes in the incremental analysis |
|--dry-run| Prints the incremental selection without running it (requires `--incremental`) |

### Test Device Selection

NPU cases pick their device with `MINDIE_TEST_DEVICE_ID`:

- When unset, the current device is used (`torch_npu.npu.current_device()`).
- When set, it is a **logical** ordinal — the index after `ASCEND_RT_VISIBLE_DEVICES` is applied, and identical to the physical card number when no mask is set.
- The test framework never changes or clears `ASCEND_RT_VISIBLE_DEVICES`; set it yourself when you need to restrict visible devices.

Exception: the checkpointed batch in `tests/ops/eagle_quant_batch_matmul_swiglu/` records the device in each checkpoint identity, so it requires `MINDIE_TEST_DEVICE_ID` to be a nonnegative **physical** id and rejects `ASCEND_RT_VISIBLE_DEVICES` with a `UsageError` during collection. On a shared host, isolate through container device mappings rather than a visibility mask.

Running NPU cases in a container requires the container to initialize the Ascend driver. On some hosts a non-privileged container cannot do so even with `/dev/davinciN`, `/dev/davinci_manager` and `/dev/hisi_hdc` mapped: `aclInit` returns 507899 `Resource_Busy` and `torch_npu.npu.device_count()` is 0. Such hosts need the same privileged mode their existing NPU workloads use.

### Artifacts and Coverage Gate

Artifacts go to the directory named by `MINDIE_TEST_RESULTS`, or to `mindiesd-test-results/` under the system temp directory when it is unset. Each run creates a `run-*` subdirectory containing:

- `cpu.xml` / `npu.xml`: JUnit reports
- `combined.coverage` and `coverage.json` contain the merged coverage data. See `files` in `coverage.json` for per-file statistics.
- `diff-coverage.json` records coverage, missed lines, and missed branch exits for each run of the PR coverage check.

Only PRs targeting `dev` run the patch coverage check after CPU tests pass. The check compares the pre-merge commit with its first parent. It counts added or modified executable Python statements and their outgoing branches across the entire patch under `mindiesd/`, excluding generated files in `mindiesd/ops/vendors/`. Coverage of at least 80% passes. The check skips patches with no executable changes. All runs retain coverage statistics without a per-file minimum.

`PR_COVERAGE_MODE` defaults to `enforce`. If the selected tests pass but patch coverage falls short, the full CPU suite runs once and its result determines the outcome. Insufficient coverage on the full run or an invalid patch report fails the job. Use `shadow` to record results only or `off` to disable the check. Neither mode retries tests for low coverage. Test failures fail the job in every mode.

### CI-Only Entry Point

CI uses `tests/run_UT_test.sh` for the full CPU suite. It selects a Python interpreter, calls `run_suites.py` with `--cpu_only tests/UT`, and propagates its exit code. For local tests, call `run_suites.py` directly.

```bash
bash tests/run_UT_test.sh   # CI only; same as run_suites.py --cpu_only tests/UT
```

## LA Operator Accuracy Testing

This section describes the method for self-testing the accuracy of LA operators in the MindIE SD repository.

1. To switch the installed version, first uninstall the current MindIE SD:

   ```bash
   python -m pip uninstall mindiesd
   ```

2. Modify the `tests/ops/plugin/la_acc_prof.py` file, select Option 1 or Option 2, and load the `test_la.csv` or `enumerated_cases.csv` file to test the accuracy of LA operators under the specified shapes.

   - `tests/ops/plugin/test_la.csv`: Contains input shapes for commonly used SD models.
   - `enumerated_cases.csv`: Contains various enumerated shapes.

3. After making the modifications, run the following command from the repository root:

   ```bash
   python tests/ops/plugin/la_acc_prof.py
   ```

Upon successful execution, a result file is generated in the repository directory, recording the similarity between LA and FAScore. This can be used to inspect the operator's accuracy performance under the target shapes.

## Test Writing Conventions

### Test Organization Principles

Tests are stored in separate directories according to whether they need a device:

| Source Module | CPU Test Directory | NPU Test Directory |
|----------|-------------|-------------|
|mindiesd/layers/| tests/UT/layers/ | tests/ops/layers/ |
| mindiesd/cache/ | tests/UT/cache/ | — |
| mindiesd/compilation/ | tests/UT/compilation/ | — |
| mindiesd/quantization/ | tests/UT/quantization/ | tests/ops/quantization/ |

When adding new code, check whether the corresponding test directory already has test files, and append to existing files or create new ones to cover the new functionality. There is a single criterion: a case belongs in `tests/ops/` only when it actually calls NPU operators or device APIs; otherwise it belongs in `tests/UT/`. Operator cases must also match the device model — a case that only holds on a specific device is marked for that device, and must not be reused to make another model pass.

### Test Performance Conventions

- If a single test file takes more than 500 seconds to run, split it into multiple files
- Prefer reusing existing device/model loading to reduce repeated initialization overhead
- CPU-friendly tests can be verified before submitting with `python tests/scripts/run_suites.py --cpu_only`

# Eagle QuantBatchMatmul Swiglu Tests

eagle_quant_batch_matmul_swiglu fuses quantized batch matrix multiplication, FP32 dequantization, and SwiGLU (Swish Gated Linear Unit). The dequantized result is split along the N dimension into left and right halves A and B, and the output is [batch, M, N/2], with batch optional. The computation stays FP32 until the final output conversion:

$$
C = \operatorname{Cast}_{\mathrm{BF16/FP16}}\left(\frac{A}{1+\exp(-A)}\cdot B\right).
$$

The source comes from QuantBatchMatmulV3 of ops-nn commit a5a8fbf3e02d7632ffa2c56b29e8755f1aa62720, migrating the 910B kernel, tiling, and shape inference. The registered name is EagleQuantBatchMatmulSwiglu. The plugin calls the auto-generated aclnnEagleQuantBatchMatmulSwiglu for ND weights and aclnnEagleQuantBatchMatmulSwigluWeightNz for NZ weights; the latter arranges the physical NZ shape and the logical ND shape in the native WeightNz way and launches the same operator through the L0 launcher. The two entries have the same parameter order, and the operator library and plugin must be recompiled and reinstalled together when updating.

## Interface and Run Conditions

On a Linux Ascend 910B environment, use a CANN 9-series SDK, torch, torch_npu, and a compiled and installed MindIE-SD compatible with the migrated source. Only local static checks are complete so far; the compile compatibility of specific SDK versions and the on-device accuracy and performance are yet to be verified. The build filter excludes CANN 8.x, which does not mean all 9.x versions are verified.

The plugin accepts INT8 x1 and x2 with 2 to 6 dimensions; x1 uses ND, and x2 can use ND or FRACTAL_NZ, with the logical tensors required to be contiguous. ND weights support transposition on either side, and NZ weights support x1 transposition. Both weight types support the same-batch or whole-matrix broadcast; interleaved batch broadcast is not supported. output_dtype defaults to BF16 when omitted and also accepts FP16. scale must be FP32 [N], and pertoken_scale must be FP32 [M], shared across batch. ND weights require N to be a positive even number. An NZ weight is stored as the transpose of W, contiguous in [N,K], with the physical fractal [ceil(K/32),ceil(N/16),16,32] and the batch dimension kept in front. Pass transpose_x2=True when calling, and N/2 must be aligned to 16. When an NZ weight stored as [K,N] is passed with transpose_x2=False, the host tiling prints the weight pre-conversion method to standard error (stderr) and then returns an error. Even if the caller catches the exception, this hint is visible under the default log configuration. group_size is 0, and offset and bias must be None; a non-None bias raises an error in both the plugin and the unified host tiling entry.

A fixed weight can be pre-converted once at model loading. The example below starts from the quantized INT8 ND weight W on the target NPU, whose last two dimensions are [K,N]. If the ND weight in the checkpoint is already saved as [N,K], call `torch_npu.npu_format_cast(W.contiguous(), 29)` directly on the contiguous weight. In both cases, the per-output-channel scale keeps the original [N] order.

```python
# At model loading, generate the NZ weight from the ND weight [...,K,N]
x2_nz = torch_npu.npu_format_cast(W.transpose(-2, -1).contiguous(), 29)

# Reuse x2_nz directly in every inference
y = torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu(
    x1, x2_nz, scale, pertoken_scale=pertoken_scale, transpose_x2=True
)
```

Cube selects baseM/baseN automatically from the shape, transposition, and weight format. The UB column span is baseN rounded up to 16, the row count is the integer part of 5632 divided by the column span, capped at 255; 256 columns map to 22 rows, and 512 columns to 11 rows. The two AIVs assign Cube output rows by UB row blocks; the left and right dequantized results and the SwiGLU staging all stay FP32, the column tail block uses the aligned row span, and only the valid columns are written out. The UB dequantization paths of ND/NZ both use 45/192 of the L2 capacity as the split threshold, which does not represent the actual cache usage ratio.

Some 910B tiling depends on libophost_comm_legacy.so of CANN. Source CANN's set_env.sh before running so that ASCEND_OPP_PATH points to a valid opp; the library must provide LegacyTilingPrepareForOpCache, LegacyTilingParsePrepareForOpCache, LegacyGenTbeMatmulTiling, and LegacyCheckSupportConditionQbmm. The internal legacy query keeps the QuantBatchMatmulV3 name. The C++17 option of host is used only for this operator, and the UB allocation budget is capped at 188160 bytes; 22x256 allocates 159936 bytes and 11x512 allocates 161920 bytes, both per AIV.

Example of building and installing from the repository root:

```bash
export ASCEND_OP_NAME=eagle_quant_batch_matmul_swiglu
export ASCEND_COMPUTE_UNIT=ascend910b
python -m build --wheel --no-isolation
python -m pip install --force-reinstall dist/mindiesd-*.whl
```

For general dependencies, see the [build guide](../../../docs/en/developer_guide/build_guide.md) in the repository. The tests call torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu directly; the process first selects a physical card and then imports MindIE-SD to complete the registration.

## Scenarios and Criteria

| Level | Scenario | Reference and criteria |
| --- | --- | --- |
| Small shape | No bias, cross-covering transposition, FP16/BF16 outputs, and whole-matrix batch broadcast; paired cases with different left/right channel scales cover the vicinity of 22/44/66/128 rows and M=1/2049, N=4096/8192, checking row-split boundaries, idle AIVs, and multiple column blocks | CPU INT32 accumulation, FP32 dequantization and SwiGLU, final rounding to the output dtype; mixed tolerance, cosine, and norm ratio are all hard gates |
| Column tail block and NZ | ND half-N covers 1/7/8/9/15/16/17/63/65/80/96/129/193/257/513; NZ covers both x1 transposition settings, short M, batches with K padding, and two output dtypes | The CPU golden checks the UB row span, partial vector masks, the NZ physical batch stride, and the left/right branch addresses |
| Interface | Invalid input and FakeTensor cases; INT32/FP32/BF16/FP16 bias rejection cases run bias=None first and then pass a non-empty bias | Checks rejections of dtype, K, group_size, contiguity, batch, offset, bias, missing token scale, odd N, unaligned NZ half, and an NZ weight stored as [K,N], plus the N/2 output of FakeTensor |
| Intermediate precision | Constructs positive and negative A with different B; additionally compares the NPU INT32 baseline against the CPU baseline on small shapes | The squared error of the fused output against the FP32 baseline must be less than 10% of the error of a computation that converts to BF16/FP16 early |
| Large-shape accuracy | x1 [5672,5376] and NZ weight x2 [28672,5376], both INT8; scale [28672] and pertoken_scale [5672] are FP32; no bias/offset, transpose_x2=True; output [5672,14336] BF16; uniform and normal, 2 cases | Calls torch_npu.npu_quant_matmul on the same inputs to obtain the INT32 accumulated result, then dequantizes and computes the SwiGLU in FP32; cosine and norm ratio are hard gates, and the mixed tolerance is only a reported soft constraint |
| Stability | Reuses the 2 cases above, 1000 rounds each by default | An independent CPU baseline first, then bit-for-bit identical outputs (including signed zeros), with the input verified unchanged each round |
| Fused performance | The production size above, normal only, one group each for ND weights and pre-converted NZ | 20 independent msprof op collections per group, each with warm-up=20 and launch-count=1; reports Task Duration(us) |
| Native-composition performance | The same production size and inputs, torch_npu.npu_quant_matmul feeding torch_npu.npu_swiglu, one group each for ND weights and pre-converted NZ | 20 independent msprof collections per group; a fixed warm-up of 5, then 10 independent Events recording complete calls, reporting the minimum Layer Duration(us) |

INT4, NZ activations, packed scale, INT8 output, and no-token-scale scenarios are not supported. The CPU reference multiplies the channel scale and then the token scale in order before computing the SwiGLU; the FP32 intermediate result is not rounded to BF16/FP16. The large-shape baseline requires the installed torch_npu.npu_quant_matmul to support INT32 output; when unsupported, the test raises an error and does not fall back to a baseline with intermediate precision conversion. For INT32 output support, see the [official API documentation](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_quant_matmul.md).

The random accuracy cases are half uniform and half normal. The uniform range is [-5,5]; for normal, each ordinary input independently draws a mean in [-5,5] and a standard deviation in [0.1,2], without clamping samples. INT8 is quantized symmetrically by absmax/127 at the data-generation stage with round-half-to-even; the per-row and per-column scales are generated from the quantized result. The FP16 random small shapes additionally multiply the channel scale by 0.01 to keep the final products finite, and this factor is recorded separately in the log. The log records the distribution parameters, seed, scale range, and the actual shape/dtype/stride/device of each input. Performance runs use the same seed and normal parameters in every round.

BF16 outputs use atol=rtol=2^-7 for the BFLOAT16 tier, and FP16 outputs use 2^-10 for the FLOAT16 tier; both tiers require a match rate of at least 0.99, with a fallback bound of 0.1. The maximum absolute error is bounded by the larger of the fallback value and 32 ULP (Unit in the Last Place) of the golden value at the maximum-error position in the actual output format. The overall cosine is at least 0.99, the norm ratio is in [0.9,1.1], and the outputs must match shape/dtype/contiguity and be finite. A large-shape PASS means only that the hard gates passed; the log lists the mixed tolerance result separately.

## Execution

The following commands are run from the repository root. The shell entries can also be started from other directories with absolute paths and locate the repository root themselves. The operator script's --help and --dry-run do not initialize the device or create batches. M/K/N can be overridden with positive integers; ND weights require N to be even, and NZ weights require N to be a multiple of 32. Large-shape accuracy and stress use an NZ weight [N,K], and performance keeps an additional ND weight [K,N] counterpart. The output is [M,N/2] in all cases.

```bash
unset ASCEND_RT_VISIBLE_DEVICES
pytest --test-mode=NPU tests/ops/eagle_quant_batch_matmul_swiglu/test_eagle_quant_batch_matmul_swiglu.py -s

bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_prod_accuracy.sh --dry-run
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_prod_accuracy.sh --device-id 1 3 --mode all
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_prod_accuracy.sh --device-id 1 --mode accuracy --distribution normal --m 5672 --k 5376 --n 28672
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --device-id 1
```

The small shapes default to physical NPU 0, can be specified through MINDIE_TEST_DEVICE_ID, and are restricted to 910B by the OpDef registration. The checkpoints require ASCEND_RT_VISIBLE_DEVICES to be unset, and resume keeps the device identity. When no card is specified, large shapes automatically select one card through select_npu_device.py of the repository; multiple cards are assigned by complete scenario, with each scenario generating data and judging independently. The all mode completes all accuracy scenarios first, then runs stress; accuracy or stress can also be selected alone. A standalone stress pass only proves repeat-run stability, not accuracy against the golden.

The tests are dispatched uniformly through tests/scripts/run_suites.py, with the CPU and NPU running in separate subprocesses. The accuracy, interface, and FakeTensor cases invoked through the real registered torch.ops stay in test_eagle_quant_batch_matmul_swiglu.py, with 240 statically expanded parameterizations in total, assigned to the NPU suite. The 2 independent checkpoint regressions in tests/UT/tools/test_qbmm_state.py are assigned to the CPU suite, 242 in total across both suites. Accuracy cases named cpu_golden still require an NPU, because the object under test is the real operator. Direct pytest defaults to CPU mode; running the operator main file requires an explicit NPU selection.

```bash
export MINDIE_TEST_RESULTS="$PWD/log/tests"
python tests/scripts/run_suites.py --all
python tests/scripts/run_suites.py --npu_only tests/ops/eagle_quant_batch_matmul_swiglu
python tests/scripts/run_suites.py --cpu_only tests/UT/tools/test_qbmm_state.py
```

The unified entry supports selecting tests by directory or file, generating separate CPU/NPU JUnit XML and a merged coverage report. `--incremental` selects tests based on changes relative to `--base-branch` (default `dev`); add `--dry-run` to preview the selection only. The per-file statistics are saved in `coverage.json`. A PR targeting `dev` checks incremental coverage over the whole PR after the CPU UT succeeds, with a default threshold of 80%.

The performance entry accepts only one card; when unspecified, it runs the device selector once and saves the report. By default, it collects 20 rounds each in the order qbmm/NZ, qbmm/ND, torch_npu/NZ, and torch_npu/ND, for 80 rounds. --path selects qbmm or torch_npu alone, and --weight-format selects ND or NZ alone; omitting them runs all corresponding options. --runs controls the number of independent processes per group, --iterations controls the number of Event samples per round of the native composition, and --warm-up applies only to the fused path. Input generation, transfer, and the NZ weight conversion are all outside the timing, and the formal calls reuse the same input, making it a warm-cache measurement.

At startup, PLAN lists all selected groups and the total collection count; the default shows 4 groups and 80 collections. The four groups run in order, and the native composition starts only after the 40 collections of fused ND/NZ complete. The summary lists the completed/planned count per group, with unrun groups marked PENDING and partially run groups marked PARTIAL; COMPLETE is shown only when all selected collections succeed. A resume restores the paths and formats of the original batch, and a single-path old batch is not expanded into four groups because --path was omitted.

Preview and select paths from the repository root:

```bash
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --dry-run
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --path qbmm --device-id 4
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --path torch_npu --device-id 4
```

Passing only --weight-format NZ still selects both NZ paths, fused and native composition; passing only --device-id does not filter paths. On an intermediate failure, a partial summary is saved with a non-zero exit, and a partial fused pass cannot substitute for the completion of the composition part.

The native composition outputs the QBMM result in BF16 and feeds it into the native SwiGLU, with the final output in BF16; the fused implementation keeps the intermediate result in FP32. The native composition calls only these two operators and does not use the INT32 output and the manual dequantization chain of the accuracy baseline. The fused Task Duration and the whole-segment composition Layer Duration are reported separately, and no speed ratio is computed between them; the performance flow computes no golden and only checks the shape, dtype, and finite values of the last output after Event timing.

```bash
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --dry-run
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --path qbmm --weight-format NZ --device-id 1
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --path torch_npu --runs 20 --iterations 10 --device-id 1
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --path torch_npu --no-msprof --device-id 1
```

--no-msprof allows only a single native-composition path and times it directly with the same Event protocol; it does not look for or call msprof. The default composition collection saves profiled_timing.json, msprof.log, event_samples.csv, and the op_summary CSV/timeline in a unique PROF directory; the direct mode saves timing.json, timing.log, and event_samples.csv. The composition uses a fixed warm-up of 5 and accepts no other warm-up count.

Accuracy displays the phase progress and durations of input preparation, DUT, golden, metric comparison, and baseline restoration. Stress refreshes at the first round, every 10 rounds, the last round, and the end of a round at least 30 seconds after the last report, showing completed/target rounds, call synchronization, and validation and submission durations; the 30-second refresh happens after the current round ends.

The fused performance workload is the standalone module below; each process invokes the real operator only once, and msprof op handles the replay warm-up and collection; the workload computes no accuracy metrics.

```bash
python -m tests.ops.eagle_quant_batch_matmul_swiglu.profile_eagle_quant_batch_matmul_swiglu_prod --device-id 1 --m 5672 --k 5376 --n 28672
```

## Results and Resume

The default results are at `log/eagle_quant_batch_matmul_swiglu/` at the repository root, with a new timestamped batch for small, accuracy, or perf each time. --output-dir can specify a new directory for large shapes and performance; existing directories are rejected. accuracy.log keeps the live accuracy log, and the per-worker independent logs and failed tensors are in the attempts subdirectory. final_summary.txt aggregates historical and current results; performance also saves task_duration_summary.txt and the raw msprof outputs of each round.

Non-finite diagnostic values in the checkpoints are saved as the strings nan, inf, and -inf, keeping standard JSON serialization and checksum reading usable; the PASS/FAIL judgment of the cases is unchanged. The checkpoint regressions operate only on CPU data in a temporary directory, require no operator loading or NPU initialization, and can run standalone from the repository root:

```bash
python -m pytest --test-mode=CPU tests/UT/tools/test_qbmm_state.py
```

After the operator is renamed, the operator library and plugin must be recompiled and reinstalled, and new test processes and batches started. Batches under the old name are kept for troubleshooting, and --resume must not be used across code or artifact fingerprints.

```bash
pytest --test-mode=NPU tests/ops/eagle_quant_batch_matmul_swiglu/test_eagle_quant_batch_matmul_swiglu.py -s --resume /absolute/path/to/small_batch
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_prod_accuracy.sh --resume /absolute/path/to/accuracy_batch --device-id 3 5
bash tests/ops/eagle_quant_batch_matmul_swiglu/run_eagle_quant_batch_matmul_swiglu_msprof_op.sh --resume /absolute/path/to/perf_batch
```

A resume validates the immutable plan, the fingerprints of code/software/installed operator artifacts, the committed records, and the checksums of the required outputs. The small shapes and performance keep the original physical device identity; large-shape accuracy allows an explicit card change and restores the last card list when omitted. A committed hard failure is reported and refused for retesting; uncommitted interrupted attempts are kept and rerun as new attempts. Stress loads the original baseline and rebuilds the inputs from the original generator before verifying the digest; accumulating rounds across processes is not equivalent to a single-process continuous stress. When all items are complete, only the reports are rebuilt and no device is accessed.

Ctrl+C and SIGTERM stop the dispatch, reclaim this round's subprocesses, and save partial reports, returning 130 and 143 respectively; SIGKILL relies on the per-unit persistent records for the next recovery. An exclusive batch lock prevents concurrent resumes, and the performance collection subprocess inherits the lock. The fused result extracts the unique valid Task Duration from Operator Basic Information, and the composition result reads the validated Event JSON; the raw outputs are saved and validated at the same time, and a missing result is not filled with 0. final_summary.txt lists all per-round durations consecutively, followed by the minimum per scenario; summary.json stores the per-round samples, the minimum with its round, and the artifact paths. The minimum is the best performance observed under the current conditions. Only the fused path computes the cross-round fluctuation; above 10%, it suggests increasing --warm-up and fully retesting 20 rounds in a new batch.

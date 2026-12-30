# laser_attention Single-Operator Test

This directory directly tests `torch.ops.mindiesd.la` on 910B / 910_93, covering small-shape accuracy, large-shape accuracy, and large-shape `msprof op`. The inputs are the contiguous BNSD (Batch, Num heads, Seq, Dim) tensors received by the operator from data generation onward. The tests invoke no business layer and apply no transposition, padding, or dtype conversion to the inputs under test; the shape, dtype, and element values are unchanged when transferred to the NPU.

| Path | Q/K dtype | V dtype | tiling key (D=128 / 256) | Raw output dtype |
|------|-----------|---------|------------|----------------|
| fp16 | FP16 | FP16 | 0 / 2 | FP32 |
| native-bf16 | BF16 | FP16 | 1 / 3 | BF16 |

Q, K, and V are generated with the target dtypes of the table above. Every shape / dtype / attribute group of both sizes runs two independent accuracy cases, `uniform` and `normal`, 50% each. In `uniform`, all of Q/K/V is sampled from `U[-5,5]`; in `normal`, the mean `[-5,5]` and standard deviation `[0.1,2]` are randomly drawn for Q/K/V separately before the complete tensor is generated, without clamping normal samples. The seed defaults to `20260921`, and the log prints the distribution, seed, and the actual normal parameters of each input. The small shapes have 16 random accuracy cases plus 2 dedicated D=256 cross-KV-section cases; the large shapes have 8 accuracy cases; the gates are judged case by case, with no merged metrics. Performance generates normal inputs for Q/K/V separately with a fixed seed. The outputs are checked and compared directly in the BNSD shape and dtype returned by the operator, with no cropping and no conversion to the business storage dtype.

## Scenarios and Reference

| Layer | Actual Q shape | Actual K/V shape | Attributes and reference |
|----|--------------|----------------|------------|
| Small shape, full sequence | `[1,2,256,D]` | `[1,2,512,D]` | Both dtype paths; `pre_tokens=2147483647`, all KV valid; CPU simulates the kernel numerical stages |
| Small shape, tail masking | `[1,2,512,D]` | `[1,2,768,D]` | Both dtype paths; explicit `pre_tokens=255`, masking the last 255 KV positions, with 513 valid KV; CPU simulates the kernel numerical stages |
| Large-shape accuracy | `[1,24,5376,D]` | `[1,24,8960,D]` | Both dtype paths; `pre_tokens=2147483647`, all KV valid; NPU FP32 block-composed golden |
| Large-shape performance | `[1,24,5376,D]` | `[1,24,8960,D]` | Same shape, dtype, and attributes as large-shape accuracy, with normal data generation; collects the Duration of `LaserAttention` |

In the table, D takes 128 and 256. The sequence lengths must be multiples of 256. Specifying unaligned sizes on the command line raises an error directly, with no automatic correction. The small-shape tail masking is expressed through operator attributes, and Q/K/V keep the valid physical shapes of the table above throughout; no layer is used to pad an invalid shape and disguise it as a single-operator tail-block test.

The D=256 dedicated cases use Q `[1,1,256,256]` and K/V `[1,1,4352,256]`. The first 4096 tokens and the last 256 tokens contribute to the first and second half-columns of the output respectively, and the scores of the two query groups have opposite signs. The expected weights are computed independently per token group and score, and the cross-section correction, the accumulation of both half-columns, and the final normalization are verified block by block.

Both golden tiers consume the same Q/K/V element values and masking attributes as the operator under test, finally landing on the operator's raw output dtype. The small-shape CPU golden simulates per `CubeForward.h` / `VectorForward.h`: QK falls to FP16 after an FP32 matmul approximating the Cube accumulation, the scale converts to FP16, and the multiply-by-scale, row-maximum subtraction, and exp stages each fall to FP16; masked positions are filled with the -60000 used by the kernel. The exponent values are zero-padded into 128-column blocks and halved by addition, each addition falling to FP16; the last 128 values are pairwise-added in adjacent elements in vcadd order, yielding FP16 per level, and the final row sum is raised to FP32; the unnormalized FP16 exponent values and the FP16 V do an FP32 PV, finally multiplied by the FP32 reciprocal of the row sum. The CPU golden is limited to a single section with KV not exceeding 4096, covering the two small-shape groups of this directory; the Cube accumulation and exp remain CPU approximations and bit-for-bit equality is not guaranteed.

The large shapes keep the NPU FP32 `Q @ K.T -> softmax -> P @ V` composed golden. native-bf16 uses BF16 Q/K and FP16 V, and the NPU composed golden losslessly raises both to FP32, avoiding another rounding of V for the sake of a unified reference-operator input dtype. The large shapes control the score-matrix footprint in blocks of 128 Q rows, with all computation on the NPU; the CPU golden is not invoked.

The hard gates of the small shapes are the mixed tolerance looked up by the Q/K compute dtype, a cosine similarity of at least 0.99, and a norm ratio in `[0.9,1.1]`. The hard accuracy gates of the large shapes are only the cosine similarity and norm ratio above; the element-wise match rate and maximum absolute error are soft constraints, with the threshold, measured value, and pass status still computed and printed, and missing the target does not fail the overall test. The shape, output dtype, and NaN/Inf checks are kept.

The mixed tolerance follows the [opbase remote standard](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) (checked 2026-10-09): for FP16, atol/rtol are both `2**-10`; for BF16, both `2**-7`; the match rate is at least 99%; and the maximum absolute error floor is 0.1 for both. The maximum absolute error threshold is `max(floor, 32 * ULP(g_low))`, where `g_low` is the golden value at the maximum finite absolute-error point narrowed to the actual output dtype, and ULP is computed in that value range. The FP16 path outputs FP32, so ULP uses the FP32 format; the BF16 path uses the BF16 format. Tied maximum errors take the first point after flattening. The FP32 composed golden of the large shapes still differs from the FP16 intermediate stages of the kernel, so an overall pass does not mean the mixed tolerance is met. Both paths compare the complete raw output.

The log reads the shape, dtype, device, stride, and contiguity of Q/K/V from the actual tensors before the invocation, and prints the layout, head_num, scale, pre_tokens, next_tokens, is_highPrecision, and the expected output status. After command-line overrides, the log still corresponds to the actual inputs; fixed business shapes are not used as scenario identifiers. The 5376 / 8960 of the large shapes are valid lengths and their results must not be interpreted as 5280 / 8800 scenarios with padding masks.

This operator is unavailable on Ascend 950PR&950DT products, and the NPU cases in this directory will skip or exit directly.

## Files and Execution

| File | Purpose |
|------|------|
| `laser_attention_accuracy_common.py` | BNSD data generation, input checks and logging, direct operator invocation, CPU / NPU golden, accuracy gates |
| `test_laser_attention_accuracy.py` | 18 NPU accuracy cases (using the visible logical card specified by `MINDIE_TEST_DEVICE_ID`, defaulting to the current device), each invoking the real LA operator |
| `check_laser_attention_prod_accuracy.py` | Large-shape accuracy, verifying fp16 and native-bf16 in turn |
| `run_laser_attention_prod_accuracy.sh` | Selects a card and starts the large-shape accuracy |
| `profile_laser_attention_prod.py` | One direct operator invocation per process, with the same shape, dtype, and attributes as large-shape accuracy |
| `run_laser_attention_msprof_op.sh` | Selects a card and collects both dtype paths separately |

Run from the repository root with the CANN environment loaded and `mindiesd` of this repository importable:

```bash
unset ASCEND_RT_VISIBLE_DEVICES
python -m pytest tests/UT/layers/flash_attn/test_laser_attention_dtype.py --test-mode=CPU
python -m pytest tests/ops/laser_attention/test_laser_attention_accuracy.py --test-mode=NPU -s
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --head-dim 256
bash tests/ops/laser_attention/run_laser_attention_msprof_op.sh
bash tests/ops/laser_attention/run_laser_attention_msprof_op.sh --path fp16 --head-dim 256
bash tests/ops/laser_attention/run_laser_attention_msprof_op.sh --path native-bf16
```

### Large-Shape Accuracy and Stability

The accuracy entry first runs the NPU FP32 golden comparison for the 8 scenarios one by one, then runs the stability test on the same scenarios. The scenarios combine head dims 128/256, FP16/BF16 Q/K, and uniform/normal distributions, with V always FP16. Each scenario fixes Q/K/V, the seed, and the attributes, invokes the operator once to save a baseline, and then repeats 1000 times. Each round synchronizes and verifies the shape, dtype, contiguity, finite values, and bit-for-bit consistency of attention_out, along with the input digest. The returned auxiliary tensor softmax_log_max_sum is metadata-checked only; the current kernel does not write its values.

```bash
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --dry-run
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --device-id 0 --mode accuracy
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --device-id 0 --head-dim 256 --dtype bf16 --mode stress --stress-runs 1000
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --device-id 0 1 --output-dir /path/to/new-batch
bash tests/ops/laser_attention/run_laser_attention_prod_accuracy.sh --resume /path/to/new-batch
```

The default batch directory is `logs/laser_attention/accuracy_YYYYMMDD_HHMMSS/` at the repository root. See `accuracy.log` and `final_summary.txt` for per-scenario results. Progress is refreshed on the first round, every ten rounds, the last round, and any round ending more than 30 seconds after the last report. After an interruption, `--resume` reads the original input digest, baseline, and completed rounds; failed records are kept and the exit is non-zero. A resume can explicitly change the device list, and rounds accumulated across processes are recorded per execution segment.

The `--device-id` of accuracy and stress can take multiple logical device IDs, with each scenario completed by one device. The A3 logical ID is the Chip Logic ID from `npu-smi info -m`. When an automatically selected physical card maps to multiple compute dies, specify the logical ID explicitly. The performance entry continues to use single-card parameters.

`--kernel-name` defaults to `LaserAttention`. If the tool reports `No profiling data matched`, retry with `KERNEL_NAME=laser_attention`. Each collection creates an independent `batch_*` subdirectory in the output parent directory, and both single and multiple selections are saved as `d<head dim>/<type>/run_NN`. The Duration of the target kernel is read from the tool's Operator Basic Information. `--path cast-fp16` is only a compatibility alias of `--path fp16`; the actual data generation, log, and output directories all use fp16.

The performance entry launches 20 independent `msprof op` runs for each dtype path on the same selected card, each with the default `--warm-up=100` and `--launch-count=1`. The warm-up count can be overridden with `MSPROF_WARMUP`; `MSPROF_LAUNCH_COUNT` caps a single collection, and the number of test rounds is fixed at 20. `run_01/` through `run_20/` under each path directory keep the collection outputs and the complete echo `msprof.log`. The script extracts the `Task Duration(us)` from each echo, prints them to the screen one by one by path and test number after all complete, and saves them to the batch directory's `task_duration_summary.txt`. The two head dims and two dtype paths give 80 results by default; selecting both a single head dim and a single path gives 20. On a collection failure, a missing duration, or multiple durations, the script exits with an error and the round's log can be consulted.

Some machine models may show increased durations across tests; after the per-round table, the minimum of all 20 groups is printed per scenario as the final performance result, representing the best performance of this implementation observed under the current test conditions, not that the fluctuation is eliminated. The warm-up remains 100 by default.

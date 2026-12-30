# fused_infer_attention_score Tests

This directory verifies the FIA FP8 quantization paths in three layers: "small-shape CPU golden, large-shape NPU golden, and large-shape `msprof op`". The four paths under test share `fia_quant_common.py`, preventing the quant mode, blocks, or `inner_precise` from diverging between the accuracy and performance scripts.

## Paths Under Test

| Path | Q/K/V quant mode | `inner_precise` | V quantization block | Description |
|------|------------------|-----------------|----------|------|
| `original` | `7/7/7` | `0` | `256 x head_dim` | K256/V256 original path, the performance baseline |
| `c8v16` | `7/7/7` | `4` | `256 x head_dim` | K256/V256 C8V16 |
| `v512` | `7/7/11` | `4` | `512x128` | K256/V512x128 C8V16 |
| `v512_d64` | `7/7/12` | `4` | `512x64` | K256/V512x64 C8V16 |

The two V512 paths must use `inner_precise=4`.

## Common Test Entries

| File | Purpose |
|------|------|
| `test_fused_infer_attention_score_v2.py` | Compares NPU small-shape outputs against the four-path CPU golden |
| `run_fused_infer_attention_score_prod_accuracy.sh` | Large-shape accuracy, fixed-input stress, and resume |
| `run_fused_infer_attention_score_msprof_op.sh` | Starts msprof op separately for the two shape sets and four paths |

The two large-shape entries call `fia_prod_*.py` to complete scenario filtering, data generation, execution, and result archiving. The performance collection of the four quantization paths shares `profile_fia_dit_quant.py`.

## Layer 1: Small-Shape CPU Golden

- Layout: BNSD
- Zero-V cases check the output format and all-zero results of D64, D128, and D256.
- The CPU golden cases cover MHA/GQA, a single KV block, and cross-block tails. D128 covers all four paths, and D256 covers `original` and `c8v16`.
- Before quantization: BF16; after quantization: FP8 E4M3; output: BF16
- `513` covers both a complete V512 tile and the tail block
- The DUT and the golden share the quantized Q/K/V and scales
- The `original` reference uses FP32 online softmax and E4M3 round-to-nearest-even (RNE). The C8V16 reference uses FP16 online softmax, FP16 pairwise summation, and RNA conversion.
- D256 ordinary FP8 additionally uses a set of QK scores that round to the same values under FP16, comparing the outputs of omitted `quant_scale1`, explicit 448, and explicit 1.

FP8 Cube MMA cannot be replicated bit-level by CPU FP32 `matmul`, so the element-wise gate uses FLOAT8 E4M3 mixed tolerance: `rtol=0.25`, `atol=0.0625`, a match rate of at least `0.99`, and a whole-tensor maximum absolute error of no more than `4`. cosine >= `0.99` and norm_ratio in `[0.9,1.1]` are also required.

```bash
python -m pytest --test-mode=NPU tests/ops/fused_infer_attention_score/test_fused_infer_attention_score_v2.py -q
```

## Layer 2: Large-Shape NPU Golden

Accuracy, stress, and performance share the 12 default scenarios in the table below. The D128 GQA and MHA each run the four paths `original`, `c8v16`, `v512`, and `v512_d64`, and the D256 GQA and MHA each run `original` and `c8v16`. Use `--path` to select a single path. The inputs are BNSD, FP8 E4M3 Q/K/V, and FP32 dequantization coefficients, and the output is BF16. All large-shape entries omit `quant_scale1` and use the operator's default P scale of 448.

| Scenario | Q / attention_out | K / V |
|------|-------------------|-------|
| GQA, first set in default order | [1,32,2304,128] | [1,4,30757,128] |
| MHA, long sequence | [1,40,75600,128] | [1,40,75600,128] |
| GQA, D=256 | [1,32,2304,256] | [1,4,30757,256] |
| MHA, long sequence D=256 | [1,40,75600,256] | [1,40,75600,256] |

The inputs are generated on the CPU at the actual sizes and encoded to FP8 per the blocks of each path, without padding the physical shape. Accuracy cross-schedules normal and uniform distributions within the selected scenarios. The normal cases sample mean in [-5,5] and std in [0.1,2] per input with a fixed seed, without clamping; the uniform distribution covers [-5,5]. Performance uses the normal distribution, keeping the same seed and inputs across rounds.

The golden is NPU npu_fusion_attention on the same pre-quantization BF16 inputs, including quantization error. The hard gates are cosine >= 0.99 and norm_ratio in [0.9,1.1]; the element-wise FP8 E4M3 tier's rtol=atol=0.125, match rate 0.99, and maximum error bound max(1, 32 x actual BF16 ULP) are printed as soft constraints and do not change the pass verdict of the large shape.

```bash
unset ASCEND_RT_VISIBLE_DEVICES

# Card-free preview of the 12 default scenarios
bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_prod_accuracy.sh --dry-run

# Single-shot accuracy of the 75600 scenarios only; multiple physical cards can run by complete scenario in parallel
bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_prod_accuracy.sh \
  --device-id 1 3 --query-seq-len 75600 --mode accuracy

# By default, complete all single-shot accuracy first, then stress each with 1000 rounds of fixed input
bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_prod_accuracy.sh --device-id 3
```

Use --path to select a single path, --mode accuracy|stress|all to select the stage, and --stress-runs to set the stress rounds. Stress saves a baseline independently and compares outputs bit-level round by round; a standalone stress pass does not mean the golden accuracy passed. The log shows the stage and rounds live and does not estimate progress during long device calls. The host time of rebuilding, validating, and committing inputs and baselines is not treated as kernel performance.

## Layer 3: Large-Shape `msprof op`

Performance uses the same sizes, dtypes, and path definitions. Each round launches Python independently, calls EagleFusedInferAttentionScore only once, and msprof op records the Task Duration(us). 950 collects 3 rounds by default and 910B 20 rounds; the same batch fixes one physical card.

```bash
unset ASCEND_RT_VISIBLE_DEVICES

bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_msprof_op.sh \
  --device-id 3 --query-seq-len 75600 --path v512_d64
```

The default warm-up is tiered by max(Q length, KV length): less than 30000 is 20 times, 30000 to 49999 is 2 times, and reaching 50000 is 1 time. The two scenario sets therefore warm up 2 and 1 times respectively. --warmup (0 allowed) and --runs can be passed explicitly. The raw outputs of each round are kept and the minimum is summarized; it is the best performance observed under the current conditions. When the fluctuation of the same scenario exceeds 10%, increase the warm-up and fully retest in a new batch.

## Logs, Interruption, and Resume

The `final_summary.txt` of a performance batch and the terminal both first list all per-round durations, then a separate table centrally lists the minimum Task Duration (µs) and valid rounds of each selected scenario. Some batches also list the selected scenarios, with `-` for scenarios without valid samples.

The default outputs are at `log/fused_infer_attention_score/accuracy_<*timestamp*>/` or `performance_<*timestamp*>/` at the repository root. Each completed unit is atomically saved immediately; Ctrl+C, SIGTERM, and execution failure output a PARTIAL summary, and normal completion outputs the full summary. After SIGKILL, committed progress can only be recovered at the next launch.

```bash
bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_prod_accuracy.sh \
  --resume /absolute/path/to/accuracy_batch --device-id 1 3
bash tests/ops/fused_infer_attention_score/run_fused_infer_attention_score_msprof_op.sh \
  --resume /absolute/path/to/performance_batch
```

A default launch is always a new batch, and an existing explicit output directory is refused for overwrite. A resume validates the original plan, code, operator artifacts, and software environment, skipping fully committed units; recorded FAILs are not automatically retested. Accuracy allows explicitly changing the card list while keeping the history and baseline; performance must keep the original card. The final `final_summary.txt` contains both the historical and current results.

## One-Minute Instruction Simulation

The host scheduling groups can be verified independently first, covering the task completeness and enablement boundaries of MHA/GQA:

```bash
bash csrc/ops/fused_infer_attention_score/tests/ut/run_fia_arch35_ut.sh --schedule-only
```

This unit test uses a standalone executable to avoid link symbol conflicts between the legacy tiling class and the arch35 structure of the same name. The default log is at `log/fused_infer_attention_score/host_ut/`.

First build the ascend950 kernel with -g and check the debug line table, then run the first default scenario in a matching simulation environment. After the CPU input encoding completes, it is copied to the device, and only the metadata is checked after the target call.

```bash
PYTHONPATH="$PWD" msprof op simulator --soc-version=Ascend950PR_9599 \
  --kernel-name=EagleFusedInferAttentionScore --core-id="0|1" \
  --aic-metrics=PipeUtilization,ResourceConflictRatio --timeout=1 --launch-count=1 \
  --output="$PWD/log/fused_infer_attention_score/simulator_default" \
  python3 -u tests/ops/fused_infer_attention_score/profile_fia_dit_quant.py --path original --device-id 0
```

A partial pipeline after a timeout proves only the executed interval; the target instructions and source mapping must be checked. The default GQA working set is small and takes the original schedule; MHA 75600 is for verifying the L2 scheduling branch, and simulating the default scenario cannot substitute for its accuracy or performance verification.

## Card Selection Constraints

Do not set `ASCEND_RT_VISIBLE_DEVICES`. Both shell entries clear the variable and call `tests/tools/select_npu_device.py` to select a physical card when `--device-id` is not passed; Python uses `torch.npu.set_device(device_id)`.

# SigmoidMulDynamicMxQuant Tests

The inputs `x` and `gate` are same-shaped BF16 matrices. The operator first computes `x * sigmoid(gate)` and then MX-quantizes the product. The outputs are an E4M3FN matrix and an E8M0 scale shared by every 32 elements along the trailing axis. torch_npu carries the scale as uint8 with the shape `[rows, ceil(cols/64), 2]`. Mode 0 computes Sigmoid and the multiplication in FP32; mode 1 rounds Sigmoid to BF16 and then multiplies in BF16. The optional parameter `scale_alg` defaults to 0, determining the scale by the maximum exponent within the group. When set to 1, the E8M0 scale is selected upward from the ratio of the maximum absolute value within the group to 448, the maximum finite value of E4M3FN. Both algorithms support both gating precision tiers.

## Accuracy

Run from an environment with this wheel installed. If the source directory is also on the Python search path, make sure `mindiesd` resolves to the directory containing this build's plugin and OPP. Applications that need the device initialized first can set the vendor path before starting the process.

```bash
vendor="$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("mindiesd").origin).parent / "ops/vendors/aie_ascendc")')"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
```

Run the following commands from the repository root where the `tests` package resolves.

```bash
python3 -m pytest --test-mode=NPU tests/ops/sigmoid_mul_dynamic_mx_quant/test_sigmoid_mul_dynamic_mx_quant.py -s
bash tests/ops/sigmoid_mul_dynamic_mx_quant/run_sigmoid_mul_dynamic_mx_quant_prod_accuracy.sh --device-id 0
```

The small shapes are checked against an independent CPU grouped-quantization implementation, covering 32-element grouping, odd scale padding, 64/256-element boundaries, non-contiguous inputs, empty input, default precision, cross-column sharding, and parameter validation. The random inputs choose uniform or normal per case. The normal distribution parameters are sampled per input, with the seed and parameters visible in the log. E4M3FN uses a relative and absolute tolerance of 0.125 with a match rate of at least 0.99, and the maximum error, cosine similarity, and norm ratio are checked at the same time. The scale is compared byte-exactly. Boundary cases use gating products of 448 and 480 to check both scale selections.

The large shapes use `[8068, 1536]`. Mode 0 uses the normal distribution, and mode 1 the uniform distribution. Both precision tiers run both scale algorithms, compared against NPU Sigmoid, Mul, and DynamicMxQuant of the same precision and algorithm. The large shapes require a cosine similarity of at least 0.99, a norm ratio between 0.9 and 1.1, record the FP8 byte-match rate, and require the scale to be exactly identical. By default, 1000 consecutive rounds on fixed input follow, comparing both outputs byte by byte each round. Use `--mode accuracy` or `--mode stress --stress-runs N` to run either alone.

## Performance

```bash
bash tests/ops/sigmoid_mul_dynamic_mx_quant/run_sigmoid_mul_dynamic_mx_quant_msprof_op.sh --device-id 0
```

Performance covers the production scenario of mode 1. The two paths use two BF16 normal inputs generated with the same seed, both shaped `[8068, 1536]`. Each round reuses the same device input, and CPU data generation and input transfer are outside the timing interval.

- `kernel` collects the fused operator. msprof op warms up 20 times per round and then collects one Task Duration.
- `native` collects the complete BF16 three-operator chain. Sigmoid applies to `gate`, the result is multiplied with `x` in BF16, and the product is fed directly into DynamicMxQuant. msprof first runs the whole chain 5 times per round, then times 10 complete calls one by one with independent NPU Events, taking that round's minimum.

On 950, the 3 rounds of the fused operator complete first by default, then the 3 rounds of the three-operator chain. `scale_alg=0` is measured by default. Use `--scale-alg 1` to measure algorithm 1 in a separate batch, with the fused and complete calls using the same algorithm. Each path takes the minimum of its 3 rounds. `final_summary.txt` and `summary.json` in the output directory give both metrics, their shortest durations, the corresponding rounds, and the data directories.

## Saving and Resume

The large-shape accuracy and performance entries accept `--output DIR` or `--resume DIR`. The small-shape accuracy can specify a new batch with the environment variable `MX_SMALL_OUTPUT`; to resume, unset the variable and append `--resume DIR` to the pytest command. Keeping the original device and parameters, a resume validates the plan, code, software versions, and completed results. The performance entry previews the plan with `--dry-run` and selects a single item with `--path kernel` or `--path native`, running both by default. `--path native --no-msprof` collects the whole-chain Event directly. The raw Event samples of each round are saved in `event_samples.csv`. If the three-round duration fluctuation of the fused kernel exceeds 10%, retest in a new directory after increasing its warm-up.

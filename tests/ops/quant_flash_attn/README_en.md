# QuantFlashAttn Single-Operator Test

The tests call `torch.ops.mindiesd.quant_flash_attn` directly, covering MXFP4 E2M1, 32-element quantization groups, E8M0 scales, non-causal attention, and BF16 output. The runtime must provide an Ascend NPU that supports the operator, matching CANN / torch_npu, and the MindIE-SD operators and plugin built from the current source.

## Scenarios and Reference Results

| Test | Scenario | Reference |
|------|------|------|
| Small shape | B=2, Q/KV heads=4/2, D=128; physical and valid length combinations in the table below; BNSD and BSND | CPU staged simulation of the same quantized inputs |
| Large-shape BNSD | Q=[1,32,2048,128], K/V=[1,4,32768,128] | NPU decodes the same quantized inputs and composes online attention with FP32 small operators, with the final output in BF16 |
| Large-shape BSND | Q=[1,2048,32,128], K/V=[1,32768,4,128] | Same as above, with the inputs generated directly in BSND |

Each row of the small shapes covers both layouts and uniform / normal, 32 real-operator cases in total. All explicitly pass `seqused_q` / `seqused_kv`: the first batch uses the valid lengths in the table, and the second batch has valid Q/KV lengths of 65/129. Paths that pass only `max_seqlen` and omit `seqused` are outside the acceptance scope of this suite.

| Case ID | Physical Q/KV lengths | Valid Q/KV lengths (first batch) | Coverage |
|---------|----------------|---------------------------------|--------|
| native-q128-kv256 | 128/256 | 128/256 | Whole tiles |
| native-q129-kv257 | 129/257 | 129/257 | Unaligned physical lengths, Q/KV tail blocks |
| native-q129-kv513 | 129/513 | 129/513 | Unaligned physical lengths, multiple KV tiles |
| pad512-q128-kv256 | 512/512 | 128/256 | Physical padding, whole-tile valid lengths |
| pad512-q129-kv257 | 512/512 | 129/257 | Physical padding, unaligned valid lengths |
| pad512-q511-kv511 | 512/512 | 511/511 | One element before the 512 boundary |
| pad512-q512-kv512 | 512/512 | 512/512 | The complete 512 boundary |
| pad512-q513-kv513 | 1024/1024 | 513/513 | Crossing the 512 boundary, physically padded to 1024 |

The inputs are generated directly by the physical shape and layout, and the unused regions also keep same-distribution random values, preventing erroneous reads of padding from being masked by zeros; the valid lengths are specified only through the interface attributes. The scale tail-group padding required by MXFP4 encoding does not change the logical input lengths. Accuracy is checked separately for the valid Q rows of each batch, and then the complete raw output is checked; invalid Q rows must be zero, preventing large amounts of zero padding from diluting the accuracy metrics. The test scope is BNSD/BSND, excluding TND; this is an underlying operator test, not through the auto-padding Python layer.

Each scenario runs both a uniform and a normal case. uniform is U[-5,5]; normal samples mean [-5,5] and standard deviation [0.1,2] independently per input before generation, without clamping. The default seed=21, and the log prints the actual distribution parameters, input shape, dtype, stride, device, and operator attributes.

The CPU reference simulates FP16 scores, probability E2M1 quantization, and the E8M0 scale; hardware exponents, reduction order, and blocking may differ. The large-scenario reference does not simulate the internal probability FP4 quantization, so the comparison includes the quantization loss of that stage.

## Accuracy and Stability Criteria

`attention_out` is agreed to include the internal E2M1 probability quantization, using the local FLOAT4 E2M1 provisional tier: atol=rtol=0.5, a match rate of at least 99%, and a maximum absolute error of no more than `max(1.0, 32xULP)`. ULP takes the spacing of the golden at the maximum-error point in the actual BF16 output format. The parameters are centralized in `qfa_tolerance.py`; the applicability of this tier still needs on-device verification.

For the small shapes, the mixed tolerance, cosine>=0.99, and norm ratio [0.9,1.1] are all hard gates. For the large shapes, only cosine and the norm ratio are hard gates, and the mixed tolerance is computed and printed as a diagnostic. The second output, `softmax_lse`, is checked as empty FP32 per the interface contract with LSE off; all outputs are checked for shape, dtype, device, contiguity, and finite values.

Stress repeats 1000 additional rounds for each layout / distribution combination after an independent baseline call, comparing all outputs bit by bit (including signed zeros) and checking that the input digest is unchanged. A standalone stress pass only proves repeat-execution stability.

Run the small shapes from the repository root (fixed physical card 0):

```bash
unset ASCEND_RT_VISIBLE_DEVICES
python3 -m pytest -s tests/ops/quant_flash_attn/test_qfa_accuracy.py --test-mode=NPU
```

To run only the BSND regressions with physical lengths aligned to 512, append `-k "pad512 and BSND"` to the pytest command above; scenarios with non-512-aligned physical lengths can be selected with `-k "native"`. The length parameter identifiers of all scenarios are `used`.

The large shapes default to `--layout all`, first completing the 4 single-shot accuracy runs of BNSD and BSND with two distributions each, then running 4 stress groups. The valid lengths of both layouts equal the physical lengths, with `seqused_q/kv` passed explicitly; the quantization format, gates, and data-generation ranges are the same. Use `--layout BNSD` or `--layout BSND` to select one:

```bash
bash tests/ops/quant_flash_attn/run_qfa_prod_accuracy.sh --device-id 1
bash tests/ops/quant_flash_attn/run_qfa_prod_accuracy.sh --device-id 1 --mode accuracy
bash tests/ops/quant_flash_attn/run_qfa_prod_accuracy.sh --device-id 1 --mode stress --stress-runs 1000
bash tests/ops/quant_flash_attn/run_qfa_prod_accuracy.sh --device-id 1 --layout BSND --mode accuracy
```

When `--device-id` is omitted, the in-repository card selection tool is used; the shell clears `ASCEND_RT_VISIBLE_DEVICES`, and Python sets the physical device before importing MindIE-SD. When calling Python directly, you must clear the environment variable yourself.

The large-shape report is saved to `log/quant_flash_attn/accuracy_<timestamp>/` in the repository by default, and `--output-dir` can specify a new directory. Each scenario's report is at `<scenario name>/accuracy_uniform.json` and `<scenario name>/accuracy_normal.json` respectively, with the scenario name containing the layout, shape, and quantization format. The per-item PASS and the root `final_summary.txt` are output only after all selected items succeed; any failure exits with a non-zero code.

## Performance Collection

```bash
bash tests/ops/quant_flash_attn/run_qfa_msprof_op.sh --device-id 1 --path all
bash tests/ops/quant_flash_attn/run_qfa_msprof_op.sh --device-id 1 --layout BSND
```

There is only one path, QuantFlashAttn; `--path qfa` is equivalent to `all`. The default `--layout all` uses the same scenarios as large-shape accuracy, with BNSD and BSND each collecting uniform and normal. Each `msprof op` round warms up 20 times by default and collects the target kernel only once, with `--kill=on`; each layout / distribution combination is collected 20 rounds independently, 80 rounds in total by default. The counts can be configured through `MSPROF_WARMUP` and `TEST_COUNT`.

Other scenario parameters are passed through after `--`, for example `-- --q-seq 2048 --kv-seq 32768`; the original `-- --layout BSND` form still works. The single workload `profile_qfa_prod.py` runs only one layout, BNSD by default; the batch collection of both layouts is done by the shell entry above.

The outputs are saved to `log/quant_flash_attn/perf_<timestamp>/` in the repository by default, and `--output-dir` can specify a new directory. Each round's log is at `<scenario name>/<uniform or normal>/run_NN/msprof.log`, and each log must contain exactly one positive, finite `Task Duration(us)`. At the end, the per-round data of all selected scenarios is printed consecutively first, then the per-scenario minimums and fluctuation notes are printed centrally, and `final_summary.txt` and `task_duration_summary.txt` are saved in the root directory. When a single layout is selected, the logs of the other layout are not read; no complete success summary is published on any collection failure.

The minimum is the best performance observed under the current test conditions, not that the fluctuation is eliminated. If the fluctuation exceeds 10%, consider raising the warm-up to 50 or 100 and fully recollecting 20 rounds in a new directory with the same card and inputs; results from different warm-up configurations must not be mixed.

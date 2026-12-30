# LaPreprocess Single-Operator Test

Run from the repository root. Load CANN, PyTorch, and torch_npu first, and compile and install the MindIE SD extensions and operator package consistent with the version under test. Performance collection additionally requires `msprof`. The operator is registered on 910B and 910_93 and not on 950.

## Small-Shape Accuracy and Interface

```bash
MINDIE_TEST_DEVICE_ID=1 python -m pytest --test-mode=NPU -s tests/ops/la_preprocess/test_la_preprocess.py
python -m pytest --test-mode=NPU -s tests/ops/la_preprocess --resume logs/la_preprocess/small_YYYYMMDD_HHMMSS
```

pytest uses the logical index within the visible devices. The 30 random accuracy cases cover the six keys, with each key testing five scenarios: a single token without padding, a single token padded to 256, different Q/K/V lengths, crossing the 256-alignment boundary, and a single token filling the available UB. The small shapes generate reference results independently from the actual CPU inputs and check the valid data and the zero-padded regions bit by bit. Special bit patterns, invalid parameters, compilation and Meta inference, and the subsequent Laser Attention call are also tested. Both the Meta and NPU entries of the registered operator should reject `head_dim=192`.

## Large-Shape Scenarios

Calls `torch.ops.mindiesd.la_preprocess` directly. The BSND input Q is `[1,5280,24,D]`, and K/V are `[1,8800,24,D]`. After 256 alignment, the BNSD output Q is `[1,24,5376,D]`, and K/V are `[1,24,8960,D]`.

| Tiling key | D | Q/K/V input | Q/K output | V output | Accuracy and stress distributions |
| --- | --- | --- | --- | --- | --- |
| 0 | 128 | BF16 | FP16 | FP16 | Normal, uniform |
| 1 | 128 | FP16 | FP16 | FP16 | Normal |
| 2 | 256 | BF16 | FP16 | FP16 | Normal |
| 3 | 256 | FP16 | FP16 | FP16 | Normal, uniform |
| 4 | 128 | BF16 | BF16 | FP16 | Normal, uniform |
| 5 | 256 | BF16 | BF16 | FP16 | Normal, uniform |

Accuracy and stress have 10 groups each. Performance tests the registered operator only: 6 groups of normal input x 1 fused path, 6 groups in total. The seed defaults to `20260921`. The uniform distribution covers [-5,5]. The normal distribution draws mean and standard deviation independently for Q, K, and V in order, in the ranges [-5,5] and [0.1,2] respectively, without clipping. Each round reproduces the same set of inputs, and the log records the actual sampled parameters and tensor attributes.

The two scripts clear `ASCEND_RT_VISIBLE_DEVICES` in independent processes. Use the allocated 910B card ID or the Chip Logic ID of A3, and verify the NPU ID and Chip ID on A3 with `npu-smi info -m`. When the card ID is omitted, one idle card is selected automatically; when the mapping is not unique, specify it explicitly. Use `--help` to see the presets and filter parameters; `--dry-run` previews only. Large shapes and performance run independently and are not started by pytest.

## Global Offset and Cross-Head Transfer Stride Regression

After recompiling and installing the operator under test, run it standalone on an idle NPU. The groups run serially; the inputs and outputs of the largest group total about 24.1 GiB, so extra runtime device memory must be reserved.

```bash
MINDIE_TEST_DEVICE_ID=0 python -m tests.ops.la_preprocess.check_la_preprocess_offsets
```

Using key 2, Q is `[B,S,64,256]`, K/V are `[B,1,64,256]`, aligned to 256. It sequentially checks the input offsets of `B=1,S=262400`, the last-head zero-padding offset of `B=1,S=266497`, and the third-batch input and output offsets of `B=3,S=131073`. A different marker value is used every 4096 tokens, and all valid data and the zero-padding bit pattern of Q are compared head by head. The test passes when all three groups output `PASS`.

The cross-head transfer stride is then verified with the two-head FP16 input of key 3: Q is `[1,8388608,2,256]`, and K/V are each `[1,1,2,256]`.

- With 256 alignment, the cross-head byte gap is `2^32 - 512`, and the outputs are checked head by head against their marker values.
- When changed to 257 alignment, Q exceeds the limit after padding, and the host should reject it.
- Restoring 256 alignment, making one of the Q, K, and V sequence lengths 8388609 and the others 1, the host should reject them one by one.

## Large-Shape Accuracy and Stability

```bash
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --dry-run
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1 3 --mode accuracy
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --device-id 1 --mode stress --stress-runs 1000
bash tests/ops/la_preprocess/run_la_preprocess_prod_accuracy.sh --resume logs/la_preprocess/accuracy_YYYYMMDD_HHMMSS
```

The default `--mode all` completes all accuracy checks first. The large shapes use the actual inputs on the same card, with the reference generated from PyTorch transposes, the necessary BF16 -> FP32 -> FP16 conversions, and zero padding. Each output is checked for shape, type, device, contiguity, and finite values. The bit-difference count `mismatches` in the valid region and the non-zero bit-pattern count `nonzero_padding` in the padded region must both be zero.

The converted outputs additionally check cosine >= 0.99 and a norm ratio in [0.9,1.1]. The FP16 mixed tolerance requires both atol and rtol to be 2⁻¹⁰, a match rate >= 99%, and a maximum absolute error <= max(0.1, 32 x FP16 ULP at the maximum-error point). The small shapes enforce the mixed tolerance; the large shapes record the metric and keep the bit-for-bit hard verdict.

Each group then fixes the input, saves one baseline independently, and repeats 1000 rounds. Each round synchronizes, compares all outputs bit by bit, and verifies the input digest. A standalone stress run verifies stability only. Multiple cards are assigned by whole group, and a resume can use `--device-id 3 5` to reassign unfinished groups. Rounds accumulated across processes or cards are reported per segment.

## Performance

```bash
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --dry-run
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1 --path fused --head-dim 256 --dtype bf16 --qk-dtype bf16
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --device-id 1 --head-dim 128 --qk-dtype fp16
bash tests/ops/la_preprocess/run_la_preprocess_msprof_op.sh --resume logs/la_preprocess/perf_YYYYMMDD_HHMMSS
```

By default all 6 groups run, each collected 20 rounds independently on the same card, and `--runs` can set the round count. The longest valid sequence is 8800, and each round warms up 20 times by default. `--warm-up` takes precedence over the environment variable `MSPROF_WARMUP`. A resume keeps the collection rounds and warm-up count of the original batch.

Each round launches one Python process, invokes the target operator only once, and uses `msprof op --kernel-name=LaPreprocess --launch-count=1 --kill=off`. If the kernel name shown by the tool is `la_preprocess`, start a new batch with `--kernel-name la_preprocess`.

Only the Task Duration(us) of Operator Basic Information is taken. `task_duration_summary.txt` lists each round, the minimum with its round, the maximum, and the fluctuation ratio. The minimum is only the best duration observed under these conditions. If (maximum − minimum) / minimum exceeds 10%, increase the warm-up and fully retest in a new batch on the same card.

When comparing against the legacy path, run the same D=128, Q/K output FP16 command above in the build environments of the baseline version `49b4106` and the current version respectively, with the same test scripts, card ID, seed, warm-up, and round count. Confirm that each loads its corresponding extensions and operator packages, and compare key 0 and 1 in separate batches. The default output path keeps the four-parameter call.

## Results and Recovery

The default directory is `logs/la_preprocess/{small,accuracy,perf}_YYYYMMDD_HHMMSS/`. Replace the timestamp in the commands with the actual batch name. Large shapes can point `--output` to a new directory. The accuracy log is `accuracy.log`; large shapes also save `worker_*.log`, baselines, and failed tensors. The performance log is `perf.log`, and each round's `key*_normal/run_*/` keeps `msprof.log`, `OpBasicInfo*.csv`, and the dump.

`plan.json` and `records/` keep the plan and per-unit records. Each batch's `final_summary.txt` summarizes the historical and new results, with interruptions or failures marked PARTIAL. Resume only with an explicit `--resume`, which skips committed units, keeps the original configuration, and checks the code, environment, and artifacts. Small shapes and performance must keep the original card. Saved hard failures are not overwritten; start a new batch after fixing them.

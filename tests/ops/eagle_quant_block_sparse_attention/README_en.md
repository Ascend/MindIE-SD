# EQBSA Tests

## MXFP4 BNSD

The accuracy and stability results of this round are in the [test report](eagle_quant_block_sparse_attention_test_report_en.md).

Run from the repository root. The CPU cases require no NPU. The real-device cases require Ascend 950, CANN, torch_npu, and the matching MindIE-SD operator package.
The examples assume `ASCEND_RT_VISIBLE_DEVICES` is unset and use card 6. Only the pytest entry supports selecting a device by its logical index in the visible devices.

```bash
python -m pytest -q --test-mode=CPU tests/UT/ops_reference/test_eagle_quant_block_sparse_attention_small_shape.py
MINDIE_TEST_DEVICE_ID=6 python -m pytest -q --test-mode=NPU \
    tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py \
    -k 'mxfp4'
D=tests/ops/eagle_quant_block_sparse_attention
bash "$D/run_eagle_quant_block_sparse_attention_prod_accuracy.sh" --precision mxfp4 --device-id 6
bash "$D/run_eagle_quant_block_sparse_attention_msprof_op.sh" --precision mxfp4 --device-id 6 \
    --test-count 20 --warm-up 2
```

- The CPU independently verifies O and LSE with 1, 129, and 257 visible KV under zero logits, plus the fully masked output.
  The QK dot product is fixed at -412, verifying that the FP4 weights of APPROX and EXP are 4 and 6 respectively. It also checks V Scale grouping per 32 tokens, pairing of adjacent groups, and tail-group padding.
- The NPU small cases reuse the device selection and resume of this directory. They cover FP16/BF16 outputs, GQA, historical max updates, fully masked rows, and sparse index tables.
  `test_mxfp4_v_scale_tail` uses dense input, covering the four PV buffers, tail blocks of 1/64/65 tokens, and Sk=10753.
  `test_mxfp4_masked_kv_invariance` flips only the sign bits of K/V in masked blocks and requires O and LSE to be byte-for-byte unchanged.
  A single case can be replayed by pytest node name, for example `-k 'mxfp4_v_scale_tail and 513'`.
- The small cases are built by `mxfp4_attention_common.py` with seed 42. The uniform distribution is U[-5,5]; the normal distribution draws μ~U[-5,5] and σ~U[0.1,2] independently for Q/K/V, converts to BF16 first, and then quantizes to MXFP4. The golden uses the same quantized inputs.
- Both modes of the small cases check that O is byte-for-byte identical before and after the LSE switch and that O is all finite. The proportion of O elements whose error against the target-type reference exceeds `0.001 + 0.001 x |Golden|` must not exceed 0.1%. LSE is FP32, with atol=0.005 and rtol=0.0001.
  Fully masked rows require O=0 and LSE=-Inf. When LSE is off, its content is not read.
- MXFP4 supports only Q and KV both BNSD, D=128, and sparse blocks [128,128]. Q/K/V store two E2M1 values per byte, with the last dimension 64.
  The real-device and registered FakeTensor entries both cover D=64, blocks [64,128] and [128,512], and TND rejection cases.
- The production tests default to Q=[1,32,2304,128], K/V=[1,4,30757,128], BF16 output, and seed=20260811.
  The accuracy entry combines the normal and uniform distributions with APPROX and EXP and the LSE off/on switch into 8 scenarios.
  Filter with `--distribution normal`, `--inner-precise 4` (APPROX) or `5` (EXP), and `--softmax-lse-flag 0` or `1`.
  The large-size golden decodes the actual quantized inputs on the same card, computes the E2M1 weights of P per 32 elements, and then computes O and LSE separately.
  The per-element thresholds of both are recorded for FP4, with atol=rtol=0.5 and a maximum-error floor of 1. The large-size hard gates are described below.
  Each group also runs a 1000-round fixed-input bit-for-bit stress. The performance entry uses normal only, 4 scenarios in total, with the msprof op Task Duration as authoritative.
- Both entries create a new batch directory automatically each time. When `--output-dir` is specified, the path must not exist yet; resume with `--resume <original batch directory>`.
  Create a new batch when changing the algorithm, distribution, or LSE switch. Add `--dry-run` to preview.

## INT8 and MXFP8 Tests

The tests call the registered operator `torch.ops.mindiesd.eagle_quant_block_sparse_attention` directly.
They require Linux, Ascend 950, and a CANN / torch_npu / MindIE-SD build matching the current source.
Both inputs default to `inner_precise=4` and support `softmax_lse_flag=0/1`.
With INT8 Q/K and FP8 E4M3 V, `inner_precise` selects the encoding of the Softmax weight P.

- `4` keeps the original approximate encoding, with a minimum code of 1.
- `6` uses two FP16 multiplications to simulate multiplying by 448 in FP16 first and then rounding to the nearest E4M3, with midpoints away from zero, keeping zero and subnormal numbers.

The tests also use a double-Cast numerical reference: convert to FP32 first, multiply by 448, then convert to E4M3 with midpoints to even. This reference does not participate in operator dispatch.

Full MXFP8 Q/K/V multiplies P by 448 before quantization, the Cube P scale is fixed at 1, and the output is divided by 448 times the row sum. MXFP8 input supports only `inner_precise=4`; passing `6` raises an error.

## Scenarios and Inputs

- The small shapes cover the numerics of both precisions, real-operator parameter validation, and registered-operator FakeTensor checks.
  FakeTensor verifies the O and LSE metadata against 0/1 and the errors against -1/2. Both inputs verify omitting or passing a wrong `inner_precise`.
  INT8 additionally compares O and LSE under both encodings with the same inputs, checking rounding midpoints, subnormal numbers, and different peak positions in long sequences.
  Coverage includes BNSD/TND, D=64/128, O=FP16/BF16, 256/257 tail blocks, KV=512+1,
  multiple batch/GQA, dense, fully/partially empty sparse rows, and zero logits.
  The generic parameterized case `test_small_cpu_golden_and_lse_identity` calls LSE=0/1 separately on the same input and compares O byte by byte (including signed zeros).
  The in-block sparse dedicated cases check prefix sharing, the packed 512-column tile boundary, invalid KV, and buffer reuse.
  Among them, the block-bitmap and index-table reference fixes LSE=0 and checks that the two formulations produce exactly the same O.
  TND multi-batch uses the actual lengths Q=[257,256], KV=[513,512], checking the scale offset of unaligned preceding batches;
  the length list holds the per-batch lengths, not cumulative lengths.
  Additional coverage: Q tail rows 1/31/32/33/63/64/65/95/96/97/127/128, empty tail blocks,
  the four-round KV tile pipeline wrap-around at D=64, and multi-task coverage of alternating empty/non-empty rows with 64 Q heads.
  KV=497/511 covers the Softmax tail block padded to 512 columns, using a negative-logits regression seed and zero logits respectively.
  Each layout covers 3 combinations of sparse Q block height and Q length: (32,128), (96,225), and (65,137).
  Q source data with an even number of quantization groups is multiplied by 1/8, checking O and LSE starting inside a group, across groups, and at tail rows.
- Large shape: Q=[1,32,2304,128], K/V=[1,4,30757,128], BNSD, O=BF16.
  The default accuracy and stress cover 17 scenarios, including the 8 MXFP4 scenarios above. INT8 and MXFP8 each have two no-prefix counterparts, using uniform input with LSE=0 and normal input with LSE=1 respectively.
  MXFP8 additionally has full (uniform input) and four mixed prefixes (normal input), all with LSE off by default.
  The default performance collects 9 INT8/MXFP8 paths, 4 MXFP4 paths, and CANN FP8 BSA, all with normal input.
- EQBSA defaults to sparse blocks [128,128] and scale_value=1/sqrt(D). The INT8 Q scale addressing regression uses the three block heights above.
  Q/K are encoded per 64 tokens with symmetric absmax/127 RNE INT8; V is encoded per channel with absmax/448
  RNE FP8 E4M3, stored as INT8 bit patterns. The three scales are all FP32.
  An all-zero quantization group uses scale=1 and an encoded value of 0.
  O keeps the shape of Q; LSE has shape Q.shape[:-1]+[1] and dtype=FP32.
- MXFP8 Q/K share one E8M0 scale along D, and V along KV, per 32 elements. P is multiplied by 448 before encoding,
  the PV matrix multiplication uses the fixed P scale 1, and the output normalization denominator is 448 times the row sum. LSE is computed from the pre-quantization row maximum and the sum of exponentials.
- BF16 source data is generated directly in the target physical layout, and the input encodings above are completed on the CPU.
  The whole uniform case uses U[-5,5]; the normal case draws μ~U[-5,5] and σ~U[0.1,2] independently for Q/K/V
  and generates the whole tensor without clamping normal samples.
  The fixed seed (20260811 by default) reproduces parameters and bit patterns, and the log records the actual μ/σ of each input.
  The sparse mask makes about half the blocks visible, forcing the first and last valid KV blocks and the last valid Q block of each batch to be connected over the actual lengths;
  the physical mask rows and columns beyond the valid block count of the batch must be 0, and special cases such as dense generate only in the valid region.
  For example, the TND KV=[513,512] mask has 5 columns, but the 5th column of the second batch must be 0;
  Mask2Idx scans the whole physical mask, and a non-zero padding column produces out-of-range KV indices.
- The invocation log reads shape/dtype/device/stride/contiguous from the actual Tensors and records all semantic attributes.
  There is no hidden pad/transpose/cast; logical views inside the reference do not change the DUT inputs.

## Golden and Criteria

The small shapes simulate the operator in stages on the CPU, using the quantized inputs passed to the operator.

| Path | QK and logits | PV and output normalization |
| --- | --- | --- |
| INT8 Q/K, FP8 V | QK accumulates in INT32, multiplies the Fixpipe coefficient and saturating-converts to FP16, then multiplies the FP16 Q/K scale product. | Computes PV with the per-channel encoded V, finally multiplying the V scale and dividing by `448 x gl`. |
| Full MXFP8 | Decodes the E4M3 Q/K/V with the per-group E8M0 scale, computes QK, multiplies the Fixpipe coefficient and converts to FP16. | Computes PV with the decoded V, finally dividing by `448 x gl`. |

Both paths compute the FP16 row maximum, the exponential sum, and the DN32 grouped reduction per tile, accumulating the FP32 row sum `gl` online.
PV uses the P scaled by the selected mode and encoded as E4M3, and rescales the previous accumulation as the row maximum changes.
The in-block sparse cases mask invalid KV before the reduction, and the corresponding P columns of PV take zero.
When LSE is on, the reference is the final row maximum `gm + log(gl)`. Empty rows expect O=0 and LSE=-inf.
The zero-logits cases additionally validate the LSE of non-empty rows with `log(number of valid keys)`.

The references of both shape sizes first apply the Arch3510 QUANT_PRE encoding to the Fixpipe coefficient:
the FP32 bit pattern keeps only bits 13..31, the low 13 bits are invalid, that is, 1 sign bit, 8 exponent bits, and 10 mantissa bits.
For example, with D=128, about 0.0883883476 is passed in and the coefficient actually used in the computation is 0.08837890625;
the 0.125 of D=64 is exactly representable. The FP16 conversion of the Q/K scale product does not follow this bit-truncation rule.
See the [Arch3510 encoding table for Ascend C accompanying quantization](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_store_key_features/accompanying_quantization.html).
This correction only aligns the reference with the hardware coefficient and does not modify the DUT inputs, kernel, or accuracy gates.

Fixpipe DEQF16 uses the saturating FP16 conversion rather than the ordinary IEEE cast that overflows to Inf.
For the interface description, see [Ascend 950 asc_copy_l0c2ub](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/C-API/cube_datamove/asc_copy_l0c2ub.md);
for the saturation mode, see the [CANN environment variable reference](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/reference/envvar/CANN%207.0.0%20%E7%8E%AF%E5%A2%83%E5%8F%98%E9%87%8F%E5%8F%82%E8%80%83%2001.pdf).
The CPU uses software exp/log to simulate the numerical stage and does not claim to replicate every bit of the device instructions.

The golden of the large shapes is composed and computed on the same NPU that runs the operator. The INT8 path first converts the actual Q/K encoded values to FP32 for the matrix multiplication,
multiplies the Fixpipe coefficient and saturating-converts to FP16, then applies the Q/K scales. The MXFP8 path first decodes Q/K/V by the E8M0 scale,
then computes QK, multiplies the Fixpipe coefficient and saturating-converts to FP16. Both paths select the visible positions by the 2D block mask.
When `block_eff_rows` is passed, the in-block prefixes of Q and KV are restricted separately. Finally, O is computed with the FP32 masked softmax and PV,
and LSE with `logsumexp`. This reference uses FP32 P directly, making it easy to measure the error introduced by the P quantization in the operator.

| Output | Acceptance tier and reason | atol=rtol | Maximum-error floor |
| --- | --- | --- | --- |
| O | FP8 E4M3: P requantization and the FP8 PV path | 2^-3 | 1 |
| LSE | FP16: logits, exp, and local reduction rounding; does not go through P/V quantization | 2^-10 | 0.1 |
| Zero-logits analytical LSE | FP32 log(integer count) | 2^-13 | 0.01 |

The per-output match-rate requirement is 0.99; the maximum error is bounded by max(floor, 32xULP).
ULP takes the spacing of the golden at the maximum finite-error point, narrowed to the **actual output format**, in that value range.
cosine is computed in FP64 and must be >=0.99, and the norm ratio must be in [0.9,1.1].
For small shapes all three are hard gates; for large shapes the match rate/maximum error are clearly marked soft constraints,
while cosine/norm ratio and the raw output contract are hard gates. NaN does not pass; legal same-signed -inf is validated separately.
Each output records the threshold, measured value, maximum-error coordinates, ULP, and the status of each gate.

With LSE=0, the returned LSE buffer is not written: its count/shape/dtype/contiguity are checked,
and the numerical and stress baselines include only O; with LSE=1, both O and LSE are accepted and stress-tested bit by bit.
This is not a statement about the numerical correctness of LSE=0.

The kernel review of this round also fixed errors in the legacy path that affected the acceptance above: the O row stride of TND,
the per-batch rounding-up offset and the K scale head stride of the TND scale, the rescale column count at D=64,
and the unwritten O of empty sparse rows. These fixes take effect consistently in both LSE branches;
the on/off bit-for-bit comparison targets the same post-fix inputs, and errors or uninitialized outputs of the legacy path must not be used as the correct baseline.
The three rescale VF arithmetic functions of D=128 stay unchanged; performance is still judged by real-device comparison.

The KV tail block selects the invalid DN32 lanes as `-inf` after dequantization and before Max/Exp, preventing the original `-60000`
fill value from exceeding the real negative logits after being multiplied by the scale and polluting gm/gl. This fix applies to both LSE=0/1.
Tiles with padding use the generic VF with the compile-time `HAS_PADDING`, including the tail block padded to 512 columns;
the generic VF without padding trims the mask logic, and the full 512 columns still use the original fused VF.
No UB partition, sync event, or pingpong buffer is added; the tail-block path performance needs to be remeasured on the device.

LSE is computed only in the last rescale. BNSD reads the contiguous FP16 row maxima staged by the tail-block Softmax
and extracts the per-row sum from the adjacent duplicated FP32 gl. TND reads the current AIV's gm[4*i] (FP16) and gl[2*i] (FP32).
The TND write-back offset is `(total Q tokens of preceding batches + q) * N + h`;
the BNSD write-back offset is `(b * N + h) * S + q`, both counted in FP32 elements.
The LSE UB sits at byte offset 243200 with a maximum usage of 2048 bytes and does not overlap O, gm/gl, or scale.
The single buffer uses the original MTE3_V(EVENT_ID4) to protect reuse and V_MTE3(EVENT_ID1) to protect the write-out,
and the final exit still waits for EVENT_ID4. In off mode, the UB binding, computation,
valid address construction, and copy of the in-kernel LSE are trimmed by if constexpr; the interface still returns the unwritten LSE output buffer described above.

## Entry

Run the following commands from the repository root. Both sh scripts can also be invoked by path from any directory.
The performance batch is dispatched by `run_eagle_quant_block_sparse_attention_msprof_op.sh`, which handles card selection, per-round collection, resume, and summarization.
Each collection runs one forward through `msprof op` invoking `profile_eagle_quant_block_sparse_attention_prod.py`.
Source the correct CANN environment first, or explicitly specify set_env.sh through ASCEND_ENV_SH.

```bash
# Real-NPU small cases only; the repository pytest default CPU mode excludes tests/ops
python -m pytest --test-mode=NPU tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py -s

# Preview accesses no NPU and produces no formal results; --help lists the complete default tuples and copyable filter parameters
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --dry-run --device-id 1 3
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --help

# After all large accuracy passes, each scenario repeats 1000 times with fixed input; the baseline is not counted
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 1 3 --mode all

# A single stage can be selected, or filtering can be done directly by actual parameters
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 3 --mode accuracy --softmax-lse-flag 1 --distribution normal
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --precision mxfp8 --softmax-lse-flag 1 --mode accuracy
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --device-id 3 --mode stress --stress-runs 1000

# Compare CANN with INT8 EQBSA and measure the LSE overhead of INT8 EQBSA
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --device-id 3 --impls cann_fp8_bsa,eqbsa
# Collect only the INT8 EQBSA on/off comparison
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --device-id 3 --impls eqbsa

# MXFP8 has 7 default scenarios, including the none LSE off/on paths
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --precision mxfp8

# Reproduce the performance comparison of the six MXFP8 prefix configurations, LSE uniformly off, 3 independent collections per scenario
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh \
  --precision mxfp8 --softmax-lse-flag 0 --test-count 3

# Additionally enable LSE for the four mixed distributions and check the accuracy of O and LSE
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh \
  --precision mxfp8 --prefix mixed --softmax-lse-flag 1 --mode accuracy
```

The small cases select a visible logical card through the shared device_support, defaulting to 0 and overridable through MINDIE_TEST_DEVICE_ID.
ASCEND_RT_VISIBLE_DEVICES mapping is supported, and the batch records the host and the corresponding board and chip identities.
A missing dependency or execution failure on a supported device must not become a skip.
Large accuracy supports multiple distinct physical card IDs, one process per card, assigned by complete scenario; the parent process does not initialize an NPU.
The accuracy, golden, and stress of the same scenario in this run use the same card.
When the two large-shape entries create a batch, they prefer the explicit `--device-id`, then the environment variable `DEVICE_ID`.
When neither is specified, they call `tests/tools/select_npu_device.py` to automatically select one card.
The Python worker runs set_device first and then imports MindIE-SD. The sh clears ASCEND_RT_VISIBLE_DEVICES;
the standalone large-accuracy and performance Python entries raise an error when they find the variable non-empty. Performance accepts only one card.

The NPU small-shape cases cover the constant-V scenarios of INT8 and MXFP8. With Q and K all zero and V all ones, under a dense mask with 256 and 257 valid keys respectively, the operator outputs are directly validated: O all ones and LSE equal to the natural logarithm of the number of valid keys.
The repository's `tests/scripts/run_suites.py --npu_only` collects only the single test file
and does not automatically start the standalone large accuracy, 1000-round stress, or msprof.
`test_eff_rows_cursor.cpp` and `test_packed_v_scale.cpp` in the directory are standalone C++ host tests
that check the valid-prefix segmentation and the transfer position of the packed V scale respectively. `eagle_quant_block_sparse_attention_fp4_golden.py`
is a standalone FP4 reference script for qmode2 that uses `mxfp4_fa_npu_input_align.py` to prepare the inputs and reference results.
These files are all outside the three formal INT8/MXFP8 entries on this page.

## Performance Basis

The default production shape collects 14 paths, using the same seed, raw BF16 Q/K/V, and the initial sparse mask.
The on and off paths of EQBSA use the same encoded inputs, with `EagleQuantBlockSparseAttention` as the target kernel.
The CANN baseline applies to B=1, BNSD, and BF16 output, reusing the existing rotation, FP8 quantization, and `BlockSparseAttention` path.
It takes the union of adjacent [128,128] sparse block columns in pairs, generating a [128,256] mask. The 241 columns of the default shape become
121 columns, so the number of KV tokens actually visible to CANN and EQBSA may differ.
Each round synchronizes after input preparation and collects one forward by target kernel name with `--launch-count=1 --kill=off`.

All scenarios report the kernel Task Duration. For `none` (prefix input omitted), once the planned samples of the corresponding scenarios are complete, the script computes two additional metrics.

- The cross-implementation speedup is the CANN minimum / the INT8 EQBSA LSE-off minimum.
- The LSE overhead of INT8 EQBSA is the difference between the LSE-on and LSE-off minima, plus that difference as a percentage of the LSE-off duration.

When testing the six MXFP8 prefixes individually, read the per-scenario minimum from the summary table. The duration reduction of a scenario relative to `none` is
`(T_none - T_scene) / T_none x 100%`, using the same batch and the same LSE setting.

On Ascend 950, each scenario defaults to **3 independent collections** (`--test-count 3`). The warm-up is tiered by the square root of the Q x KV length product:
less than 20000 is 20 times, [20000,30000) is 10 times, [30000,50000) is 2 times, and reaching 50000 is 1 time.
The current 2304 x 30757 corresponds to **20 times**. `--warm-up` can override it, including 0; `--test-count` can specify any positive number of rounds.
After all collections complete, the per-round Task Duration table is printed consecutively, followed by the per-scenario minimums.
The maximum and (max-min)/min x 100% are also saved; when strictly >10%, it suggests increasing the warm-up
and fully retesting in a new directory with the fixed card and input configuration and the selected `--test-count`. The minimum is only the best value observed under the current conditions
and does not mean the fluctuation is eliminated; no performance conclusion is drawn without measured data.

## Outputs, Interruption, and Resume

A new independent batch is created by default at `logs/eagle_quant_block_sparse_attention/accuracy_<*timestamp*>/` or
`perf_<*timestamp*>/` at the repository root, with a unique suffix appended on name conflicts; an explicit `--output-dir` refuses to overwrite an old directory.
The plan records the source/operator artifact digests, software versions, scenarios/seed/gates/target rounds;
the execution segments record the physical card, host, stable device identity, and scenario assignment.
Input parameters and bit-pattern digests, baselines, failed Tensors, and logs are all saved within the same batch.

Each small case / large accuracy scenario / stress round / performance round is fsynced and atomically committed immediately after validation;
an exclusive lock and the recorded collection process group prevent another executor from taking over active tasks.
Ctrl+C, SIGTERM, and handlable errors stop the subtasks, exit non-zero, and print/save a partial summary,
keeping the header even with zero results. SIGKILL cannot summarize on the spot and recovers from the committed records next time.
A unit terminated before commit can be redone; committed units (including FAIL) are not retested or overwritten.

```bash
python -m pytest --test-mode=NPU tests/ops/eagle_quant_block_sparse_attention/test_eagle_quant_block_sparse_attention.py --resume /absolute/old/accuracy_batch -s
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --resume /absolute/old/accuracy_batch
# Large accuracy/stress allows an explicit card change; the original inputs/baseline/history device records are kept
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_prod_accuracy.sh --resume /absolute/old/accuracy_batch --device-id 1 5
bash tests/ops/eagle_quant_block_sparse_attention/run_eagle_quant_block_sparse_attention_msprof_op.sh --resume /absolute/old/perf_batch
```

Unspecified parameters are restored from the old plan; conflicting parameters, corrupted records/artifacts, and source/software/operator changes are all refused for merging.
Performance restores the original physical card and device identity; the small cases verify the logical card and the corresponding host, board, and chip identities. Large accuracy keeps the previous segment's card list when no card is specified.
A completed batch only rebuilds the summary without repeating the DUT. To resume small cases, specify this operator's test file separately;
the shared NPU availability check of the whole-repository pytest still runs.

The large-accuracy log is accuracy.log; stress refreshes committed progress on the first round, every 10 rounds, the last round,
and any round ending >=30 seconds after the last report. Each long phase is announced in advance, and the timing is split into DUT+sync, validation, and host commit,
which are not treated as kernel performance. There is no intra-round timing heartbeat.
All valid outputs of the baseline are saved independently, and the resume verifies the baseline and the rebuilt input digest;
each round checks the output bit pattern and that the inputs are unchanged. A cross-process resume is cumulative stability, not a single-process continuous stress.

Each performance round/retry directory is attempts/`<*scenario_round_unique_suffix*>`/, keeping msprof.log,
OpBasicInfo*.csv, dump data, and digests; a round is committed only when it has a unique valid Task Duration and the target artifact validation passes.
All entries save final_summary.txt; performance additionally saves task_duration_summary.txt.
The existence of logs/directories or a zero subprocess return is not itself a successful collection.

## Acceptance Record

Commit `3b5da02`, recompiled on Ascend 950, completed the following verification through the three formal entries. [PR #1077 test report](https://gitcode.com/Ascend/MindIE-SD/pull/1077)

| Entry | Measured result |
| --- | --- |
| Small-shape accuracy and interface | 169 items passed. |
| Large-shape accuracy and stress | All default 9 scenarios passed accuracy, each completing 1000 rounds of fixed-input bit-for-bit checking. The four MXFP8 mixed distributions additionally enabled LSE, and all 4 accuracy scenarios passed. |
| Large-shape performance | The default 10 scenarios each warmed up 2 times and collected 1 time independently, all obtaining valid timings. The six-scenario MXFP4 performance comparison is listed separately in the PR, taking the minimum of 3 samples per scenario. |

### Historical INT8 Local Verification

The early INT8 version completed syntax, static rules, CPU data-generation/reference pre-checks, and scheduler-state verification on Windows.
The historical verification data below corresponds to the 68 small cases of the INT8 solution. 58 numerical scenarios passed the CPU data generation and reference output contract checks,
of which the input bit patterns and reference outputs of the original 52 matched those before this review. The registered FakeTensor covered 8 combinations in CPU dispatch verification.
The CPU staged reproduction of the tail-block fix exactly reproduced the O and LSE of the server failure coordinates; after masking the invalid logits,
the Q block matched the original golden bit for bit, and the DN32 mask boundaries of KV tile lengths 1 to 512 were enumerated and checked.
The actual epilogue source was also placed into a host-API logical model, checking 24576 calls covering 1 to 128 rows,
D=64/128, BNSD/TND, empty rows, and multi-round rescale, verifying write-back boundaries, gm/gl read-only, and on/off O consistency.
Five classes of faults were additionally injected—gm/gl stride, TND contiguous write-back, the legacy D=64 VF, and empty rows not writing O—and the model detected all of them.
The model does not simulate device FP16/BF16 rounding or asynchronous execution timing and is not a CANN compilation or NPU accuracy acceptance.
The local scheduler stand-in covered pytest interruption/resume/no-rerun-after-completion, performance 30->40 round continuation, zero-result interruption,
retaining 10 committed records after forced termination, and stress baseline restoration, card-change segmentation, corrupted artifacts, and FAIL refusing overwrite.
These interruption and resume results come from the local scheduler stand-in. The table above separately records the accuracy, stress, and performance entry acceptance of the real operator.

## MXFP8 In-Block Sparsity

The optional INT32 `block_eff_rows[B,Nq,L,2]` works with the block bitmap or the index table, with L covering at least the block counts of the Q/KV axes.
Block (x,y) keeps the top-left prefix: the Q length is taken from [b,h,x,0], the KV length from [b,h,y,1], clipped to the actual sequence and block boundaries.
A Q row with no valid KV outputs O=0 and negative infinity when LSE is on. P is still computed under the upstream mode-4 448x quantization convention.

Both large-shape entries support `--precision mxfp8`. Omitting the prefix filter covers the six configurations in the table below.
Passing `--prefix mixed` selects the four mixed distributions, which can be selected individually with `--eff-rows`.

| `--prefix` | `--eff-rows` | Valid Q block rows | Valid KV block columns |
| --- | --- | --- | --- |
| `none` | Omitted | Omits the prefix input entirely, using all actual Q rows in the block | All actual KV columns in the block |
| `full` | Omitted | Explicitly passes 128 | Explicitly passes 128 |
| `mixed` | `uniform1-128` | Draws integers uniformly from [1, 128] | Draws independently from the same closed interval |
| `mixed` | `uniform64-128` | Draws integers uniformly from [64, 128] | Draws independently from the same closed interval |
| `mixed` | `q128_kv96` | 128 | 96 |
| `mixed` | `q128_kv64-128` | 128 | Alternates by the original KV block number: even blocks take 64 and odd blocks take 128, numbered from 0 |

Random prefixes use a fixed seed for reproducibility. Explicitly passing `--prefix mixed --eff-rows preset` additionally tests prefix combinations containing zero and boundary values.
`normal` in the performance scenarios denotes the data-generation distribution of Q/K/V, while the prefix lengths are specified independently by the table above.

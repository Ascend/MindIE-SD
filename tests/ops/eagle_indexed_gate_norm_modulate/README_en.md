# eagle_indexed_gate_norm_modulate Tests

This directory directly calls the registered operator torch.ops.mindiesd.eagle_indexed_gate_norm_modulate, covering small-shape accuracy, large-shape accuracy and stability stress, and single-operator performance collection. Install a MindIE-SD that supports the operator and load the CANN environment before running.

Ascend 950PR_957b, Ascend 910B, and Ascend 910C (A3, `ascend910_93`) all support 1<=D<=7168. The 950 path partitions cores by row, processes adjacent rows in a double-buffered pipeline, and uses the RegBase VF to compute FP32 intermediate results. For unaligned D, the GM moves in and writes back only the D valid elements of each row.

910B and A3 share the single-buffer vector path. All five per-row inputs are moved in as whole rows, and larger sizes are computed in FP32 in segments of 3072, 2048, or 1024 elements of capacity; branch/scale and residual/shift each reuse one FP32 computation buffer. The weight is loaded per core and converted to FP32 once, and later rows reuse it read-only; updated and the normalization workspace stay resident for the whole row. indices are read from GM directly by Scalar through GlobalTensor::GetValue. The default reserves 8 KiB of API space and 256 B of system space, and no compile option disabling the reserved UB is added. The Host checks the capacity against the actual explicit cache; the whole-row computation scratch is 288 B and the segmented computation scratch is 1056 B. With D=7168, 185376 B is explicitly allocated, leaving 2784 B of the available 188160 B.

The computation segmentation first determines the number of segments, then distributes the complete 128-element blocks by quotient and remainder, with the unaligned tail merged into the last segment; segments differ by at most 128 valid elements. D<=3968 uses whole-row computation, D=3969 to 6144 uses the 3072 capacity, D=6145 to 6656 uses the 2048 capacity, and D=6657 to 7168 uses the 1024 capacity; D>7168 is rejected. 5376 is split into 2688+2688, 6656 into four segments of 1664, and 7168 into seven segments of 1024. The transfer length is independent of the computation segmentation, and each of the five inputs is transferred once per row; no path uses an explicit MTE2 barrier.

The sum of squares uses a two-level WholeReduceSum on the whole-row load path and a three-level reduction on the segmented path; the inverse RMS is computed in UB with Sqrt and Div, avoiding the approximation error of the base Rsqrt. It is then broadcast with Brcb, and normalization is completed with Mul; the numerical path does not read the Scalar reduction result. The segmented path reuses the original weight load space as the residual_out staging area, and the final modulated_out is narrowed in place in the FP32 workspace; the reuse of these spaces must be checked by the multi-row accuracy and stability tests. Index reading and loop control are still performed by Scalar.

## Inputs and Scenarios

residual and branch are [rows,D]; the independent gate, shift, and scale are [K,D]; weight is [D]; and indices is [rows]. The six floating-point inputs share FP16 or BF16, the output dtype is independently FP16 or BF16, and the two outputs are residual_out and modulated_out in order, both contiguous. indices supports int32 or int64, with elements in [0,K). eps defaults to 1e-6.

The default precision is `norm_in_fp32=False, norm_out_fp32=True`. The operator first computes the gated residual `u = residual + gate[indices] * branch` in FP32, rounds it to BF16, and converts it back to FP32, shared by the first output and RMSNorm. RMSNorm reduces, normalizes, and multiplies by `weight` in FP32, and the weighted result goes directly into the FP32 scale/shift modulation. Passing `norm_in_fp32=True` explicitly keeps the FP32 gated residual, and `norm_out_fp32=False` rounds the weighted result to BF16 before modulation. These two BF16 roundings also apply to FP16 inputs, and the storage type of the two outputs is determined by `output_dtype`.

| norm_in_fp32 | norm_out_fp32 | RMSNorm input | Weighted RMSNorm output used by modulation |
| --- | --- | --- | --- |
| False | True | BF16 rounded | FP32 (default, consistent with the rounding position of the vLLM-Omni device Triton) |
| False | False | BF16 rounded | BF16 rounded (simulating a standalone BF16 RMSNorm) |
| True | False | FP32 | BF16 rounded |
| True | True | FP32 | FP32 |

The device implementation of vLLM-Omni rounds the gated residual to BF16, and the weighted RMSNorm output goes directly into modulation. [Triton implementation](https://github.com/vllm-project/vllm-omni/blob/304a7cc01ec066c57ad2b1c39c1e5c6c0dc9559c/vllm_omni/diffusion/layers/indexed_modulation.py#L188-L206)

The parameter order of the registered operator and the Python interface is residual, gate, branch, shift, scale, indices, weight, bias, norm_type, eps, output_dtype. weight is declared optional with a default of None in the interface; only norm_type=0 (weighted RMSNorm) is currently supported, so omitting weight or passing None raises an error, as does any other norm_type. bias is reserved for a later normalization mode, defaults to None, and any Tensor passed currently raises an error. norm_type defaults to 0, and output_dtype defaults to the input dtype. Specifying optional parameters by name is recommended when calling:

```python
residual_out, modulated_out = torch.ops.mindiesd.eagle_indexed_gate_norm_modulate(
    residual, gate, branch, shift, scale, indices,
    weight=weight, bias=None, norm_type=0, eps=1e-6, output_dtype=torch.bfloat16,
)
```

The small-shape interface tests include valid calls that omit eps/norm_type/output_dtype or use the default or an explicit bias=None, plus rejection checks for a missing weight, an invalid norm_type, and a Tensor bias.

A model can pass the 2D AdaLN projection result directly to the packed interface. `indices` selects the table row. Each token reads D consecutive columns from each table, with D taken from residual. Segment numbers in the default six-segment layout start from 0.

```python
from mindiesd import indexed_gate_rms_norm_scale_shift_packed

# After attention in the same layer, gate, shift, and scale take segments 2, 3, and 4 of the current [K,6D].
y, h = indexed_gate_rms_norm_scale_shift_packed(residual, current, branch, weight, indices)

# Across layers, gate takes segment 5 of the previous layer, and shift and scale take segments 0 and 1 of the current layer.
y, h = indexed_gate_rms_norm_scale_shift_packed(residual, current, branch, weight, indices, previous_adaln=previous)

# Custom start columns in the order gate, shift, scale, in elements. The parent table may contain row-tail padding.
y, h = indexed_gate_rms_norm_scale_shift_packed(
    residual, current, branch, weight, indices, previous_adaln=previous,
    column_starts=(gate_start, shift_start, scale_start),
)
```

| Layer | Scenario | Reference and gate |
|---|---|---|
| Small shape | D=1, 63, 64, 65, 127, 128, 129, 255, 3968, 3969, 4095, 4096, 4097, 5376, 6144, 6145, 6655, 6656, 6657, 7167, 7168; rows=0, 1, 3, 81; four input/output dtype combinations; two index dtypes; non-contiguous inputs at D=255, 6656, 6655, 7167; D=7169 over-limit rejection; default output dtype, different eps, and invalid interface checks | CPU computes by FP32 numerical stage; per-output mixed tolerance, cosine, and norm ratio are all hard gates |
| Large-shape accuracy | (rows,K)=(13640,3) or (5672,12), D=2048, 5376, 6656, or 7168; BF16->BF16 and two cross-dtype conversions, contiguous ND, int64 indices | Same-device NPU small-operator composition; cosine and norm ratio are hard gates, and the mixed tolerance is a printed soft constraint |
| Large-shape stress | Same as large-shape accuracy, fixed input per group, 1000 repetitions by default beyond the first baseline | The two outputs are bit-for-bit identical, including signed zeros; the input is verified unchanged; a standalone stress pass does not prove golden accuracy |
| Performance | Eight large-shape groups, BF16->BF16 only, normal data only | msprof op collects the EagleIndexedGateNormModulate prefix, with Task Duration(us) as the metric |

The original 49 small-shape cases cover size boundaries, four input/output dtypes, two distributions, invalid indices, and the public interface. New regressions cover the residual precision switches and packed table addressing.

Large-shape accuracy and stress each use the 10 rows of the table below. uniform uses U[-5,5]; for normal, the six floating-point inputs each independently draw mean in [-5,5] and std in [0.1,2] before the whole tensor is generated, without clamping samples. seed=20261024, and the log records the actual parameters of each input plus shape, dtype, device, and stride. Large-shape indices use row%K, covering the first and last indices and repeated indices. Performance runs reproduce data with the same seed, input order, and parameters in every round.

Large shapes include (rows,K)=(13640,3) and (5672,12), with hidden_size 2048, 5376, 6656, and 7168, for 8 shape groups covering the four computation paths; unaligned tail segments are covered by the small shapes. Performance runs BF16->BF16 only, 8 normal scenarios in total. Accuracy and stress each select 10 rows: all 8 shape groups have a BF16->BF16 counterpart, plus two cross-dtype conversions; five normal and five uniform. FP16->FP16 and the complete combinations are covered by the small shapes.

| rows | K | hidden_size | Input->Output | Distribution |
|---|---|---|---|---|
| 13640 | 3 | 2048 | BF16->BF16 | normal |
| 13640 | 3 | 5376 | BF16->BF16 | uniform |
| 13640 | 3 | 6656 | BF16->BF16 | normal |
| 13640 | 3 | 7168 | BF16->BF16 | uniform |
| 5672 | 12 | 2048 | BF16->BF16 | uniform |
| 5672 | 12 | 5376 | BF16->BF16 | normal |
| 5672 | 12 | 6656 | BF16->BF16 | uniform |
| 5672 | 12 | 7168 | BF16->BF16 | normal |
| 5672 | 12 | 6656 | FP16->BF16 | uniform |
| 13640 | 3 | 7168 | BF16->FP16 | normal |

Both entries support filtering with `--rows 5672` or `--rows 13640`, with K fixed to 12 or 3 accordingly. The size and dtype parameters of accuracy only filter the table above and generate no extra combinations; an error is returned when nothing matches. The default all mode is 10 accuracy rows plus 10 stress rows, with 1000 repetitions per stress row by default.

The two outputs select the acceptance accuracy tier by the actual output format. For FP16, $atol=rtol=2^{-10}$; for BF16, $2^{-7}$; the match-rate requirement is 0.99, and the maximum absolute error is bounded by $\max(0.1,32\times\mathrm{ULP})$. ULP (Unit in the Last Place) uses the spacing of the golden value at the maximum-error position in the actual output format. cosine>=0.99, norm ratio in [0.9,1.1]; when both sides are all zero, the two metrics are recorded as 1. The metrics of both shape sizes are computed uniformly in CPU FP64; large shapes only move the completed DUT and NPU golden outputs to the CPU for statistics and do not compute the golden on the CPU. The log states the result and the soft/hard nature of each gate separately.

Stress additionally keeps a snapshot of all inputs and two independent output baselines on the NPU, and the log prints the snapshot byte count; each round's outputs are released after comparison and not accumulated.

## Run Accuracy and Stress

In the target environment with CANN loaded, build and install this wheel from the repository root. The compute unit is `ascend950` for 950, `ascend910b` for 910B, and `ascend910_93` for A3. Replace the file name in the pip command with the one generated this time.

```bash
unset MINDIESD_SKIP_OPS_BUILD SKIP_ALL_OPS_PLUGIN_BUILD
ASCEND_COMPUTE_UNIT=ascend950 python3 setup.py bdist_wheel
python3 -m pip install --force-reinstall --no-deps "dist/<*file name generated this time*>.whl"
```

The small shapes use the logical NPU device of the current process by default. When specified explicitly, use the logical index in the currently visible device list. `ASCEND_RT_VISIBLE_DEVICES` follows the job environment setting. The explicit card-selection examples below assume `ALLOCATED_LOGICAL_ID` is set to the logical index of the healthy card allocated this time.

```bash
test_dir=tests/ops/eagle_indexed_gate_norm_modulate
python3 -m pytest --test-mode=NPU -q "$test_dir/test_eagle_indexed_gate_norm_modulate_accuracy.py"
MINDIE_TEST_DEVICE_ID="${ALLOCATED_LOGICAL_ID:?}" python3 -m pytest --test-mode=NPU -q "$test_dir/test_eagle_indexed_gate_norm_modulate_accuracy.py"
```

Both large-shape launchers require `--device-id` or the environment variable `DEVICE_ID`. The accuracy entry completes all single-run accuracy first, then runs the 1000-repetition stress per group.

```bash
bash "$test_dir/run_eagle_indexed_gate_norm_modulate_prod_accuracy.sh" --device-id "${ALLOCATED_LOGICAL_ID:?}" --mode accuracy
bash "$test_dir/run_eagle_indexed_gate_norm_modulate_prod_accuracy.sh" --device-id "${ALLOCATED_LOGICAL_ID:?}" --mode accuracy --no-norm-out-fp32
bash "$test_dir/run_eagle_indexed_gate_norm_modulate_prod_accuracy.sh" --device-id "${ALLOCATED_LOGICAL_ID:?}" --mode stress --stress-runs 1000
```

After all selected items succeed, PASS is printed item by item at the end, with the stress rows including the actual repetition count; any failure exits non-zero. The default log is written to log/eagle_indexed_gate_norm_modulate/accuracy_<*timestamp*>/accuracy.log at the repository root and can be redirected with `--output-dir DIR`.

## Run Performance Collection

On the same allocated card, compare three calls with the same BF16 data: explicit slicing then materialization, passing a slice view directly, and passing the parent table directly. The script compares the two outputs of the three calls bit by bit, checks the device-composed golden, and reports the batch-average call time including slicing, materialization, and host submission, with a synchronization before and after each batch, in μs. `--norm-in-fp32` keeps the FP32 gated residual, and `--no-norm-out-fp32` rounds the weighted RMSNorm output to BF16 before modulation. If the vLLM-Omni device kernel above is installed locally, append `--triton-reference` to the commands below and use the default precision to count the per-output bit differences against Triton; the command returns non-zero when differences exist.

```bash
test_dir=tests/ops/eagle_indexed_gate_norm_modulate
set -o pipefail
for layout in same cross; do
    python3 "$test_dir/profile_eagle_indexed_gate_norm_modulate_prod.py" \
        --device-id "${ALLOCATED_LOGICAL_ID:?}" --rows 5672 --hidden-size 5376 \
        --layout "$layout" --compare-layouts --warmup 100 --iterations 20 --repeats 5 \
        | tee "gate_${layout}_end_to_end.log"
done
```

The msprof op command below counts only the Task Duration of the target kernel. Append `--layout same` or `--layout cross` to select the parent table. The precision defaults to the Python interface, and other combinations can be selected through `--norm-in-fp32` and `--no-norm-out-fp32`.

The single performance entry runs the eight BF16->BF16 fused scenarios by default, supports `--path all` or `--path fused`, and can be filtered by size parameters. The input and output dtype parameters of the performance script accept only bf16; the large-shape accuracy parameters filter the ten cases above, and the small shapes cover all dtype combinations. The kernel prefix can be overridden with `--kernel-name PREFIX`, subject to the actual build artifacts.

```bash
test_dir=tests/ops/eagle_indexed_gate_norm_modulate
TEST_COUNT=2 MSPROF_WARMUP=100 bash "$test_dir/run_eagle_indexed_gate_norm_modulate_msprof_op.sh" --device-id "${ALLOCATED_LOGICAL_ID:?}"
```

The example above warms up 100 times per scenario and collects 2 times independently, for 16 records. By default, each round runs `msprof op --warm-up=20` and collects 20 rounds independently; each Python process invokes the target operator only once, and the tool uses `--launch-count=1`. For command parameter semantics, see the [msOpProf official reference](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md#命令参考).

The default outputs are at log/eagle_indexed_gate_norm_modulate/perf_<*timestamp*>/ at the repository root, with run_NN/msprof.log and the tool analysis files saved per scenario; for in-depth analysis, use the metric CSVs exported by the tool in each round. The collection log must contain exactly one valid, positive Task Duration(us); a missing value, multiple values, or a collection failure exits immediately. On success, all per-round details and the per-scenario minimum are displayed consecutively, and the same content is saved to task_duration_summary.txt and final_summary.txt, with the details including the absolute DataDir.

The final value is the minimum duration across rounds for each scenario. The summary keeps the maximum and the fluctuation ratio (max-min)/min; when it strictly exceeds 10%, retest in a new directory with the same card, warm-up, and input configuration, and keep the raw samples.

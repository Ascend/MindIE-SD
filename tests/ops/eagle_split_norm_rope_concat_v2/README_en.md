# EagleSplitNormRopeConcat V2 Invocation and Testing

The [public interface `mindiesd.fused_ops.eagle_split_norm_rope_concat_v2`](../../../mindiesd/fused_ops.py) splits QKV into three paths, applies RMSNorm over the full head dimension of Q and K, and then applies RoPE to the specified channels. V is only moved according to the layout and row order.
V2 supports Ascend 950 only.

## Choose the Invocation Mode by Operation

| Desired operation | QKV shape | Key parameters | Return values |
| --- | --- | --- | --- |
| [Split by heads](#split-by-heads) | `[S,N,D]` or `[B,S,N,D]` | `split_sizes=[Hq,Hk,Hv]`, the three summing to N | `q, k, v` |
| [Interleaved split and grouped rotation](#interleaved-split-and-grouped-rotation) | `[S,H,3,D]` or `[B,H,S,3,D]` | `split_sizes=None`, with `rotary_dim` specifying each segment width | `q, k, v` |
| [Pre-rotation K cache](#pre-rotation-k-cache) | `[S,H,3,128]` | Explicitly pass `k_cache_mode=0/1/2` on top of the interleaved split | `q, k, v, k_cache` |
| [Reorder by index](#reorder-by-index) | `[S,72,128]` | `token_indices` selects source rows, `weight_indices` selects the weight group | `q, k, v` |

The inputs in the examples are contiguous tensors on the same NPU. B is the batch size, S the sequence length, H the head count, and D the per-head dimension.
Import the function first, then choose an example as needed. For the full parameters, see [Interface](#interface); for the input/output shapes of each path, see [Input/Output Layouts](#inputoutput-layouts).

```python
from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2
```

### Split by Heads

When the input stores all Q heads, K heads, and V heads consecutively along the head axis, pass the head counts of each.
The following splits the SND `[S,12,128]` into 8, 2, and 2 heads. The weights are each `[128]`, the phase tables are each `[S,64]`, all inputs are BF16, and the full 128 dimensions are rotated by default.

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[8, 2, 2], norm_type=3, rope_mode=1, output_bnsd=True,
)
# q: BNSD [1, 8, S, 128]    k, v: BNSD [1, 2, S, 128]
```

Passing `output_bnsd=False` on the same input gives Q as SND `[S,8,128]` and K and V each as SND `[S,2,128]`. To do only unweighted RMSNorm, pass `q_weight=None`, `k_weight=None`, and `norm_type=2`.

### Interleaved Split and Grouped Rotation

When Q, K, and V are stored consecutively within each head, explicitly pass `split_sizes=None`.
The example below uses BF16 input SH3D `[S,H,3,128]`, two BF16 weights `[128]`, and two FP32 phase tables each `[S,64]`.

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=None, norm_type=3, rope_mode=1,
    epsilon=1e-6, output_bnsd=False,
    rotary_dim=[32, 48, 48], rope_fused=False, norm_bf16_gain=True,
)
# q, k, v: SND [S, H, 128]
```

- With **grouped rotation**, each segment pairs its first and second halves independently. The three segments of the example use 16, 24, and 24 columns of phases in order. Head-concatenated inputs can also use `rotary_dim`.
- To **rotate only the first 32 dimensions**, use `rotary_dim=[32]` with two half-width tables `[S,16]`. Normalization still covers 128 dimensions, and the last 96 dimensions keep the weighted result.
- **Weighted-multiply precision** is controlled by `norm_bf16_gain`. When `True`, one BF16 rounding is applied before and after the weighted multiply, taking precedence over `norm_out_fp32`.
- **Rotation precision** is controlled independently by `rope_fused`: step-by-step by default, `True` uses FP32 FMA.

### Pre-Rotation K Cache

When K needs to be retained additionally, keep the BF16 interleaved input, weights, and FP32 half-width tables of the example above. The example below uses FMA rotation and additionally returns K after the weighted multiply and before rotation.

```python
q, k, v, k_cache = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=None, norm_type=3, rope_mode=1,
    epsilon=1e-6, output_bnsd=False,
    rotary_dim=[32, 48, 48], rope_fused=True, norm_bf16_gain=True,
    k_cache_mode=2,
)
# q, k, v, k_cache: SND [S, H, 128]
```

| `k_cache_mode` | Public interface returns | Content of the fourth item |
| --- | --- | --- |
| Omitted or `None` | Three items | No fourth item |
| `0` | Four items | `None`, no cache allocated |
| `1` | Four items | The raw K after splitting and before normalization |
| `2` | Four items | K after the weighted multiply, the second BF16 rounding, and before rotation |

All three integer modes require BF16 `[S,H,3,128]` input, `split_sizes=None`, `norm_type=3`, `norm_bf16_gain=True`, `rope_mode=1`, and `output_bnsd=False`.
Only `rotary_dim=[32,48,48]` or `[32]` is supported, with phase table widths of 64 or 16 respectively. `rope_fused` can be toggled independently.
The actual output tensors are all contiguous BF16 `[S,H,128]`. When S is 0, empty tensors are returned directly and the device computation is skipped.

### Reorder by Index

Ascend 950 only; the sequence length satisfies `1 <= S <= 233016`. After `token_indices` is passed, output row `t` reads `qkv[token_indices[t]]`,
using row `t` of cos, sin, and the weight group. V is only reordered by the same rows.
For example, with index values `[2,0,1]`, row 0 of the output comes from row 2 of the input, using row 0 of the phase tables.

**With all rows sharing weights**, the input is BF16 SND `[S,72,128]`, the Q/K weights are each FP32 `[128]`, and cos and sin are each contiguous FP32 `[S,48]`.
The first 96 dimensions of Q and K rotate as 48 channel pairs, and the last 32 dimensions keep the normalized weighted result.

```python
q, k, v = eagle_split_norm_rope_concat_v2(
    qkv, q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[24, 24, 24], norm_type=3, rope_mode=1,
    rotary_dim=[96], epsilon=1e-6, output_bnsd=False, norm_out_fp32=True,
    token_indices=token_indices,
)
# q, k, v: SND [S, 24, 128], all BF16
```

**When selecting three weight groups by row**, the Q/K weights are each FP32 `[3,128]`, and `weight_indices[t]` takes 0, 1, or 2.
The operator multiplies the passed weights directly. If the input consists of delta weights `[384]`, an FP32 phase table `[S,96]` concatenated as `[sin, cos]`, and flattened BF16 QKV `[S,9216]`, prepare it as in the example below.

```python
# Only delta weights need the +1; convert once when loading the weights
q_weight = (q_delta.float() + 1).view(3, 128)
k_weight = (k_delta.float() + 1).view(3, 128)

# Split once when the phase table is updated; the call order is cos, sin
rope_sin, rope_cos = (part.contiguous() for part in rope.split(48, dim=-1))

q, k, v = eagle_split_norm_rope_concat_v2(
    qkv_flat.view(-1, 72, 128), q_weight, k_weight, rope_cos, rope_sin,
    split_sizes=[24, 24, 24], norm_type=3, rope_mode=1,
    rotary_dim=[96], epsilon=1e-6, output_bnsd=False, norm_out_fp32=True,
    token_indices=token_indices, weight_indices=weight_indices,
)
# q, k, v: SND [S, 24, 128]
```

- The index tensors are contiguous INT32 or INT64 `[S]`, and the widths can be mixed. `token_indices` must be a permutation of `0` to `S-1`. With shared weights, `weight_indices` can be omitted; with three weight groups, it must be provided.
- The default `validate_indices=True` validates the permutation and group numbers on the CPU. Set it to `False` only when upstream has already validated, to skip the index read-back on each call.
- Index reordering supports only single-segment Half rotation, and `rotary_dim=[96]` must be passed. `[48,48]` changes the pairing and cannot be used for index reordering.
- Keep `rope_fused=False` and `norm_bf16_gain=False`, and omit `k_cache_mode`. Explicitly passing `k_cache_mode=0` also raises an error.

## Interface

| Parameter | Constraints and defaults |
| --- | --- |
| `qkv` | FP16 or BF16, contiguous ND, with the input shape in the layout table below. Each component head count is 1 to 128 |
| `q_weight`, `k_weight` | In a normal call, the same type as QKV by default, shaped `[D]`. Required when `norm_type=3`, can be `None` when `2`. For head-split BF16 QKV with D=128, FP32 phase tables, `norm_type=3`, `norm_out_fp32=True`, and `norm_bf16_gain=False`, two FP32 `[128]` tensors can also be passed. Index reordering uses two same-shaped FP32 `[128]` or `[3,128]` |
| `rope_cos`, `rope_sin` | Same shape and type. `[S,W]`, `[Bc,S,W]`, or `[Bc,S,1,W]` are supported, with Bc as 1 or B and W as R or R/2. The same type as QKV; BF16 QKV can also use FP32 tables |
| `split_sizes` | Required. `[Hq,Hk,Hv]` specifies the head-concatenated layout, and `None` specifies the interleaved layout |
| `norm_type` | Required. 2 is RMSNorm and 3 is weighted RMSNorm, both normalizing over the full D |
| `rope_mode` | Required. 0 pairs adjacent channels within a group, 1 pairs the first and second halves within a group |
| `rotary_dim` | A list of 1 to 64 positive even numbers, specifying each segment width in order. The rotation prefix length R is the sum of the segment widths. With D=128, R takes 32, 64, 96, 128, and the default `None` is equivalent to `[128]`. With D=64, a list summing to 48 must be passed explicitly; only mode 0 supports multiple segments |
| `epsilon` | A finite positive number after conversion to FP32, default `1e-5` |
| `output_bnsd` | `True` by default, outputting BNSD. When set to `False`, the output is BSND if the input has a batch dimension, otherwise SND |
| `norm_out_fp32` | `False` by default, first rounding the RMSNorm result to the input type. When set to `True`, FP32 is preserved into RoPE |
| `rope_fused` | `False` by default, FP32 step-by-step multiply-add. Set to `True` to enable FP32 FMA |
| `norm_bf16_gain` | `False` by default. When enabled, one BF16 rounding is applied before and after the weighted multiply, taking precedence over `norm_out_fp32`. With D=128, the square root is computed in FP32 first, followed by a high-precision division for the reciprocal |
| `k_cache_mode` | `None` by default, returning `(q, k, v)`. When 0, 1, or 2 is passed explicitly, it returns `(q, k, v, k_cache)`; see [Pre-Rotation K Cache](#pre-rotation-k-cache) |
| `token_indices` | `None` by default. When passed, enables [Reorder by Index](#reorder-by-index), specifying one input row number for each output position |
| `weight_indices` | `None` by default. Used with `token_indices`; with three weight groups, specifies the weight group for each output position |
| `validate_indices` | `True` by default. Controls index value validation, without affecting shape, type, and device validation |

When migrating from V1, change the scalar width to a single-element list, for example `rotary_dim=96` to `rotary_dim=[96]`. Pass each segment width directly for multi-segment rotation; no separate total width is needed.
The parameters from `norm_out_fp32` onward are keyword-only. All input tensors must be contiguous and on the same NPU, and the output tensors are contiguous and of the same type as QKV.
When calling `torch.ops.mindiesd.eagle_split_norm_rope_concat_v2` directly, the underlying operator always returns four items, with the fourth being `None` when caching is not enabled.
The underlying `norm_query_weight`, `norm_key_weight`, `head_counts`, `rope_type`, and `eps` correspond to the public interface's
`q_weight`, `k_weight`, `split_sizes`, `rope_mode`, and `epsilon`. Code that directly unpacks the underlying call must accept the fourth item, or switch to the public interface above.

## Input/Output Layouts

With `output_bnsd=True`, Q, K, and V uniformly output BNSD, and inputs without a batch dimension get a batch dimension of size 1 added.
With `output_bnsd=False`, whether the batch dimension is kept is determined by the input layout. Even with B=1, BSND and BHS3D inputs still output four-dimensional BSND.

In the table, `N=Hq+Hk+Hv`. For the Q, K, and V paths, `Hx` takes `Hq`, `Hk`, and `Hv` respectively. All three interleaved input paths have the head count H.

| `qkv` input layout and shape | `split_sizes` | Per-path output with `output_bnsd=False` | Per-path output with `output_bnsd=True` |
| --- | --- | --- | --- |
| SND `[S,N,D]` | `[Hq,Hk,Hv]` | SND `[S,Hx,D]` | BNSD `[1,Hx,S,D]` |
| BSND `[B,S,N,D]` | `[Hq,Hk,Hv]` | BSND `[B,S,Hx,D]` | BNSD `[B,Hx,S,D]` |
| SH3D `[S,H,3,D]` | `None` | SND `[S,H,D]` | BNSD `[1,H,S,D]` |
| BHS3D `[B,H,S,3,D]` | `None` | BSND `[B,S,H,D]` | BNSD `[B,H,S,D]` |

Calls with reorder-by-index or an explicit `k_cache_mode=0/1/2` all require `output_bnsd=False`. With reorder by index, the SND `[S,72,128]` is split into three SND `[S,24,128]`.
When generating the K cache from SH3D `[S,H,3,128]`, Q, K, V, and the actually returned `k_cache` are all SND `[S,H,128]`.

All input tensors must be contiguous. Pass `split_sizes=None` explicitly for interleaved input; an empty list is invalid.
The interleaved dimension is arranged as Q, K, V. A four-dimensional input given a head-count list is always BSND, even when N is 3.
The cores continue to share contiguous tokens, with SH3D moved in strided and BHS3D moved in along the sequence direction of the same head.
Q/K are arranged in UB by token and head, and V is moved in directly in output order.

## Test Entry

Run from the repository root. On Ascend 950, use matching CANN, PyTorch, torch_npu, plugin, and operator packages. Index reordering adds an optional ACLNN input.
Set `ASCEND_COMPUTE_UNIT=ascend950`; when building the accuracy suite, also enable `ASCEND_OP_NAME='eagle_split_norm_rope_concat;eagle_split_norm_rope_concat_v2'`, used to verify the head-split result bit by bit.

```bash
op=eagle_split_norm_rope_concat_v2
dir=tests/ops/$op
accuracy="$dir/run_${op}_prod_accuracy.sh"
perf="$dir/run_${op}_msprof_op.sh"
profile="$dir/profile_${op}_prod.py"

# CPU plan and inference checks
c++ -std=c++17 -I"csrc/ops/$op/op_host" "$dir/host_ut/test_fp32_gamma_plan.cpp" -o /tmp/test_fp32_gamma_plan
/tmp/test_fp32_gamma_plan
python -m pytest -q tests/UT/test_eagle_split_v2_pro.py
python -m pytest -q tests/UT/layers/test_custom_ops_cpu.py -k indexed_v2_meta

# Small-scale accuracy, boundaries, real registered interface, and graph capture
python -m pytest --test-mode=NPU -q "$dir"
python -m pytest --test-mode=NPU -q "$dir/test_$op.py" -k indexed
python tests/scripts/run_suites.py --npu_only "$dir"

# Preview parses the plan only
bash "$accuracy" --help
bash "$accuracy" --dry-run
bash "$perf" --dry-run
```

`python tests/scripts/run_suites.py --all` runs the CPU and NPU pytest sets separately. Large-scale accuracy, stress, and performance must be started explicitly.
Small-scale tests use the repository's device allocation, and `MINDIE_TEST_DEVICE_ID` can select a visible index. Other chips skip V2, and scripts beyond small-scale require Ascend 950.

## Production Inputs and Filtering

The [scenario definitions](cases.py) have 6 QKV shapes and 10 configurations in total. Large-scale accuracy and stress reuse these 10 configurations, and performance uses the same shape, layout, type, and attributes for each one.
The input `qkv` and the actual output tensors are all contiguous BF16, D=128, `norm_type=3`, `rope_mode=1`.
The Q, K, and V head counts of these 10 configurations are equal, and the output shapes in the table apply to each path. The shapes and types of the weights and phase tables also apply to the two inputs in the column respectively.

| `qkv` input layout and shape | `output_bnsd` | Per-path output layout and shape for Q, K, V | `k_cache_mode` | `k_cache` layout and shape | `q_weight` / `k_weight` | `rope_cos` / `rope_sin` | `rotary_dim` | `norm_out_fp32` | `rope_fused` | `norm_bf16_gain` | Accuracy distribution |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | No fourth item | [128] BF16 | [1,5672,1,128] BF16 | [128] | False | False | False | Normal |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | No fourth item | [128] BF16 | [1,5672,1,96] BF16 | [96] | True | False | False | Uniform |
| BSND [1,5672,168,128] | True | BNSD [1,56,5672,128] | None | No fourth item | [128] BF16 | [1,5672,1,96] BF16 | [48,48] | True | False | False | Normal |
| BHS3D [1,32,16512,3,128] | True | BNSD [1,32,16512,128] | None | No fourth item | [128] BF16 | [16512,64] FP32 | [32,48,48] | True | False | False | Uniform |
| SH3D [3096,8,3,128] | False | SND [3096,8,128] | 0 | None | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | False | True | Normal |
| SH3D [3096,8,3,128] | False | SND [3096,8,128] | 2 | SND [3096,8,128] | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | True | True | Uniform |
| SH3D [25,8,3,128] | False | SND [25,8,128] | 1 | SND [25,8,128] | [128] BF16 | [25,16] FP32 | [32] | False | False | True | Normal |
| SH3D [3096,32,3,128] | False | SND [3096,32,128] | 0 | None | [128] BF16 | [3096,64] FP32 | [32,48,48] | False | True | True | Uniform |
| SND [28908,72,128] | False | SND [28908,24,128] | None | No fourth item | [128] FP32 | [28908,48] FP32 | [96] | True | False | False | Uniform |
| SND [28908,72,128] | False | SND [28908,24,128] | None | No fourth item | [3,128] FP32 | [28908,48] FP32 | [96] | True | False | False | Normal |

With `k_cache_mode=None`, only Q, K, and V are returned. Passing `0` makes the fourth item `None`; passing `1` or `2` returns the raw K or the normalized, pre-rotation K respectively, with the same layout and shape as K.

- `--suite v2` selects the first four rows. The BSND Q/K/V each have 56 heads, with `epsilon=1e-5`. BHS3D splits interleaved by 32 heads.
- `--suite pro` selects the four SH3D rows. Only these four rows enable `norm_bf16_gain`, covering no-cache, raw K, and normalized K. The 32 heads reuse length 3096 as the representative value.
  All except BSND use `epsilon=1e-6`.
- `--suite indexed` selects the last two rows. They use `rotary_dim=[96]`. Q/K/V each have 24 heads, with FP32 [128] or [3,128] weights. Three marker classes are built with 28644, 250, and 14 and shuffled,
  the INT64 source row numbers are generated as the inverse permutation of a stable sort, and the INT32 group numbers are read by output position. The fixed generated valid indices use `validate_indices=False`, and strict validation is covered by pytest.

Omitting a filter executes all matches, and multiple filters take the intersection. A combination with no matches raises an error before card selection. Single-configuration information can also be copied line by line from `--help`.
The following two commands select the same set of index-reordered inputs.

```bash
bash "$accuracy" --qkv-shape 28908 72 128 --weight-groups 3 --dry-run
bash "$perf" --suite indexed --weight-groups 3 --dry-run
bash "$perf" --qkv-shape 3096 8 3 128 --k-cache-mode 2 --dry-run
```

## Accuracy and Fixed-Input Stress

- On 950, 276 items are collected by directory, including 262 in the [main file](test_eagle_split_norm_rope_concat_v2.py) and 14 in [plain-path FP32 gamma](test_plain_fp32_gamma.py). The main file contains 10 Indexed items; among the random accuracy cases, 58 are basic-path, 24 FMA, and 6 Indexed, with normal and uniform split evenly within each type.
  Another 4 items use 5 heads to cover both multi-head and tail-head RMSNorm rounding boundaries at once, verifying single-segment, grouped, and both multiply-add modes separately.
  Cross-coverage includes FP16/BF16, full-width and half-width tables, both rotation modes, unequal segment widths, valid tail blocks, independent head counts, empty sequences, index bit widths, and cache switching.
  The interface negative cases cover the native operator, FakeTensor, and Meta. The CPU has two additional Indexed inference tests. Independent parameter combinations are expanded by branch and backend, and equivalent expressions and repeated calls are checked within the same item.
- Small-scale computation is done by the [CPU reference](accuracy_common.py) through normalization, weighted-multiply rounding, segmented rotation, and output layout. FMA first rounds the signed sine products and then does the fused multiply-add.
  The [Indexed reference](indexed_common.py) independently selects source rows and weights, then computes the full-head RMSNorm and the first-96-dimension rotation, additionally checked against grouped NPU RMSNorm and RoPE.
- Large scale is checked against NPU small-operator composition on the same card. The hard requirements for Q, K, and the normalized K are cosine >= 0.99 and a norm ratio in [0.9,1.1].
  The error statistics use FP64 in blocks. By the actual output format, the atol and rtol of FP16 and BF16 are 2⁻¹⁰ and 2⁻⁷ respectively.
  The proportion satisfying `abs(a-g) <= atol + rtol * abs(g)` is at least 99%, and the maximum error does not exceed `max(0.1, 32 x ULP)`, with ULP taking the spacing of the reference value at the maximum-error point.
  These two mixed tolerances are hard gates at small scale, while at large scale the measured values and whether they meet the target are reported. V, the raw K, and the fixed-input rerun check bit patterns, including signed zeros.
- Large scale uses seed 20261017. Each ordinary floating-point input is sampled independently on the CPU: the uniform distribution is U[-5,5], and the normal distribution draws mean U[-5,5] and standard deviation U[0.1,2] per input, without clamping.
  Indexed first generates two delta weights, and the V2 inputs are FP32 `1 + delta`. The log records the parameters and the actual shape, type, and stride of the device tensors.

```bash
# By default, run all accuracy first, then verify stability with 1000 calls per group beyond the independent baseline
bash "$accuracy" --device-id 1 2
bash "$accuracy" --device-id 1 --suite indexed --mode accuracy
bash "$accuracy" --device-id 1 --mode stress --weight-groups 3 --stress-runs 10
```

`--mode` supports `all`, `accuracy`, and `stress`. Multiple cards are assigned by scenario, with one worker process per card. Stress reuses the fixed inputs, indices, and baseline, synchronizing, validating the inputs and all outputs, and saving results each round.
Progress is output on the first round, every 10 rounds, the last round, or any round ending 30 seconds after the last report. The cumulative times of DUT+sync, validation, and persistence are host wall-clock times. A standalone stress run checks stability only.

## Complete-Call Performance Comparison

Run the following commands from the repository root, specifying an idle Ascend 950 device and a new JSON file path.

```bash
unset ASCEND_RT_VISIBLE_DEVICES
python -m tests.ops.eagle_split_norm_rope_concat_v2.compare_performance \
    --device-id 2 --warmup 20 --rounds 6 --iterations 30 --output comparison.json
```

Using the same BF16 input already on the card, the QKV is BSND `[1,5672,168,128]`, and each path outputs contiguous BNSD `[1,56,5672,128]`.
Single-segment Half `[128]`, `[96]`, and grouped Interleave `[48,48]` are compared bit by bit against V1 by total width.
Grouped Half `[48,48]` is checked against the [per-segment reference](accuracy_common.py), with Q/K checked by the production accuracy standard and V checked bit by bit.
The per-segment reference includes QKV splitting, full 128-dimension RMSNorm with the weighted multiply, independent rotation of each segment, tail preservation, concatenation, and output layout conversion.

After each path warms up, they alternate in order, and complete calls are measured one by one with NPU Events on the same stream, excluding data generation, host transfer, and accuracy validation.
The JSON saves the time of each call in each round (microseconds), the median of the per-round medians, and the newly allocated peak bytes measured independently (including outputs).
The shortest single-kernel time from `msprof op` below is for analyzing the target kernel only and must not be compared directly with the complete-call time.

## Performance Collection

Run the following commands from the repository root, replacing the device ID with an actually idle one. The script clears `ASCEND_RT_VISIBLE_DEVICES` first; unset the variable before running Python directly too.
When no device is specified, performance reads `DEVICE_ID` first; otherwise it automatically selects one physical card with the [shared card-selection script](../../tools/select_npu_device.py).

```bash
unset ASCEND_RT_VISIBLE_DEVICES
bash "$perf" --device-id 2
bash "$perf" --device-id 2 --suite indexed --weight-groups 1
```

Each batch fixes one Ascend 950 physical card and measures the 10 configurations in the table by default. Each configuration is collected 3 rounds independently, each warmed up 20 times by `msprof op`,
using `--launch-count=1 --kill=off`. The command-line `--warmup` and `--runs` take precedence over `MSPROF_WARMUP` and `TEST_COUNT`.

`final_summary.csv` has one row per configuration, listing the input layout and shape of `qkv`, the weights and phase tables, the rotation and normalization parameters, the indices, and `output_bnsd`.
`output_layout` applies to Q, K, and V, with each one's shape recorded in its own column. The layout and shape of `k_cache` are filled in only when a cache tensor is returned.
The single duration column `Task Duration(us)` is the shortest kernel time measured on the same card for that configuration, excluding data generation, copies, and Python dispatch.
Configurations with the same shape but different segmentation, weight group counts, or cache modes are counted separately. Blank optional parameters mean they are omitted in the call.

Per-round details and the selected rounds are kept in text and JSON records. If `(maximum − minimum)/minimum` exceeds 10%, check the frequency and, after increasing the warm-up, retest in a separate batch.

### Manual Profile

```bash
python3 "$profile" --suite indexed --weight-groups 3 --dry-run
python3 "$profile" --suite v2 --qkv-shape 1 5672 168 128 --heads 56 56 56 \
    --rotary-dim 48,48 --cache-shape 1 5672 1 96 --norm-out-fp32 1 --dry-run
```

The [single-shot entry](profile_eagle_split_norm_rope_concat_v2_prod.py) can be handed directly to the collection tool; real runs must pass `--device-id`. Ordinary custom inputs default to BF16, Half, full-width tables, and BNSD output,
`norm_out_fp32=0`. `--rotary-dim` uses comma-separated segment widths, or a single width directly for one segment. Head concatenation must pass `--heads`; interleaved inputs omit it. Indexed selects by preset, with `--weight-groups` distinguishing the two weight types.
Each process copies the prepared inputs from the CPU, synchronizes, invokes the target operator only once, then synchronizes and checks the output metadata.

## Interruption and Recovery

By default, a new `small_YYYYMMDD_HHMMSS`, `accuracy_YYYYMMDD_HHMMSS`, or `perf_YYYYMMDD_HHMMSS` is created under `logs/eagle_split_norm_rope_concat_v2/` at the repository root.
The standalone entry can specify a new directory with `--output`. The batch keeps `plan.json`, per-stage device assignments, per-unit atomic records, logs, and `final_summary.txt`.
Large-scale accuracy and stress additionally save `accuracy.log`, per-card logs, input digests, baselines, and `final_summary.csv`.
Performance additionally saves per-round paths, `task_duration_summary.txt`, `final_summary.csv`, and `final_summary.json`.

```bash
python -m pytest --test-mode=NPU -q "$dir" --resume /path/to/small_batch
bash "$accuracy" --resume /path/to/accuracy_batch --device-id 1 2
bash "$perf" --resume /path/to/perf_batch
```

On interruption, completed results are marked in a PARTIAL report. An explicit resume reads the original plan, re-verifies the test code, operator, environment, inputs, and baseline, skips committed units, and merges the historical reports.
Existing hard failures, corrupted files, or parameter conflicts refuse mixing. On forced termination, the last successfully committed results prevail. Completed batches only rebuild the summary.
Small-scale and performance keep the original device. Large-scale accuracy and stress allow explicitly changing the card count and IDs, and cross-process cumulative rounds are recorded per segment.

## Ascend 950 Targeted Verification

`test_950_kernel_signatures` verifies the three compilation signatures of FP16 input with FP32 phase tables and BF16 input with BF16 or FP32 phase tables, and checks whether the implementation needed for index reordering is packaged. This check requires the 950 compilation metadata in the current package.

- The host allocates UB by the phase-table element byte count and the longest interval a single core processes in one batch.
  A single buffer is used when the interval fits in one window; otherwise two slots alternate with prefetch. The QKV core partitioning, computation, and output pipeline reuse the existing implementation.
  With 56 cores, each core processes 55 or 56 tokens of the SH3D input `[3096,8,3,128]`.
  With R=128, the FP32 half-width table uses a single buffer, and the full-width table a double buffer. Strict mode also verifies `cacheSlots` and `phaseBytes`.
- 950 checks independent chunking, multiple V moves within one K pass, and the two phase cache slots with B=1, S=2049, Q/K/V=82/3/123, grouping [16,56,56].
  With a UB query capacity of 248 or 256 KiB, Tq/Tk/Tv are expected to be 2/43/1. The per-slot capacity of the full-width and half-width tables is 2 and 4 tokens at 248 KiB
  and 10 and 20 tokens at 256 KiB. With 56 cores, each core processes 36 or 37 tokens, all crossing the first window.
  The full-width and half-width numerical regressions with B=1, S=1025, Q/K/V=85/3/124 are kept, where the Q and V chunk sizes can be the same at 248 KiB.
  A BF16 boundary input is also compared against `torch_npu.npu_rms_norm` and the fixed value 0.8203125.

Numerical checks run by default, and `Host=UNVERIFIED` in the summary means the actual chunking was not verified.
To verify the chunking, run the following command in a new process. Strict mode validates the queues, chunking, and blockDim in the host log,
and fails when the log is missing or the target branch is not hit. A resumed batch keeps the original mode.

```bash
EAGLE_CHECK_HOST_ROUTE=1 ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
  python -m pytest --test-mode=NPU -q "$dir/test_$op.py" -k 'test_950_grouped_cache or test_fp32_phase_cache_slots'
```

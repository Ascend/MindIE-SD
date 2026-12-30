# EagleSplitNormRopeConcat

`eagle_split_norm_rope_concat` targets Ascend 910B, 910C (Atlas A3), and Ascend 950, fusing packed QKV splitting, Q/K RMSNorm, full-dimension or partial-dimension RoPE, and the output layout transformation into one operator. Q, K, and V are already projected, and the input is arranged along the head axis as all Q heads, all K heads, then all V heads.

## Interface

```python
query, key, value = torch.ops.mindiesd.eagle_split_norm_rope_concat(
    qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, [8, 2, 2],
    norm_type=3, rope_type=1,
)
```

The example splits the 12 heads of qkv into 8 Q heads, 2 K heads, and 2 V heads, applies weighted RMSNorm and HALF RoPE over the full head_dim, with the last dimension of cos/sin being head_dim or head_dim/2, and outputs BNSD by default. Partial-dimension RoPE must pass `rotary_dim` explicitly; pass `output_bnsd=False` to keep the SND/BSND layout of the input. The function of the same name can also be imported from `mindiesd.layers._custom_ops`. The interface is for inference and provides no backward implementation.

| Parameter | Constraint |
| --- | --- |
| qkv | Contiguous ND, FP16 or BF16, [S,Nq+Nk+Nv,D] or [B,S,Nq+Nk+Nv,D] |
| `norm_query_weight`, `norm_key_weight` | Both required when `norm_type=3`, contiguous `[D]`, same dtype and NPU as qkv; not used in computation when `norm_type=2`, can be `None`, and if Tensors are provided they must still satisfy the constraints above |
| `rope_cos`, `rope_sin` | Same shape, contiguous, same dtype and NPU as qkv; the shape is `[S,W]`, `[Bc,S,W]`, or `[Bc,S,1,W]`; Bc is 1 or B, W is R or R/2, and R is the number of dimensions actually participating in RoPE |
| head_counts | int[] parameter of length 3 with the value [Nq,Nk,Nv]; the Q/K/V head counts in order, all positive and summing to the input head axis. 910B/910C requires Nk=Nv and Nq to be an integer multiple of Nk; the three paths of 950 are independent, each capped at 128, and the total may exceed 128 |
| `norm_type` | Required, no default; currently only 2: RMSNorm and 3: weighted RMSNorm are supported, and other modes raise an error |
| `rope_type` | Required, no default; 0: INTERLEAVE, pairing adjacent even-odd positions; 1: HALF, pairing the first R/2 with the last R/2; no mode for skipping RoPE is provided |
| `rotary_dim` | The RoPE prefix length R; the default `None` means the full D; an explicit value must be a multiple of 32, 32 <= R <= D |
| `eps` | A finite positive number after conversion to FP32, default 1e-5 |
| `output_bnsd` | True by default, returning BNSD with B=1 for 3D input; False keeps SND/BSND |
| `norm_out_fp32` | Keyword-only, False by default. The RMSNorm outputs of Q/K are rounded to qkv.dtype and raised back to FP32 for RoPE. True enters RoPE directly in FP32 |
| `num_head_partitions` | Keyword-only, 1 by default, keeping the output layout above. P > 1 is for the 950 A2A send buffer, requiring B=1, `output_bnsd=False`, and every path's head count divisible by P. Q, K, and V are written out contiguously as [P,S,Nq/P,D], [P,S,Nk/P,D], and [P,S,Nv/P,D] respectively |

The `norm_type` of this operator has no mode that skips normalization, and the numbering is as follows. Except for 2 and 3, the current implementation rejects all others in the interface, shape inference, and tiling validation.

| Number | Meaning | Currently supported |
| --- | --- | --- |
| 0 | LAYER_NORM | No |
| 1 | LAYER_NORM_AFFINE | No |
| 2 | RMS_NORM, normalizing per head over D | Yes |
| 3 | RMS_NORM_AFFINE, normalizing per head over D and multiplying the weight | Yes |
| 4 | LAYER_NORM_ACROSS_HEADS | No |
| 5 | LAYER_NORM_AFFINE_ACROSS_HEADS | No |
| 6 | RMS_NORM_ACROSS_HEADS | No |
| 7 | RMS_NORM_AFFINE_ACROSS_HEADS | No |
| 8 | L2_NORM | No |

D=128 supports R=32, 64, 96, 128. Both 910B/A3 and 950 support D=64, R=48. 910B/A3 moves adjacent tokens in and out in pairs. The Q, K, and V of 950 are chunked into two tokens each, computed token by token, and each handles its own tail block. Empty Tensors are rejected, and each floating-point input has no more than INT32_MAX elements. Non-contiguous inputs or sizes that violate the constraints raise an error directly, with no implicit padding.

Q/K each run FP32 RMSNorm over the full D. 910B/A3 uses Sqrt and Div for the inverse square root, and 950 uses the Newton–Raphson correction of the CANN RMSNorm. The weighted mode multiplies the corresponding weight in FP32, and the unweighted mode uses a weight of 1. The FP32 normalized result of each head is

$$
n_d=x_d\cdot\frac{1}{\sqrt{\frac{1}{128}\sum_{j=0}^{127}x_j^2+\varepsilon}}\cdot\mathrm{weight}_d.
$$

By default, $n_d$ is first rounded to the input FP16 or BF16 and raised back to FP32, giving the RoPE input $z_d$. When `norm_out_fp32=True` is passed, $z_d=n_d$.

The first R dimensions compute $y_d=z_d\cdot\mathrm{cos}_d+\mathrm{rotate}(z)_d\cdot\mathrm{sin}_d$, the remaining dimensions take $y_d=z_d$, and the whole row is finally converted to the output dtype. The rotation term of HALF swaps the first and second halves of the first R dimensions and negates the first half; INTERLEAVE satisfies $\mathrm{rotate}(z)_{2i}=-z_{2i+1}$ and $\mathrm{rotate}(z)_{2i+1}=z_{2i}$ for each pair. The half-width cache is expanded in UB: HALF repeats the whole half region twice, and INTERLEAVE repeats each element twice adjacently; the full-width cache is used as is, without requiring the paired coefficients to be identical. V is copied by the original bit pattern, and the layout is determined by output_bnsd.

When rotary_dim is omitted, the input D is used; D=64 must explicitly specify 48. With D=128, nothing is inferred from the cache width. For example, a cache with a last dimension of 64 with the default R means rotating 128 dimensions, and with an explicit R=64 it means rotating 64 dimensions. The half-width cache of R=96 has a last dimension of 48, and the last 32 dimensions still get only Norm.

The three outputs are all contiguous, of the same dtype as the input, with head counts Nq/Nk/Nv respectively. GQA does not duplicate the KV heads. concat refers to the concatenation of the RoPE prefix and the normalized tail along the feature axis.

The output shapes are inferred directly from the shape of qkv and the integer list `head_counts`; FakeTensor/Meta needs no Tensor data, and neither the `dynamic_output_shape` flag nor the `capture_dynamic_output_shape_ops` switch for data-dependent output shapes is needed. The B/S dimensions are still propagated by the input shape. The plugin passes the head counts into the existing CANN `aclIntArray` interface through `at::IntArrayRef`; the CANN host continues to read the head counts as value-dependent metadata into the tiling, and the device kernel uses the head counts from the tiling.

## Implementation and 910B/910C Boundaries

The host registration, shape inference, tiling, and kernel are in `csrc/ops/eagle_split_norm_rope_concat/`; the CANN OpType is `EagleSplitNormRopeConcat`, with the entry `aclnnEagleSplitNormRopeConcat`. The kernel partitions independent tasks across AIVs, writes directly into the target layout, and uses neither Cube nor inter-core synchronization.

The CANN-level `norm_type` and `rope_type` are also mandatory attributes, and `output_bnsd` defaults to true. CANN integer attributes use `rotary_dim=0` for unspecified; the PyTorch interface uses `None` for unspecified and resolves it to the actual D before calling CANN. Explicitly passing 0 in PyTorch raises an error.

The HALF and INTERLEAVE math is still computed in contiguous head chunks of a single token, with a capacity cap of 64. The host selects the actual capacity by `align_up(min(Hq,64),8)`: a 56-head scenario allocates 56, and 55 heads allocates 56 to satisfy Brcb's 8-row read and alignment requirements, while 57 and above still use the capacity of 64. The input double buffer, FP32 x/tmp, and reduction are allocated by this capacity for a single token. The default mode reuses tmp after the reduction to stage the low-precision Norm output, and RoPE continues to use tmp after the two casts. Nk=Nv, and V keeps the same task assignment and tail block as K; the weights, Cos/Sin semantics, and math logic are unchanged.

When UB suffices, two adjacent tokens of the same batch are assigned to the same core. Q/K uses two independent output queues, each holding one pair of tokens, and the two slots rotate across the Q/K phases. At 56 heads, each slot is 28 KiB, 56 KiB for both. The output area of the original 64-head single-token double buffer is 32 KiB in total. One Store is submitted per completed pair, and each slot independently keeps the Vector->MTE3 synchronization and the MTE3->Vector reuse protection.

BNSD forms `[head,token,128]` directly through repeat stride in the last FP32->FP16/BF16 cast, requiring no extra transpose area. The move-out parameters of a complete pair are `blockCount=number of valid heads`, `blockLen=512B`, and the inter-segment GM gap `(S-2)*256B`; the single-token tail group uses 256B and `(S-1)*256B`, with each batch finishing separately. BSND keeps `[token,head,128]` and submits the valid rows of the pair with one multi-segment DMA, compatible with the head tail block.

V reorganizes the two original single-token buffers into one two-token bound-queue buffer with the same total space. BSND moves the pair's V in with one multi-segment MTE2; BNSD performs multi-segment MTE2 moves for the two tokens separately, with the UB destination row stride `number of valid tokens*256B`, directly forming `[head,token,128]`. V submits only one Store per pair, still before this pair's K computation; the bound queue keeps the MTE2->MTE3 and MTE3->MTE2 reuse protection. V no longer prefetches across pairs, and the MTE2 segmentation of BNSD has also changed, so it must be measured together with the Task Duration.

If the actual UB cannot hold two two-token output slots, the original single-token tasks, one double-buffered output queue, and the V double buffer are kept, and the originally runnable 64-capacity scenarios are not rejected. The input always keeps the single-token double buffer, prefetching the next token when computing token by token, including prefetch across token pairs.

The host deducts the 8 KiB API reserve and the 256 B system reserve from the queried physical UB (at most 192 KiB), leaving a standard available budget of 188160 B. The 256 B bank gaps of x/tmp and the parameter area are kept; buffer sizes are 32 B aligned, and BNSD only changes the write-back address and stride without allocating extra UB.

Compared with the original 64 capacity at 56 heads, input, original output, V, x, and tmp each save 4096 B, 20480 B in total; the reduction saves another 320 B, 20800 B in total. The two-slot two-token output adds `2*56*128*2=28672 B` over the original single-token double-buffered output. With the standard physical UB = 192 KiB:

| RoPE/cache | Original 64 capacity, single-token UB | New 56 capacity, two-token two-slot output UB | Available budget remaining |
| --- | --- | --- | --- |
| HALF Full | 170496 B | 178368 B | 9792 B |
| HALF Compact | 171008 B | 178880 B | 9280 B |
| INTERLEAVE Full | 179200 B | 187072 B | 1088 B |
| INTERLEAVE Compact | 179712 B | 187584 B | 576 B |

INTERLEAVE continues to use 16x128 uint32 byte offsets and 128 FP32 sign values; Gather is grouped by at most 16 heads, and the last group processes only the valid rows. The R=96 64/32-column mask, the normalized tail, and the final dtype narrowing are unchanged. Compact additionally uses 128 uint32 expansion indices; the coefficients are converted in tmp first and then gathered into the parameter area, continuing to address GM by the actual cache width.

The host log `EAGLE910_TILE` records the head capacity, tokenTile, the number of independent output queues, buffers per queue, tokens per buffer, the complete-group BNSD blockLen, and the UB usage. A 56-head run should show `tokenTile=2 outputQueues=2 buffersPerQueue=1 tokensPerBuffer=2 bnsdBlockBytes=512`; this host log is not evidence of device execution. With B=1, S=5672, and 56 Q/K/V heads each, the total number of source move-out calls drops from 17016 to 8508, 2836 per path; the actual device instruction count, MTE3/Vector overlap, and the performance gain still must be confirmed through the build artifacts, the simulator, and same-card measurement.

Once the build environment is ready, build and install through the whl from the repository root. Replace the file name in the install command with the whl generated this time:

```bash
unset MINDIESD_SKIP_OPS_BUILD SKIP_ALL_OPS_PLUGIN_BUILD
python setup.py bdist_wheel
python -m pip install --force-reinstall --no-deps "dist/<*file name generated this time*>.whl"
```

`setup.py` invokes the in-repository build script and packs the operator and the corresponding plugin into the whl; installing the whl completes the deployment. `--force-reinstall` replaces an installed package of the same version, and `--no-deps` keeps the existing dependency environment. The build target for A3 is `ascend910_93`.

## Ascend 910C (Atlas A3) Build and Card Selection

The following commands run from the repository root to verify the two-token path of 910B/A3 and 950. The input is BF16 with 56/56/56 heads, using HALF RoPE with R=48, testing BSND and BNSD outputs separately. Replace the device numbers with the actually allocated ones; see `final_summary.txt` in the run directory for the performance results.

```bash
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id 0 --mode accuracy --shape 1 5672 168 64 --heads 56 56 56 --rotary-dim 48
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_msprof_op.sh --device-id 0 --shape 1 5672 168 64 --path fused
```

Run from the repository root in an environment with CANN and torch_npu loaded. A3 reuses the D=128 vector kernel and the runtime UB plan of 910B. The 56-head customer scenario uses the two-token write-back, and the 950-specific independent-head scenario runs only on 950.

```bash
export ASCEND_COMPUTE_UNIT=ascend910_93
unset MINDIESD_SKIP_OPS_BUILD SKIP_ALL_OPS_PLUGIN_BUILD
python3 setup.py bdist_wheel
# Run the following commands after installing the wheel generated this time
suite=tests/ops/eagle_split_norm_rope_concat
python3 -m pytest "$suite/test_eagle_split_norm_rope_concat.py" --test-mode=NPU -s
npu-smi info -m
# Set A3_LOGIC_ID to the actually allocated, healthy Chip Logic ID
bash "$suite/run_eagle_split_norm_rope_concat_prod_accuracy.sh" --device-id "${A3_LOGIC_ID:?}" --mode accuracy
# msprof collection must run in an environment that can directly address the allocated die and has ASCEND_RT_VISIBLE_DEVICES unset
bash "$suite/run_eagle_split_norm_rope_concat_msprof_op.sh" --device-id "$A3_LOGIC_ID" --path fused --runs 2
```

The small-shape pytest uses the device of the current process by default, and `MINDIE_TEST_DEVICE_ID` can explicitly specify the in-process visible index. The `--device-id` of the production scripts denotes the driver Chip Logic ID on A3. pytest, large-shape accuracy and stress, and the Event timing of `--path composed --no-msprof` all keep the visibility mapping. For example, when the visible list of allocated devices is `8,12`, pytest's visible index 1 and the production scripts' `--device-id 12` select the same die. The actual NPU ID and Chip ID can be queried with `npu-smi info -m` and verified with `npu-smi info -t board -i <NPU ID> -c <Chip ID>`.

When `ASCEND_RT_VISIBLE_DEVICES` is unset, the A3 entry queries the physical device ID for the process index through CANN, then the Chip Logic ID with `npu-smi info -t phyid-remap -p <physical device ID>`, cross-checked against the NPU ID and Chip ID of `npu-smi info -m`. The production scripts reverse-map the allocated Chip Logic ID to a process index for card selection. For example, for two dies with driver IDs 8 and 12, `--device-id 12` still binds logical ID 12 even if the management table reorders rows. If a unique mapping cannot be confirmed, the entry raises an error. Accuracy and Event timing can use a visibility mask whose correspondence the administrator has confirmed; msprof collection requires fixing the mapping in a mask-free environment. [CANN device ID conversion](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_2286.html) · [A3 driver mapping query](https://www.hiascend.com/doc_center/source/zh/HDK/2610/A3/A3npu/npusmia3_0062.html)

A3 large-shape accuracy and stress can take multiple allocated logical IDs (`--device-id ID1 ID2`) and run by complete scenario in parallel. The batch conclusion of `accuracy.log` is output by the parent process after all devices finish. If any shard fails, the script returns non-zero and lists failed or unfinished items by device, stage, scenario, and input distribution. The performance batch uses one logical ID, and `device.json` records the device selected by the application. With the build target above, `--dry-run` can preview the A3 plan offline. The default accuracy plan has 8 scenarios, and the performance plan has 10 scenarios.

## Three-Layer Testing

The 910B/910C large-shape tests use the BSND packed QKV `[1,5672,168,128]`, head counts `[56,56,56]`, BF16, with `norm_type=3` and `eps=1e-5` fixed. The weights are each `[128]`, and cos/sin is `[1,5672,1,W]`. The scenario table cross-selects RoPE, output layout, cache width, and R=96/128, for 8 groups; the 16-group Cartesian product is not expanded. Each R covers both RoPE types and full/half width.

| Internal scenario key | RoPE | Output layout | R | W | Accuracy/stress distribution |
| --- | --- | --- | --- | --- | --- |
| `half-bsnd` | HALF | BSND | 96 | 96 | uniform |
| `half-bnsd-r128` | HALF | BNSD | 128 | 128 | normal |
| `interleave-bsnd-r128` | INTERLEAVE | BSND | 128 | 128 | normal |
| `interleave-bnsd` | INTERLEAVE | BNSD | 96 | 96 | uniform |
| `half-bsnd-compact-r128` | HALF | BSND | 128 | 64 | normal |
| `half-bnsd-compact` | HALF | BNSD | 96 | 48 | uniform |
| `interleave-bsnd-compact` | INTERLEAVE | BSND | 96 | 48 | uniform |
| `interleave-bnsd-compact-r128` | INTERLEAVE | BNSD | 128 | 64 | normal |

The BSND outputs of Q/K/V are all `[1,5672,56,128]`, and BNSD is `[1,56,5672,128]`. Accuracy and stress each have 8 entries, with distributions cross-assigned per the table, no longer multiplied by two distributions; direct Python's `--distribution all` uses this table. The performance of the original eight scenarios uses a uniform normal distribution, with the fused and the accompanying complete QKV concatenation paired item by item; the same pairing uses the same input configuration, CPU data-generation backend, and seed. The BF16 expansion of the half-width cache is included in the complete concatenation call timing.

950 adds `half-bsnd-asymmetric`: input `[1,5672,257,128]`, head counts `[1,128,128]`, BF16, HALF, BSND, full width W=R=96, norm_type=3, eps=1e-5, seed=20261017, with accuracy and stress covering normal and uniform respectively. The outputs are `[1,5672,1,128]`, `[1,5672,128,128]`, and `[1,5672,128,128]`. Production accuracy and stability total 10 entries each (the original eight + two distributions of the new shape); msprof op still uses normal for that shape, and the performance record count is unchanged. 910B does not select this item.

The half-width dedicated cases cover four R values, two RoPE types, two dtypes, two Norm types, two output layouts, SND/BSND, three cache ranks, and batch shared/independent, and compare bit by bit against explicitly expanded full-width calls. Gather boundaries, head tile boundaries, pipeline and resident cache reuse, Norm output precision, and the default-R cases cover both widths at the same time; the real entry and FakeTensor/Meta validate the width constraints, rejecting widths that are neither R nor R/2 and inconsistent cos/sin widths.

| Level | Entry | Reference and criteria |
| --- | --- | --- |
| Small shape and interface | `test_eagle_split_norm_rope_concat.py` | CPU staged golden; mixed tolerance by FLOAT16 or BFLOAT16 tier, cosine, and norm ratio for Q/K are all hard gates; V is exactly equal; the dispatcher schema, defaults, integer head-count validation, and FakeTensor/Meta shape and layout are also checked |
| Production accuracy | `run_eagle_split_norm_rope_concat_prod_accuracy.sh` | Small-operator composition golden on the same NPU; cosine and norm ratio are hard gates, the mixed tolerance is diagnostic only; V is exactly equal |
| Stability stress | Same accuracy entry, `--mode stress` | Fixed input, 1000 rounds per distribution by default, Q/K/V bit-for-bit identical to the first output |
| Production performance | `run_eagle_split_norm_rope_concat_msprof_op.sh` | The fused operator uses msprof op; the complete QKV small-operator chain uses msprof + Event; all run by default, `--path` selects the path |

The original matrix shared by 910B and 950 keeps 100 parameterized cases: 38 numerical/semantic regressions and 62 interface checks. The cases cross-select through explicit parameter tuples and do not expand the Cartesian product over dtype, Norm, layout, or distribution. The main random accuracy matrix has 26 cases, 13 uniform and 13 normal; the rest are dedicated regressions for defaults, weight semantics, and special values. The normal cases sample mean in [-5,5] and std in [0.1,2] per input without clamping, with a fixed seed and the parameters printed.

| Test group | Expanded cases | Cross-coverage and merged checks |
|--------|----------|--------------------|
| Half-width/full-width equivalence | 8 | R=32/64/96/128 x two RoPE types; cross dtype, Norm, layout, cache rank, and batch sharing; also compare the output bits of the CPU golden and both encodings |
| Basic accuracy | 4 | MHA/GQA/MQA, S=1/16/17, B=1/2, SND/BSND; uses a full-width cache that does not require the two halves to repeat |
| INTERLEAVE R=96 boundaries | 6 | head=15/16/17/63/64/65; cross dtype, layout, cache width, and distribution; the unrotated suffix is checked separately |
| Pipeline reuse | 4 | S=1/81/129, head=56, GQA=[130,65,65], MQA=[512,1,1]; two seeds, repeated execution on the same input, and a V bit check |
| Resident cache reuse | 4 | Two RoPE types x two widths, crossing shared/independent batch cache and distributions |
| Numerical and interface default semantics | 12 | Norm output precision switches 2, zero input 1, V negative zero 2, suffix not rotated 2, default R/layout 2, unweighted mode 3 |
| Real entry rejects invalid parameters | 30 | 26 generic negative cases, 2 invalid D, 2 invalid Norm |
| Cache width interface | 9 | Fake/Meta valid widths 4, real/Fake/Meta invalid or inconsistent widths 5 |
| Other interfaces | 23 | Required weights 2, schema 1, Fake invalid D/eps 5, explicit head counts 4, default R 2, required modes 2, Fake invalid Norm/RoPE/head counts 4, Meta layout 2, signed dimensions 1 |

The table above counts only the shared matrix; repeated seeds for the same scenario, repeated calls on the same input, and equivalence comparisons do not count as separate scenarios. The 950-specific cases and the above are collected by the same pytest file, see the end of this page. The representative combinations cover the values of each dimension and the key dependencies, not every pairwise combination.

The default cases call the public interface directly, verifying that omitting rotary_dim is equivalent to an explicit D, that the default output is BNSD, and the accuracy of both RMSNorm types on the D=128 HALF and INTERLEAVE batched paths. The unweighted mode additionally compares passing None with providing weights for bit-for-bit identical outputs; the weighted mode must raise an error when either weight is missing, an unimplemented normalization mode is used, or an invalid RoPE number is given. The real-call representative checks D=64/127/129, and FakeTensor checks the rejection behavior of D=32/256. The interface tests also check that both mode parameters are required, the specific output head counts of MHA/GQA/MQA, and the FakeTensor/Meta inference without data-dependent shape support enabled.

The batching boundaries are merged into the Gather and pipeline cases, checking complete tiles, tail tiles, GQA with different Q/K tile counts, and both output layouts, and the pipeline cases require bit-for-bit identical outputs on repeated execution with the same input. INTERLEAVE R=96 checks the 15/16/17-head Gather grouping boundaries and the 63/64/65-head batch boundaries, crossing FP16/BF16, two widths, and two output layouts, with the last 32 dimensions compared separately. The 910B HALF multi-tile and tail blocks are covered by the [130,65,65] pipeline scenario; 950 checks the error for this over-limit configuration.

The pipeline cases use S=1/81/129 and R=32/64/96/128, covering multi-round double-buffer reuse, a tail tile with only one head, GQA where some cores have no K/V tasks, and input data changing between adjacent calls; FP16/BF16, two distributions, and output layouts all check the Q/K accuracy and the bit-for-bit preservation of V.

The 910B resident RoPE reuse cases use B=2, S=1, and head counts [4096,1,1] (950 checks the over-limit error), checking multiple head tiles on the same core, Q/K switching, and shared and independent batch caches. The precision-switch regression sets the input and weights to 1, eps to 2, cos to 1.375, and sin to 0. The Q/K prefix is 0.796875 in the BF16 default mode and 0.79296875 after `norm_out_fp32=True`.

The negative-zero case first confirms that the BF16 bit pattern of the input V is `0x8000`, then compares the outputs bit by bit on the CPU through an int16 view, also checking the shape, dtype, and contiguity. The accuracy checks keep the maximum-error coordinates, actual values, reference values, and failing metrics for reproducing the corresponding test point.

The golden of Q/K handles the post-Norm rounding per the selected mode, and both modes select the mixed tolerance parameters of the table below by the final output dtype. The internal FP32 computation and the dtype used for the metrics do not change the acceptance tier; V only does copy and layout transformation and always requires the bit pattern to be exactly identical.

| Q/K actual output dtype | Acceptance tier | atol | rtol | Minimum match rate | Maximum-error floor |
| --- | --- | --- | --- | --- | --- |
| FP16 | FLOAT16 | $2^{-10}$ | $2^{-10}$ | 0.99 | 0.1 |
| BF16 | BFLOAT16 | $2^{-7}$ | $2^{-7}$ | 0.99 | 0.1 |

The maximum absolute error is bounded by $\max(0.1,32\times\mathrm{ULP})$. ULP is computed from the golden value at the maximum-error point and the actual output dtype: FP16 output uses the FP16 spacing, and BF16 output uses the BF16 spacing. cosine is at least 0.99, and the norm ratio is in [0.9,1.1]. For small shapes all three metrics are hard gates; for production accuracy only cosine and the norm ratio are hard gates, and the mixed tolerance is a soft constraint. The small-shape metrics are computed in CPU FP64; the production metrics stay on the NPU, computed in FP32, printing only the scalar results.

The per-output log records `tolerance_dtype`, the tier selection basis, the actual `output_dtype`, the tolerance and floor, the match rate, the coordinates and golden of the maximum-error point, ULP, 32x ULP, the final bound, and the pass status of each item; V prints the exact comparison result separately.

## Accuracy Run

Source the CANN environment first and make sure torch_npu and the current MindIE-SD operator artifacts are installed. The small-shape pytest uses the logical NPU device of the current process by default. To change the card, specify the logical index within the current visibility with `MINDIE_TEST_DEVICE_ID`; both approaches keep the existing visibility mapping. The following commands are run from the repository root:

```bash
python -m pytest --test-mode=NPU tests/ops/eagle_split_norm_rope_concat -s

# Explicit card selection: use the logical index allocated to this process
MINDIE_TEST_DEVICE_ID="${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" \
  python -m pytest --test-mode=NPU tests/ops/eagle_split_norm_rope_concat -s

# Formal large-shape acceptance: the launcher passes the allocated logical card ID explicitly
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}"
```

The production accuracy entry defaults to `--mode all`: 950 runs 10 single-shot accuracy tests per the allocation table, then stresses each of these 10 groups with 1000 rounds of fixed input; 910B keeps the original 8 entries. Use `--shape B S Htotal D`, `--heads Q K V`, `--rope-type all|half|interleave`, `--cache-width all|full|half`, `--output-layout all|bsnd|bnsd`, and `--rotary-dim all|96|128` to select directly, without looking up scenario IDs. The shape/heads are selected per scenario by default: the original eight scenarios are `1 5672 168 128` / `56 56 56`, and the new scenario is `1 5672 257 128` / `1 128 128`; the four semantic selectors default to all, and specifying multiple takes the intersection. Each stress group fixes the input outside the loop and keeps the first output in an independent CPU copy; the 1000 rounds do not include the baseline call. Each round synchronizes and then checks the shape, dtype, device, contiguity, and raw BF16 bit pattern of all Q/K/V, including signed zeros; the first output must be finite, and the input digest is re-verified before and after the baseline, at the end, and on an output anomaly. Results of the current round are released inside the loop, progress is printed every 100 rounds and on the last round, and the golden is not recomputed.

```bash
# Run single-shot accuracy only (10 entries on 950, 8 on 910B/910C)
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" --mode accuracy

# Test only the interleaved rotation, BNSD full-width cache scenario (uniform in the allocation table)
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" --mode accuracy --rope-type interleave --cache-width full --output-layout bnsd

# Custom BSND shape and GQA head counts, checking INTERLEAVE + half-width cache + BNSD
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh \
  --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" --mode accuracy --shape 2 1024 12 128 --heads 8 2 2 \
  --rope-type interleave --cache-width half --output-layout bnsd

# Preview the selection without device access; selecting half-width cache only gives 4 configurations
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --cache-width half --dry-run

# Run R=128 accuracy only, covering 4 representative combinations
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" --mode accuracy --rotary-dim 128

# Run stress only, with the default number of rounds
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_prod_accuracy.sh --device-id "${ALLOCATED_LOGICAL_ID:?set allocated logical device ID}" --mode stress --stress-runs 2000
```

The accuracy Python entry accepts the same shape, heads, and four semantic selectors; `--dry-run` is provided by the shell, launching no Python/NPU and creating no output directory. Custom shapes are for the real input and output contracts and require each dimension to be a positive int32, the total number of input elements not to exceed 2147483647, D to be 128 or 64, and Q+K+V=Htotal; each 950 path head is within 1 to 128, and 910B/910C requires K=V and Q divisible by K. The current large shape fixes BF16, norm_type=3, and eps=1e-5; R takes 96 or 128 per the representative scenarios, and cos/sin is `[B,S,1,R]` (full) or `[B,S,1,R/2]` (half). R=32/64 and FP16 are covered by the small shapes; the small shapes already include the R=128 bit-for-bit equivalence of both RoPE half/full widths and the default-R regression. The custom shape and heads must match. The shell must pass both; direct Python defaults to [1,128,128] for the 257-head production shape. A general custom shape runs the original eight combinations, and precisely selecting the new shape/heads runs both the normal and uniform cases of that scenario. The selectors filter only the representative configurations in the table and raise an error when nothing matches, without auto-completing unlisted combinations. `--stress-runs` must be a positive integer; see `--help` for parameters. Accuracy and stress create `log/eagle_split_norm_rope_concat/accuracy_YYYYMMDD_HHMMSS/` in the repository of the script by default, and the live output is also saved as that batch's `accuracy.log`; `--output DIR` can specify an empty directory. A same-second duplicate batch name refuses to overwrite; retry later or specify a new directory, independent of the launch directory. The stress follows this operator's bit-for-bit determinism requirement: any bit change is a failure, and the round, distribution, output, number of differences, maximum absolute/relative error, and difference locations are reported. Abnormal outputs and the baseline are saved to this batch's `stress-*/mismatch.pt`. When running the Python accuracy entry directly, `--output` specifies the failed-tensor directory, and the same timestamped default path is used when unspecified. A standalone stress pass only proves repeat-run stability, not that the golden accuracy acceptance passed.

When a test fails, that device's shard stops and the other shards continue. The end of the log summarizes each result and the whole batch conclusion. The default 950 mode is 10 accuracy and 10 stress items, and 910B/910C is 8+8. The following are partial summary lines when two A3 devices run in parallel:

```text
FAIL device=8 mode=accuracy case=half-bsnd distribution=uniform exit=1
PASS device=12 mode=accuracy case=half-bnsd-r128 distribution=normal
NOT RUN device=8 mode=accuracy case=interleave-bsnd-r128 distribution=normal
```

To check the 910B pipeline cases and the negative-zero copy with BF16, S=129, head counts [130,65,65], and R=32, run the following (the selected pipeline scenario is HALF, SND output, full-width cache, uniform distribution):

```bash
python -m pytest --test-mode=NPU tests/ops/eagle_split_norm_rope_concat/test_eagle_split_norm_rope_concat.py -k 'bf16-gqa-r32 or value_signed_zero' -s
```

## Production Performance Collection

The performance entry is `run_eagle_split_norm_rope_concat_msprof_op.sh`. By default it collects, for each scenario, the fused operator with the Norm output rounded to BF16 (`fused-bf16`), the FP32-preserving variant (`fused-fp32`), and one BF16 composed-operator baseline (`composed`). `--path fused` collects both fused modes; passing only `--no-norm-out-fp32` or `--norm-out-fp32` collects only the BF16 or FP32 mode respectively. All modes use the same normal input distribution and the default seed 20261017.

910B, A3, and 950 all include the D=64 `half-bnsd-r48` and `half-bsnd-r48`. In a full default collection, the 11 scenarios of 950 each test 3 configurations, 3 rounds each, 99 collections in total; 910B and A3 each have 10 scenarios, testing 20 rounds and 2 rounds per configuration, 600 and 60 collections in total.

Before invoking `msprof op` (fused) or `msprof` (composed), the launcher checks `ASCEND_RT_VISIBLE_DEVICES`. If the variable is set, the collection entry exits with an error. Collect in an environment that can directly address the allocated target card or die; in a mask-only environment, run `--path composed --no-msprof` to measure the Event time of the complete call. [CANN 9.1 environment variable notes](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/maintenref/envvar/envref_07_0028.html)

When no mask is set, 910B and 950 can specify the physical NPU ID with `--device-id` or `DEVICE_ID`, and the card is selected automatically once by `tests/tools/select_npu_device.py` when omitted. In masked Event timing, the in-process visible index is passed explicitly. A3 always passes the allocated Chip Logic ID. `--runs N` specifies the collection rounds for all selected paths, and `--path fused` or `--path composed` collects only the corresponding path.

The fused profile generates BF16 inputs on the CPU and copies them to the target card; the process submits only one target-operator call, with warm-up and collection handled by `msprof op --kernel-name=EagleSplitNormRopeConcat --warm-up=100 --launch-count=1 --kill=off`, letting the program finish synchronization and metadata checks naturally. Numerical accuracy is accepted by the accuracy entry. Each round extracts the unique positive Task Duration and outputs all collection records, the minimum, the maximum, and the fluctuation ratio; a fluctuation over 10% keeps a warning, the warm-up can be adjusted through MSPROF_WARMUP, and the full rounds should be collected in a brand-new result directory. The minimum is the best performance observed under the current conditions.

```bash
# 910B/950 explicitly use physical card 3, collecting the fused and composed paths by default; the card is selected automatically when device-id is omitted
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_msprof_op.sh \
  --device-id 3

# The new [1,128,128]-head fused scenario on 950 only, 3 rounds for each of both precisions, 6 records in total
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_msprof_op.sh \
  --device-id 3 --path fused --shape 1 5672 257 128

# The original eight scenarios only; the original RoPE/layout/cache/R filters remain available
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_msprof_op.sh \
  --device-id 3 --shape 1 5672 168 128

# Card-free preview: shows the scenarios, paths, rounds, and total collections of 910B, A3, and 950 respectively
bash tests/ops/eagle_split_norm_rope_concat/run_eagle_split_norm_rope_concat_msprof_op.sh --dry-run
```

The composed path uses the complete QKV Slice/RmsNorm/RoPE/Concat small-operator chain as the performance reference, sliced by the actual Q/K/V head counts of each scenario. The default independent collection rounds per group are 3 on 950 and 20 on 910B; each round includes 5 in-process warm-ups and 10 Event samples by default, taking that round's minimum. `--no-msprof` applies only to runs that explicitly select composed. The composed path passes BF16 between operators, consistent with the Norm output dtype of the fused operator's default mode. The half-width expansion, V slicing, and BNSD transposition are all included in the complete call. The fused and the concatenation use the same CPU data generation, seed, and input specifications; the two timings are reported separately, and the sum of kernel times is not treated as the complete-call duration.

`--output DIR` requires an empty directory; by default, records are written to `log/eagle_split_norm_rope_concat/perf_<*timestamp*>/` in the repository. The summary reads only the scenarios and paths selected this time, keeping the per-item Task Duration or Event samples and the corresponding data directories. `--shape` accepts the three production shapes above, and `--rope-type`, `--cache-width`, `--output-layout`, and `--rotary-dim` continue to select by intersection. Direct profiling Python uses `--case half-bsnd-asymmetric` or `--shape 1 5672 257 128` to select the new scenario.

The production Python entry and helpers use the full test-package paths. When run standalone, use the module form from the repository root, for example `python -m tests.ops.eagle_split_norm_rope_concat.check_eagle_split_norm_rope_concat_prod_accuracy --help`. Both shell entries can be started outside the repository, with the scripts locating the root; the standalone msprof op file entry has the repository root added to PYTHONPATH by the launcher. When simulating manually and passing the profile file directly, you must also set `PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` from the repository root, without adding operator subdirectories.

The composed path's Q/K/V slices and the prefix and tail slices of partial RoPE use `Tensor.narrow(...).clone(memory_format=torch.contiguous_format)`, always generating contiguous independent copies, and the slice copies stay within the Event timing range. This path does not depend on `torch_npu.npu_slice`, which lacks a 950 ACLNN implementation. The collection protocol is `eagle_snrc_layer_event_v7`, and the summarizer rejects collection records mixed with the old slice implementation. To collect only the composed path again, use `--path composed` and specify a new empty output directory.

## Ascend 950 Implementation and Testing

### EagleSplitNormRopeConcatMxQuant (Ascend 950 Only)

`torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant` takes contiguous BF16 inputs. The parameters are the same as the three-output interface, with the new keyword-only `is_q_quant=False`, `is_k_quant=False`, `is_v_quant=False`, and `dst_type="mxfp4"`. The three paths are switched independently and share mxfp4 or mxfp8. The MX interface supports only the ungrouped layout (P=1) and does not take the `num_head_partitions` parameter of the original three-output interface. It returns `(q,k,v,q_scale,k_scale,v_scale)`; disabled branches keep BF16 and the scale is None. MXFP4 packs two E2M1 values along D into one uint8, with the even column in the low nibble. MXFP8 returns E4M3FN.

Q/K share one E8M0 byte per 32 columns along D, with the scale shape `[...,D/64,2]`. V fixes the batch, head, and channel, sharing one E8M0 byte per 32 tokens along S. Let G=ceil(S/64); the V scales for BNSD, BSND, and SND are `[B,Nv,G,D,2]`, `[B,G,Nv,D,2]`, and `[G,Nv,D,2]` respectively. Each pair of scales is handled by one core; the last group reduces only the valid rows, and a missing second group writes 0. A 3D input denotes a single sequence.

On 950, Q/K complete Norm and RoPE in place within two shared input slots. When any path enables quantization, Q/K share two quantization output slots, each allocated by the larger of the enabled branches' total MXFP8 data and scale capacity. V allocates an additional MXFP8-capacity output slot only when quantized. MXFP4 reuses the capacities of these slots, with the actual data length and scale offsets computed at 4 bits. The quantization scratch area is shared by all branches, and no quantization output slots or scratch are allocated when all three paths are off.

When reusing the build artifacts of the same version from an independent source directory, run the following commands from the root of the repository under test. The plugin directory must contain `libPTAExtensionOPS.so`, and `build/vendors` must contain the operators needed for this test. The script copies the artifacts to the actual directories, verifies the file contents, and checks the symbolic links. A regular deployment already in place can skip this step. The Attention cases also require compiling `quant_flash_attn` and `quant_flash_attn_metadata`.

```bash
python tests/ops/eagle_split_norm_rope_concat/stage_eagle_test_artifacts.py --plugin-dir /path/to/built/mindiesd/plugin
export ASCEND_CUSTOM_OPP_PATH="$PWD/mindiesd/ops/vendors/aie_ascendc"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH}"
```

The small shapes use the CPU reference, grouping along the quantization axis, restoring the axis order, and packing along D. The branch-isolation cases toggle all eight switch combinations on the same input, checking the type, shape, data, and scale bytes. Lengths 31/32/33 and 63/64/65, non-finite values, and rounding boundaries are constructed independently. After dequantization, against the quantized CPU reference, cosine >= 0.99 and the norm ratio in [0.9,1.1], with atol and rtol of 0.5/0.125 for E2M1/E4M3, a match rate >= 99%, and a maximum error <= max(1, 32xULP).

Each random case directly generates contiguous BF16 tensors in the order qkv, Q weight, K weight, rope_cos, rope_sin. Weights not passed are skipped in sampling. The two rotation coefficient tables are sampled independently per actual batch and width. The uniform cases take U[-5,5] for all floating-point inputs. The normal cases initialize the random generator once with the seed outside the input loop, and each tensor draws mean μ~U[-5,5] and standard deviation σ~U[0.1,2] separately, without clipping normal samples. The case ID and per-input logs record the distribution and seed, and the normal log also gives μ and σ of each input.

`test_mx_value_tile_layout` enables only V quantization, covering 48 combinations of the SND, BSND, and BNSD layouts with MXFP4/MXFP8, D=64/128, V head counts 1/4, and S=8/129. S=8 checks short sequences, S=129 checks two complete 64-row tiles and the last row, and the four-dimensional long sequences also cover two batches. The case verifies V and the E8M0 scale byte by byte and, with exactly representable inputs, checks the values and positions of each row after dequantization.

Run the following command from the repository root with the Ascend 950 custom operator package loaded to view the data-generation and acceptance logs of the MX cases. To verify only the 48 groups above, change the filter to `-k test_mx_value_tile_layout`.

```bash
unset ASCEND_RT_VISIBLE_DEVICES
MINDIE_TEST_DEVICE_ID=0 python -m pytest --test-mode=NPU -v -s -x -k "test_mx and not test_mx_attention" \
    tests/ops/eagle_split_norm_rope_concat/test_eagle_split_norm_rope_concat.py
```

The large shapes use BF16 SND `[2304,40,128]`, head counts `[32,4,4]`, HALF, R=128, W=64, eps=1e-6, and norm_out_fp32=True, with all three paths quantized. The accuracy reference is composed of the NPU three-output operator and `npu_dynamic_mx_quant`, with the axes of Q/K/V being -1, -1, and 0 respectively. MXFP4 uses the uniform distribution, MXFP8 the normal distribution, and the fixed-input stress repeats 1000 times by default. Performance uses normal input, and each process invokes `EagleSplitNormRopeConcatMxQuant` only once. The example below specifies card 0, warms up 5 times, and collects 5 independent minimum Task Durations. The two scripts can select `mxfp4` or `mxfp8` respectively. The logs are written to `log/eagle_split_norm_rope_concat` in the repository: see `accuracy.log` for accuracy and the per-round `msprof.log` and `final_summary.txt` for performance.

```bash
unset ASCEND_RT_VISIBLE_DEVICES
dir=tests/ops/eagle_split_norm_rope_concat
bash "$dir/run_eagle_split_norm_rope_concat_prod_accuracy.sh" --device-id 0 --mx-format mxfp4 --mode all
MSPROF_WARMUP=5 bash "$dir/run_eagle_split_norm_rope_concat_msprof_op.sh" --device-id 0 --mx-format mxfp4 --runs 5
# The Attention integration runs separately, comparing against the external quantization paths of QuantFlashAttn and FIA
MINDIE_TEST_DEVICE_ID=0 python -m pytest --test-mode=NPU -v -s -x -k test_mx_attention "$dir/test_eagle_split_norm_rope_concat.py"
```

### Original Three-Output Operator

950 dynamically plans the token tile by head count. The shared shape inference allows independent head counts into the host tiling, finally validated by the 950 per-path 1-to-128 limit or the 910B GQA constraint. The 910B scheduling fields `outputQueues910` and `tokenTile910` are appended after the 950 fields, and the 950 path sets both to 0. Deployment rebuilds the host, kernel, and complete wheel from the same commit.

The host searches capacities C=128, 127, ... 98 in descending order, computing `T=max(1,round(C/H))` (positive half-integers rounded up) for Q/K/V separately, increasing T per branch until `100*T*H >= 55*C`. It selects the largest C that satisfies the complete queue and at least one cache token; if none fits, an error is raised. Normal tiles are not uniform, and batch/core-interval tails and cache sub-windows shrink by the valid count.

The host deducts the 8 KiB stack/API reserve from the queried physical UB (cap 256 KiB) and aligns to 32 B. With D=128, let `Q=Tq*Hq*256`, `K=Tk*Hk*256`, and `V=Tv*Hv*256`. The two shared Q/K input slots each take `max(Q,K)` bytes and are written back directly after the in-place computation. V forms the target layout directly through a single-slot bound queue, taking V bytes. Weight takes 512 B and Maps 1536 B.

RoPE has two independent VECIN cache slots, with cos and sin contiguous in each. Each slot reserves `align32(2*(128-W))` bytes of masked-read protection at the end, because the existing VF still issues full 128-element reads for half-width/partial-width coefficients. After deducting all inputs, outputs, fixed areas, and the two protection areas, the per-slot capacity is `floor(UB_remain/(8*W))` tokens. Both FP16 and BF16 are two bytes. Apart from the remainder of less than one cache token, no fixed 4 KiB is reserved and no fixed 244 KiB is allocated.

The following is a planning example with physical UB=256 KiB and W=96; the `EAGLE950_TILE` host log is authoritative:

| Hq/Hk/Hv | C | Tq/Tk/Tv | Tokens of cos+sin per slot | Total UB (B) |
| --- | --- | --- | --- | --- |
| 56/56/56 | 128 | 2/2/2 | 215 | 253312 |
| 1/128/128 | 128 | 128/1/1 | 199 | 253312 |
| 43/65/86 | 128 | 3/2/1 | 212 | 253568 |
| 85/85/85 | 128 | 2/2/2 | 157 | 253312 |

Each core handles a contiguous token interval, truncated at batch boundaries; the cache window also does not cross batches. The full window and the tail window each submit one multi-segment cos DMA and one multi-segment sin DMA, with segment length W elements and zero GM/UB inter-segment gaps. Q and K each advance their own consumer cursor, reading only one copy of the coefficients; the current slot is released only after both have finished consuming. The next slot is moved in early, isolated from the current slot's readers; the queue carries the MTE2->Vector and Vector->MTE2 reuse protection. If the tile is larger than the cache capacity, it is split into multiple windows.

Q/K are moved in already arranged in the target layout, with BNSD moving in per token to avoid the in-place write-back overwriting unread data. Each slot is used in MTE2->Vector->MTE3 order and can be moved into again only after the write-back completes. The Q and K task counts can differ, and one path continues to be processed after the other is exhausted. V uses its own Tv and Hv, following the MTE2->MTE3 bound queue. The K round first prefetches the first V tile, then computes and submits the K write-back, then submits V. When the V tile is smaller, the remaining V tiles within the range advanced by this round's K continue to be moved. The V single-slot reuse still waits for MTE3.

The operator's accuracy and interface tests share one pytest entry, `test_eagle_split_norm_rope_concat.py`. The original three-output cases cover grouped write-back, original-layout compatibility, Fake/Meta shape inference, and parameter constraints. The BF16 regressions of USP4 and USP8 use packed QKV [9440, 168, 128] and [4720, 168, 128] respectively, comparing Q/K/V and the original layout packed by rank bit for bit. 950 has one inverse-square-root rounding-boundary regression, comparing bit by bit with the CANN RMSNorm single operator on the same Q/K inputs, covering the four-head main loop and the tail head. The 40 paired-output rotation regressions of 910B combine 8 parameter sets with sequence lengths 1, 2, 3, 128, and 129. They cover 56-head, 55-head alignment, 57-head fallback, GQA/MQA, R=32/64/96/128, two tokens within a batch and tail groups, shared and independent batch coefficients, repeated calls, and the V bit pattern. The 910B production accuracy keeps the eight large-shape scenarios.

The 950 pipeline scenarios use [1,128,128] and [128,65,43], checking asymmetric tiles, coefficient changes, and the V bit pattern. The 130/512/4096-head configurations in the shared cases do numerical checks on 910B and over-limit error checks on 950. HALF/INTERLEAVE, BSND/BNSD, and Full/Compact all cover R=32/64/96/128, checking the Q/K mixed tolerance, cosine, norm ratio, and the V bit pattern.

```bash
pytest test_eagle_split_norm_rope_concat.py --test-mode=NPU
```

Setting `EAGLE_CHECK_HOST_ROUTE=1 ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1` before the command verifies the host routing, and `EAGLE950_TILE` additionally records C, Tq/Tk/Tv, the per-slot cache capacity, and the UB usage. Host logs and offline CPU replay cannot prove the execution of the target device object. Until evidence of execution is obtained from the target CANN compilation, on-device accuracy/performance, or the simulator, they are marked as pending; cross-version performance comparisons must use the same allocated healthy card and the same scenario, seed, and actually loaded artifacts.

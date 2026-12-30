# EagleHadamardQuant Test Report

## Test Plan

The following commands are run from the repository root. The small-shape UT uses the CPU and a C++ compiler. The large-shape tests use an Ascend 950 environment with this OPP, the PyTorch plugin, and msprof installed; `--device-id 5` refers to physical card 5.

1. **Small-shape accuracy and interface.** Check the rotation, quantization encoding, and scale against an independent scalar reference, and call the production C++ `CheckParams` to check valid and invalid inputs.

   ```bash
   python -m pytest -q tests/UT/ops_reference/test_eagle_hadamard_quant_small_shape.py
   ```

2. **Large-shape accuracy.** Test 3 input variants for each of the 3 production configurations. The CPU reference computes the rotation in FP64, then encodes to BF16 and the target quantization format. For all rows, verify y, the E8M0 scale per 32 elements, the output shape, dtype, device, and input integrity.

   ```bash
   cd tests/ops/eagle_hadamard_quant
   bash run_eagle_hadamard_quant_prod_accuracy.sh --device-id 5 --mode accuracy
   ```

3. **Large-shape stability.** Run in the same test directory: first verify the first-round output, then fix the input and repeat 1000 times. In each round, compare y and the scale byte by byte with the first round and check that the input is unchanged.

   ```bash
   bash run_eagle_hadamard_quant_prod_accuracy.sh --device-id 5 --mode stress --stress-runs 1000
   ```

4. **Large-shape performance.** Collect the `Task Duration(us)` of EagleHadamardQuant with `msprof op` in the same test directory. Each run warms up 20 rounds, and each group is collected 10 times independently in two batches, taking the minimum of the combined 20 samples as the execution time.

   ```bash
   for batch in 1 2; do
       bash run_eagle_hadamard_quant_msprof_op.sh --device-id 5 --repeats 10 --output "/tmp/eagle-msprof-$batch"
   done
   ```

## Test Report

### 950

- The hardware is an Ascend950PR, physical card 5. The small-shape UT ran on a Windows CPU.
- The software is PyTorch 2.9.0+cpu and torch_npu 2.9.0.post6.dev20260715, with the toolchain CANN 9.2.0 and msprof op.
- The tested version is based on `ab4711252a35c50dc6c867348eaebc100437def1` of PR906, recompiled with the reviewed operator source code and the matching CMake and PyTorch registration code.
- The test date is 2026-11-24, and the last performance collection finished at 23:09:02 Beijing time.

| Item | Result |
| --- | --- |
| Small-shape accuracy/interface | CPU UT 219/219 PASS, taking 7.41 seconds |
| Large-shape accuracy | 9/9 PASS, covering complete y and scale |
| Large-shape stability | 9 x 1000 PASS, input unchanged |
| Large-shape performance | 9/9 groups fully collected, 20 valid samples per group, 180 in total |

| Small-shape scenario | Coverage | Result |
| --- | --- | --- |
| Rotation and layout | 6 shape groups x 4 layouts x 2 output formats x 2 rotation matrices | 96 PASS |
| Valid parameters and row boundaries | 48 shape/layout/format combinations, plus row counts 63, 64, 65, 127, 128, 129 | 54 PASS |
| Invalid parameters | Dimension ranges, block sizes, weight shapes, layouts, output formats | 20 PASS |
| Encoding and boundary values, and so on | BF16 rounding, FP4 packing, E4M3 finite encodings and midpoints, E8M0 grouping, zero groups and padding, non-finite value isolation, asymmetric layouts and random weights | 49 PASS |

| M | H | K | Weight layout | Output format | Accuracy result |
| ---: | ---: | ---: | --- | --- | --- |
| 0 | 32 | 32 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |
| 1 | 32 | 32 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |
| 3 | 96 | 32 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |
| 5 | 128 | 64 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |
| 3 | 256 | 128 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |
| 1 | 256 | 256 | Shared/per-block, ND/NZ | MXFP4, MXFP8 E4M3 | PASS |

The large-shape BF16 activations use the fixed seed 42, and the signs of the per-block weights use the fixed seed 43. The standard normal input uses normalized Hadamard weights with signs applied per column. The uniform input covers [−5, 5], and the other normal input has μ = 3.8226926 and σ = 1.8385075. The last two variants use the same logical permutation weights and insert zero groups, near-zero values, and rounding midpoints at the first and last rows and at row-block boundaries.

| Large-shape configuration | (M, H) | K | Output format | Distribution / weight layout | Accuracy | Stability |
| --- | --- | ---: | --- | --- | --- | --- |
| k128-fp4 | (81920, 4096) | 128 | MXFP4 | Standard normal / ND Hadamard | PASS | 1000/1000 PASS |
| k128-fp4 | (81920, 4096) | 128 | MXFP4 | Uniform / ND permutation | PASS | 1000/1000 PASS |
| k128-fp4 | (81920, 4096) | 128 | MXFP4 | Normal / NZ permutation | PASS | 1000/1000 PASS |
| k32-fp4 | (81920, 1536) | 32 | MXFP4 | Standard normal / ND Hadamard | PASS | 1000/1000 PASS |
| k32-fp4 | (81920, 1536) | 32 | MXFP4 | Uniform / ND permutation | PASS | 1000/1000 PASS |
| k32-fp4 | (81920, 1536) | 32 | MXFP4 | Normal / NZ permutation | PASS | 1000/1000 PASS |
| k128-fp8 | (81920, 4096) | 128 | MXFP8 E4M3 | Standard normal / ND Hadamard | PASS | 1000/1000 PASS |
| k128-fp8 | (81920, 4096) | 128 | MXFP8 E4M3 | Uniform / ND permutation | PASS | 1000/1000 PASS |
| k128-fp8 | (81920, 4096) | 128 | MXFP8 E4M3 | Normal / NZ permutation | PASS | 1000/1000 PASS |

The y and scale of the 6 permutation inputs are byte-for-byte identical to the CPU reference. The 3 Hadamard inputs pass the dense accumulation accuracy gate. When rounding differences occur, the accumulated error bound of the encoding is checked element by element, and per row the cosine similarity >= 0.99, the norm ratio within [0.9, 1.1], and the proportion of elements within tolerance >= 99% are checked.

**Single-operator performance [exploratory]**. The Block row/column in the table below refers to the size of the rotated weight block. The row order matches the case order of the table above. The minimum, median, and maximum are computed from the 20 raw CSV files merged per group, and the fluctuation is (maximum − minimum) / minimum.

| Configuration | Input shape (M, H) | Block row/column (rotation block) | Warm-up/collection rounds | Minimum execution time (μs) | Median (μs) | Maximum (μs) | Fluctuation |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| k128-fp4 | [81920, 4096] | [128, 128] | 20/20 | 699.645020 | 705.143005 | 714.179993 | 2.08% |
| k128-fp4 | [81920, 4096] | [128, 128] | 20/20 | 700.787964 | 704.753022 | 711.604980 | 1.54% |
| k128-fp4 | [81920, 4096] | [128, 128] | 20/20 | 698.901001 | 704.649506 | 713.375977 | 2.07% |
| k32-fp4 | [81920, 1536] | [32, 32] | 20/20 | 255.707993 | 256.975006 | 259.242004 | 1.38% |
| k32-fp4 | [81920, 1536] | [32, 32] | 20/20 | 255.323013 | 257.572495 | 259.319000 | 1.57% |
| k32-fp4 | [81920, 1536] | [32, 32] | 20/20 | 255.968002 | 256.903503 | 259.761993 | 1.48% |
| k128-fp8 | [81920, 4096] | [128, 128] | 20/20 | 817.603027 | 822.322968 | 831.454956 | 1.69% |
| k128-fp8 | [81920, 4096] | [128, 128] | 20/20 | 815.864014 | 821.875000 | 827.273010 | 1.40% |
| k128-fp8 | [81920, 4096] | [128, 128] | 20/20 | 815.184021 | 818.924988 | 827.765015 | 1.54% |

### 950 Supplementary Verification (2026-11-25)

The measurement used an Ascend950PR physical card 5 with CANN 9.2.0. The operator and plugin source code matches `dc64f05` of PR906.
The CPU small-shape and device support tests totaled 272/272 PASS, taking 5.40 seconds. The NPU suite runs from the real
`torch.ops.mindiesd.eagle_hadamard_quant` entry, 116/116 PASS, taking 14.43 seconds. [Reproduction commands](README_en.md)

| Verification item | Input and checks | Passed |
| --- | --- | ---: |
| CPU small shape | Independent reference, parameter contract, and quantization boundaries | 219/219 |
| CPU device support | Operator registration list and OpDef consistency, and so on | 53/53 |
| NPU small-shape accuracy | 6 shape groups above x shared/per-block ND/NZ x Hadamard/permutation x FP4/FP8, byte-for-byte verification of y and scale | 96/96 |
| NPU non-contiguous input | Both x and the weight have a last-dimension stride of 2, (M,H,K) is (3,128,32) and (5,256,64), covering both formats and four layouts; per-block weights trigger automatic grouping | 16/16 |
| NPU dynamic graph | FP4/FP8 each tested with fullgraph compile and export, confirming the graph contains real operator nodes and checking the symbolic row count, shape, and dtype of node outputs; the same graph runs M=3 and 5 | 4/4 |

### Default Build and Blaze Source (2026-11-25)

On an Ascend 950 with CANN 9.2.0, the source archive of PR906 commit `d7b6bd7` was extracted into two empty directories, and `bash build/build.sh` was run.
Both builds used the default operator and compute-unit lists without setting `MINDIESD_BLAZE_INCLUDE_DIR`. The default list selected 18 operators, including EagleHadamardQuant.

| Blaze retrieval path | Build result |
| --- | --- |
| Official GitCode URL configured by CMake | The container timed out connecting to the Git proxy, and the build exited with code 1 after 3 clone retries. |
| Temporary Git mirror of the official pinned commit | The mirror was specified only through a Git URL rewrite. CMake checked out `cee7d18649df06467384d275aed40f4c33169188` automatically and passed the header check. Both ascend950 kernel targets of Eagle were generated, and the default build of the whole repository exited with code 0. |

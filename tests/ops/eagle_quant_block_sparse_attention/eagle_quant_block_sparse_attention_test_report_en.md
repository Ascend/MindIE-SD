# EQBSA MXFP4 BNSD Rectification Verification

Verified on Ascend 950DT on 2026-12-18. CANN 9.3.0, PyTorch 2.10.0, torch_npu 2.10.0.post7.
The baseline is the target branch at test time `Ascend/MindIE-SD dev@7b5c79b`, and the test group is `b314479` before the merge of PR 967 plus Host, FakeTensor, and test rectifications.
The two versions compiled the plugin and EQBSA operator packages separately. The kernel of the rectified version matches `b314479`. For the retest commands, see [README](README_en.md#mxfp4-bnsd).

## Interface and Accuracy

| Stage | Result | Verification content |
| --- | ---: | --- |
| CPU | 17/17 | Numerical anchors, cross-validation of the two reference implementations, V Scale pairing, scenario filtering, rejection coverage, and resume |
| NPU full small cases | 247/247 | Card 0, regressing each quantization path in synchronous mode, including the 68 MXFP4 cases below |
| NPU MXFP4 dedicated | 68/68 | Card 0, including 12 D and block-shape negative cases, 4 TND negative cases, 2 FakeTensor positive cases, and 50 numerical cases |
| Production accuracy | 8/8 | Card 0, two distributions, two algorithms, and both LSE switch positions |
| Fixed-input stress | 8000/8000 | A separate baseline per scenario, 1000 rounds of bit-for-bit comparison of valid outputs |

MXFP4 accepts only BNSD, D=128, and sparse blocks [128,128]. D=64, [64,128], and [128,512] are all rejected on the host.
The negative cases run in an independent synchronous stream to avoid the queue delaying error reporting. FakeTensor is verified through the registered torch.ops entry.
The maximum exceedance proportion of small-size O is 0.009084%, and the maximum absolute error of visible-row LSE is 1.52588x10⁻⁵.

The production size is Q=[1,32,2304,128], K/V=[1,4,30757,128], O is BF16, and LSE is FP32.
The large-size reference is computed by decoding the actual operator inputs on the same card. With LSE off, only its output metadata is checked, and the bit-for-bit comparison reads only O.

| Distribution | Algorithm | Maximum absolute O error (off / on) | Maximum absolute LSE error (on) | O bit-for-bit identical on/off | Stress mismatch rounds (off / on) |
| --- | --- | ---: | ---: | --- | ---: |
| Normal | APPROX | 0.015625 / 0.015625 | 1.52588x10⁻⁵ | Yes | 0 / 0 |
| Normal | EXP | 0.015625 / 0.015625 | 1.52588x10⁻⁵ | Yes | 0 / 0 |
| Uniform | APPROX | 0.03125 / 0.03125 | 1.90735x10⁻⁵ | Yes | 0 / 0 |
| Uniform | EXP | 0.03125 / 0.03125 | 1.90735x10⁻⁵ | Yes | 0 / 0 |

The cosine similarity of each output is greater than 0.9999999, the norm ratio is within [0.9999998, 1.000004], and no abnormal non-finite values occurred.

## Performance Retest

The production size is as above, with normal input and seed=20260811. The default frequency is used, without locking or downclocking.
Both versions use the same test entry, verifying by scenario the card ID and the SHA-256 of Q/K/V, the scale tensors, the mask, and the prefix tensors.
Each group keeps all 20 valid samples and takes the minimum. The unit in the table is μs, with the round of the first occurrence of the minimum in parentheses.
The duration change is computed as (rectified / target branch − 1). The MXFP4 LSE increment is computed as (rectified on / rectified off − 1).

- The kernel duration takes the Task Duration of `msprof op`. Each round launches one independent process, warming up 2 times and collecting the target kernel once.
- The whole call is additionally wrapped around one registered-operator invocation on the same stream with NPU Events. After 2 warm-ups, 20 timed rounds are measured, each waiting for the end event. Data generation, transfer, and result validation are excluded.
- The two timing types are sampled independently. The same round number denotes the sampling order within each batch, and each version runs in separate batches.

A dash in the table means the configuration was not collected. The baseline does not support the MXFP4 LSE output, and the MXFP8 full and mixed were measured with LSE off only, per the existing entries.

Card 0 ran 24 groups, 20 rounds each, with 480 samples each for the kernel and the whole call. The first baseline collection of MXFP8 no-prefix LSE-off overlapped with the small-case execution; an independent batch retested the whole group of 20 rounds, and the table below uses the retested values.

### Kernel Task Duration

| Sq / Sk | Algorithm or scenario | Card | Baseline LSE off | Baseline LSE on | 967 LSE off | 967 LSE on | Duration change (LSE off) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2304 / 30757 | MXFP4 APPROX | 0 | 716.358 (19) | — | 719.559 (16) | 721.411 (12) | +0.447% |
| 2304 / 30757 | MXFP4 EXP | 0 | 719.477 (18) | — | 718.358 (10) | 717.120 (6) | -0.156% |
| 2304 / 30757 | INT8 | 0 | 1049.661 (19) | 1051.860 (6) | 1049.433 (2) | 1050.486 (17) | -0.022% |
| 2304 / 30757 | MXFP8 no prefix | 0 | 1034.152 (17) | 1031.169 (16) | 1033.608 (5) | 1031.795 (20) | -0.053% |
| 2304 / 30757 | MXFP8 full | 0 | 1033.666 (20) | — | 1033.818 (17) | — | +0.015% |
| 2304 / 30757 | MXFP8 uniform1-128 | 0 | 844.649 (5) | — | 845.146 (4) | — | +0.059% |
| 2304 / 30757 | MXFP8 uniform64-128 | 0 | 1053.563 (4) | — | 1053.426 (7) | — | -0.013% |
| 2304 / 30757 | MXFP8 q128_kv96 | 0 | 996.140 (1) | — | 996.514 (18) | — | +0.038% |
| 2304 / 30757 | MXFP8 q128_kv64-128 | 0 | 802.783 (2) | — | 802.759 (6) | — | -0.003% |

### Whole-Call Event

| Sq / Sk | Algorithm or scenario | Card | Baseline LSE off | Baseline LSE on | 967 LSE off | 967 LSE on | Duration change (LSE off) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2304 / 30757 | MXFP4 APPROX | 0 | 776.811 (18) | — | 777.859 (15) | 787.916 (13) | +0.135% |
| 2304 / 30757 | MXFP4 EXP | 0 | 801.038 (19) | — | 786.428 (19) | 785.915 (18) | -1.824% |
| 2304 / 30757 | INT8 | 0 | 1110.906 (18) | 1115.627 (19) | 1111.308 (11) | 1115.765 (17) | +0.036% |
| 2304 / 30757 | MXFP8 no prefix | 0 | 1089.172 (18) | 1092.572 (17) | 1090.680 (19) | 1093.521 (12) | +0.138% |
| 2304 / 30757 | MXFP8 full | 0 | 1082.587 (9) | — | 1083.099 (14) | — | +0.047% |
| 2304 / 30757 | MXFP8 uniform1-128 | 0 | 899.413 (15) | — | 899.490 (14) | — | +0.009% |
| 2304 / 30757 | MXFP8 uniform64-128 | 0 | 1101.927 (11) | — | 1097.001 (20) | — | -0.447% |
| 2304 / 30757 | MXFP8 q128_kv96 | 0 | 1049.075 (20) | — | 1057.899 (9) | — | +0.841% |
| 2304 / 30757 | MXFP8 q128_kv64-128 | 0 | 862.090 (11) | — | 854.398 (17) | — | -0.892% |

The kernel LSE increments of MXFP4 are APPROX +0.257% and EXP -0.172%.

### APPROX Per-Round Kernel Duration

| Round | Target branch LSE off | Rectified LSE off | Rectified LSE on |
| ---: | ---: | ---: | ---: |
| 1 | 722.651 | 721.989 | 723.945 |
| 2 | 722.157 | 722.383 | 723.536 |
| 3 | 722.588 | 722.637 | 724.042 |
| 4 | 723.142 | 722.608 | 722.289 |
| 5 | 722.721 | 721.382 | 722.763 |
| 6 | 723.249 | 722.642 | 723.453 |
| 7 | 723.827 | 721.853 | 723.628 |
| 8 | 725.433 | 721.169 | 722.793 |
| 9 | 725.463 | 722.559 | 722.942 |
| 10 | 724.713 | 721.902 | 722.800 |
| 11 | 722.672 | 722.382 | 724.463 |
| 12 | 723.467 | 720.237 | **721.411** |
| 13 | 722.999 | 721.957 | 723.664 |
| 14 | 723.766 | 721.706 | 724.102 |
| 15 | 723.965 | 722.944 | 724.175 |
| 16 | 725.801 | **719.559** | 724.872 |
| 17 | 718.401 | 720.014 | 724.128 |
| 18 | 16627.459 | 721.507 | 725.229 |
| 19 | **716.358** | 721.289 | 723.553 |
| 20 | 721.900 | 720.328 | 721.611 |
| Minimum | 716.358 (19) | 719.559 (16) | 721.411 (12) |

Round 18 of the baseline is 16627.459 μs and is kept in the statistics. The minimum change of baseline versus rectified LSE-off is +0.447%, with medians of 723.196 and 721.878 μs respectively. The minimum and the median move in different directions this round, which is not yet sufficient to conclude a stable regression.

### APPROX Per-Round Whole-Call Duration

| Round | Target branch LSE off | Rectified LSE off | Rectified LSE on |
| ---: | ---: | ---: | ---: |
| 1 | 862.385 | 867.076 | 804.489 |
| 2 | 818.719 | 825.948 | 809.868 |
| 3 | 809.575 | 807.307 | 803.511 |
| 4 | 793.762 | 800.927 | 801.225 |
| 5 | 802.005 | 795.306 | 798.487 |
| 6 | 789.169 | 795.752 | 811.983 |
| 7 | 793.234 | 788.818 | 791.573 |
| 8 | 786.874 | 789.426 | 794.617 |
| 9 | 794.281 | 780.413 | 796.484 |
| 10 | 780.419 | 785.795 | 795.829 |
| 11 | 795.224 | 781.855 | 793.583 |
| 12 | 785.149 | 790.799 | 795.538 |
| 13 | 791.201 | 790.522 | **787.916** |
| 14 | 784.667 | 784.475 | 790.864 |
| 15 | 785.868 | **777.859** | 794.032 |
| 16 | 778.363 | 787.827 | 797.906 |
| 17 | 789.812 | 784.942 | 789.705 |
| 18 | **776.811** | 793.669 | 796.157 |
| 19 | 785.918 | 778.043 | 794.639 |
| 20 | 782.910 | 781.682 | 796.568 |
| Minimum | 776.811 (18) | 777.859 (15) | 787.916 (13) |

### Kernel Fluctuation Record

All valid rounds are kept. The table below lists the scenarios where (maximum / minimum − 1) exceeds 10%.

| Scenario | Version | Maximum μs | Round |
| --- | --- | ---: | ---: |
| MXFP4 APPROX off | Target branch | 16627.459 | 18 |
| MXFP8 no prefix on | Target branch | 28208.979 | 18 |
| MXFP8 uniform1-128 off | Target branch | 12369.999 | 2 |

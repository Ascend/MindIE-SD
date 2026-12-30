# MiniMax-H3 Benchmark

This document summarizes the performance test data of MiniMax-H3 on Ascend hardware platforms. For deployment and inference startup, refer to [infer.md](./infer_en.md).

<!-- npu="950" id5 -->
## Atlas 850 SuperPoD (Air-Cooled) (Single Node, 8 Ascend 950PR Cards)

Test environment image: `quay.io/ascend/vllm-omni:nightly-20261122-df1bd5c-a5` (MindIE SD 3.2.0, driver version `25.6.rc3.1`).

The deployment uses a single node with 8 cards (USP8, Ring1, VAE `tile` parallelism of 8), with Cache-DiT disabled and no LoRA. The test requests use 24 FPS and 50 denoising steps, covering T2VA, FL2VA, and Ref2VA configurations at 5, 10, and 15 seconds, with a formal test after warm-up for each item:

- Lossless (BF16): `FLASH_ATTN`.
- Lossy (W8A8F8 + 80% sparse): MXFP8 online weight quantization and `RAINFUSION_ATTN` mixed-precision sparse attention (`precision=mix`, `sparsity=0.8`, `start_step=8`, `end_step=12`).

| Task type | Output resolution | Output frames | Output duration (s) | Optimization configuration | E2E total latency (s) | DiT total latency (s) | DiT per-step latency (s) | DiT executed steps | Text encoding latency (s) | Reference audio/video encoding time (s) | VAE decoding latency (s) | CPU MP4 (s) | Peak memory usage during inference (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 69.019 | 64.696 | 1.294 | 50 | 1.249 | — | 2.548 | 0.44 | 79.674 |
| T2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 206.263 | 199.43 | 3.989 | 50 | 1.227 | — | 4.803 | 0.821 | 80.084 |
| T2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 409.882 | 400.482 | 8.01 | 50 | 1.235 | — | 7.048 | 1.073 | 80.377 |
| FL2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 75.977 | 71.466 | 1.429 | 50 | 1.336 | — | 2.506 | 0.401 | 79.713 |
| FL2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 214.249 | 207.188 | 4.144 | 50 | 1.344 | — | 4.803 | 0.706 | 80.064 |
| FL2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 424.105 | 414.482 | 8.29 | 50 | 1.321 | — | 7.073 | 1.262 | 80.533 |
| Ref2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 220.272 | 208.322 | 4.166 | 50 | 1.669 | 3.57 | 2.545 | 0.402 | 80.084 |
| Ref2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 755.578 | 733.506 | 14.67 | 50 | 2.601 | 6.976 | 4.896 | 0.646 | 80.123 |
| Ref2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 1578.622 | 1546.859 | 30.937 | 50 | 3.763 | 10.426 | 7.183 | 1.024 | 80.631 |
| T2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8 + 80% sparse) | 49.9 | 43.855 | 0.877 | 50 | 1.241 | — | 2.482 | 0.381 | 49.811 |
| T2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8 + 80% sparse) | 128.071 | 116.862 | 2.337 | 50 | 1.226 | — | 4.843 | 0.689 | 50.221 |
| T2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8 + 80% sparse) | 239.449 | 224.182 | 4.484 | 50 | 1.231 | — | 7.075 | 0.918 | 50.553 |
| FL2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8 + 80% sparse) | 54.901 | 48.611 | 0.972 | 50 | 1.333 | — | 2.488 | 0.374 | 49.791 |
| FL2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8 + 80% sparse) | 135.798 | 124.679 | 2.494 | 50 | 1.331 | — | 4.818 | 0.611 | 50.201 |
| FL2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8 + 80% sparse) | 243.95 | 228.291 | 4.566 | 50 | 1.358 | — | 7.093 | 0.927 | 50.67 |
| Ref2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8 + 80% sparse) | 140.521 | 128.569 | 2.571 | 50 | 1.574 | 3.61 | 2.579 | 0.369 | 49.928 |
| Ref2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8 + 80% sparse) | 430.815 | 408.709 | 8.174 | 50 | 2.567 | 7.086 | 4.939 | 0.662 | 50.26 |
| Ref2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8 + 80% sparse) | 857.189 | 822.143 | 16.443 | 50 | 3.688 | 10.471 | 7.231 | 0.861 | 51.168 |
<!-- end id5 -->

## Atlas 650 Server (Single Node, 8 Ascend 950PR Cards)

The vLLM-Omni version is `v0.32.0-a5`.

The deployment uses USP8, Ring1, text-encoding TP8, and VAE `tile` parallelism of 8, with Cache-DiT disabled and no LoRA. The test requests use 24 FPS and 50 denoising steps, covering three configurations of T2VA and Ref2VA at nominal 5 and 15 seconds, with a formal test after warm-up for each item:

- Lossless: DLO and `FLASH_ATTN`.
- Lossy (BF16): MXFP8 online weight quantization and RainFusion BF16 sparse attention, with DLO disabled.
- Lossy (mix): MXFP8 online weight quantization and RainFusion mix mixed-precision sparse attention, with DLO disabled.

Both lossy configurations use `sparsity=0.8`, `start_step=8`, and `end_step=12`.

| Task type | Output resolution | Output frames | Output duration (s) | Optimization configuration | E2E total latency (s) | DiT total latency (s) | DiT per-step latency (s) | DiT executed steps | Text encoding latency (s) | Reference audio/video encoding time (s) | VAE decoding latency (s) | Reference video preprocessing (s) | Post-processing (s) | CPU MP4 (s) | Resident weight memory usage (GB) | Peak memory usage during inference (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2VA | 1344×768 | 124 | 5.17 | Lossless | 89.389 | 84.331 | 1.687 | 50 | 0.329 | — | 3.207 | — | 0.000 | 0.888 | 3.22 | 21.726 |
| T2VA | 1344×768 | 124 | 5.17 | Lossy (BF16) | 57.934 | 53.627 | 1.073 | 50 | 0.078 | — | 2.636 | — | 0.000 | 1.153 | 51.20 | 61.967 |
| T2VA | 1344×768 | 124 | 5.17 | Lossy (mix) | 57.025 | 52.907 | 1.058 | 50 | 0.079 | — | 2.646 | — | 0.000 | 0.954 | 51.20 | 61.994 |
| T2VA | 1344×768 | 362 | 15.08 | Lossless | 464.657 | 452.738 | 9.055 | 50 | 0.354 | — | 8.776 | — | 0.000 | 1.532 | 3.22 | 23.673 |
| T2VA | 1344×768 | 362 | 15.08 | Lossy (BF16) | 276.564 | 265.398 | 5.308 | 50 | 0.072 | — | 8.127 | — | 0.000 | 1.968 | 51.20 | 63.890 |
| T2VA | 1344×768 | 362 | 15.08 | Lossy (mix) | 265.239 | 248.834 | 4.977 | 50 | 0.077 | — | 8.143 | — | 0.000 | 1.930 | 51.20 | 63.890 |
| Ref2VA | 1344×768 | 124 | 5.17 | Lossless | 257.325 | 242.801 | 4.856 | 50 | 0.789 | 4.646 | 3.304 | — | 0.001 | 0.836 | 3.22 | 21.890 |
| Ref2VA | 1344×768 | 124 | 5.17 | Lossy (BF16) | 170.461 | 157.469 | 3.149 | 50 | 0.645 | 4.153 | 2.652 | — | 0.000 | 0.657 | 50.93 | 62.095 |
| Ref2VA | 1344×768 | 124 | 5.17 | Lossy (mix) | 159.724 | 146.356 | 2.927 | 50 | 0.635 | 4.147 | 2.663 | — | 0.000 | 1.068 | 50.93 | 62.153 |
| Ref2VA | 1344×768 | 362 | 15.08 | Lossless | 1757.931 | 1719.482 | 34.390 | 50 | 2.517 | 12.730 | 8.732 | — | 0.003 | 1.572 | 3.22 | 23.926 |
| Ref2VA | 1344×768 | 362 | 15.08 | Lossy (BF16) | 1091.935 | 1054.333 | 21.087 | 50 | 2.237 | 12.388 | 8.117 | — | 0.001 | 2.358 | 50.93 | 65.565 |
| Ref2VA | 1344×768 | 362 | 15.08 | Lossy (mix) | 956.927 | 919.068 | 18.381 | 50 | 2.384 | 12.364 | 8.158 | — | 0.000 | 2.429 | 50.93 | 65.691 |

<!-- npu="910b" id3 -->
## Atlas 800I A2 Inference Server

| Task type | Output resolution | Output frames | Output duration (s) | Optimization configuration | E2E total latency (s) | DiT total latency (s) | DiT per-step latency (s) | DiT executed steps | Text encoding latency (s) | Reference video encoding latency (s) | Reference audio encoding latency (s) | VAE decoding latency (s) | Reference video preprocessing (s) | Post-processing (s) | CPU MP4 (s) | Resident weight memory usage (GB) | Peak memory usage during inference (GB) |
| -------- | -------- | ---- | --------- | ------------ | ------------ | ------------ | -------------- | -------------- | ------------- | ------------- | ----------- | ------------------------ | ------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| T2VA | 1344×768 | 124 | 5 | Lossless | 150.06 | 139.9 | 2.85 | 49 | 0.83 | — | — | 6.76 | — | 0.462 | 1.18 | 2.97 | 24.7 |
| T2VA | 1344×768 | 362 | 15 | Lossless | 786.239 | 761.357 | 15.53 | 49 | 1.196 | — | — | 15.87 | — | 1.977 | 2.95 | 2.97 | 36.21 |
| T2VA | 1344×768 | 124 | 5 | Lossy | 108.1 | 95.85 | 1.95 | 49 | 0.9 | — | — | 6.73 | — | 0.745 | 1.04 | 2.55 | 22.47 |
| T2VA | 1344×768 | 362 | 15 | Lossy | 552.51 | 526.041 | 10.73 | 49 | 1.28 | — | — | 16.07 | — | 1.903 | 3.76 | 2.55 | 35.11 |
| Ref2VA | 1344×768 | 124 | 5 | Lossless | 474.89 | 421.678 | 8.6 | 49 | 2.42 | 13.31 | 0.38 | 6.469 | 3.94 | 0.489 | 1.157 | 3.4 | 23.45 |
| Ref2VA | 1344×768 | 362 | 15 | Lossless | 3414.184 | 3336.981 | 68.08 | 49 | 6.48 | 30.85 | 0.59 | 15.8 | 12.59 | 1.988 | 3.08 | 3.4 | 36.28 |
| Ref2VA | 1344×768 | 124 | 5 | Lossy | 380.915 | 326.495 | 6.66 | 49 | 2.47 | 13.48 | 0.38 | 6.36 | 4.68 | 0.591 | 1.217 | 2.55 | 22.57 |
| Ref2VA | 1344×768 | 362 | 15 | Lossy | 2332.041 | 2249.63 | 45.89 | 49 | 6.33 | 35.1 | 0.59 | 15.72 | 11.07 | 1.345 | 2.3 | 2.55 | 35.58 |
<!-- end id3 -->

<!-- npu="A3" id4 -->
## Atlas 800I A3 SuperPoD Server

Test environment image: `mindiesd:v3.3.0-A3-ubuntu22.04-py3.12-arm64` (vLLM-Omni `0.34.0rc2.dev446+g4e007c8ad.npu`, MindIE SD 3.2.0, driver version `26.2.rc1`).

The deployment uses a single node with 8 cards (USP8, Ring1, text-encoding TP8, DLO, and VAE `tile` parallelism of 8), with Cache-DiT disabled and no LoRA. The test requests use 24 FPS and 50 denoising steps, covering T2VA, FL2VA, and Ref2VA configurations at 5, 10, and 15 seconds (Ref2VA uses a 5-second reference video in all cases), with a formal test after warm-up for each item:

- Lossless (BF16): `FLASH_ATTN` (`MINDIE_SD_FA_TYPE="ascend_laser_attention"`).
- Lossy (INT8 + 80% sparse): INT8 online weight quantization and `RAINFUSION_ATTN` block-sparse attention (`sparsity=0.8`, `start_step=12`).

| Task type | Output resolution | Output frames | Output duration (s) | Optimization configuration | E2E total latency (s) | DiT total latency (s) | DiT per-step latency (s) | DiT executed steps | Text encoding latency (s) | Reference audio/video encoding time (s) | VAE decoding latency (s) | CPU MP4 (s) | Peak memory usage during inference (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 139.481 | 132.892 | 2.658 | 50 | 1.172 | — | — | — | 19.316 |
| T2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 371.435 | 361.726 | 7.235 | 50 | 1.171 | — | — | — | 19.297 |
| T2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 728.526 | 716 | 14.32 | 50 | 1.171 | — | — | — | 19.297 |
| FL2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 150.169 | 142.912 | 2.858 | 50 | 1.212 | — | — | — | 19.219 |
| FL2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 391.066 | 380.589 | 7.612 | 50 | 1.241 | — | — | — | 19.26 |
| FL2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 742.454 | 729.011 | 14.58 | 50 | 1.231 | — | — | — | 19.338 |
| Ref2VA | 1344×768 | 124 | 5 | Lossless (BF16) | 455.489 | 437.403 | 8.748 | 50 | 1.753 | 8.766 | — | — | 19.395 |
| Ref2VA | 1344×768 | 243 | 10 | Lossless (BF16) | 844.182 | 822.09 | 16.442 | 50 | 1.756 | 8.608 | — | — | 19.375 |
| Ref2VA | 1344×768 | 362 | 15 | Lossless (BF16) | 1339.204 | 1314.903 | 26.298 | 50 | 1.676 | 8.259 | — | — | 19.434 |
| T2VA | 1344×768 | 124 | 5 | Lossy (INT8 + 80% sparse) | 98.267 | 92.29 | 1.846 | 50 | 1.122 | — | — | — | 18.576 |
| T2VA | 1344×768 | 243 | 10 | Lossy (INT8 + 80% sparse) | 248.779 | 239.659 | 4.793 | 50 | 1.113 | — | — | — | 18.576 |
| T2VA | 1344×768 | 362 | 15 | Lossy (INT8 + 80% sparse) | 477.009 | 464.983 | 9.3 | 50 | 1.095 | — | — | — | 18.557 |
| FL2VA | 1344×768 | 124 | 5 | Lossy (INT8 + 80% sparse) | 112.496 | 106.078 | 2.122 | 50 | 1.148 | — | — | — | 18.479 |
| FL2VA | 1344×768 | 243 | 10 | Lossy (INT8 + 80% sparse) | 276.742 | 267.145 | 5.343 | 50 | 1.162 | — | — | — | 18.615 |
| FL2VA | 1344×768 | 362 | 15 | Lossy (INT8 + 80% sparse) | 505.559 | 492.959 | 9.859 | 50 | 1.152 | — | — | — | 18.596 |
| Ref2VA | 1344×768 | 124 | 5 | Lossy (INT8 + 80% sparse) | 374.518 | 357.209 | 7.144 | 50 | 1.645 | 7.92 | — | — | 18.535 |
| Ref2VA | 1344×768 | 243 | 10 | Lossy (INT8 + 80% sparse) | 629.011 | 608.543 | 12.171 | 50 | 1.647 | 8.148 | — | — | 18.596 |
| Ref2VA | 1344×768 | 362 | 15 | Lossy (INT8 + 80% sparse) | 976.638 | 953.268 | 19.065 | 50 | 1.623 | 7.811 | — | — | 18.693 |

>[!NOTE] Note
>
> This round of vLLM-Omni (0.34.0 and later) enables `preencode_mp4=true` by default, which fuses VAE decoding and CPU MP4 encoding concurrently through the `MiniMaxH3Pipeline.decode_to_mp4` pipeline and counts them into the E2E total latency, and no longer reports the two sub-metrics separately. Therefore, the `*VAE decoding latency (s)*` and `*CPU MP4 (s)*` columns in the table are filled with `—`. Estimated total time of the streaming fused stage: about 4.4-5.4 s for T2VA/FL2VA at 5 seconds, about 7.4-8.5 s at 10 seconds, and about 10.6-11.3 s at 15 seconds; about 7.5-7.7 s for Ref2VA at 5 seconds, about 10.6-11.6 s at 10 seconds, and about 13.9-14.3 s at 15 seconds. Measured with streaming disabled (T2VA 5 s BF16, `preencode_mp4=false`): VAE decoding 5.448 s, CPU MP4 encoding 1.197 s, and end-to-end inference 149.733 s (about 9.26 s slower than the default streaming mode).
<!-- end id4 -->

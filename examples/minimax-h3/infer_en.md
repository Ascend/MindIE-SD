# MiniMax-H3

This document describes how to deploy and run inference with MiniMax-H3 on Ascend NPUs, covering environment preparation, service startup, request sending, training-assisted inference, and benchmark results. It is intended for developers who deploy and tune the model on Atlas 800I A2/A3 and 950PR&950DT products.

## 1. Overview

On August 3, 2026, MiniMax officially open-sourced MiniMax-H3, a general omni-modal generation model with 33B parameters that covers workflows such as text-to-audio-video (T2VA), first/last frame to audio-video (FL2VA), and multimodal reference to audio-video (Ref2VA). The model uniformly understands multimodal context such as text, images, video, and audio, and generates native dual-channel audio-video with up to 15 seconds of 2K output, showing strong controllable generation capabilities in scenarios such as instruction following, brand and text rendering, and video motion transfer.

## 2. Environment Preparation

### 2.1 Model Weights

MiniMax-H3: [Download the model weights](https://huggingface.co/MiniMaxAI/MiniMax-H3)

```bash
export MODEL=/path/to/MiniMax-H3
hf download MiniMaxAI/MiniMax-H3 --local-dir "${MODEL}"
```

After downloading, the weights directory structure should be as follows:

```text
MiniMax-H3/
├── FL2VA/          # Weights shared by the T2VA/FL2VA tasks
├── Ref2VA/         # Weights for the Ref2VA task
└── model_index.json
```

### 2.2 Deployment Environment

#### 2.2.1 Official Docker Image

You can deploy by downloading the officially released vLLM-Omni Docker image from the [vLLM-Omni image repository](https://quay.io/repository/ascend/vllm-omni?tab=tags). The official image already has the matching vLLM / vLLM-Ascend / vLLM-Omni installed. The procedure is as follows, using the Ascend 950PR series as an example:

<details>
<summary>Pull image and create container commands</summary>

```bash
# Pull the Ascend 950PR series image; the latest version is recommended
docker pull quay.io/ascend/vllm-omni:v0.34.0-a5

# Create the container
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a5
export CONTAINER_NAME=h3

docker run -it -u root --name ${CONTAINER_NAME} \
  --shm-size=2000g \
  --net=host \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3 \
  --device /dev/davinci4 \
  --device /dev/davinci5 \
  --device /dev/davinci6 \
  --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /dev/log:/dev/log \
  -v /home:/home \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  ${IMAGE} \
  /bin/bash
```

</details>

>[!NOTE] Note
>
> If the host (such as Atlas 350 or certain Ascend 950 platforms) does not have `/dev/ummu` or `/dev/uburma`, remove the corresponding `--device` flags; for Atlas 800I A2 / A3 series, replace `--device /dev/ummu` and `--device /dev/uburma` with `--device /dev/devmm_svm`; if the host does not use `ascend-docker-runtime` and the container cannot access NPUs, add the `--privileged=true` flag when starting the container.

#### 2.2.2 Install MindIE SD [Optional]

If `mindiesd` is not installed in the official image or needs to be upgraded, refer to the [MindIE SD Installation Guide](../../docs/en/installation.md#source-build).

#### 2.2.3 Install the Latest vLLM-Omni [Optional]

If you want to try the latest vLLM-Omni, refer to the following instructions:

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -e . --no-build-isolation -i https://mirrors.aliyun.com/pypi/simple
```

## 3. Starting the Service

T2VA and FL2VA share the same model weights, while Ref2VA uses a different set of weights. Pass the **--task-type** argument when starting the service to specify the task type and load the corresponding weights. All other environment variables and CLI arguments are shared across T2VA/FL2VA/Ref2VA. If omitted, only the T2VA/FL2VA weights are loaded by default.

Start the T2VA/FL2VA service:

```bash
--task-type fl2va
```

Start the Ref2VA service:

```bash
--task-type ref2va
```

<!-- npu="950" id2 -->
### 3.1 950PR&950DT products

Below are the 8-card launch commands adapted for 950PR&950DT products, using 8-card USP, VAE `tile` parallelism, and layerwise offloading for `text_encoder` only via `--diffusion-offload-config` (without DLO).
The recommended lossless optimization section enables only lossless optimizations (fused operators and a high-performance Flash Attention backend).
The recommended lossy optimization section builds on the lossless configuration by adding DiT sparse Flash Attention and online MXFP8 quantization. Additional optional lossy optimizations are also provided below.

#### 3.1.1 Recommended Lossless (BF16) Configuration

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}' \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-backend FLASH_ATTN
```

#### 3.1.2 Recommended Lossy (W8A8F8+80% Sparse) Configuration

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}' \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":8,"end_step":12}}}' \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}'
```

<!-- end id2 -->

<!-- npu="A3,910b" id1 -->
### 3.2 Atlas 800I A2 Inference Server / Atlas 800I A3 Supernode Server

Below are the 8-card launch commands adapted for Atlas 800I A2 / Atlas 800I A3 servers, using 8-card USP, 8-card text encoder TP, distributed layerwise offloading (DLO), and VAE `tile` parallelism.
The recommended lossless optimization section enables only lossless optimizations (fused operators and a high-performance Flash Attention backend). The recommended lossy optimization section builds on the lossless configuration by adding DiT sparse Flash Attention and online INT8 quantization. Additional optional lossy optimizations are also provided below.

#### 3.2.1 Recommended Lossless (BF16) Configuration

<details>
<summary>Atlas 800I A2/A3 Recommended Lossless (BF16) Configuration</summary>

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-distributed-layerwise-offload \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-backend FLASH_ATTN
```

</details>

#### 3.2.2 Recommended Lossy (INT8+80% Sparse) Configuration

<details>
<summary>Atlas 800I A2/A3 Recommended Lossy (INT8+80% Sparse) Configuration</summary>

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-distributed-layerwise-offload \
  --enable-diffusion-pipeline-profiler \
  --diffusion-quantization-config '{"transformer":{"method":"int8"}}' \
  --diffusion-attention-config '{"default": {"backend": "RAINFUSION_ATTN",
      "block_sparse": {"sparsity": 0.8, "start_step": 12}}}'
```

</details>

#### 3.2.3 A3 Lite (16 die) YAML Deployment

Use vLLM-Omni image `quay.io/ascend/vllm-omni:v0.34.0-a3` or a newer `-a3` image. Starting from vLLM-Omni v0.34.0-a3, vLLM-Omni ships the three-stage deployment YAML used in this section. Set `DEPLOY_CONFIG` in the command below to the YAML file path inside the container.
[Deployment YAML](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml)

The following command starts the T2VA / FL2VA service and overrides the NPU memory utilization of Stage 0 to `0.4`.

<details>
<summary>A3 Lite (16 die) YAML deployment command</summary>

```bash
export MODEL=/path/to/MiniMax-H3
export DEPLOY_CONFIG=/path/to/minimax_h3_disaggregated_16card_agkv2.yaml
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=80000
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=36000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE=ascend_laser_attention
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export MIMALLOC_PURGE_DELAY=0

vllm serve "${MODEL}" \
  --omni --host 127.0.0.1 --port "${PORT}" \
  --task-type fl2va \
  --deploy-config "${DEPLOY_CONFIG}" \
  --stage-overrides '{"0":{"gpu_memory_utilization":0.4}}' \
  --stage-init-timeout 1800 --init-timeout 1800
```

</details>

This YAML uses AllGather-KV 2; do not combine it with the `RAINFUSION_ATTN` configuration above.

<!-- end id1 -->

### 3.3 Other Optional Performance Optimization: Enabling Cache-DiT

Append the following arguments to the end of the recommended launch command for your hardware to enable DiT block caching and TaylorSeer extrapolation (keep all environment variables and other launch arguments unchanged):

```bash
  --cache-backend cache_dit \
  --enable-cache-dit-summary \
  --cache-config '{"Fn_compute_blocks":2,"Bn_compute_blocks":1,"max_warmup_steps":4,"residual_diff_threshold":0.4,"max_continuous_cached_steps":4,"enable_taylorseer":true,"taylorseer_order":2}'
```

## 4. Sending Requests

### 4.1 T2VA (Text-to-Audio-Video)

<details>
<summary>T2VA request command</summary>

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'width=1344' \
  -F 'height=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=1101" \
  -F 'extra_params={"task":"t2va","duration":5.0}' \
  -o "t2va.mp4"
```

</details>

### 4.2 FL2VA (First/Last Frame-to-Audio-Video)

<details>
<summary>FL2VA request command</summary>

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""
export FIRST_FRAME=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=1101" \
  -F "input_references=@${FIRST_FRAME};type=image/png" \
  -F 'extra_params={"task":"fl2va","duration":5.0}' \
  -o "fl2va.mp4"
```

</details>

FL2VA controls the short edge length via `short_edge`, while the aspect ratio is determined by `aspect_ratio` or the first-frame image.

### 4.3 Ref2VA (Reference Video/Audio-to-Audio-Video)

<details>
<summary>Ref2VA request command</summary>

```bash
# Text + reference video to audio-video
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""
export VIDEO_REF=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=2101" \
  -F 'extra_params={"task":"ref2va","duration":5.0}' \
  -F "input_references=@${VIDEO_REF};type=video/mp4" \
  -o "ref2va.mp4"
```

</details>

## 5. Training-Assisted Inference Acceleration

MiniMax-H3 provides FlashGen four-step inference, SLA sparse attention and native C7 W4A4 quantization. These features can be configured separately or combined as required.

| Feature | Inference behavior | Usage |
| --- | --- | --- |
| FlashGen four-step LoRA | Load the task-specific LoRA and four-step sampling schedule for T2VA, FL2VA or Ref2VA | [Four-step online LoRA](./flashgen-sla-qat.md#flashgen-4-步在线-lora) |
| SLA sparse attention | Use a BF16 or FP8 sparse branch in the main DiT and retain BF16 linear correction; text/audio prefix KV protection defaults to off and requires a supported layout | [SLA configuration](./flashgen-sla-qat.md#配置-sla) / [Prefix KV protection](./flashgen-sla-qat.md#可选保护文本与音频前缀) |
| Native C7 W4A4 | Load an offline-merged floating transformer, encode weights and activations with C7 and execute native FP4 matrix multiplication | [C7 W4A4 configuration](./flashgen-sla-qat.md#配置原生-c7-w4a4) |
| W4A4 + FP8 SLA | Use W4A4 linear layers with an FP8 SLA sparse branch and BF16 linear correction | [Combined inference startup](./flashgen-sla-qat.md#启动推理服务) |

SLA does not require four-step inference; denoising steps and the sampling schedule must match the checkpoint. See the [FlashGen, SLA and QAT inference guide](./flashgen-sla-qat.md) for model preparation, offline LoRA merging, complete serving commands, requests and execution checks.

## 6. Benchmark

### 6.1 Atlas 850 Air-Cooled Supernode (Single-Node 8-Card Ascend 950PR)

Test environment image: `quay.io/ascend/vllm-omni:nightly-20261122-df1bd5c-a5` (MindIE SD 3.2.0, driver version `25.6.rc3.1`).

Deployment uses single-node 8-card parallelism (USP8, Ring1, VAE `tile` parallel size 8) with Cache-DiT disabled and no LoRA. Test requests use 24 fps and 50 denoising steps across T2VA, FL2VA, and Ref2VA for 5s, 10s, and 15s durations. Formal measurements are recorded after warmup for each configuration:

- Lossless (BF16): `FLASH_ATTN`.
- Lossy (W8A8F8+80% Sparse): MXFP8 online weight quantization and `RAINFUSION_ATTN` mixed-precision sparse attention (`precision=mix`, `sparsity=0.8`, `start_step=8`, `end_step=12`).

| Task | Resolution | Frames | Duration (s) | Optimization | E2E Latency (s) | DiT Total (s) | DiT Step (s) | Steps | Text Encode (s) | Ref A/V Encode (s) | VAE Decode (s) | CPU MP4 (s) | Peak Memory (GB) |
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
| T2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8+80% Sparse) | 49.9 | 43.855 | 0.877 | 50 | 1.241 | — | 2.482 | 0.381 | 49.811 |
| T2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8+80% Sparse) | 128.071 | 116.862 | 2.337 | 50 | 1.226 | — | 4.843 | 0.689 | 50.221 |
| T2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8+80% Sparse) | 239.449 | 224.182 | 4.484 | 50 | 1.231 | — | 7.075 | 0.918 | 50.553 |
| FL2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8+80% Sparse) | 54.901 | 48.611 | 0.972 | 50 | 1.333 | — | 2.488 | 0.374 | 49.791 |
| FL2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8+80% Sparse) | 135.798 | 124.679 | 2.494 | 50 | 1.331 | — | 4.818 | 0.611 | 50.201 |
| FL2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8+80% Sparse) | 243.95 | 228.291 | 4.566 | 50 | 1.358 | — | 7.093 | 0.927 | 50.67 |
| Ref2VA | 1344×768 | 124 | 5 | Lossy (W8A8F8+80% Sparse) | 140.521 | 128.569 | 2.571 | 50 | 1.574 | 3.61 | 2.579 | 0.369 | 49.928 |
| Ref2VA | 1344×768 | 243 | 10 | Lossy (W8A8F8+80% Sparse) | 430.815 | 408.709 | 8.174 | 50 | 2.567 | 7.086 | 4.939 | 0.662 | 50.26 |
| Ref2VA | 1344×768 | 362 | 15 | Lossy (W8A8F8+80% Sparse) | 857.189 | 822.143 | 16.443 | 50 | 3.688 | 10.471 | 7.231 | 0.861 | 51.168 |

For performance benchmark data on additional Ascend hardware platforms, see [benchmark.md](./benchmark.md).

## 7. Roadmap

- Distributed sparse attention and quantized communication are currently being integrated.
- Additional performance optimizations for MiniMax-H3 are continuously being updated; stay tuned.

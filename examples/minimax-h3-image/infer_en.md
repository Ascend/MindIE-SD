# MiniMax-H3-Image

## Introduction

MiniMax-H3-Image is the image generation/editing model of the MiniMax-H3 family, open-sourced in November 2026. The model merges text-to-image (t2i) and reference-image editing (edit) into a single checkpoint: the DiT keeps the 33.1B single-stream structure of the H3 video model with the audio branch removed, and the text encoder directly reuses the unmodified Qwen3-VL of MiniMax-H3.
This document provides the inference deployment configuration of MiniMax-H3-Image on Ascend.

## Supported Machine Models

- Atlas 800I A2 inference server (1/2/4/8 cards)
- Atlas 800T A3 SuperPoD server (1/2/4/8 cards)
- Atlas 350 accelerator card (1/2/4/8 cards)

## Environment Preparation

### Model Weights

MiniMax-H3-Image: [download the model weights](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)

A complete download of MiniMax-H3-Image includes the `text_encoder/` directory. The encoder source recorded in `model_index.json` is `MiniMaxAI/MiniMax-H3`, with `text_encoder` as the subdirectory.

```bash
export MODEL=/path/to/MiniMax-H3-Image

# ModelScope download
modelscope download --model MiniMax/MiniMax-H3-Image \
  --local_dir "${MODEL}" --max-workers 8
```

After the download, the weights directory structure should be as follows:

```text
MiniMax-H3-Image/
├── model_index.json
├── pdd_config.json                 # 6-step distilled sigma schedule
├── pdd_fused_heads.safetensors     # Per-step output heads
├── processor/  tokenizer/          # Qwen3-VL tokenizer/processor
├── transformer/                    # DiT, 12 shards, BF16, about 61.7 GiB
├── vae/                            # Image VAE, FP32, about 2.2 GiB
└── text_encoder/                   # Qwen3-VL text encoder
```

If `text_encoder/` was excluded during the download, link `${MODEL}/text_encoder` to an existing text encoder directory of the same version.

### Deployment Environment

#### Official Docker Image

MiniMax-H3-Image has been adapted since vLLM-Omni 0.33, and later vLLM-Omni versions will keep updating and maintaining support. Select an official image that matches your machine model and includes vLLM-Omni 0.33 or later from the [vLLM-Omni image repository](https://quay.io/repository/ascend/vllm-omni?tab=tags):

| Applicable product | Image tag |
| --- | --- |
| Atlas 800I A2 inference server | `quay.io/ascend/vllm-omni:v0.34.0` |
| Atlas 800T A3 SuperPoD server | `quay.io/ascend/vllm-omni:v0.34.0-a3` |
| Atlas 350 accelerator card | `quay.io/ascend/vllm-omni:v0.34.0-a5` |

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a3
export CONTAINER_NAME=h3-image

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
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /home:/home \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  ${IMAGE} \
  /bin/bash
```

> [!NOTE] Note
>
> - Add `--privileged=true` when starting the container to obtain NPU access.
> - The Atlas 350 accelerator card has no `/dev/devmm_svm` device; remove that mapping when creating the container. Keep `/dev/davinciN` according to the number of visible cards.
> - For the Atlas 350 accelerator card, also add `-v /usr/local/Ascend/driver/topo:/usr/local/Ascend/driver/topo`.

#### Install the Latest vLLM-Omni (Optional)

Model support for MiniMax-H3-Image was introduced upstream in vLLM-Omni ([vllm-project/vllm-omni#10120](https://github.com/vllm-project/vllm-omni/pull/10120)). If the image bundles an older version, install the latest source code inside the container:

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -e . --no-build-isolation -i https://mirrors.aliyun.com/pypi/simple
```

#### Install MindIE SD (Optional)

If mindiesd is not installed in the official image, install it through pip as follows:

```bash
pip install mindiesd
```

## Start the Service

This document lists only the 1-card and 8-card reference configurations. For a 2- or 4-card deployment, adjust `--num-gpus`, `--usp`, `--tensor-parallel-size`, and `--text-encoder-tp-size` according to the actual card count and parallelism method, and adjust the offload configuration according to the memory requirements.
The request method is identical for all three machine models; see [Send Requests](#send-requests).

### Atlas 800T A3 / Atlas 800I A2

#### Atlas 800T A3 / Atlas 800I A2, 1 Card

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
```

#### Atlas 800T A3 8-Die / Atlas 800I A2, 8 Cards

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 8 --tensor-parallel-size 8 --usp 1 --text-encoder-tp-size 8
```

### Atlas 350 Accelerator Card

#### Atlas 350 Accelerator Card, 1 Card

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 1 \
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}'
```

#### Atlas 350 Accelerator Card, 8 Cards

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port 18089 \
  --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --enforce-eager --num-gpus 8 --usp 8 --text-encoder-tp-size 8
```

## Send Requests

### Text-to-Image

```bash
curl -fsS http://127.0.0.1:18089/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"MiniMaxAI/MiniMax-H3-Image",
    "prompt":"Documentary photograph of a lighthouse keeper on a cliff at dawn, Kodak Portra 400",
    "size":"2048x2048",
    "seed":42,
    "response_format":"b64_json"
  }' | jq -er '.data[0].b64_json' | base64 -d > t2i-2048.png
```

### Reference Image Editing

```bash
ASSETS=/path/to/MiniMax-H3-Image/examples

curl -fsS http://127.0.0.1:18089/v1/images/edits \
  -F 'model=MiniMaxAI/MiniMax-H3-Image' \
  -F "image=@$ASSETS/reference1.png;type=image/png" \
  -F "prompt=<$ASSETS/prompt.edit.txt" \
  -F 'size=4096x4096' \
  -F 'seed=1234' -F 'generator_device=cpu' \
  -F 'response_format=b64_json' -F 'output_format=png' \
  | jq -er '.data[0].b64_json' | base64 -d > edit-4096.png
```

`prompt=<file` reads the prompt from a file. Reference images correspond to `Picture 1`, `Picture 2`, and so on in upload order, with at most 9 images per request.

### Request Parameter Description

| Parameter | Type | Required | Description |
| --- | --- | --- | --- |
| `prompt` | `str` | Yes | Detailed English description of the entire image; content beyond 4096 tokens is truncated |
| `size` | `str` | Yes | `*width x height*`; both dimensions must be multiples of 32, and the returned image size exactly matches the request |
| `image` | `file` | Edit only | Reference images, one `image` field per file, 1 to 9 images; upload order corresponds to `Picture 1`, `Picture 2`, and so on |
| `seed` | `int` | Recommended | Random seed |
| `generator_device` | `str` | Recommended | When set to `cpu`, the initial noise is identical across machines |
| `response_format` | `str` | Recommended | `b64_json`; the image is in `data[0].b64_json` |
| `output_format` | `str` | Optional | `png` (default) or `jpeg` |
| `extra_args.min_generation_area` | `int` | Optional | Minimum generation canvas area (pixels), from 32² to 4096², default 4194304 (2048x2048); a smaller `size` is generated on a larger canvas at the same aspect ratio and then scaled back to the target size |
| `num_inference_steps` | `int` | Optional | Omit or set to `6`; other values are rejected |
| `guidance_scale` | `float` | Optional | Omit or set to `1`; other values are rejected (the model is CFG-distilled) |
| `negative_prompt` | `str` | Not supported | The request is rejected |

### Input and Output Sizes

The effective working range of the model is about 4MP to 20MP, with the best results near 16MP. The official 16MP sizes are as follows:

| Aspect ratio | Size (width x height) |
| --- | --- |
| 1:1 | 4096x4096 |
| 4:3 / 3:4 | 4736x3552 / 3552x4736 |
| 3:2 / 2:3 | 5024x3360 / 3360x5024 |
| 16:9 / 9:16 | 5472x3072 / 3072x5472 |
| 21:9 | 6272x2688 |

vLLM-Omni accepts any `WIDTHxHEIGHT` in which both dimensions are multiples of 32 and returns that size as is, so all the official sizes above can be used directly. `t2i` and `edit` use the same size rules.

| Aspect ratio | Size | 32-pixel aligned | vLLM-Omni |
| --- | --- | --- | --- |
| 1:1 | 4096x4096 | Yes | Supported |
| 4:3 | 4736x3552 | Yes | Supported |
| 3:4 | 3552x4736 | Yes | Supported |
| 3:2 | 5024x3360 | Yes | Supported |
| 2:3 | 3360x5024 | Yes | Supported |
| 16:9 | 5472x3072 | Yes | Supported |
| 9:16 | 3072x5472 | Yes | Supported |
| 21:9 | 6272x2688 | Yes | Supported |

Requests smaller than 2048x2048 are first generated at the same aspect ratio on a canvas of at least 2048x2048 (with edges aligned to 32 pixels), and then scaled to the target size with LANCZOS on the device. For example, when `1024x1024` is requested, the output is exactly 1024x1024. You can adjust the canvas lower bound through `extra_args.min_generation_area`. For editing requests, requesting the canvas size directly is recommended to skip the final scaling and keep the best alignment with the reference images.

## Verification

Confirm that the service has loaded the model:

```bash
curl -s http://127.0.0.1:18089/v1/models | jq -r '.data[].id'
# MiniMaxAI/MiniMax-H3-Image
```

The generated image is in `data[0].b64_json` of the response; after base64 decoding, the PNG dimensions should exactly match the requested `WIDTHxHEIGHT`.

## Performance

### Atlas 350 Accelerator Card Performance Tests

Client-side end-to-end latency, measured until the complete HTTP response is received. For the first three columns, the value is the median of three requests after one warm-up per case; Edit 4096² is a single request. T2I uses the lighthouse prompt, seed 42, and the default minimum generation area (1024² is generated on a 2048² canvas and then scaled); editing uses the released 1024² reference image with a structured prompt, CPU generator, and seed 1234.

| Profile | T2I 1024² | T2I 2048² | Edit 2048² | Edit 4096² | Peak HBM/NPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 cards, Ulysses SP4, text encoder TP4, fully resident | 1.52 s | 1.49 s | 2.47 s | 8.56 s | 85.61 GiB |
| 2 cards, Ulysses SP2, text encoder TP2, DiT DLO AllGather | 6.45 s | 6.45 s | 7.27 s | 18.89 s | 39.65 GiB |
| 1 card, DiT layer-wise offload | 7.79 s | 7.76 s | 8.36 s | 31.10 s | 64.20 GiB |

### Atlas 800I A2 Performance Tests

The test cases are the same as those of the Atlas 350 accelerator card.

| Profile | T2I 1024² | T2I 2048² | Edit 2048² | Edit 4096² | Peak HBM/NPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 cards, DiT TP4, weights resident | 5.28 s | 4.98 s | 7.75 s | 24.66 s | 39.10 GiB |
| 2 cards, Ulysses SP2, DiT DLO AllGather | 16.14 s | 16.09 s | 18.72 s | 55.83 s | 38.44 GiB |
| 1 card, DiT + text encoder layer-wise offload | 24.54 s | 24.86 s | 26.04 s | 98.19 s | 12.69 GiB |

## Supported Optimizations

| Optimization | Enabling configuration |
| --- | --- |
| DiT USP parallelism | `--num-gpus N --usp N` |
| DiT TP parallelism | `--num-gpus N --tensor-parallel-size N --usp 1` |
| Text encoder TP parallelism | `--text-encoder-tp-size N` |
| DiT DLO | `--diffusion-offload-config '{"mode":"layer","components":["dit"]}'` (add `"layer_options":{"dit":{"weight_transfer":"allgather"}}` on multiple cards) |
| Text encoder DLO | `--diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'` (add `"layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}` on multiple cards) |
| VAE tile parallelism | Enabled by default on multiple cards (`additional_config.vae_tile_parallel`) |

## Roadmap

Fused operators, sparse attention, quantization, and cache optimizations for MiniMax-H3-Image are being continuously adapted. Stay tuned.

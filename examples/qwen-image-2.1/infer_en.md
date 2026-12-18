# Qwen-Image-2.1

## Overview

Qwen-Image-2.1 is an image generation model that covers workflows such as text-to-image (T2I) and reference image editing (I2I). The model uses Qwen3-VL to encode text and reference images, generates images through a single-stream DiT, and uses a VAE to encode reference images and decode the generated images. Text-to-image and reference image editing share the same model weights and the same inference service.

## Typical specifications and recommended configurations

Use the Qwen-Image-2.1 base weights with `FLASH_ATTN` and eager enabled throughout. Typical use cases are 1024×1024 text-to-image, 1024×1024 single-reference editing, 2048×2048 single-reference editing, and 2048×2048 ten-reference editing. Each request is fixed at 50 steps, `true_cfg_scale=1.0`, and `seed=42`, and outputs one PNG per request.

| Platform | Cards | Parallel configuration | Precision | CPU offload | Use case |
| --- | ---: | --- | --- | --- | --- |
| 950PR&950DT products | 1 | TP1, SP1 | BF16 / Linear MXFP8 / W8A8F8 | Off | Single-card text-to-image and editing; for ten-reference images, select based on the measured memory of the corresponding platform |
| 950PR&950DT products | 4 | TP1, SP4 | BF16 / Linear MXFP8 | Off | Text-to-image and editing with latency requirements; each card must hold the full DiT weights |
| Atlas 850 SuperPoD (Air-Cooled) (Ascend 950PR) | 1 | TP1, SP1 | BF16 / Linear MXFP8 / W8A8F8 | Off | Single-card text-to-image and editing; for ten-reference images, select based on measured peak memory |
| Atlas 850 SuperPoD (Air-Cooled) (Ascend 950PR) | 4 | TP1, SP4 | BF16 / Linear MXFP8 | Off | Single-image and ten-reference editing; for the measured data of the four-card configuration, see the Benchmark |
| Atlas 800I A2 | 1 | TP1, SP1 | BF16 / INT8 | Off | 1024×1024 text-to-image and single-reference editing; 2048×2048 single-reference editing requires verifying peak memory |
| Atlas 800I A2 | 4 | TP1, SP4 | BF16 | Off | Text-to-image and single-reference editing with latency requirements |
| Atlas 800I A2 | 1 | TP1, SP1 | BF16 | On | Used when memory is constrained; 2048×2048 ten-reference editing has been completed |
| Atlas 800I A3 | — | — | — | — | Online performance is pending measurement in this round; for a deployment example, see the Start the service section |

The Atlas 850 SuperPoD (Air-Cooled) uses the image and startup examples of the 950PR&950DT products section below; memory is assessed from the whole-machine test results recorded separately in the [Benchmark](#benchmark). For the Atlas 800I A2, 2048×2048 ten-reference editing hits OOM in all of BF16 SP1, BF16 SP4, and INT8 SP1 when CPU offload is off.

## Environment preparation

### Model weights

Qwen-Image-2.1: [Download model weights](https://huggingface.co/Qwen/Qwen-Image-2.1).

Download the complete model directory:

```bash
export MODEL=/path/to/Qwen-Image-2.1
hf download Qwen/Qwen-Image-2.1 --local-dir "${MODEL}"
```

The main directory structure after download is as follows:

```text
Qwen-Image-2.1/
├── text_encoder/       # Qwen3-VL weights for encoding text and reference images
├── transformer/        # DiT weights for image generation
├── vae/                # Weights for image encoding and decoding
├── processor/          # Configuration for text and image preprocessing
├── scheduler/          # Denoising scheduler configuration
└── model_index.json    # Model component configuration
```

When the service starts, `MODEL` points to the root directory above, and the text encoder is loaded from its `text_encoder/` subdirectory. When you use the full model package, there is no need to download the generic Qwen3-VL weights separately. Both BF16 and the online quantization configurations in this document use this same original weight set.

### Deployment environment

#### 1) Official Docker image

The following uses the v0.33.0 image as an example; this version can run Qwen-Image-2.1. Use the latest version matched to the target device to get more optimizations. For image installation methods, see the [installation guide](../../docs/en/installation.md#image-installation-vllm-omni) in this repository.

| Platform | Image |
| --- | --- |
| 950PR&950DT products | `quay.io/ascend/vllm-omni:v0.33.0-a5` |
| Atlas 800I A2 | `quay.io/ascend/vllm-omni:v0.33.0` |
| Atlas 800I A3 | `quay.io/ascend/vllm-omni:v0.33.0-a3` |

Using 950PR&950DT products as an example, pull the image first and then create a single-card container:

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.33.0-a5
export CONTAINER_NAME=qwen21
export OUTPUT_DIR="${HOME}/qwen21-results"
mkdir -p "${OUTPUT_DIR}" "${HOME}/.cache"
docker pull "${IMAGE}"

docker run -it -u root --name "${CONTAINER_NAME}" \
  -e MODEL="${MODEL}" \
  --shm-size=200g \
  --net=host \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /usr/local/Ascend/driver/topo:/usr/local/Ascend/driver/topo:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v "${HOME}/.cache":/root/.cache \
  -v "${MODEL}":"${MODEL}":ro \
  -v "${OUTPUT_DIR}":/outputs \
  -w /outputs \
  "${IMAGE}" /bin/bash
```

>[!NOTE] Note
> Add the `--privileged=true` parameter when starting the container to obtain NPU access.

When you use 950PR&950DT products, mount the host driver topology directory `/usr/local/Ascend/driver/topo` to the same path inside the container when creating the container. The Atlas 800I A2 / Atlas 800I A3 use their corresponding images; adjust the mounts to the actual driver directories.

For the four-card scenario, append the following device parameters before the image name in `docker run`, and specify the devices to use with `ASCEND_RT_VISIBLE_DEVICES` when starting the service:

```bash
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3
```

Adjust device numbers to the actual host configuration. CPU offload uses host memory, so reserve enough space for model offloading and inference.

#### 2) Install the latest MindIE SD [Optional]

Inside the container, get the latest source code of the MindIE SD `dev` branch, then build and install it. The build uses the PyTorch, torch_npu, and CANN Toolkit bundled in the container. For the remaining dependencies, see the [MindIE SD installation guide](../../docs/en/installation.md).

```bash
# Prepare the source directory and build tools
export SOURCE_DIR="${HOME}/qwen21-src"
mkdir -p "${SOURCE_DIR}"
cd "${SOURCE_DIR}"
python -m pip install setuptools wheel pybind11 cmake ninja

# Get the source code
git clone --branch dev https://gitcode.com/Ascend/MindIE-SD.git
cd MindIE-SD

# Load the CANN environment and build the wheel
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python setup.py bdist_wheel

# Install the build artifact, reusing the runtime dependencies already matched in the image
python -m pip install --no-deps --force-reinstall dist/mindiesd-*.whl
```

#### 3) Install the latest vLLM-Omni [Optional]

You can skip this step when using the version bundled in the image. When you need newer model adaptation or optimization features, install the vLLM-Omni source code in the matching vLLM and vLLM-Ascend environment. For the version relationships, see the [vLLM-Omni NPU installation guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/npu/).

```bash
export SOURCE_DIR="${HOME}/qwen21-src"
mkdir -p "${SOURCE_DIR}"
cd "${SOURCE_DIR}"

git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation

export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

For the software versions and enablement methods required by the optional optimizations, see [Optimizations adapted so far](#currently-supported-optimizations).

#### 4) Install other dependencies [Optional]

The request examples below use Bash, curl, jq, and base64. Install them in the Ubuntu environment that sends the requests:

```bash
apt-get update
apt-get install -y curl jq coreutils
```

## Start the service

Run the following commands inside the container. Choose a startup configuration by device model and the number of cards used; T2I and I2I share one service.

The lossless optimization configuration uses BF16, together with Ascend attention operators and parallel computation. The lossy optimization configuration adds online quantization on top of this. The commands in this document use eager mode throughout.

### 950PR&950DT products

The Atlas 850 SuperPoD (Air-Cooled) (Ascend 950PR) uses the single-card and four-card startup configurations in this section.

#### Recommended lossless optimization configuration

**Single-card BF16**: Uses one NPU and calls the Ascend attention implementation through the `FLASH_ATTN` backend.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 1 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN
```

**Four-card SP BF16**: Uses Ulysses sequence parallelism, TP1, SP4.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 4 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 4 \
  --diffusion-attention-backend FLASH_ATTN
```

Ulysses shares the sequence computation and does not split the DiT weights. The four-card setup still needs to reserve memory on each device for the model weights and for stages such as text encoding and the VAE.

#### Recommended lossy optimization configuration

MXFP8 applies online quantization to the linear layers in the DiT that support quantization, while the text encoder, VAE, and Attention stay in BF16.

**Single-card MXFP8**:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 1 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"text_encoder":null,"vae":null}'
```

**Four-card SP MXFP8**:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 4 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 4 \
  --diffusion-attention-backend FLASH_ATTN \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"text_encoder":null,"vae":null}'
```

#### Other optional optimization configurations

**Single-card W8A8F8**: The DiT linear layers use MXFP8; Attention stays in BF16 for the prefill at step 0 and uses MXFP8 for the subsequent decode steps.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 1 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"text_encoder":null,"vae":null}' \
  --diffusion-kv-cache-dtype mxfp8 \
  --diffusion-kv-cache-skip-steps "0"
```

`--diffusion-kv-cache-skip-steps "0"` skips Attention quantization at step 0, so the prefill runs normally. The DiT linear layers still use MXFP8 at every step.

**Four-card TP**: To split the DiT weights, replace the parallelism parameters in the four-card SP command with:

```bash
  --tensor-parallel-size 4 \
  --ulysses-degree 1
```

**MXFP4 online quantization**: In a software environment for 950PR&950DT products that supports this quantization method, replace the quantization configuration in the MXFP8 command with:

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp4"},"text_encoder":null,"vae":null}'
```

The applicable versions, generation quality, and performance data for MXFP4 are to be added later.

**VAE tiling / Tile parallelism**: For high-resolution output, use `--vae-use-tiling` to encode and decode in tiles, which lowers the memory needed for a single tile. On versions that support Qwen-Image-2.1 Tile parallelism, append the following to the end of the four-card startup command:

```bash
  --vae-use-tiling \
  --vae-parallel-mode tile \
  --vae-patch-parallel-size 4
```

Tile parallelism divides the VAE decode tiles across the same four devices. The tiled output may differ from the untiled output, so choose based on both image quality and VAE peak memory. The corresponding versions and measured data for 950PR&950DT products are to be added later.

**CPU offload**: When memory is insufficient, add `--enable-cpu-offload` to the end of the chosen service command.

### Atlas 800I A2 / Atlas 800I A3

#### Recommended lossless optimization configuration (Atlas 800I A2 / Atlas 800I A3)

For the Atlas 800I A2 with CPU offload off, use the single-card BF16 or four-card SP BF16 commands from above, and use the image for this device model in the container. Four-card SP uses `--num-gpus 4 --tensor-parallel-size 1 --ulysses-degree 4`.

**Single-card BF16 + CPU offload**:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 1 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN \
  --enable-cpu-offload
```

**Four-card TP BF16**:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 4 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 4 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN
```

Four-card TP leaves CPU offload off by default. When memory is insufficient, add `--enable-cpu-offload` to reduce memory usage.

#### Recommended lossy optimization configuration (Atlas 800I A2 / Atlas 800I A3)

Use INT8 to apply online quantization to the DiT linear layers, while the text encoder, VAE, and Attention stay in BF16. A single-card startup example is kept below:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PORT=8091

vllm serve "${MODEL}" \
  --omni \
  --served-model-name Qwen/Qwen-Image-2.1 \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --num-gpus 1 \
  --max-num-seqs 1 \
  --cfg-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 1 \
  --diffusion-attention-backend FLASH_ATTN \
  --diffusion-quantization-config '{"transformer":{"method":"int8"},"text_encoder":null,"vae":null}'
```

Four-card TP uses the same quantization configuration; set the visible devices to `0,1,2,3`, set both `--num-gpus` and `--tensor-parallel-size` to `4`, and keep `--ulysses-degree` at `1`.

#### Other optional optimization configurations (Atlas 800I A2 / Atlas 800I A3)

Both BF16 and INT8 can be combined with CPU offload. Append the following to the end of the chosen command:

```bash
  --enable-cpu-offload
```

Offload reduces device memory usage but also introduces data movement between the CPU and the NPU. After it is enabled, record the peak memory and E2E as a separate configuration.

### CFG configuration

`true_cfg_scale` is the guidance strength in the request, and `--cfg-parallel-size` is the CFG parallelism at service startup; they mean different things:

- When no `negative_prompt` is provided, or when `true_cfg_scale <= 1`, true CFG is not enabled and you should use `--cfg-parallel-size 1`. Setting it to 2 does not fall back to a single branch and instead produces redundant computation.
- To use true CFG, provide a `negative_prompt` and set `true_cfg_scale > 1`. With CFG parallelism of 1, the two branches run sequentially. A four-card SP service can also use `--cfg-parallel-size 2 --ulysses-degree 2` while keeping `--tensor-parallel-size 1`, so the two branches run in parallel.

The request examples below use `true_cfg_scale=1.0` throughout and do not send a negative prompt.

## Send requests

After the service starts, single-card and multi-card, BF16 and quantized services all use the same request format. On the client, set the service address and the reference image path:

```bash
set -o pipefail
export BASE_URL=http://127.0.0.1:8091
export REF_IMAGE=/path/to/qwen_bear.png
```

To send requests from another machine, replace `127.0.0.1` with the IP address of the machine hosting the service. The reference image path is a file path on the request client.

The typical use cases use the following input and output specifications.

| Use case | Request | Input | Expected output |
| --- | --- | --- | --- |
| 1K T2I | [Text to image](#text-to-image) | Teapot prompt | 1024×1024 PNG |
| 1K I2I | [Single reference image editing](#single-reference-image-editing) | `qwen_bear.png` and an editing prompt, `size=1024x1024` | 1024×1024 PNG |
| 2K I2I | [Single reference image editing](#single-reference-image-editing) | Same as 1K I2I | 2048×2048 PNG |
| 2K I2I ten reference images | [Multi reference image editing](#multi-reference-image-editing) | Upload ten 1024×1024 portraits in order | 2048×2048 PNG |

Run the corresponding curl command and check that the HTTP status is 200, the PNG decodes, and the dimensions match the table. The ten-reference-image case also requires verifying that the server received and processed ten reference images. The E2E time printed by each command is the elapsed time from the client issuing the request to fully receiving the response.

### Text to image

Generate a 1024×1024 PNG with the prompt "A ceramic teapot on a wooden table", following the [vLLM-Omni Qwen-Image-2.1 text-to-image example](https://github.com/vllm-project/vllm-omni/blob/0be14932ba0f823709c16d7f23ded32c32bdb138/recipes/Qwen/Qwen-Image-2.1.md#text-to-image).

```bash
curl -fsS "${BASE_URL}/v1/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen-Image-2.1",
    "prompt": "A ceramic teapot on a wooden table",
    "size": "1024x1024",
    "n": 1,
    "num_inference_steps": 50,
    "true_cfg_scale": 1.0,
    "seed": 42,
    "response_format": "b64_json",
    "output_format": "png"
  }' \
  -o t2i_1024_response.json \
  -w '\nHTTP: %{http_code}\nE2E: %{time_total} s\n' \
&& jq -er '.data[0].b64_json' t2i_1024_response.json \
  | base64 --decode > t2i_1024.png
```

### Reference image editing

#### Single reference image editing

Use the mascot image `qwen_bear.png` and ask it to dance under the moon, surrounded by floating stars. The reference image name and prompt follow the [vLLM-Omni Qwen-Image-2.1 editing example](https://github.com/vllm-project/vllm-omni/blob/0be14932ba0f823709c16d7f23ded32c32bdb138/recipes/Qwen/Qwen-Image-2.1.md#image-conditioned-generation-editing). The example outputs 2048×2048. To run the 1K case, change `size` to `1024x1024`.

```bash
curl -fsS "${BASE_URL}/v1/images/edits" \
  -F "model=Qwen/Qwen-Image-2.1" \
  -F "image=@${REF_IMAGE}" \
  -F "prompt=Let this mascot dance under the moon, surrounded by floating stars" \
  -F "size=2048x2048" \
  -F "n=1" \
  -F "num_inference_steps=50" \
  -F "true_cfg_scale=1.0" \
  -F "seed=42" \
  -F "response_format=b64_json" \
  -F "output_format=png" \
  -o i2i_2048_response.json \
  -w '\nHTTP: %{http_code}\nE2E: %{time_total} s\n' \
&& jq -er '.data[0].b64_json' i2i_2048_response.json \
  | base64 --decode > i2i_2048.png
```

#### Multi reference image editing

Multi-image editing uploads multiple reference images in order through repeated `image` fields. This example uses `person-01.png` through `person-10.png`. The case requires a vLLM-Omni version that includes [#9770](https://github.com/vllm-project/vllm-omni/pull/9770). During testing each reference image is 1024×1024 and the output is 2048×2048.

```bash
REF_DIR=/path/to/reference-images
images=()
for image in "${REF_DIR}"/person-{01..10}.png; do
  images+=(-F "image=@${image};type=image/png")
done

curl -fsS "${BASE_URL}/v1/images/edits" \
  -F 'model=Qwen/Qwen-Image-2.1' \
  "${images[@]}" \
  --form-string "prompt=Create a group portrait with all ten people from the reference images. Arrange them in two rows of five and preserve each person's distinct appearance." \
  -F 'size=2048x2048' \
  -F 'n=1' \
  -F 'num_inference_steps=50' \
  -F 'true_cfg_scale=1.0' \
  -F 'seed=42' \
  -F 'response_format=b64_json' \
  -F 'output_format=png' \
  -o i2i_10_response.json \
  -w '\nHTTP: %{http_code}\nE2E: %{time_total} s\n' \
&& jq -er '.data[0].b64_json' i2i_10_response.json \
  | base64 --decode > i2i_10.png
```

### Request parameters

| Parameter | Example value | Description |
| --- | --- | --- |
| `model` | `Qwen/Qwen-Image-2.1` | Matches the `--served-model-name` set when the service starts |
| `prompt` | — | Text prompt or image editing instruction |
| `negative_prompt` | blurry, low quality | Optional; enables true CFG when used with `true_cfg_scale > 1` |
| `true_cfg_scale` | 1.0 | True CFG guidance strength; true CFG is not enabled when no negative prompt is supplied |
| `num_inference_steps` | 50 | Number of denoising steps |
| `size` | 1024x1024 | Output image size; width and height must be multiples of 32; explicitly setting it is recommended |
| `seed` | 42 | Random seed |
| `n` | 1 | Number of images output per request |
| `image` | Client image file | Reference image file for editing requests. Versions including [#9770](https://github.com/vllm-project/vllm-omni/pull/9770) support up to 10 per request |
| `response_format` | b64_json | Returns a Base64-encoded image |
| `output_format` | png | Output image format |

The size and number of I2I reference images affect the compute of encoding and prefill; `size` specifies the output dimensions and there is no need to pre-stretch the reference images to that size.

## Currently supported optimizations

### Attention backend and fused operators

| Optimization | Effect | Configuration and version notes |
| --- | --- | --- |
| Ascend attention backend | Accelerates DiT Attention computation | The recommended command uses `--diffusion-attention-backend FLASH_ATTN`; see [core layers](../../docs/en/features/core_layers.md) for the related operators |

### Online quantization: INT8, MXFP8, MXFP4

Online quantization loads the original weights directly and processes the linear layers that support quantization during inference initialization. By default this document quantizes only the DiT; the text encoder and VAE remain in BF16.

| Precision | Where used | Typical platform | Configuration |
| --- | --- | --- | --- |
| INT8 | DiT linear layers | Atlas 800I A2 / Atlas 800I A3 | `transformer.method=int8` |
| MXFP8 | DiT linear layers | 950PR&950DT products | `transformer.method=mxfp8` |
| MXFP4 | DiT linear layers | 950PR&950DT products | `transformer.method=mxfp4`; applicable version and effect data to be added |
| W8A8F8 | DiT linear layers and decode Attention | 950PR&950DT products | Linear MXFP8 + Attention MXFP8, skipping prefill Attention quantization |

All the `transformer.method` values above are set through the JSON configuration of `--diffusion-quantization-config`. The output quality after quantization must be chosen for the business scenario; a reduction in weight footprint does not necessarily bring a proportional reduction in peak memory for the whole request.

### USP / TP / Tile parallelism

| Method | Target | Main parameters | Memory vs E2E |
| --- | --- | --- | --- |
| USP (this document uses Ulysses SP) | DiT sequence computation | `--ulysses-degree`, alias `--usp` | Shares out sequence computation without splitting DiT weights; speedup gains depend on sequence length and communication overhead |
| TP | DiT layers that support tensor parallelism | `--tensor-parallel-size` | Shares out the relevant weights and computation, reducing per-device footprint for that part while introducing communication |
| Tile | VAE tiled decoding | `--vae-use-tiling`, `--vae-parallel-mode tile`, `--vae-patch-parallel-size` | Lowers the memory requirement of a single tile and distributes decode tiles across multiple devices; specific gains depend on output size and tiling configuration |

SP/TP parameters do not automatically enable text encoder parallelism or VAE Tile parallelism. If the peak of the whole request comes from the text encoder or the VAE, increasing DiT parallelism may still leave peak memory largely unchanged.

When choosing a four-card solution, first confirm the target task can complete within single-device capacity, then compare the E2E of SP4 and TP4 under the same precision, offload, and request conditions. Tile memory and latency must be recorded separately as the tiling parameters change.

### CPU offload

Use `--enable-cpu-offload` to offload model components not currently involved in computation to host memory. This can reduce device memory usage but introduces data transfer overhead.

When choosing offload, look at both peak memory and E2E: when capacity is sufficient, prefer reducing transfers; when capacity is insufficient, use offload to complete the deployment. List the results with offload enabled and disabled separately.

## Benchmark

Each platform lists the online service test results separately. The tests use the Qwen-Image-2.1 base weights, with `FLASH_ATTN` and eager enabled, fixed TP1, CFG parallelism 1, 50 steps, `true_cfg_scale=1.0`, `seed=42`. The service processes requests serially with `--max-num-seqs 1`.

HTTP E2E takes the `curl time_total` output of a loopback request from the same host. DiT latency is collected independently, and for each request the rank with the longest accumulated time is used to report the 50-step total, the average per step, the step-0 prefill, and the average per-step latency of decode for steps 1-49. Both latency types take the median of five formal measurements after two warm-up runs.

Resident weight memory is the size of the weights stored on device after the service is ready, with shared storage counted only once. Peak inference memory is the highest observed value of whole-card HBM during the request. Multi-card results all take the maximum single-card value, in GB (10^9 bytes). `OOM` indicates a measured out-of-memory condition and `—` indicates no result yet.

The HBM of Ascend 950PR is sampled by `npu-smi`. Ascend 950DT, Atlas 850 SuperPoD (Air-Cooled), and Atlas 800I A2 use the driver DCMI interface.

### Test environment

The online tests from 2026-11-17 to 2026-11-18 load the [merge commit of vLLM-Omni #9770](https://github.com/vllm-project/vllm-omni/commit/9ab4fabc74f271074d77485560a3599649cc9853). All tested platforms use PyTorch `2.10.0+cpu`, torch_npu `2.10.0.post7`, vLLM `0.33.0+empty`, vLLM-Ascend `0.19.1rc2.dev3349+g221fb096c.d20261104`, and MindIE SD `3.2.0`.

| Platform | CPU architecture | Single-device HBM capacity | Driver | CANN | Measured image |
| --- | --- | ---: | --- | --- | --- |
| Atlas 350 accelerator card (Ascend 950PR) | x86_64 | 112 GiB | 25.7.rc1.b999 | 9.2.1 | `quay.io/ascend/vllm-omni:v0.33.0rc1-a5` |
| Atlas 850E air-cooled SuperPoD (Ascend 950DT) | aarch64 | 84 GiB | 25.6.rc2.b001 | 9.2.1 | `quay.io/ascend/vllm-omni:v0.33.0rc1-a5` |
| Atlas 850 SuperPoD (Air-Cooled) (Ascend 950PR) | aarch64 | 84 GiB | 25.1.rc1.b097 | 9.2.1 | `quay.io/ascend/vllm-omni:v0.33.0rc1-a5` |
| Atlas 800I A2 (910B4-1) | aarch64 | 64 GiB | 25.2.0 | 9.2.1 | `quay.io/ascend/vllm-omni:v0.33.0rc1` |

The original reference image `qwen_bear.png` for single-image I2I is 514×556. The prompt and other inputs are in [Send requests](#send-requests).

### Atlas 350 accelerator card (Ascend 950PR) performance data

| Task | Output resolution | Number of reference images | Parallel configuration | Precision | CPU offload | HTTP E2E (s) | DiT total latency (s) | DiT average per step (s) | Prefill per step (s) | Decode average per step (s) | Resident weight memory (GB) | Peak inference memory (GB) | Status |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Disabled | 12.632 | 12.435 | 0.249 | 0.239 | 0.249 | 32.44 | 42.27 | Completed (latency re-measured, memory from the first run) |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Disabled | 16.712 | 16.288 | 0.326 | 0.603 | 0.320 | 32.44 | 42.29 | Completed |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Disabled | 91.544 | 90.517 | 1.810 | 2.070 | 1.805 | 32.44 | 58.01 | Completed |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Disabled | 176.452 | 171.650 | 3.433 | 8.234 | 3.335 | 32.44 | 89.40 | Completed |
| T2I | 1024×1024 | 0 | SP4 | BF16 | Disabled | 3.822 | 3.672 | 0.073 | 0.076 | 0.073 | 32.44 | 43.26 | Completed |
| I2I | 1024×1024 | 1 | SP4 | BF16 | Disabled | 5.209 | 4.797 | 0.096 | 0.346 | 0.091 | 32.44 | 43.29 | Completed |
| I2I | 2048×2048 | 1 | SP4 | BF16 | Disabled | 26.706 | 25.807 | 0.516 | 0.788 | 0.510 | 32.44 | 57.86 | Completed |
| I2I | 2048×2048 | 10 | SP4 | BF16 | Disabled | 55.362 | 51.455 | 1.029 | 4.508 | 0.958 | 32.44 | 73.42 | Completed |
| T2I | 1024×1024 | 0 | SP1 | Linear MXFP8 | Disabled | 9.741 | 9.631 | 0.193 | 0.177 | 0.193 | 25.68 | 35.52 | Completed |
| I2I | 1024×1024 | 1 | SP1 | Linear MXFP8 | Disabled | 12.671 | 12.349 | 0.247 | 0.448 | 0.243 | 25.68 | 35.74 | Completed |
| I2I | 2048×2048 | 1 | SP1 | Linear MXFP8 | Disabled | 77.175 | 75.927 | 1.519 | 1.705 | 1.515 | 25.68 | 52.64 | Completed |
| I2I | 2048×2048 | 10 | SP1 | Linear MXFP8 | Disabled | 159.724 | 156.690 | 3.134 | 7.207 | 3.051 | 25.68 | 85.47 | Completed |
| T2I | 1024×1024 | 0 | SP4 | Linear MXFP8 | Disabled | 2.896 | 2.739 | 0.055 | 0.057 | 0.055 | 25.68 | 36.55 | Completed |
| I2I | 1024×1024 | 1 | SP4 | Linear MXFP8 | Disabled | 4.007 | 3.620 | 0.072 | 0.245 | 0.069 | 25.68 | 36.57 | Completed |
| I2I | 2048×2048 | 1 | SP4 | Linear MXFP8 | Disabled | 22.126 | 21.463 | 0.429 | 0.620 | 0.425 | 25.68 | 51.55 | Completed |
| I2I | 2048×2048 | 10 | SP4 | Linear MXFP8 | Disabled | — | — | — | — | — | — | — | To be filled in |
| T2I | 1024×1024 | 0 | SP1 | W8A8F8 | Disabled | 9.401 | 9.337 | 0.187 | 0.182 | 0.187 | 25.68 | 35.54 | Completed |
| I2I | 1024×1024 | 1 | SP1 | W8A8F8 | Disabled | 11.571 | 11.203 | 0.224 | 0.444 | 0.220 | 25.68 | 35.76 | Completed |
| I2I | 2048×2048 | 1 | SP1 | W8A8F8 | Disabled | 75.959 | 74.748 | 1.495 | 1.685 | 1.491 | 25.68 | 52.66 | Completed |
| I2I | 2048×2048 | 10 | SP1 | W8A8F8 | Disabled | 164.203 | 160.959 | 3.219 | 7.110 | 3.140 | 25.68 | 85.49 | Completed |

The Linear MXFP8 SP4 ten-reference-image scenario on Ascend 950PR x86_64 occupies a four-card device group, so its formal timing is to be filled in.

### Atlas 850E air-cooled SuperPoD (Ascend 950DT) performance data

| Task | Output resolution | Number of reference images | Parallel configuration | Precision | CPU offload | HTTP E2E (s) | DiT total latency (s) | DiT average per step (s) | Prefill per step (s) | Decode average per step (s) | Resident weight memory (GB) | Peak inference memory (GB) | Status |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Disabled | 11.309 | 11.190 | 0.224 | 0.226 | 0.224 | 32.44 | 42.00 | Completed |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Disabled | 13.657 | 13.214 | 0.264 | 0.490 | 0.260 | 32.44 | 42.02 | Completed |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Disabled | 72.812 | 71.882 | 1.438 | 1.673 | 1.433 | 32.44 | 57.76 | Completed |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Disabled | 140.773 | 137.845 | 2.757 | 6.613 | 2.678 | 32.44 | 73.31 | Completed |
| T2I | 1024×1024 | 0 | SP4 | BF16 | Disabled | 3.481 | 3.314 | 0.066 | 0.078 | 0.066 | 32.44 | 42.94 | Completed |
| I2I | 1024×1024 | 1 | SP4 | BF16 | Disabled | 4.429 | 4.004 | 0.080 | 0.288 | 0.076 | 32.44 | 42.98 | Completed |
| I2I | 2048×2048 | 1 | SP4 | BF16 | Disabled | 20.540 | 19.601 | 0.392 | 0.619 | 0.387 | 32.44 | 57.57 | Completed |
| I2I | 2048×2048 | 10 | SP4 | BF16 | Disabled | 41.855 | 38.406 | 0.768 | 3.304 | 0.717 | 32.44 | 73.13 | Completed |
| T2I | 1024×1024 | 0 | SP1 | Linear MXFP8 | Disabled | 8.068 | 7.927 | 0.159 | 0.146 | 0.159 | 25.68 | 35.24 | Completed |
| I2I | 1024×1024 | 1 | SP1 | Linear MXFP8 | Disabled | 10.303 | 9.950 | 0.199 | 0.353 | 0.196 | 25.68 | 35.46 | Completed |
| I2I | 2048×2048 | 1 | SP1 | Linear MXFP8 | Disabled | 59.970 | 59.160 | 1.183 | 1.337 | 1.180 | 25.68 | 52.38 | Completed |
| I2I | 2048×2048 | 10 | SP1 | Linear MXFP8 | Disabled | 127.280 | 124.195 | 2.484 | 5.668 | 2.419 | 25.68 | 73.59 | Completed |
| T2I | 1024×1024 | 0 | SP4 | Linear MXFP8 | Disabled | 2.615 | 2.501 | 0.050 | 0.067 | 0.050 | 25.68 | 36.23 | Completed |
| I2I | 1024×1024 | 1 | SP4 | Linear MXFP8 | Disabled | 3.505 | 3.053 | 0.061 | 0.198 | 0.058 | 25.68 | 36.26 | Completed |
| I2I | 2048×2048 | 1 | SP4 | Linear MXFP8 | Disabled | 17.207 | 16.250 | 0.325 | 0.474 | 0.322 | 25.68 | 51.26 | Completed |
| I2I | 2048×2048 | 10 | SP4 | Linear MXFP8 | Disabled | 37.888 | 34.355 | 0.687 | 2.533 | 0.650 | 25.68 | 69.05 | Completed |
| T2I | 1024×1024 | 0 | SP1 | W8A8F8 | Disabled | 7.511 | 7.384 | 0.148 | 0.146 | 0.148 | 25.68 | 35.27 | Completed |
| I2I | 1024×1024 | 1 | SP1 | W8A8F8 | Disabled | 9.327 | 8.960 | 0.179 | 0.351 | 0.176 | 25.68 | 35.49 | Completed |
| I2I | 2048×2048 | 1 | SP1 | W8A8F8 | Disabled | 58.601 | 57.676 | 1.154 | 1.335 | 1.150 | 25.68 | 52.41 | Completed |
| I2I | 2048×2048 | 10 | SP1 | W8A8F8 | Disabled | 120.540 | 116.948 | 2.339 | 5.546 | 2.273 | 25.68 | 73.61 | Completed |

### Atlas 850 SuperPoD (Air-Cooled) (Ascend 950PR) performance data

| Task | Output resolution | Number of reference images | Parallel configuration | Precision | CPU offload | HTTP E2E (s) | DiT total latency (s) | DiT average per step (s) | Prefill per step (s) | Decode average per step (s) | Resident weight memory (GB) | Peak inference memory (GB) | Status |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Disabled | 11.583 | 11.417 | 0.228 | 0.254 | 0.228 | 32.44 | 42.51 | Completed |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Disabled | 13.903 | 13.427 | 0.269 | 0.529 | 0.263 | 32.44 | 42.53 | Completed |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Disabled | 71.951 | 70.787 | 1.416 | 1.656 | 1.411 | 32.44 | 58.27 | Completed |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Disabled | 134.463 | 131.068 | 2.621 | 6.542 | 2.542 | 32.44 | 73.82 | Completed |
| T2I | 1024×1024 | 0 | SP4 | BF16 | Disabled | 3.611 | 3.421 | 0.068 | 0.087 | 0.068 | 32.44 | 43.39 | Completed |
| I2I | 1024×1024 | 1 | SP4 | BF16 | Disabled | 4.636 | 4.134 | 0.083 | 0.344 | 0.078 | 32.44 | 43.43 | Completed |
| I2I | 2048×2048 | 1 | SP4 | BF16 | Disabled | 20.085 | 18.923 | 0.378 | 0.668 | 0.373 | 32.44 | 58.02 | Completed |
| I2I | 2048×2048 | 10 | SP4 | BF16 | Disabled | 39.229 | 35.325 | 0.707 | 3.455 | 0.650 | 32.44 | 73.58 | Completed |
| T2I | 1024×1024 | 0 | SP1 | Linear MXFP8 | Disabled | 8.338 | 8.179 | 0.164 | 0.177 | 0.163 | 25.68 | 35.75 | Completed |
| I2I | 1024×1024 | 1 | SP1 | Linear MXFP8 | Disabled | 10.495 | 10.024 | 0.200 | 0.392 | 0.197 | 25.68 | 35.97 | Completed |
| I2I | 2048×2048 | 1 | SP1 | Linear MXFP8 | Disabled | 59.855 | 58.718 | 1.174 | 1.351 | 1.171 | 25.68 | 52.89 | Completed |
| I2I | 2048×2048 | 10 | SP1 | Linear MXFP8 | Disabled | 121.920 | 118.361 | 2.367 | 5.644 | 2.300 | 25.68 | 74.10 | Completed |
| T2I | 1024×1024 | 0 | SP4 | Linear MXFP8 | Disabled | 2.908 | 2.673 | 0.053 | 0.079 | 0.053 | 25.68 | 36.68 | Completed |
| I2I | 1024×1024 | 1 | SP4 | Linear MXFP8 | Disabled | 3.774 | 3.235 | 0.065 | 0.252 | 0.061 | 25.68 | 36.71 | Completed |
| I2I | 2048×2048 | 1 | SP4 | Linear MXFP8 | Disabled | 16.846 | 15.681 | 0.314 | 0.522 | 0.309 | 25.68 | 51.71 | Completed |
| I2I | 2048×2048 | 10 | SP4 | Linear MXFP8 | Disabled | 35.760 | 31.775 | 0.635 | 2.731 | 0.593 | 25.68 | 69.49 | Completed |
| T2I | 1024×1024 | 0 | SP1 | W8A8F8 | Disabled | 7.951 | 7.799 | 0.156 | 0.179 | 0.156 | 25.68 | 35.78 | Completed |
| I2I | 1024×1024 | 1 | SP1 | W8A8F8 | Disabled | 9.971 | 9.539 | 0.191 | 0.393 | 0.187 | 25.68 | 36.00 | Completed |
| I2I | 2048×2048 | 1 | SP1 | W8A8F8 | Disabled | 69.430 | 68.273 | 1.365 | 1.342 | 1.366 | 25.68 | 52.92 | Completed |
| I2I | 2048×2048 | 10 | SP1 | W8A8F8 | Disabled | 147.190 | 143.751 | 2.875 | 5.642 | 2.818 | 25.68 | 74.12 | Completed |

### Atlas 800I A2 performance data

| Task | Output resolution | Number of reference images | Parallel configuration | Precision | CPU offload | HTTP E2E (s) | DiT total latency (s) | DiT average per step (s) | Prefill per step (s) | Decode average per step (s) | Resident weight memory (GB) | Peak inference memory (GB) | Status |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Disabled | 21.299 | 20.973 | 0.419 | 0.457 | 0.419 | 32.44 | 45.42 | Completed |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Disabled | 26.788 | 25.847 | 0.517 | 1.034 | 0.506 | 32.44 | 45.45 | Completed |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Disabled | 159.886 | 157.899 | 3.158 | 4.432 | 3.132 | 32.44 | 64.33 | Completed |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Disabled | — | — | — | — | — | — | — | OOM |
| T2I | 1024×1024 | 0 | SP4 | BF16 | Disabled | 7.699 | 7.332 | 0.147 | 0.174 | 0.146 | 32.44 | 46.26 | Completed |
| I2I | 1024×1024 | 1 | SP4 | BF16 | Disabled | 9.552 | 8.671 | 0.173 | 0.543 | 0.166 | 32.44 | 46.29 | Completed |
| I2I | 2048×2048 | 1 | SP4 | BF16 | Disabled | 41.734 | 39.412 | 0.788 | 1.186 | 0.780 | 32.44 | 65.17 | Completed |
| I2I | 2048×2048 | 10 | SP4 | BF16 | Disabled | — | — | — | — | — | — | — | OOM |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Enabled | 24.414 | 20.387 | 0.408 | 0.455 | 0.407 | 14.91 | 28.07 | Completed |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Enabled | 29.813 | 25.232 | 0.505 | 1.026 | 0.494 | 14.91 | 30.98 | Completed |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Enabled | 162.637 | 156.543 | 3.131 | 4.328 | 3.106 | 14.91 | 57.57 | Completed |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Enabled | 346.985 | 333.908 | 6.678 | 19.731 | 6.406 | 14.91 | 68.72 | Completed |
| T2I | 1024×1024 | 0 | SP1 | INT8 | Disabled | 16.445 | 16.170 | 0.323 | 0.366 | 0.323 | 25.47 | 38.44 | Completed |
| I2I | 1024×1024 | 1 | SP1 | INT8 | Disabled | 21.566 | 20.718 | 0.414 | 0.870 | 0.405 | 25.47 | 38.47 | Completed |
| I2I | 2048×2048 | 1 | SP1 | INT8 | Disabled | 137.712 | 135.814 | 2.716 | 3.983 | 2.690 | 25.47 | 62.62 | Completed |
| I2I | 2048×2048 | 10 | SP1 | INT8 | Disabled | — | — | — | — | — | — | — | OOM |

All three OOM cases for the 2048×2048 ten-reference-image scenario occur at DiT step 0. BF16 SP1 rank 0 requests 1.32 GiB with 779.64 MiB remaining. BF16 SP4 has each of its four ranks request 1.04 GiB with 932.74-945.95 MiB remaining. INT8 SP1 rank 0 requests 1.32 GiB with 1.07 GiB remaining. Single-card BF16 with CPU offload enabled completed this case, with peak inference memory of 68.72 GB.

### Atlas 800I A3 performance data

| Task | Output resolution | Number of reference images | Parallel configuration | Precision | CPU offload | HTTP E2E (s) | DiT total latency (s) | DiT average per step (s) | Prefill per step (s) | Decode average per step (s) | Resident weight memory (GB) | Peak inference memory (GB) | Status |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| T2I | 1024×1024 | 0 | SP4 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 1024×1024 | 1 | SP4 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 1 | SP4 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 10 | SP4 | BF16 | Disabled | — | — | — | — | — | — | — | To be tested |
| T2I | 1024×1024 | 0 | SP1 | BF16 | Enabled | — | — | — | — | — | — | — | To be tested |
| I2I | 1024×1024 | 1 | SP1 | BF16 | Enabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 1 | SP1 | BF16 | Enabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 10 | SP1 | BF16 | Enabled | — | — | — | — | — | — | — | To be tested |
| T2I | 1024×1024 | 0 | SP1 | INT8 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 1024×1024 | 1 | SP1 | INT8 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 1 | SP1 | INT8 | Disabled | — | — | — | — | — | — | — | To be tested |
| I2I | 2048×2048 | 10 | SP1 | INT8 | Disabled | — | — | — | — | — | — | — | To be tested |

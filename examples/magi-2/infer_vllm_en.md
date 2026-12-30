# MAGI-2 Ascend Inference Guide (vLLM-Omni Platform Deployment)

## Overview

Deploy [SandAI MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on the vLLM-Omni platform. The same service can generate videos from [text prompts](#text-to-video-t2v), [first-frame images](#first-frame-image-to-video-i2v), or [reference videos uploaded in order](#reference-video-generation-ref2v). Send only one request at a time.

| Configuration item | Example configuration |
| --- | --- |
| Video | Resolution 1280x720, frame rate 25 fps, duration 10 seconds (250 frames in total) |
| Audio | 44.1 kHz stereo |
| Sampling | 16 denoising steps, random seed 42 |
| Transformer | BF16 by default, with optional [MX quantization](#quantization-configuration). Uses eager execution, tensor parallelism of 1 (TP1), Ulysses parallelism of 8 (USP8), and MoE head parallelism of 8 (HP8) |
| Text encoder | Qwen3.5-27B runs tensor parallelism (TP8) on the same 8 processes |
| Video decoder | Turbo VAE is chunked along the time dimension and decoded with 8-way parallelism (VAE8) |
| Weight offload | Each process performs distributed layer-wise offload (DLO) independently, with 0 resident Transformer layers. BF16 mode only reserves 16 GiB of pinned host memory per process as the cache |

## Hardware Requirements

Allocate 8 NPU cards on a single A5, A2, or A3 server. The reference environment uses 8 Ascend 950DT cards, each with 96 GiB of high-bandwidth memory (HBM).

The service loads Transformer weights layer by layer from host memory through DLO. In BF16 mode, reserving up to 128 GiB of pinned host memory for the cache alone is required (16 GiB per worker process). Model weights, data staging, and the runtime also require additional host memory.

## Software Environment

On the host, choose one set of commands by machine model to pull the MAGI-2 image with vLLM-Omni preinstalled. Create the container in the same terminal so that the `IMAGE` variable that has been set is used.

### A5 Image

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2-a5
docker pull "$IMAGE"
```

### A2 Image

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2
docker pull "$IMAGE"
```

### A3 Image

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2-a3
docker pull "$IMAGE"
```

## Prepare Model Weights

You can use existing MAGI-2 weights, or download and organize the weights of each component according to the [weight download instructions](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/recipes/SandAI/MAGI-2/MAGI-2-B300.md#prepare-the-checkpoint). Reserve about 955 GB of disk space, and confirm that the weights directory contains the subdirectories in the following table.

| Subdirectory | Content |
| --- | --- |
| `base/` and `turbo_vae/` | MAGI-2 Transformer weight shards, audio latent statistics, and the Turbo video decoder |
| `text_encoder/` | Qwen3.5-27B weights, processor, and tokenizer with the chat template |
| `vae/` | Wan2.2 image encoder weights (`Wan2.2_VAE.pth`) |
| `ear_vae/pretrained_weight/` | EAR audio codec weights (`ear_vae_44k.pyt`) |

## Create the Container

Run the corresponding command below by machine model. Both sets of commands use NPUs 0 through 7 on the host and mount the weights read-only to `/models/MAGI-2` in the container. Replace `/path/to/MAGI-2` with the absolute path of the weights root directory. If a symbolic link points to a file outside the directory, mount the link target as well to keep it accessible inside the container.

### A5 (Ascend 950DT, 950PR)

The following example maps UB devices and read-only mounts the host HCCL communication configuration file `/etc/hccl_rootinfo.json` to the same path inside the container.

```bash
export MODEL_DIR="/path/to/MAGI-2"

docker run -it --name magi-2 \
  --network host --shm-size 128g \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/MAGI-2,readonly" \
  "$IMAGE" /bin/bash
```

### A2/A3

A2 and A3 share the following device mounting parameters. Confirm that `IMAGE` is set to the image for your machine model.

```bash
export MODEL_DIR="/path/to/MAGI-2"

docker run -it --name magi-2 \
  --network host --shm-size 128g \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --device /dev/devmm_svm \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/MAGI-2,readonly" \
  "$IMAGE" /bin/bash
```

## Online Inference

### Start the Service

Run the startup command inside the container. Point `MODEL_PATH` to the weights root directory that contains `base/` and `turbo_vae/`; vLLM-Omni automatically recognizes the model. The following settings apply only to the current service and its worker processes.

HTTP requests, model-execution remote procedure calls (RPC), and background output each have a default timeout of 600 seconds. Generating a 10-second video may take longer, so the example sets all three timeouts to 7200 seconds.

All modes keep the default `pin_cpu_memory` value of `true`. Each process loads its own expert weights independently, so the startup commands disable the weight AllGather. Text-encoder TP8 and VAE8 reuse the 8 processes of the Transformer. VAE8 parallelizes video decoding only; audio is still decoded by process 0 (rank 0).

The following two commands use the same BF16 weights. A5 supports either BF16 or MXFP8 online quantization; for A2/A3, use the BF16 startup command.

#### BF16

```bash
export MODEL_PATH="/models/MAGI-2"

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" \
  --omni \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16}' \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

#### W8A8F8 Quantization and Sparse Attention

On Ascend 950, the following command enables MXFP8 online quantization for all experts, QKV projections, and output projections. Keep `--dtype bfloat16`. RainFusion uses the `mix` precision, and its precision setting is independent of the weight quantization method.

```bash
export MODEL_PATH="/models/MAGI-2"

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
VLLM_TARGET_DEVICE=npu \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200 \
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=7200 \
VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=7200 \
vllm serve "$MODEL_PATH" \
  --omni \
  --host 127.0.0.1 \
  --port 8000 \
  --max-num-seqs 1 \
  --num-gpus 8 \
  --dtype bfloat16 \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}' \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --ulysses-degree 8 \
  --ring-degree 1 \
  --text-encoder-tp-size 8 \
  --vae-patch-parallel-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers 0 \
  --init-timeout 7200 \
  --stage-init-timeout 7200
```

### Quantization Configuration

The MXFP8 and mixed-precision configurations below apply to A5 only.

The [BF16 startup command](#bf16) omits the quantization parameter, and the [MXFP8 startup command](#w8a8f8-quantization-and-sparse-attention) already includes it. When switching quantization modes, specify `--diffusion-quantization-config` at most once in each startup command.

The DLO weight cache applies only to unquantized BF16 weights. When using MXFP8 or mixed precision, keep the per-process independent DLO and omit the `magi2_dlo_cache_gib` parameter.

| Mode | Routed experts | Shared experts, modality experts, QKV projections, and output projections |
| --- | --- | --- |
| BF16 (quantization parameter omitted) | BF16 | BF16 |
| MXFP8 | MXFP8 | MXFP8 |
| Mixed precision (Mixed) | MXFP4 | MXFP8 |

To use **MXFP8** for all experts, QKV projections, and output projections, use the following configuration.

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
```

To use **mixed precision**, replace the quantization parameter with the following configuration. Only the routed experts use MXFP4 in this case.

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp4"},"transformer.shared_experts":{"method":"mxfp8"}}' \
```

At service startup, `--diffusion-quantization-config` sets `quantization_config`. Within it, `transformer` specifies the default quantization format of each module in the table. The mixed-precision configuration changes the quantization format of the shared experts, modality experts, and the two projections (`linear_qkv` and `linear_proj`) to MXFP8 through `transformer.shared_experts`. Router weights remain FP32, and Split and Merge operations remain BF16.

### MoE Chunking (Optional)

Native MoE and NPU MHMoE process at most `250000` rows of token data per chunk by default. Setting `magi2_moe_chunk_rows` to a positive integer adjusts the per-chunk row limit, and setting it to `0` disables chunking.

On Ascend A2/A3, you may need to lower the limit according to the available HBM capacity. Smaller chunks help reduce the device memory peak during expert computation but may increase inference latency.

In BF16 mode, replace `--custom-pipeline-args` in the startup command with the following configuration to set the per-chunk row limit to 125000 while keeping the 16 GiB cache.

```bash
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}' \
```

In MXFP8 and mixed-precision modes, add only the chunk row limit.

```bash
  --custom-pipeline-args '{"magi2_moe_chunk_rows":125000}' \
```

### RainFusion Sparse Attention (Optional)

RainFusion reduces the compute of the denoising stage through block-sparse attention. The [MXFP8 startup command](#w8a8f8-quantization-and-sparse-attention) already includes the following configuration. To enable RainFusion on A2/A3, change `precision` to `bf16` and add the parameter to the BF16 startup command.

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}'
```

| `block_sparse` parameter | Value description |
| --- | --- |
| `precision` | Use `mix` on Ascend 950 and `bf16` on A2/A3. |
| `sparsity` | The video block drop ratio, in the range `[0, 1)`, defaulting to 0.8. Setting it to 0 uses full attention. |
| `dense_steps` | Specifies the denoising steps that use all video blocks, with steps counted from 0. With 16 denoising steps, `[0,1,14,15]` means the first two and the last two steps. |

### mHC Fusion (Optional)

On Ascend 950, MAGI-2 enables mHC fusion by default for BF16 inputs that support fusion. The fused operator uses approximate computation, which may reduce numerical precision.

To preserve the numerical precision of native mHC, set the following environment variable before starting or restarting the service.

```bash
export MAGI2_BASE_MHC_FUSION=0
```

### Check the Service Status

Open another terminal on the host, run `docker exec -it magi-2 bash` to enter the same container, and then run the following command. After the service returns HTTP 200, switch to a writable directory and send one inference request at a time. The synchronous endpoint returns an MP4 file directly. `seconds` specifies the video duration, an integer from 1 to 30, in seconds.

```bash
curl --noproxy '*' -fsS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:8000/health
```

### Text-to-Video T2V

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-t2v.mp4"
```

### First-Frame Image-to-Video I2V

Place the first-frame image `first.png` in the current directory on the client, or change the file path in the following command. JPEG, PNG, and WebP formats are supported, and the file must not exceed 30 MiB.

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=The fox walks forward through the snow.' \
  -F "input_references=@first.png" \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-i2v.mp4"
```

### Reference Video Generation Ref2V

Place `clip1.mp4` and `clip2.mp4` in the current directory on the client. In the prompt, `ref_1` and `ref_2` point to the first and second uploaded videos. If you use only one reference video, remove the second `input_references` field and reference only `ref_1` in the prompt.

Each reference video must be in MP4 or MOV format, 2 to 30 seconds long, and no larger than 50 MiB. Each request uploads at most 10 videos, with a total duration of at most 60 seconds.

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox like ref_1 walks through fresh snow while wind moves the pine branches as in ref_2.' \
  -F "input_references=@clip1.mp4" \
  -F "input_references=@clip2.mp4" \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-ref2v.mp4"
```

### Asynchronous Requests (Optional)

For time-consuming requests, submit a job asynchronously with `POST /v1/videos`. Keep the form fields of the synchronous request, remove the `Accept: video/mp4` header, and save the returned JSON response to a file. Save a separate job file for each request.

```bash
url="http://127.0.0.1:8000/v1/videos"
curl --noproxy '*' -fsS "$url" \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -o "job.json"
```

To keep querying the job progress, read the job ID from the file and query the status instead of resubmitting the request.

```bash
id=$(python -c 'import json,sys; print(json.load(sys.stdin)["id"])' < "job.json")
job="http://127.0.0.1:8000/v1/videos/$id"
echo "$job"
curl --noproxy '*' -fsS "$job"
```

When the job status becomes `completed`, run the following command to download the MP4 file.

```bash
curl --noproxy '*' -fsS "$job/content" -o "async-t2v.mp4"
```

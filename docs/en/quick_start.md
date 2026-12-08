# Quick Start

This document uses MiniMax-H3 as an example to describe the complete workflow of audio-video generation with MindIE SD + vLLM-Omni on 950PR&950DT products.

## Environment Preparation

### Model Weights

Download the weights from [Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3), or get the same weights from [ModelScope](https://modelscope.cn/models).

```bash
export MODEL=/path/to/MiniMax-H3
hf download MiniMaxAI/MiniMax-H3 --local-dir "${MODEL}"
```

After downloading, the `MiniMax-H3` directory should contain `FL2VA/` (weights shared by the T2VA/FL2VA tasks), `Ref2VA/` (weights for the Ref2VA task), and `model_index.json`. In the following, we use the T2VA task as an example to describe the text-to-video process.

### Pull the Image

```bash
docker pull quay.io/ascend/vllm-omni:v0.33.0rc1-a5
```

>[!NOTE] Note
>
> - The `-a5` image targets 950PR&950DT products and already bundles the matching vLLM, vLLM-Ascend, vLLM-Omni and MindIE SD, so no additional installation is required.
> - Image tags are available in the [vLLM-Omni image repository](https://quay.io/repository/ascend/vllm-omni?tab=tags).
> - The CANN version bundled in an image must be compatible with the host Ascend HDK driver, so verify the pairing before switching images across CANN versions. The bundled CANN version of each image is listed in the [vLLM-Omni Ascend NPU image compatibility matrix](https://github.com/vllm-project/vllm-omni/issues/11049); CANN-to-Ascend-HDK compatibility can be checked with the [Ascend version pairing query tool](https://www.hiascend.com/en-sg/developer/download/compatibility). Select the product series (950PR&950DT products) first, and check both the version pairing and the version compatibility results.

### Create the Container

```bash
export MODEL=/path/to/MiniMax-H3/FL2VA
export IMAGE=quay.io/ascend/vllm-omni:v0.33.0rc1-a5
export CONTAINER_NAME=h3

docker run -it -u root --name "${CONTAINER_NAME}" \
  --shm-size=2000g \
  --net=host \
  --ipc=shareable \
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
  -v /home:/home \
  -v "${MODEL}:${MODEL}:ro" \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  "${IMAGE}" \
  /bin/bash
```

>[!NOTE] Note
>
> Add `--privileged=true` when starting the container to grant access to the NPU.

## Start the Online Service

Run the following commands inside the container, and adjust `MODEL` and `PORT` for your environment. By default the service listens only on the local host `127.0.0.1`; to serve external clients, bind an intranet address and configure `--api-key` or other network access restrictions.

```bash
export MODEL=/path/to/MiniMax-H3/FL2VA
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE=48300-48499

vllm serve "${MODEL}" \
  --omni \
  --host 127.0.0.1 \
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

Two parameters take effect through MindIE SD and determine the acceleration effect:

| Parameter | Description |
| :--- | :--- |
| `--diffusion-attention-config` | Sparse attention configuration. `backend` sets the backend to `RAINFUSION_ATTN`; `block_sparse` sets the sparsity `sparsity=0.8` and the compute precision `precision=mix`, and restricts the strategy to steps 8–12 (`start_step` / `end_step`). |
| `--diffusion-quantization-config` | Linear layer quantization configuration. `mxfp8` quantizes both weights and activations to 8 bit (W8A8_MXFP8), reducing memory usage and improving compute utilization. |

## Send a Request

When the log prints `Application startup complete.`, the service is ready. Send the request inside the container; the generated video is saved as `t2va.mp4`.

```bash
export PORT=9098
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="a red fox crossing a snowy forest at sunrise, cinematic lighting, ultra detailed"

curl -sS -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'width=1344' \
  -F 'height=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F 'flow_shift=12.0' \
  -F 'audio_flow_shift=3.0' \
  -F 'seed=1101' \
  -F 'extra_params={"task":"t2va","duration":5.0}' \
  -o 't2va.mp4'
```

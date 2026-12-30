# MAGI-2

## Introduction

MAGI-2 supports text-to-audio/video generation (T2VA). This document uses the `magi2` model of LightX2V to configure online-quantized W8A8 MXFP8 inference on an Atlas 850, outputting an MP4 with an audio track. [LightX2V repository](https://github.com/ModelTC/LightX2V)

## Target Machine Models

| Product | Recommended scale | Task | Output level |
| --- | --- | --- | --- |
| Atlas 850 | Single node, 8 cards (SP8 + EP8) | T2VA | 10 seconds / 720P / 16 steps |

## Environment Preparation

### Model Weights

On the host, install the Hugging Face CLI and download the weights of each model component. Reserve about 955 GB of disk space, and confirm that the weights directory contains the subdirectories in the following table.

```bash
export MODEL_DIR=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$MODEL_DIR/base"
hf download Qwen/Qwen3.5-27B --local-dir "$MODEL_DIR/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MODEL_DIR/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$MODEL_DIR/ear_vae"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$MODEL_DIR/turbo_vae"
```

| Subdirectory | Content |
| --- | --- |
| `base/` and `turbo_vae/` | MAGI-2 Transformer weight shards, audio latent statistics, and the Turbo video decoder |
| `text_encoder/` | Qwen3.5-27B weights, processor, and tokenizer with the chat template |
| `vae/` | Wan2.2 image encoder weights (`Wan2.2_VAE.pth`) |
| `ear_vae/pretrained_weight/` | EAR audio codec weights (`ear_vae_44k.pyt`) |

### Deployment Environment

#### Official MindIE-SD Image

This document uses the official MindIE-SD image (with MindIE-SD, torch_npu, and inference dependencies preinstalled). Pull the image for your host CPU architecture.

##### x86_64 Architecture

```bash
docker pull swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindiesd:v3.4.1-a5-ubuntu22.04-py3.12-x86_64
```

##### arm64 Architecture

```bash
docker pull swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindiesd:v3.4.1-a5-ubuntu22.04-py3.12-arm64
```

On the host, enter the working directory of your choice and keep the absolute model path `MODEL_DIR` from the previous step. The following command mounts the current directory as the container working directory `/workspace` and mounts the weights read-only to `/weights`:

```bash
export WORKSPACE=/path/to/lightx2v_workspace
export IMAGE=swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindiesd:v3.4.1-a5-ubuntu22.04-py3.12-arm64
export CONTAINER_NAME=magi2-lightx2v

mkdir -p "$WORKSPACE" && cd "$WORKSPACE"
docker run -it --name "$CONTAINER_NAME" \
  --network host --shm-size 2000g \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager \
  --device /dev/hisi_hdc \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL_DIR:/weights:ro" -v "$PWD:/workspace" -w /workspace \
  -e OMP_NUM_THREADS=32 \
  "$IMAGE" /bin/bash
```

The example maps eight NPUs. Adjust the device nodes according to the host driver configuration: if `/dev/ummu` or `/dev/uburma` is absent, remove the corresponding mapping. The read-only mounts of the driver directory include `topo`. On an x86_64 host, replace `arm64` in `IMAGE` with `x86_64`.

>[!NOTE] Note
>
> The command above does not use privileged mode. If `ascend-docker-runtime` is not configured on the host, accessing NPUs inside the container fails (`npu-smi` reports `dcmi model initialized failed, because the device is used. ret is -8020`). In this case, add `--privileged=true` when starting the container; add `--ipc=shareable` when other containers need to join the same IPC namespace (this parameter affects only IPC namespace sharing, not huge-page memory sharing).
>
> To rebuild the container as described above, first remove the existing container with the same name (`docker rm -f "$CONTAINER_NAME"`), and then rerun the `docker run` command to avoid a container name conflict.

#### Install LightX2V from Source

Inside the container, run the following command to clone and install the LightX2V source code:

```bash
cd /workspace
if [ ! -d /workspace/LightX2V/.git ]; then
  git clone --depth 1 https://github.com/ModelTC/LightX2V.git
fi
cd /workspace/LightX2V
pip install -v -e . --no-deps --no-build-isolation
```

The image has preinstalled PyTorch, torch_npu, MindIE-SD, and inference dependencies matching the NPU, so the installation skips unnecessary dependency resolution to avoid replacing the PyTorch in the image. After installation, the `lightx2v` module runs directly from `/workspace/LightX2V`. The inference configuration used in this document is `configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8_rainfusion_mix.json` in the repository, and cloning the latest source code provides it.

## Start the Service

Run the following command in the `/workspace/LightX2V` directory inside the container to start the 8-card inference service from source. `request_defaults` in the configuration specifies the default task parameters, which requests can override through fields. The preset specified by `--config_json` enables the features required for this inference: online W8A8 MXFP8 quantization and EQBSA attention with 80% sparsity.

```bash
export PLATFORM=ascend_npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=32
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=14400
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-17000,17999}
export MODEL_DIR=/weights
export lightx2v_path=/workspace/LightX2V
export model_path="$MODEL_DIR"

cd /workspace/LightX2V
source scripts/base/base.sh
nohup torchrun --nproc_per_node=8 --master_port=29951 -m lightx2v.server \
  --model_cls magi2 \
  --model_path "$MODEL_DIR" \
  --config_json configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8_rainfusion_mix.json \
  --host 127.0.0.1 --port 8000 > server.log 2>&1 &
```

The first service startup loads the base weights from disk and completes W8A8 MXFP8 online quantization, which takes about 15 to 18 minutes in tests. The service is ready after `Application startup complete` and `Uvicorn running on http://127.0.0.1:8000` appear in the `server.log` log file.

## Send Requests

After the service is ready, run the following command inside the container to submit a text-to-audio/video (T2VA) task. The example generates a 10-second video with sound using 16 denoising steps:

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/tasks/video/ \
  -H 'Content-Type: application/json' \
  -d '{
    "task": "t2av",
    "prompt": "A cozy living room at dusk: a kitten kneads a blanket on the sofa while rain taps the window and soft lo-fi piano plays from a vintage radio.",
    "seconds": 10.0,
    "resolution": "720p",
    "aspect_ratio": "16:9",
    "infer_steps": 16,
    "seed": 42,
    "save_result_path": "magi2-t2va-720p.mp4"
  }'
```

The endpoint returns a task ID, for example:

```json
{"task_id": "91S0-CV0E-FY4G-D6VK-Y9N5", "task_status": "pending", "save_result_path": "magi2-t2va-720p.mp4"}
```

Fill in the returned `task_id` in the following command to query the task status:

```bash
export TASK_ID="<*returned task_id*>"
curl -sS "http://127.0.0.1:8000/v1/tasks/${TASK_ID}/status"
```

The status is `processing` while the task is running and becomes `completed` when it finishes. After the task completes, download the video through the result endpoint:

```bash
curl -f "http://127.0.0.1:8000/v1/tasks/${TASK_ID}/result" -o magi2-t2va-720p.mp4
```

When `save_result_path` is a relative path, the video is generated in the service cache directory and returned by the result endpoint; when an absolute path is specified, the video is written directly to that path.

The container uses the host network, so `127.0.0.1:8000` is the same inside and outside the container, and the commands above can also be run from a host terminal. When run inside the container, the downloaded video lands in the current directory (`/workspace/LightX2V`), which is `$WORKSPACE/LightX2V` on the host.

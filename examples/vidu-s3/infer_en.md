# Vidu S3

## Introduction

Vidu S3 supports audio-driven avatars (Avatar) and reference-image-guided video editing (Editing). The [vLLM-Omni main repository](https://github.com/vllm-project/vllm-omni) already supports Vidu S3. The following describes the streaming video inference deployment on Ascend 950 (A5).

| Model | Number of NPU cards | Parallelism | Default backbone precision |
| --- | ---: | --- | --- |
| Avatar / Editing Mini | 1 | Single card | INT8 |
| Avatar / Editing Pro | 4 | TP4 | W4A8 |

## Environment Preparation

### 1) Deployment Environment

Use the following ARM64 image on Ascend 950DT, which contains vLLM 0.35.0, PyTorch 2.13.0, and TorchNPU 2.13.0.post1.

```bash
export IMAGE=quay.io/ascend/vllm-omni:v0.35.0rc1-a5
docker pull --platform=linux/arm64 "${IMAGE}"

docker run -it --name vidu-s3-950 \
  --runtime=runc --privileged --net=host --shm-size=500g \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci_manager --device /dev/hisi_hdc \
  -v /home:/home -v /mnt:/mnt \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/vnpu.cfg:/etc/vnpu.cfg \
  --entrypoint /bin/bash "${IMAGE}"
```

Inside the container, install from the `main` branch of the vLLM-Omni main repository and check the video-processing dependencies.

```bash
cd /opt
git clone --depth 1 --branch main https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-deps --no-build-isolation
python -c "import av, soundfile"
ffmpeg -version
```

### 2) Model Weights

[Vidu S3 model weights](https://modelscope.cn/models/GensPI/Vidu-S3) (also downloadable from [Hugging Face](https://huggingface.co/GensPI/Vidu-S3)). Before downloading with the commands below, accept the terms of use on the [T5Gemma model page](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it), and run `hf auth login` inside the container after access is granted. If the server cannot reach Hugging Face, download the weights on an internet-connected machine and copy them to the server following the directory structure below.

```bash
export MODEL=/mnt/share/weight/Vidu-S3
export VIDU_REVISION=7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6
export VARIANT=avatar-mini  # Optional: avatar-pro, editing-mini, editing-pro
export TASK=${VARIANT%-*}

hf download GensPI/Vidu-S3 --revision "${VIDU_REVISION}" --local-dir "${MODEL}" \
  --include 'model_index.json' --include 'lightvae/*' \
  --include "${VARIANT}/backbone/quantized/*" --include "refiner/${TASK}/quantized/*"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "${MODEL}/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "${MODEL}/local/text_encoder"

# Required only for the Avatar task
if [ "${TASK}" = avatar ]; then
  hf download GensPI/Vidu-S3 --revision "${VIDU_REVISION}" --local-dir "${MODEL}" --include 'audio_vae/*'
  hf download facebook/wav2vec2-base-960h --local-dir "${MODEL}/local/wav2vec"
fi
```

When switching models, change `VARIANT` and rerun the download commands to ensure that all weight shards are complete. `VARIANT` is used for downloading only; the corresponding deployment configuration must still be selected when starting the service.

Weights directory layout:

```text
Vidu-S3/
├── model_index.json
├── avatar-mini/backbone/quantized/  # INT8
├── avatar-pro/backbone/quantized/   # W4A8
├── editing-mini/backbone/quantized/
├── editing-pro/backbone/quantized/
├── refiner/avatar/quantized/
├── refiner/editing/quantized/
├── audio_vae/
├── lightvae/decoder.safetensors
└── local/
    ├── video_vae/Wan2.2_VAE.pth
    ├── text_encoder/
    └── wav2vec/
```

## Start the Service

Place the [official sample assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets) directly under `/home/vidu-assets`. Start one service at a time by running the following command inside the container. If you change the port, update `--port` on the client accordingly.

```bash
cd /opt/vllm-omni
export MODEL=/mnt/share/weight/Vidu-S3
export PORT=9098
export HF_HUB_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

### Ascend 950, Single Card (Mini)

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export CONFIG=vllm_omni/deploy/vidu_s3_mini_realtime.yaml

# Editing Mini: uncomment the following two lines
# sed 's/model_variant: avatar-mini/model_variant: editing-mini/' "$CONFIG" > /tmp/vidu-s3-editing-mini.yaml
# export CONFIG=/tmp/vidu-s3-editing-mini.yaml

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port "${PORT}" \
  --served-model-name vidu-s3 \
  --deploy-config "${CONFIG}" \
  --allowed-local-media-path /home/vidu-assets \
  --stage-init-timeout 1800 --init-timeout 2100
```

### Ascend 950, Four Cards (Pro)

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export HCCL_ALGO=allgather:mesh
export CONFIG=vllm_omni/deploy/vidu_s3_pro_realtime.yaml

# Editing Pro: uncomment the following two lines
# sed 's/model_variant: avatar-pro/model_variant: editing-pro/' "$CONFIG" > /tmp/vidu-s3-editing-pro.yaml
# export CONFIG=/tmp/vidu-s3-editing-pro.yaml

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port "${PORT}" \
  --served-model-name vidu-s3 \
  --deploy-config "${CONFIG}" \
  --allowed-local-media-path /home/vidu-assets \
  --stage-init-timeout 1800 --init-timeout 2100
```

The Pro configuration already includes `tensor_parallel_size: 4`. Both deployments can use a BF16 backbone: copy the corresponding YAML, add `backbone_precision: bf16` under `stages[0].model_config`, and prepare the complete weights of `<variant>/backbone/bf16/`; the Refiner remains INT8 by default.

## Send Inference Requests

After the service starts, open another terminal on the host and run `docker exec -it -w /opt/vllm-omni vidu-s3-950 /bin/bash`. Select the WebSocket request for the started service. Mini and Pro share the same client commands.

### Avatar

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 9098 --model vidu-s3 \
  --no-helios-distilled-preset --fps 24 --num-frames 37 \
  --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params '{"image_path":"/home/vidu-assets/avatar_example_image.png","audio_path":"/home/vidu-assets/avatar_example_audio.wav","backbone_resolution":"512"}' \
  --output avatar.mp4
```

### Editing

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 9098 --model vidu-s3 \
  --no-helios-distilled-preset --fps 24 --num-frames 37 \
  --width 832 --height 1248 --seed 42 \
  --prompt "$(cat /home/vidu-assets/editing_example_prompt.txt)" \
  --extra-params '{"video_path":"/home/vidu-assets/editing_example_source.mp4","reference_image_paths":["/home/vidu-assets/editing_example_subject.webp","/home/vidu-assets/editing_example_background.png"],"backbone_resolution":"512"}' \
  --output editing.mp4
```

Inference results are saved as MP4 files. Use the following command to verify the actual decoded frame count, frame rate, and audio track.

```bash
export OUTPUT=avatar.mp4  # For the Editing task, change to editing.mp4
ffprobe -v error -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate \
  -of json "${OUTPUT}"
```

WebSocket inference for Avatar Mini, Editing Mini, Avatar Pro, and Editing Pro has been verified on Ascend 950DT.

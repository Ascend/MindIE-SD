# Vidu S3

## 简介

Vidu S3 支持音频驱动数字人（Avatar）和参考图引导的视频编辑（Editing）。[vLLM-Omni 主仓](https://github.com/vllm-project/vllm-omni)已支持 Vidu S3。下文介绍 Ascend 950（A5）上的流式视频推理部署。

| 模型 | NPU 卡数 | 并行方式 | 默认 Backbone 精度 |
| --- | ---: | --- | --- |
| Avatar / Editing Mini | 1 | 单卡 | INT8 |
| Avatar / Editing Pro | 4 | TP4 | W4A8 |

## 环境准备

### 1）部署环境

在 Ascend 950DT 上使用以下 ARM64 镜像，内含 vLLM 0.35.0、PyTorch 2.13.0 和 TorchNPU 2.13.0.post1。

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

在容器内从 vLLM-Omni 主仓的 `main` 分支安装，并检查视频处理依赖。

```bash
cd /opt
git clone --depth 1 --branch main https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu python -m pip install -e . --no-deps --no-build-isolation
python -c "import av, soundfile"
ffmpeg -version
```

### 2）模型权重

[Vidu S3 模型权重](https://modelscope.cn/models/GensPI/Vidu-S3)（亦可通过 [Hugging Face](https://huggingface.co/GensPI/Vidu-S3) 下载）。使用下方命令下载前，请在 [T5Gemma 模型页面](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) 接受使用条款，获得访问权限后在容器内执行 `hf auth login`。如果服务器无法访问 Hugging Face，可在联网机器上下载，再按下方目录结构复制到服务器。

```bash
export MODEL=/mnt/share/weight/Vidu-S3
export VIDU_REVISION=7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6
export VARIANT=avatar-mini  # 可选 avatar-pro、editing-mini、editing-pro
export TASK=${VARIANT%-*}

hf download GensPI/Vidu-S3 --revision "${VIDU_REVISION}" --local-dir "${MODEL}" \
  --include 'model_index.json' --include 'lightvae/*' \
  --include "${VARIANT}/backbone/quantized/*" --include "refiner/${TASK}/quantized/*"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "${MODEL}/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "${MODEL}/local/text_encoder"

# 仅 Avatar 任务需要
if [ "${TASK}" = avatar ]; then
  hf download GensPI/Vidu-S3 --revision "${VIDU_REVISION}" --local-dir "${MODEL}" --include 'audio_vae/*'
  hf download facebook/wav2vec2-base-960h --local-dir "${MODEL}/local/wav2vec"
fi
```

切换模型时，修改 `VARIANT` 并重新执行下载命令，确保所有权重分片齐全。`VARIANT` 仅用于下载，启动服务时还需选择相应的部署配置。

权重目录示意：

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

## 启动服务

将[官方样例素材](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)直接放在 `/home/vidu-assets` 下。每次启动一个服务，在容器内执行以下命令。如果更换端口，请同步修改客户端的 `--port`。

```bash
cd /opt/vllm-omni
export MODEL=/mnt/share/weight/Vidu-S3
export PORT=9098
export HF_HUB_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

### Ascend 950 单卡（Mini）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export CONFIG=vllm_omni/deploy/vidu_s3_mini_realtime.yaml

# Editing Mini：取消以下两行注释
# sed 's/model_variant: avatar-mini/model_variant: editing-mini/' "$CONFIG" > /tmp/vidu-s3-editing-mini.yaml
# export CONFIG=/tmp/vidu-s3-editing-mini.yaml

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port "${PORT}" \
  --served-model-name vidu-s3 \
  --deploy-config "${CONFIG}" \
  --allowed-local-media-path /home/vidu-assets \
  --stage-init-timeout 1800 --init-timeout 2100
```

### Ascend 950 四卡（Pro）

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export HCCL_ALGO=allgather:mesh
export CONFIG=vllm_omni/deploy/vidu_s3_pro_realtime.yaml

# Editing Pro：取消以下两行注释
# sed 's/model_variant: avatar-pro/model_variant: editing-pro/' "$CONFIG" > /tmp/vidu-s3-editing-pro.yaml
# export CONFIG=/tmp/vidu-s3-editing-pro.yaml

vllm serve "${MODEL}" --omni \
  --host 127.0.0.1 --port "${PORT}" \
  --served-model-name vidu-s3 \
  --deploy-config "${CONFIG}" \
  --allowed-local-media-path /home/vidu-assets \
  --stage-init-timeout 1800 --init-timeout 2100
```

Pro 配置已包含 `tensor_parallel_size: 4`。两种部署均可选择 BF16 Backbone：复制对应 YAML，在 `stages[0].model_config` 下增加 `backbone_precision: bf16`，并准备 `<variant>/backbone/bf16/` 的完整权重；Refiner 默认仍为 INT8。

## 发送推理请求

服务启动后，在宿主机另开终端，执行 `docker exec -it -w /opt/vllm-omni vidu-s3-950 /bin/bash`。根据已启动的服务选择对应的 WebSocket 请求，Mini 和 Pro 共用客户端命令。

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

推理结果保存为 MP4 文件。可用以下命令核对实际解码帧数、帧率和音轨。

```bash
export OUTPUT=avatar.mp4  # Editing 任务改为 editing.mp4
ffprobe -v error -count_frames \
  -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames,sample_rate \
  -of json "${OUTPUT}"
```

Avatar Mini、Editing Mini、Avatar Pro 和 Editing Pro 的 WebSocket 推理均已在 Ascend 950DT 上验证通过。

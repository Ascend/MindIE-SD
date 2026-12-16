# MAGI-2 Preview

## 简介

MAGI-2 Preview 支持文本生成音视频（T2VA），也可以根据单张首帧图和文本提示词生成音视频（I2VA）。本文使用 vLLM-Omni 的 `Magi2Pipeline` 在 Atlas 350 和 Atlas 850 上配置 BF16 推理。文本编码器先编码提示词；I2VA 还通过图像 VAE 编码首帧条件。DiT 对视频和音频潜变量联合去噪，再分别解码并封装为带声音的 MP4。[模型权重与模型卡](https://huggingface.co/sand-ai/MAGI-2-preview) · [本版本推理流水线](https://github.com/vllm-project/vllm-omni/blob/67688ee17a0b91423956845324fc7d8aee85e38e/vllm_omni/diffusion/models/magi2/pipeline_magi2.py)

## 目标机型

| 产品 | 270P 推荐规模 | 540P 推荐规模 | 任务 |
| --- | --- | --- | --- |
| Atlas 350 加速卡 | 单机 4 卡或 8 卡 | 单机 4 卡 | T2VA、I2VA |
| Atlas 850 风冷超节点 | 单机 4 卡或 8 卡 | 单机 4 卡 | T2VA、I2VA |

本文将低分辨率档位称为 **270P**，请求接口使用模型预设名 `272p`，实际输出为 **448×256**。**540P** 对应 `540p`，输出为 **896×512**。

## 环境准备

### 模型权重

在宿主机上安装 Hugging Face CLI，选择有足够空间的模型目录，下载完整模型。容器内将以 `/weights` 访问该目录。下面默认下载 `main`；多次对比时可在下载命令中追加 `--revision <模型提交 SHA>`，使各次运行使用相同权重。

```bash
export MODEL=/path/to/MAGI-2-preview
hf download sand-ai/MAGI-2-preview --local-dir "$MODEL"
```

| 根目录下的组件 | 用途 |
| --- | --- |
| `preview/`、`text_encoder/` | Preview DiT、Qwen 文本编码器及分片索引 |
| `turbo_vae/` | 将生成的视频潜变量解码为视频帧 |
| `stable-audio-open-1.0/` | 将音频潜变量解码为波形 |
| `vae/` | 参考图像编码器权重；该版本在启动时也会检查 `Wan2.2_VAE.pth` |
| `refiner/` | 独立的高分辨率精修模型；本文的两个原生档位均使用 Preview 流水线 |

### 部署环境

#### 官方 Docker 镜像

本文选用 `quay.io/ascend/vllm-omni:nightly-20261201-67688ee-a5`。[Quay 镜像仓库](https://quay.io/repository/ascend/vllm-omni?tab=tags)

在宿主机进入自选工作目录，沿用上一步的模型绝对路径 `MODEL`。以下命令将当前目录挂载为容器工作目录 `/workspace`，将权重只读挂载到 `/weights`。

```bash
export IMAGE=quay.io/ascend/vllm-omni:nightly-20261201-67688ee-a5
export CONTAINER_NAME=magi2-preview

docker pull "$IMAGE"
docker run -it --name "$CONTAINER_NAME" \
  --network host --shm-size 128g \
  --ulimit memlock=-1:-1 --ulimit nofile=65536:65536 \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/ummu --device /dev/uburma \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL:/weights:ro" -v "$PWD:/workspace" -w /workspace \
  "$IMAGE" /bin/bash
```

示例映射八张 NPU，以便在同一容器中选择四卡或八卡服务。仅分配四卡时，保留分配到的四个 `/dev/davinciN`，并在启动服务时使用对应的物理卡号。设备节点按宿主机驱动配置调整：若没有 `/dev/ummu` 或 `/dev/uburma`，移除相应映射；若驱动提供并要求 `/dev/hisi_hdc`，追加 `--device /dev/hisi_hdc`。驱动目录的只读挂载包含 `topo`。[MindIE SD 安装指导](../../docs/zh/installation.md)

## 启动服务

### 准备容器环境

在刚创建的**容器内**执行以下命令。服务监听宿主机回环地址 `127.0.0.1:8091`，后续请求从同一台宿主机发送。镜像内的 `imageio_ffmpeg` 提供音视频封装所需的 FFmpeg。

```bash
export GLOO_SOCKET_IFNAME=lo
export VLLM_TARGET_DEVICE=npu VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=14400
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=14400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAGI2_DETERMINISTIC=0
export LD_PRELOAD=libjemalloc.so.2
bin_dir=$(mktemp -d)
ln -s "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$bin_dir/ffmpeg"
export PATH="$bin_dir:$PATH"
```

### 启动推理服务

Atlas 350 和 Atlas 850 使用同一条启动命令。下方示例可直接启动 **270P USP4（4 卡）** 服务。使用其他配置时，按表中对应列替换参数值，并在命令末尾追加标为“添加”的开关。实际输出分辨率由请求中的 `size` 和 `resolution` 指定。

| 启动参数 | 270P USP4（4 卡） | 270P CFG2+USP4（8 卡） | 540P USP4（4 卡） |
| --- | --- | --- | --- |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1,2,3` | `0,1,2,3,4,5,6,7` | `0,1,2,3` |
| `--num-gpus` | `4` | `8` | `4` |
| `--text-encoder-tp-size` | `4` | `8` | `4` |
| `--cfg-parallel-size` | `1` | `2` | `1` |
| `--enable-distributed-layerwise-offload` | 不添加 | 不添加 | 添加 |
| `--dlo-no-use-allgather` | 不添加 | 不添加 | 添加 |

三组配置均使用 DiT TP1、Ulysses 4 和 eager 模式。USP4 在四卡间切分序列。CFG2+USP4 将正、负引导分支分到两个四卡组，每组使用 USP4。文本编码器复用全部 NPU，无需额外设备。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 vllm serve /weights --omni --model-class-name Magi2Pipeline \
  --num-gpus 4 --tensor-parallel-size 1 --text-encoder-tp-size 4 \
  --ulysses-degree 4 --cfg-parallel-size 1 \
  --enforce-eager --stage-overrides '{"0":{"pin_cpu_memory":false}}' \
  --init-timeout 3600 --stage-init-timeout 3600 --host 127.0.0.1 --port 8091
```

`--num-gpus` 是该 CLI 的设备数参数，在此对应 NPU 数。540P 的 100 步请求可能超过 DLO 内部 RPC 默认的 600 秒，公共环境变量 `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT` 将等待上限设为 14400 秒，覆盖两种机型的长请求。540P 启动后可在日志中查看 DiT 的 DLO 权重传输模式 `rank-local`。

## 发送请求

服务就绪后，在同一宿主机执行对应的请求。每个示例生成一段 10 秒的带声视频，使用 100 步去噪。预热时将 `num_inference_steps` 改为 `2`。

### 270P 文本生成音视频（T2VA）

```bash
curl -fsS --max-time 3600 http://127.0.0.1:8091/v1/videos/sync \
  -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F 'size=448x256' -F 'extra_params={"resolution":"272p"}' \
  -F 'seconds=10' -F 'num_frames=125' -F 'fps=12.5' \
  -F 'num_inference_steps=100' -F 'seed=42' \
  -o magi2-t2va-270p.mp4 -w 'HTTP %{http_code}, %{time_total} s\n'
```

### 540P 文本生成音视频（T2VA）

```bash
curl -fsS --max-time 14400 http://127.0.0.1:8091/v1/videos/sync \
  -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F 'size=896x512' -F 'extra_params={"resolution":"540p"}' \
  -F 'seconds=10' -F 'num_frames=125' -F 'fps=12.5' \
  -F 'num_inference_steps=100' -F 'seed=42' \
  -o magi2-t2va-540p.mp4 -w 'HTTP %{http_code}, %{time_total} s\n'
```

### I2VA 首帧图

两组 I2VA 示例和性能测试均使用同一张[红狐首帧图](./assets/fox-in-snow.png)（RGB PNG，448×256，宽高比 7:4）。该图取自 MAGI-2 Preview 生成的 T2VA 视频。模型按目标档位的长边等比缩放首帧图。使用此图时，270P 的图像编码输入为 448×256，540P 为 896×512。更换宽高比可能改变图像编码的计算量和显存占用。

请在宿主机的 `examples/magi-2/` 目录下执行 I2VA 请求。单独下载首帧图时，请将其保存到请求执行目录下的 `assets/fox-in-snow.png`。

### 270P 单张首帧图加提示词生成音视频（I2VA）

```bash
curl -fsS --max-time 3600 http://127.0.0.1:8091/v1/videos/sync \
  -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F 'input_reference=@./assets/fox-in-snow.png;type=image/png' \
  -F 'size=448x256' -F 'extra_params={"resolution":"272p"}' \
  -F 'seconds=10' -F 'num_frames=125' -F 'fps=12.5' \
  -F 'num_inference_steps=100' -F 'seed=42' \
  -o magi2-i2va-270p.mp4 -w 'HTTP %{http_code}, %{time_total} s\n'
```

### 540P 单张首帧图加提示词生成音视频（I2VA）

```bash
curl -fsS --max-time 14400 http://127.0.0.1:8091/v1/videos/sync \
  -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F 'input_reference=@./assets/fox-in-snow.png;type=image/png' \
  -F 'size=896x512' -F 'extra_params={"resolution":"540p"}' \
  -F 'seconds=10' -F 'num_frames=125' -F 'fps=12.5' \
  -F 'num_inference_steps=100' -F 'seed=42' \
  -o magi2-i2va-540p.mp4 -w 'HTTP %{http_code}, %{time_total} s\n'
```

## 验证

请求返回 HTTP 200 后，用 `ffprobe` 检查对应的输出文件。下例使用 270P I2VA 的输出；检查其他用例时替换文件名。视频流应与所选档位的尺寸一致，帧率为 25/2，共 125 帧；音频流应为 44.1 kHz 双声道，容器总时长约 10 秒。

```bash
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels:format=duration \
  -of json magi2-i2va-270p.mp4
```

### I2VA 首帧与动作检查

完成 I2VA 请求后，以下命令从 MP4 中提取第一帧。下例使用 270P I2VA 的输出。将导出的 PNG 与请求中上传的首帧图并排查看，核对主体外观、朝向和背景布局，例如红狐的位置与松枝的相对位置。模型会缩放并编码输入图，首帧以内容和构图一致性判断。再播放完整的 100 步结果，观察红狐是否按提示行走、场景是否连续，并试听声音是否与画面相符。两步结果用于检查链路和输出格式。

```bash
ffmpeg -v error -y -i magi2-i2va-270p.mp4 -map 0:v:0 -frames:v 1 magi2-i2va-270p-first-frame.png
```

## 推荐配置性能测试

两种机型的测试视频时长均为 **10 秒**，共 **125 帧**，帧率为 **12.5 FPS**。T2VA 与 I2VA 使用相同的提示词和随机种子。所有 I2VA 用例使用同一张[红狐首帧图](./assets/fox-in-snow.png)。

每个用例先用 2 步去噪预热。正式测试关闭 profiling，每个用例发送一次 100 步去噪请求。端到端耗时取 `curl` 的 `time_total`，包含编码、去噪、解码、MP4 封装和响应传输。I2VA 还包含首帧上传及图像编码。峰值 HBM 取计时期间轮询 `npu-smi info` 观测到的最大单卡占用，按 1024 MiB = 1 GiB 换算。

### Atlas 850 风冷超节点性能测试

实测环境为 AArch64 主机，单卡 HBM 容量 96 GiB。两档分辨率的四卡数据均采自物理卡 0–3。

| 档位（宽×高） | 并行配置 | 任务 | NPU 数 | 文本 TP | DiT DLO | 100 步端到端耗时（s） | 峰值 HBM/NPU（GiB） |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 270P（448×256） | USP4 | T2VA | 4 | 4 | 关闭 | 336.37 | 84.46 |
| 270P（448×256） | USP4 | I2VA | 4 | 4 | 关闭 | 348.00 | 87.06 |
| 270P（448×256） | CFG2+USP4 | T2VA | 8 | 8 | 关闭 | 177.21 | 76.01 |
| 270P（448×256） | CFG2+USP4 | I2VA | 8 | 8 | 关闭 | 182.74 | 77.44 |
| 540P（896×512） | USP4 | T2VA | 4 | 4 | 开启 | 1650.67 | 82.94 |
| 540P（896×512） | USP4 | I2VA | 4 | 4 | 开启 | 1713.25 | 85.25 |

### Atlas 350 加速卡性能测试

实测环境为 x86_64 主机，单卡 HBM 容量 128 GiB。270P 四卡数据采自物理卡 4–7，540P 四卡数据采自物理卡 0–3。

| 档位（宽×高） | 并行配置 | 任务 | NPU 数 | 文本 TP | DiT DLO | 100 步端到端耗时（s） | 峰值 HBM/NPU（GiB） |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| 270P（448×256） | USP4 | T2VA | 4 | 4 | 关闭 | 268.57 | 85.36 |
| 270P（448×256） | USP4 | I2VA | 4 | 4 | 关闭 | 278.15 | 87.96 |
| 270P（448×256） | CFG2+USP4 | T2VA | 8 | 8 | 关闭 | 148.71 | 76.87 |
| 270P（448×256） | CFG2+USP4 | I2VA | 8 | 8 | 关闭 | 152.83 | 78.31 |
| 540P（896×512） | USP4 | T2VA | 4 | 4 | 开启 | 3147.58 | 83.83 |
| 540P（896×512） | USP4 | I2VA | 4 | 4 | 开启 | 4545.02 | 86.01 |

## 支持的优化项

| 优化项 | 开启配置 |
| --- | --- |
| DiT USP 并行 | `--ulysses-degree N` |
| CFG 并行（正、负引导分支） | `--cfg-parallel-size 2` |
| 文本编码器 TP 并行 | `--text-encoder-tp-size N` |
| DiT DLO（rank-local） | `--enable-distributed-layerwise-offload --dlo-no-use-allgather` |

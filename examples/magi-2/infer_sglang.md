# MAGI-2 昇腾推理指南（SGLang 平台部署）

本文介绍如何在单机 8 张 Ascend 950 上使用 SGLang 部署 [MAGI-2 Base](https://huggingface.co/sand-ai/MAGI-2)（482B），根据文本、首帧图像或多模态参考素材生成带同步音频的 MP4。示例分辨率为 1280×720，帧率为 25 fps。

首次部署建议使用 [SGLang Cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#ascend-950) 推荐的 **MXFP8 分层卸载**，按文生视频示例生成 250 帧（10 秒）视频。其他配置可根据视频时长和显存需求选择。

| 推理配置 | 每卡常驻的 DiT 层数 | 推荐帧数 | 适用场景 |
| --- | ---: | ---: | --- |
| MXFP8 分层卸载 | 32/40 | 250 | 生成 10 秒视频，其余 8 层按需从主机内存加载 |
| MXFP8 + MXFP4 混合精度 | 40/40 | 250 | 生成 10 秒视频，减少去噪期间的权重搬运 |
| MXFP8 全常驻 | 40/40 | 102 | 生成约 4 秒的短视频，保留 MXFP8 精度 |

## 01 准备运行环境

### 1. 获取 SGLang 镜像

按 [SGLang 昇腾安装指导](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) 在宿主机准备 HDK 26.2.0、Docker 和 Ascend Docker Runtime。以下命令在宿主机的同一个 Bash 终端中执行，直到进入容器。

```bash
export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B091
docker pull "$IMAGE"
```

该镜像支持 x86_64 和 AArch64，配套 CANN 9.2.0、Python 3.12、PyTorch 和 `torch_npu` 2.13.0、`triton-ascend` 3.6.0.post3、`sgl-kernel-npu` 2026.12.0.test6。

### 2. 下载模型权重

在宿主机上安装 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)，确认能访问 Base 和 [Turbo VAE](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) 权重。为模型和下载缓存预留约 1 TB 磁盘空间，镜像和输出文件另计。

在 MindIE SD 仓库根目录执行以下命令。将 `MODEL_PATH` 和 `WORK_DIR` 改为本机可写的绝对路径。已有完整权重时，将 `MODEL_PATH` 指向五个组件的共同上级目录，跳过 `hf download` 命令。

```bash
export MODEL_PATH=/data/MAGI-2
export WORK_DIR=/data/magi2-run
mkdir -p "$MODEL_PATH" "$WORK_DIR"

hf download sand-ai/MAGI-2 --local-dir "$MODEL_PATH/base"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$MODEL_PATH/turbo_vae"
hf download Qwen/Qwen3.5-27B --local-dir "$MODEL_PATH/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MODEL_PATH/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$MODEL_PATH/ear_vae"
```

<details>
<summary>检查权重目录中的关键文件（可选）</summary>

若提示文件缺失，请重新执行对应的下载命令。

```bash
(
  cd "$MODEL_PATH" || exit 1
  for file in base/model.safetensors.index.json base/audio_latent_stats.safetensors \
    text_encoder/config.json text_encoder/model.safetensors.index.json \
    turbo_vae/config.json turbo_vae/model.safetensors \
    vae/Wan2.2_VAE.pth ear_vae/pretrained_weight/ear_vae_44k.pyt; do
    test -s "$file" || { echo "Missing $file" >&2; exit 1; }
  done
)
```

</details>

### 3. 创建容器

在宿主机的 MindIE SD 仓库根目录启动容器。示例分配 0 至 7 号设备，将权重和仓库中的[参考图目录](./assets)分别只读挂载到 `/weights` 和 `/inputs`。源码和日志保存在宿主机的 `WORK_DIR` 下。

```bash
docker run -it --name magi2-sglang --runtime=ascend \
  --network=host --shm-size=128g \
  -e ASCEND_VISIBLE_DEVICES=0-7 -e ASCEND_USE_FIA=1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$MODEL_PATH:/weights:ro" \
  -v "$PWD/examples/magi-2/assets:/inputs:ro" \
  -v "$WORK_DIR:/workspace" -w /workspace \
  "$IMAGE" /bin/bash
```

### 4. 安装 MindIE SD

本示例使用 MindIE SD 的量化块稀疏注意力和多头混合专家（MH-MoE）算子。按照所选 SGLang 版本的 [NPU 安装说明](https://github.com/sgl-project/sglang/blob/38721553c1eedc4686e3a39ad336f48129e5ef17/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx#mindie-sd-for-diffusion)，在**容器内**安装 MindIE SD 3.4.0。镜像中已安装该版本时可跳过此步。

```bash
python3 -m pip install 'mindiesd==3.4.0'
```

如需从源码安装，请参阅 [MindIE SD 安装指导](../../docs/zh/installation.md#源码安装)。

### 5. 准备 SGLang 昇腾适配版本

在容器内获取 [SGLang MAGI-2 昇腾适配代码](https://github.com/sgl-project/sglang/pull/62576)。示例使用提交 `38721553c1`，通过 `PYTHONPATH` 加载该版本，并将 `MODEL_PATH` 设置为容器内的权重目录。

```bash
cd /workspace
git init sglang-magi2
git -C sglang-magi2 fetch --depth=1 https://github.com/sgl-project/sglang.git \
  38721553c1eedc4686e3a39ad336f48129e5ef17
git -C sglang-magi2 checkout --detach FETCH_HEAD
python3 -m pip install 'transformers==5.19.0'
export PYTHONPATH="/workspace/sglang-magi2/python${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/weights
python3 -c 'import sglang, torch_npu, mindiesd; print(sglang.__file__)'
```

确认打印的 SGLang 路径位于 `/workspace/sglang-magi2/python` 下。重新进入容器后，在启动服务的终端重新设置 `PYTHONPATH` 和 `MODEL_PATH`。

## 02 部署指导

### 1. 启动服务

在容器内的 Bash 终端设置公共参数，再选择一条启动命令。三种配置均采用 8 路 Ulysses 序列并行、MXFP8 在线量化和稀疏度为 0.8 的块稀疏注意力。服务仅监听宿主机的回环地址，本地参考素材限定在容器的 `/inputs` 目录下。

```bash
cd /workspace
set -o pipefail
unset SGLANG_MAGI2_EXPERT_MXFP4
export OMP_NUM_THREADS=64 HCCL_ALGO=mesh
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
common_args=(
  --model-path "$MODEL_PATH" --pipeline-class-name Magi2BasePipeline
  --host 127.0.0.1 --port 30000 --allowed-local-media-paths /inputs
  --num-gpus 8 --ulysses-degree 8 --quantization mxfp8
  --attention-backend ascend_sparse_attn --attention-backend-config sparsity=0.8
  --use-fsdp-inference false --pin-cpu-memory false --warmup-mode off
)
```

生成 250 帧视频时，推荐使用 **MXFP8 分层卸载**。每张卡常驻 32 层 DiT 权重，其余 8 层按需从主机内存预取。切换到其他配置前，请先停止当前服务。

```bash
sglang serve "${common_args[@]}" \
  --dit-layerwise-offload true --dit-layerwise-resident-layers 32 \
  --dit-layerwise-residency-lifetime permanent --dit-layerwise-residency-policy strided \
  --dit-offload-prefetch-size 1 \
  --component-residency text_encoder=component-offload vae=component-offload \
    turbo_vae=component-offload audio_vae=component-offload \
  2>&1 | tee magi2-mxfp8-offload.log
```

<details>
<summary>MXFP8 + MXFP4 混合精度（250 帧）</summary>

将第 10 至 25 层（从 0 编号）的路由专家量化为 MXFP4，为全部 40 层 DiT 权重常驻显存留出空间。注意力、共享专家和模态投影保留 MXFP8。环境变量只对本次启动生效。

```bash
SGLANG_MAGI2_EXPERT_MXFP4=gate_up_down:16 \
sglang serve "${common_args[@]}" \
  --component-residency transformer=resident text_encoder=component-offload \
    vae=component-offload turbo_vae=component-offload audio_vae=component-offload \
  2>&1 | tee magi2-mixed.log
```

</details>

<details>
<summary>MXFP8 全常驻（102 帧）</summary>

全部 40 层 DiT 权重均以 MXFP8 精度常驻显存。使用此配置时，请将文生视频示例中的 `num_frames` 设为 `102`。

```bash
sglang serve "${common_args[@]}" \
  --dit-cpu-offload false --component-residency text_encoder=component-offload \
  2>&1 | tee magi2-mxfp8-resident.log
```

</details>

### 2. 文生视频示例（T2VA）

服务就绪后，在**同一宿主机另开一个 Bash 终端**，准备好 `curl`、`jq` 和 FFmpeg 提供的 `ffprobe`。以下示例生成 250 帧视频，去噪 16 步，关闭 Cache-DiT。使用 MXFP8 全常驻配置时，将 `num_frames` 改为 `102`。25 fps 下，帧数须满足 `4n + 2`，其中最后一帧重复一次。

执行以下代码后，客户端提交请求，每 5 秒查询一次任务状态，完成后将 MP4 下载到当前目录。如果只需测试首帧或多模态参考输入，可仅复制执行 `generate_magi2_video` 函数定义，再在同一终端运行第 3 步或第 4 步的示例。

```bash
generate_magi2_video() (
  set -euo pipefail
  api=http://127.0.0.1:30000/v1/videos
  job=$(curl -fsS "$api" -H 'Content-Type: application/json' --data "${1:?请提供请求体}")
  id=$(jq -er '.id' <<< "$job")
  echo "Task ID: $id"
  for ((i=0; i<720; i++)); do
    job=$(curl -fsS "$api/$id")
    case $(jq -er '.status' <<< "$job") in
      completed) break ;;
      queued|in_progress|processing|running) sleep 5 ;;
      *) echo "$job" >&2; exit 1 ;;
    esac
  done
  jq -e '.status == "completed"' <<< "$job" >/dev/null || {
    echo "Timed out: $api/$id" >&2
    exit 1
  }
  curl -fsS "$api/$id/content" -o "magi2-$id.mp4"
  echo "Saved magi2-$id.mp4"
  ffprobe -v error -count_frames \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,channels:format=duration \
    -of json "magi2-$id.mp4"
)

t2va_payload='{
  "prompt": "A waterfall flows over mossy rocks in a sunlit forest. The camera moves slowly toward the falls. Water splashes and birds sing.",
  "size": "1280x720", "fps": 25, "num_frames": 250,
  "num_inference_steps": 16, "seed": 42, "guidance_scale": 1,
  "quality": "high", "enable_cache_dit": false
}'
generate_magi2_video "$t2va_payload"
```

首次请求可能触发编译。若等待超时，可使用打印的任务地址继续查询。成功后检查 `ffprobe` 输出，视频流应为 1280×720，`avg_frame_rate` 为 `25/1`，`nb_read_frames` 与请求帧数一致。音频流的 `sample_rate` 应为 `44100`，`channels` 为 `2`。

<details>
<summary>检查 MindIE SD 算子和权重常驻情况</summary>

在宿主机上进入创建容器时指定的工作目录（示例为 `/data/magi2-run`），执行以下命令。混合精度和 MXFP8 全常驻配置的日志文件分别为 `magi2-mixed.log` 和 `magi2-mxfp8-resident.log`。

```bash
grep -E 'W4A4 routed experts in|using mhMoE|declined input|using EagleQBSA|packed MXFP8 Ulysses|DiT resident blocks' magi2-mxfp8-offload.log
```

- `using EagleQBSA mix, sparsity=0.8` 表示执行了 MindIE SD 量化块稀疏注意力。
- `W4A4 routed experts in 16/36 MoE blocks` 表示选中了 16 个混合精度层。`using mhMoE w4a4` 和 `using mhMoE w8a8` 表示对应的本地专家算子已执行。出现 `declined input` 时，对应计算回退到分组矩阵乘。
- `DiT resident blocks` 表示常驻设备的 DiT 层数。分层卸载时为 `32/40`，混合精度和 MXFP8 全常驻时为 `40/40`。

有关算子调用和回退条件，请参阅 [SGLang 的 MAGI-2 昇腾实现](https://github.com/sgl-project/sglang/blob/38721553c1eedc4686e3a39ad336f48129e5ef17/python/sglang/multimodal_gen/runtime/models/dits/magi2_npu.py)。

</details>

### 3. 首帧图生视频示例（I2VA）

`input_reference` 使用服务端可读的路径。示例将仓库中的[红狐图片](./assets/fox-in-snow.png)作为首帧，模型会按目标宽高比居中裁剪。

```bash
generate_magi2_video '{
  "prompt": "The fox takes a few steps through the snow. Wind shakes the pine branches and snow crunches under its paws.",
  "input_reference": "/inputs/fox-in-snow.png",
  "size": "1280x720", "fps": 25, "num_frames": 102,
  "num_inference_steps": 16, "seed": 42, "guidance_scale": 1,
  "quality": "high", "enable_cache_dit": false
}'
```

### 4. 参考音视频生成示例（Ref2VA）

`reference_groups` 中的素材依次对应提示词中的 `ref_1`、`ref_2` 等。此处用同一张图片指定红狐的外观，首帧构图由模型生成。还可以在后续组中用 `video_path` 或 `audio_path` 引用挂载到 `/inputs` 的视频或音频。

```bash
generate_magi2_video '{
  "prompt": "The fox from ref_1 crosses a frozen lake at sunrise. The shot starts wide, with the sound of wind over the ice.",
  "reference_groups": [{"image_path": "/inputs/fox-in-snow.png"}],
  "size": "1280x720", "fps": 25, "num_frames": 102,
  "num_inference_steps": 16, "seed": 42, "guidance_scale": 1,
  "quality": "high", "enable_cache_dit": false
}'
```

### 5. Cache-DiT 加速配置（可选）

自适应 Cache-DiT 根据残差变化决定是否复用计算结果。以下命令在第 2 步的 `t2va_payload` 基础上开启缓存，并将去噪步数改为 100，保留原请求的提示词和帧数。按 [Cookbook 的 Ascend 请求配置](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#ascend-request)，分层卸载和混合精度使用 250 帧，MXFP8 全常驻使用 102 帧。

```bash
cached_payload=$(jq '.num_inference_steps = 100 | .enable_cache_dit = true |
  .cache_dit_params = {
    "enable_adaptive_rdt": true, "residual_diff_threshold": 0.4,
    "Fn_compute_blocks": 2, "Bn_compute_blocks": 1, "max_warmup_steps": 4,
    "max_continuous_cached_steps": 2, "enable_taylorseer": true, "taylorseer_order": 2
  }' <<< "${t2va_payload:?请先设置 T2VA 请求体}") &&
  generate_magi2_video "$cached_payload"
```

将上面的 `100` 改为 `16` 即可比较相同步数下启用和关闭缓存的效果。100 步请求不要使用仅适用于 16 步的 `magi2_*` 缓存预设。

如需单独测试 MXFP8 Ulysses 通信，可在 `quality` 为 `high` 的请求顶层添加 `"ulysses_comm_quantization": "fp8"`。生效时日志包含 `packed MXFP8 Ulysses executed`。

### 6. 性能参考

以下数据引自 [SGLang Cookbook 的 Ascend 950 测试](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#text-to-video-with-audio)，仅供估算资源需求。官方使用单机 8 卡、1280×720、25 fps、250 帧、种子 42、注意力稀疏度 0.8 和自适应 Cache-DiT。每项为预热后单次请求的服务端流水线耗时和单卡峰值预留显存，不含客户端轮询及下载时间。

| 去噪步数 | 配置 | 流水线耗时（秒） | 峰值预留显存（GiB/卡） |
| ---: | --- | ---: | ---: |
| 16 | MXFP8 分层卸载 | 114.65 | 87.95 |
| 16 | MXFP8 + MXFP4 混合精度 | 106.63 | 88.33 |
| 100 | MXFP8 分层卸载 | 521.67 | 88.33 |
| 100 | MXFP8 + MXFP4 混合精度 | 395.21 | 88.51 |

两组配置同时改变了专家精度和常驻层数。复现时请使用官方请求中的提示词和缓存参数。首次运行示例默认关闭缓存，耗时会有差异。

量化、稀疏注意力和缓存可能影响生成结果。比较配置时，请固定提示词、输入素材、随机种子和步数，分别检查画面、运动和音频质量。

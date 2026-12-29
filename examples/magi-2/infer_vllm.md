# MAGI-2 昇腾推理指南（vLLM-Omni 平台部署）

## 概述

在 vLLM-Omni 平台上部署 [SandAI MAGI-2](https://huggingface.co/sand-ai/MAGI-2)。同一个服务可以根据[文本提示词](#文生视频-t2v)、[首帧图像](#首帧图生视频-i2v)或[按顺序上传的参考视频](#参考视频生成-ref2v)生成视频。请每次只发送一个请求。

| 配置项 | 示例配置 |
| --- | --- |
| 视频 | 分辨率 1280×720，帧率 25 帧/秒，时长 10 秒（共 250 帧） |
| 音频 | 44.1 kHz 立体声 |
| 采样 | 去噪 16 步，随机种子为 42 |
| Transformer | 默认使用 BF16，可选 [MX 量化](#量化配置)。采用即时执行模式，张量并行度为 1（TP1），Ulysses 并行度为 8（USP8），MoE 头并行度为 8（HP8） |
| 文本编码器 | Qwen3.5-27B 在相同的 8 个进程上执行张量并行（TP8） |
| 视频解码器 | Turbo VAE 沿时间维度分块，使用 8 路并行解码（VAE8） |
| 权重卸载 | 每个进程独立执行分布式逐层卸载（DLO），常驻的 Transformer 层数为 0。仅 BF16 模式为每个进程预留 16 GiB 锁页内存作为缓存 |

## 硬件要求

在同一台 A5、A2 或 A3 服务器上分配 8 张 NPU 卡。参考环境使用 8 张 Ascend 950DT，每张卡配备 96 GiB 高带宽内存（HBM）。

服务通过 DLO 从主机内存逐层加载 Transformer 权重。在 BF16 模式下，仅缓存一项就需要预留最多 128 GiB 主机锁页内存（每个工作进程 16 GiB）。模型权重、数据暂存和运行时还需要额外的主机内存。

## 软件环境

在主机上按机型选择一组命令，拉取预装了 vLLM-Omni 的 MAGI-2 镜像。请在同一终端中继续创建容器，以便使用已设置的 `IMAGE` 变量。

### A5 镜像

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2-a5
docker pull "$IMAGE"
```

### A2 镜像

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2
docker pull "$IMAGE"
```

### A3 镜像

```bash
export IMAGE=quay.io/ascend/vllm-omni:magi-2-a3
docker pull "$IMAGE"
```

## 准备模型权重

可以使用已有的 MAGI-2 权重，也可以按照[权重下载说明](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/recipes/SandAI/MAGI-2/MAGI-2-B300.md#prepare-the-checkpoint)下载并整理各组件的权重。请预留约 955 GB 磁盘空间，确认权重目录包含下表中的子目录。

| 子目录 | 内容 |
| --- | --- |
| `base/` 和 `turbo_vae/` | MAGI-2 Transformer 权重分片、音频潜变量统计数据和 Turbo 视频解码器 |
| `text_encoder/` | Qwen3.5-27B 权重、处理器和带对话模板的分词器 |
| `vae/` | Wan2.2 图像编码器权重（`Wan2.2_VAE.pth`） |
| `ear_vae/pretrained_weight/` | EAR 音频编解码器权重（`ear_vae_44k.pyt`） |

## 创建容器

根据机型执行下方对应的命令。两组命令都使用主机上的 0 至 7 号 NPU，并将权重只读挂载到容器内的 `/models/MAGI-2`。请将 `/path/to/MAGI-2` 替换为权重根目录的绝对路径。如果符号链接指向目录外的文件，请同时挂载链接目标，确保容器内可以访问。

### A5（Ascend 950DT、950PR）

以下示例映射 UB 设备，并将主机上的 HCCL 通信配置文件 `/etc/hccl_rootinfo.json` 只读挂载到容器内的同一路径。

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

A2 和 A3 共用以下设备挂载参数。请确认 `IMAGE` 已设置为对应机型的镜像。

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

## 在线推理

### 启动服务

在容器内执行启动命令。请将 `MODEL_PATH` 指向包含 `base/` 和 `turbo_vae/` 的权重根目录，vLLM-Omni 会自动识别模型。以下设置仅对当前服务及其工作进程生效。

HTTP 请求、模型执行远程调用（RPC）和后台输出各自的默认超时时间均为 600 秒。生成一段 10 秒的视频可能需要更长时间，因此示例将三项超时时间都设为 7200 秒。

所有模式均保留 `pin_cpu_memory` 的默认值 `true`。每个进程独立加载自己的专家权重，因此启动命令禁用了权重 AllGather。文本编码器 TP8 和 VAE8 复用 Transformer 的 8 个进程。VAE8 只对视频解码做并行处理，音频仍由 0 号进程（rank 0）解码。

以下两条命令使用同一份 BF16 权重。A5 可选择 BF16 或 MXFP8 在线量化，A2/A3 请使用 BF16 启动命令。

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

#### W8A8F8 量化与稀疏注意力

在 Ascend 950 上，以下命令为所有专家、QKV 投影和输出投影启用 MXFP8 在线量化。请保留 `--dtype bfloat16`。RainFusion 使用 `mix` 精度，其精度设置与权重量化方式相互独立。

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

### 量化配置

下文的 MXFP8 和混合精度配置仅适用于 A5。

[BF16 启动命令](#bf16)省略了量化参数，[MXFP8 启动命令](#w8a8f8-量化与稀疏注意力)已包含该参数。切换量化模式时，每条启动命令最多只指定一次 `--diffusion-quantization-config`。

DLO 权重缓存仅适用于未量化的 BF16 权重。使用 MXFP8 或混合精度时，请保留各进程独立执行的 DLO，省略 `magi2_dlo_cache_gib` 参数。

| 模式 | 路由专家 | 共享专家、模态专家、QKV 投影和输出投影 |
| --- | --- | --- |
| BF16（省略量化参数） | BF16 | BF16 |
| MXFP8 | MXFP8 | MXFP8 |
| 混合精度（Mixed） | MXFP4 | MXFP8 |

如需对所有专家、QKV 投影和输出投影使用 **MXFP8**，请使用以下配置。

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"}}' \
```

如需使用**混合精度**，请将量化参数替换为以下配置。此时只有路由专家使用 MXFP4。

```bash
  --diffusion-quantization-config '{"transformer":{"method":"mxfp4"},"transformer.shared_experts":{"method":"mxfp8"}}' \
```

服务启动时，`--diffusion-quantization-config` 会设置 `quantization_config`。其中，`transformer` 指定表中各模块的默认量化格式。混合精度配置通过 `transformer.shared_experts` 将共享专家、模态专家以及两种投影（`linear_qkv` 和 `linear_proj`）的量化格式改为 MXFP8。路由器权重保持 FP32，Split 和 Merge 操作保持 BF16。

### MoE 分块（可选）

原生 MoE 和 NPU MHMoE 默认每块最多处理 `250000` 行词元数据。将 `magi2_moe_chunk_rows` 设为正整数可以调整每块的行数上限，设为 `0` 可以关闭分块。

在 Ascend A2/A3 上，可能需要根据可用 HBM 容量调低上限。减小分块有助于降低专家计算时的显存峰值，但可能增加推理时延。

在 BF16 模式下，将启动命令中的 `--custom-pipeline-args` 替换为以下配置，即可将每块行数上限设为 125000，同时保留 16 GiB 缓存。

```bash
  --custom-pipeline-args '{"magi2_dlo_cache_gib":16,"magi2_moe_chunk_rows":125000}' \
```

在 MXFP8 和混合精度模式下，只需添加分块行数上限。

```bash
  --custom-pipeline-args '{"magi2_moe_chunk_rows":125000}' \
```

### RainFusion 稀疏注意力（可选）

RainFusion 通过块稀疏注意力减少去噪阶段的计算量。[MXFP8 启动命令](#w8a8f8-量化与稀疏注意力)已包含以下配置。A2/A3 如需启用 RainFusion，请将 `precision` 改为 `bf16`，再将该参数加入 BF16 启动命令。

```bash
--diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"precision":"mix","sparsity":0.8,"dense_steps":[0,1,14,15]}}}'
```

| `block_sparse` 参数 | 取值说明 |
| --- | --- |
| `precision` | Ascend 950 使用 `mix`，A2/A3 使用 `bf16`。 |
| `sparsity` | 视频块丢弃比例，取值范围为 `[0, 1)`，默认为 0.8。设为 0 时使用全注意力。 |
| `dense_steps` | 指定使用全部视频块的去噪步骤，步数从 0 开始计数。去噪 16 步时，`[0,1,14,15]` 表示前两步和最后两步。 |

### mHC 融合（可选）

在 Ascend 950 上，对于支持融合的 BF16 输入，MAGI-2 默认启用 mHC 融合。融合算子采用近似计算，可能降低数值精度。

如需保持原生 mHC 的数值精度，请在启动或重启服务前设置以下环境变量。

```bash
export MAGI2_BASE_MHC_FUSION=0
```

### 检查服务状态

在主机上另开一个终端，执行 `docker exec -it magi-2 bash` 进入同一容器，再执行以下命令。等服务返回 HTTP 200 后，切换到可写目录，每次发送一个推理请求。同步接口直接返回 MP4 文件。`seconds` 用于指定视频时长，取值为 1 到 30 之间的整数，单位为秒。

```bash
curl --noproxy '*' -fsS -o /dev/null -w 'HTTP=%{http_code}\n' http://127.0.0.1:8000/health
```

### 文生视频 T2V

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-t2v.mp4"
```

### 首帧图生视频 I2V

将首帧图像 `first.png` 放在客户端当前目录下，或修改以下命令中的文件路径。支持 JPEG、PNG 和 WebP 格式，文件大小不得超过 30 MiB。

```bash
curl --noproxy '*' -fsS --connect-timeout 10 --max-time 7500 \
  "http://127.0.0.1:8000/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string 'prompt=The fox walks forward through the snow.' \
  -F "input_references=@first.png" \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -w 'HTTP=%{http_code}\n' -o "online-i2v.mp4"
```

### 参考视频生成 Ref2V

将 `clip1.mp4` 和 `clip2.mp4` 放在客户端当前目录下。提示词中的 `ref_1` 和 `ref_2` 分别指向第一个和第二个上传的视频。如果只使用一个参考视频，请删除第二个 `input_references` 字段，并在提示词中仅引用 `ref_1`。

每个参考视频须为 MP4 或 MOV 格式，时长为 2 至 30 秒，大小不得超过 50 MiB。每次请求最多上传 10 个视频，总时长不得超过 60 秒。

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

### 异步请求（可选）

对于耗时较长的请求，可以使用 `POST /v1/videos` 异步提交任务。沿用同步请求的表单字段，去掉 `Accept: video/mp4` 请求头，将返回的 JSON 响应保存到文件中。请为每个请求单独保存一份任务文件。

```bash
url="http://127.0.0.1:8000/v1/videos"
curl --noproxy '*' -fsS "$url" \
  --form-string 'prompt=A red fox walks through fresh snow while wind moves the pine branches.' \
  -F seconds=10 -F size=1280x720 -F fps=25 \
  -F num_inference_steps=16 -F seed=42 \
  -o "job.json"
```

如需继续查询任务进度，请从文件中读取任务 ID 并查询状态，无需重新提交请求。

```bash
id=$(python -c 'import json,sys; print(json.load(sys.stdin)["id"])' < "job.json")
job="http://127.0.0.1:8000/v1/videos/$id"
echo "$job"
curl --noproxy '*' -fsS "$job"
```

当任务状态变为 `completed` 时，执行以下命令下载 MP4 文件。

```bash
curl --noproxy '*' -fsS "$job/content" -o "async-t2v.mp4"
```

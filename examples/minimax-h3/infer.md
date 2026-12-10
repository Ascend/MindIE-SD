# MiniMax-H3

本文档介绍 MiniMax-H3 全模态生成模型在昇腾 NPU 上的部署与推理方法，涵盖环境准备、服务启动、请求发送、以训助推及性能测试，适用于在 Atlas 800I A2/A3、Ascend 950PR&950DT 系列产品上部署调优该模型的开发者。

## 1. 简介

2026年8月3日，MiniMax正式开源通用全模态生成模型 MiniMax-H3，有33B参数量，覆盖文本生成音视频（T2VA）、首帧/末帧生成音视频（FL2VA）及多模态参考生成音视频（Ref2VA）等工作流。该模型统一理解文本、图像、视频和声音等多模态上下文，并生成原生双声道音视频，最高支持 15 秒 2K 分辨率输出，在指令遵循、品牌与文字呈现、视频动作迁移等场景展现出较强的可控生成能力。

## 2. 环境准备

### 2.1 模型权重

MiniMax-H3: [下载模型权重](https://huggingface.co/MiniMaxAI/MiniMax-H3)

```bash
export MODEL=/path/to/MiniMax-H3
hf download MiniMaxAI/MiniMax-H3 --local-dir "${MODEL}"
```

下载完成后，权重目录结构应如下：

```text
MiniMax-H3/
├── FL2VA/          # T2VA/FL2VA 任务共用权重
├── Ref2VA/         # Ref2VA 任务权重
└── model_index.json
```

### 2.2 部署环境

#### 2.2.1 官方 Docker 镜像

可以通过[vLLM-Omni镜像仓库](https://quay.io/repository/ascend/vllm-omni?tab=tags)下载vLLM-Omni官方发布的Docker镜像来进行部署。官方镜像中已安装好配套的vllm/vllm-ascend/vllm-omni。具体流程如下，以 Ascend 950PR 系列产品为例：

<details>
<summary>拉取镜像与创建容器命令</summary>

```bash
# 拉取 Ascend 950PR 系列产品镜像，建议拉取最新版本的镜像
docker pull quay.io/ascend/vllm-omni:v0.34.0-a5

# 创建容器
export IMAGE=quay.io/ascend/vllm-omni:v0.34.0-a5
export CONTAINER_NAME=h3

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
  --device /dev/hisi_hdc \
  --device /dev/ummu \
  --device /dev/uburma \
  -v /dev/log:/dev/log \
  -v /home:/home \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/.cache:/root/.cache \
  ${IMAGE} \
  /bin/bash
```

</details>

>[!NOTE] 说明
>
> 若宿主机（如 Atlas 350 等部分 Ascend 950 机型）不存在 `/dev/ummu` 或 `/dev/uburma` 设备，请删除对应 `--device` 参数；Atlas 800I A2 / A3 系列请将 `--device /dev/ummu` 和 `--device /dev/uburma` 替换为 `--device /dev/devmm_svm`；若宿主机未配置 `ascend-docker-runtime` 导致容器内无法访问 NPU，启动容器时请添加 `--privileged=true` 参数。

#### 2.2.2 安装 MindIE SD【可选】

官方镜像中如未安装或需要升级 MindIE SD，请参考 [MindIE SD 安装指导](../../docs/zh/installation.md#源码安装)。

#### 2.2.3 安装最新的 vLLM-Omni【可选】

如果想体验最新的vLLM-Omni，参考如下指导：

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
VLLM_OMNI_TARGET_DEVICE=npu pip install -e . --no-build-isolation -i https://mirrors.aliyun.com/pypi/simple
```

## 3. 启动服务

T2VA/FL2VA任务共享同一份模型权重，Ref2VA的模型权重与之不同。在启动服务时通过传入`--task-type`参数指定任务类型来加载对应的模型权重。其他环境变量和传参配置均为T2VA/FL2VA/Ref2VA通用。如果不指定，默认情况下只会加载T2VA/FL2VA的模型权重。

启动 T2VA/FL2VA服务：

```bash
--task-type fl2va
```

启动 Ref2VA 服务：

```bash
--task-type ref2va
```

<!-- npu="950" id2 -->
### 3.1 Ascend 950PR&950DT 系列产品

以下是 Ascend 950PR&950DT系列产品适配的 8 卡启动命令，均使用了 8 卡 USP、VAE `tile` 并行，并通过 `--diffusion-offload-config` 仅对 `text_encoder` 开启逐层卸载（不开启 DLO）。
其中，推荐无损优化配置章节只启动了无损优化（融合算子、高性能FA后端）。
推荐有损优化配置章节在推荐无损优化配置的基础上叠加了DiT的稀疏FA和在线MXFP8量化，另外提供了其他可选的有损优化配置。

#### 3.1.1 推荐无损（BF16）优化配置

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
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
  --diffusion-attention-backend FLASH_ATTN
```

#### 3.1.2 推荐有损（W8A8F8+80%稀疏）优化配置

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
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

<!-- end id2 -->

<!-- npu="A3,910b" id1 -->
### 3.2 Atlas 800I A2 推理服务器 / Atlas 800I A3 超节点服务器

以下是 Atlas 800I A2 推理服务器 / Atlas 800I A3 超节点服务器适配的 8 卡启动命令，均使用了 8 卡 USP、8 卡文本编码器 TP、逐层卸载、VAE `tile` 并行。
其中，推荐无损优化配置章节只启动了无损优化（融合算子、高性能FA后端）；推荐有损优化配置章节在推荐无损优化配置的基础上叠加了DiT的稀疏FA和在线INT8量化，另外提供了其他可选的有损优化配置。

#### 3.2.1 推荐无损（BF16）优化配置

<details>
<summary>Atlas 800I A2/A3 推荐无损（BF16）优化配置</summary>

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-distributed-layerwise-offload \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-backend FLASH_ATTN
```

</details>

#### 3.2.2 推荐有损（INT8+80%稀疏）优化配置

<details>
<summary>Atlas 800I A2/A3 推荐有损（INT8+80%稀疏）优化配置</summary>

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-distributed-layerwise-offload \
  --enable-diffusion-pipeline-profiler \
  --diffusion-quantization-config '{"transformer":{"method":"int8"}}' \
  --diffusion-attention-config '{"default": {"backend": "RAINFUSION_ATTN",
      "block_sparse": {"sparsity": 0.8, "start_step": 12}}}'
```

</details>

#### 3.2.3 A3 Lite（16 die）YAML 部署

请使用 vLLM-Omni `quay.io/ascend/vllm-omni:v0.34.0-a3` 或更高版本的 `-a3` 镜像。从此版本起，vLLM-Omni 提供本节所用的三阶段部署 YAML。将下方命令中的 `DEPLOY_CONFIG` 设置为容器内的 YAML 文件路径。
[部署 YAML](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/minimax_h3_disaggregated_16card_agkv2.yaml)

以下命令启动 T2VA / FL2VA 服务，并将 Stage 0 的显存预算覆盖为 `0.4`。

<details>
<summary>A3 Lite（16 die）YAML 部署命令</summary>

```bash
export MODEL=/path/to/MiniMax-H3
export DEPLOY_CONFIG=/path/to/minimax_h3_disaggregated_16card_agkv2.yaml
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=80000
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=36000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE=ascend_laser_attention
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export MIMALLOC_PURGE_DELAY=0

vllm serve "${MODEL}" \
  --omni --host 127.0.0.1 --port "${PORT}" \
  --task-type fl2va \
  --deploy-config "${DEPLOY_CONFIG}" \
  --stage-overrides '{"0":{"gpu_memory_utilization":0.4}}' \
  --stage-init-timeout 1800 --init-timeout 1800
```

</details>

此 YAML 使用 AllGather-KV 2，请勿叠加前文的 `RAINFUSION_ATTN` 配置。

<!-- end id1 -->

### 3.3 通用可选性能优化配置：使能 Cache-DiT

在对应硬件的推荐配置启动命令末尾追加以下参数，启用 DiT block 缓存与 TaylorSeer 外推（环境变量与其余启动参数均保持不变）：

```bash
  --cache-backend cache_dit \
  --enable-cache-dit-summary \
  --cache-config '{"Fn_compute_blocks":2,"Bn_compute_blocks":1,"max_warmup_steps":4,"residual_diff_threshold":0.4,"max_continuous_cached_steps":4,"enable_taylorseer":true,"taylorseer_order":2}'
```

## 4. 发送请求

### 4.1 T2VA 文生视频

<details>
<summary>T2VA 请求命令</summary>

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'width=1344' \
  -F 'height=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=1101" \
  -F 'extra_params={"task":"t2va","duration":5.0}' \
  -o "t2va.mp4"
```

</details>

### 4.2 FL2VA 参考首帧/末帧生视频

<details>
<summary>FL2VA 请求命令</summary>

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""
export FIRST_FRAME=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=1101" \
  -F "input_references=@${FIRST_FRAME};type=image/png" \
  -F 'extra_params={"task":"fl2va","duration":5.0}' \
  -o "fl2va.mp4"
```

</details>

FL2VA 通过 `short_edge` 控制短边长度，宽高比由 `aspect_ratio` 或首帧图像决定。

### 4.3 Ref2VA 参考视频/音频生视频

<details>
<summary>Ref2VA 请求命令</summary>

```bash
# 文本 + 参考视频生成音视频
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT=""
export VIDEO_REF=""

HDR_FILE=$(mktemp)
curl -sS -D "$HDR_FILE" -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=50' \
  -F "flow_shift=12.0" \
  -F "audio_flow_shift=3.0" \
  -F "seed=2101" \
  -F 'extra_params={"task":"ref2va","duration":5.0}' \
  -F "input_references=@${VIDEO_REF};type=video/mp4" \
  -o "ref2va.mp4"
```

</details>

## 5. 以训助推

MiniMax-H3 提供 FlashGen 四步推理、SLA 稀疏注意力及原生 C7 W4A4 量化，可按需分别配置或组合使用。

| 功能 | 推理方式 | 使用说明 |
| --- | --- | --- |
| FlashGen 四步 LoRA | 加载场景对应的 LoRA 与四步采样调度，支持 T2VA、FL2VA 和 Ref2VA | [四步在线 LoRA](./flashgen-sla-qat.md#flashgen-4-步在线-lora) |
| SLA 稀疏注意力 | 主干使用 BF16 或 FP8 稀疏分支，线性修正保持 BF16；文本与音频前缀 KV 保护默认关闭，可按布局要求启用 | [SLA 配置](./flashgen-sla-qat.md#配置-sla) / [前缀保护](./flashgen-sla-qat.md#可选保护文本与音频前缀) |
| 原生 C7 W4A4 | 加载离线合并的浮点 transformer，按 C7 规则编码权重和激活，执行原生 FP4 矩阵乘 | [C7 W4A4 配置](./flashgen-sla-qat.md#配置原生-c7-w4a4) |
| W4A4 + FP8 SLA | 线性层使用 W4A4，SLA 稀疏分支使用 FP8，线性修正保持 BF16 | [组合推理启动](./flashgen-sla-qat.md#启动推理服务) |

SLA 本身不限定四步，推理步数与采样调度应匹配模型权重。权重准备、LoRA 离线合并、完整启动命令、请求及执行检查见 [FlashGen、SLA 与 QAT 推理指南](./flashgen-sla-qat.md)。

## 6. Benchmark

### 6.1 Atlas 850 风冷超节点（单机 8 卡 Ascend 950PR）

测试环境镜像：`quay.io/ascend/vllm-omni:nightly-20261122-df1bd5c-a5`（MindIE SD 3.2.0，驱动版本 `25.6.rc3.1`）。

部署采用单机 8 卡（USP8、Ring1、VAE `tile` 并行 8），关闭 Cache-DiT，不使用 LoRA。测试请求采用 24 FPS、50 个去噪步骤，覆盖 T2VA、FL2VA、Ref2VA 在 5 秒、10 秒和 15 秒下的配置，每项预热后执行正式测试：

- 无损（BF16）：`FLASH_ATTN`。
- 有损（W8A8F8+80%稀疏）：MXFP8 在线权重量化与 `RAINFUSION_ATTN` 混合精度稀疏注意力（`precision=mix`、`sparsity=0.8`、`start_step=8`、`end_step=12`）。

| 任务类型 | 输出分辨率 | 输出帧数 | 输出时长(s) | 优化配置 | E2E总时延(s) | DiT总时延(s) | DiT单步时延(s) | 实际步数 | 文本编码时延(s) | 参考音视频编码耗时(s) | VAE解码时延(s) | CPU MP4(s) | 推理过程峰值显存占用(GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2VA | 1344×768 | 124 | 5 | 无损（BF16） | 69.019 | 64.696 | 1.294 | 50 | 1.249 | — | 2.548 | 0.44 | 79.674 |
| T2VA | 1344×768 | 243 | 10 | 无损（BF16） | 206.263 | 199.43 | 3.989 | 50 | 1.227 | — | 4.803 | 0.821 | 80.084 |
| T2VA | 1344×768 | 362 | 15 | 无损（BF16） | 409.882 | 400.482 | 8.01 | 50 | 1.235 | — | 7.048 | 1.073 | 80.377 |
| FL2VA | 1344×768 | 124 | 5 | 无损（BF16） | 75.977 | 71.466 | 1.429 | 50 | 1.336 | — | 2.506 | 0.401 | 79.713 |
| FL2VA | 1344×768 | 243 | 10 | 无损（BF16） | 214.249 | 207.188 | 4.144 | 50 | 1.344 | — | 4.803 | 0.706 | 80.064 |
| FL2VA | 1344×768 | 362 | 15 | 无损（BF16） | 424.105 | 414.482 | 8.29 | 50 | 1.321 | — | 7.073 | 1.262 | 80.533 |
| Ref2VA | 1344×768 | 124 | 5 | 无损（BF16） | 220.272 | 208.322 | 4.166 | 50 | 1.669 | 3.57 | 2.545 | 0.402 | 80.084 |
| Ref2VA | 1344×768 | 243 | 10 | 无损（BF16） | 755.578 | 733.506 | 14.67 | 50 | 2.601 | 6.976 | 4.896 | 0.646 | 80.123 |
| Ref2VA | 1344×768 | 362 | 15 | 无损（BF16） | 1578.622 | 1546.859 | 30.937 | 50 | 3.763 | 10.426 | 7.183 | 1.024 | 80.631 |
| T2VA | 1344×768 | 124 | 5 | 有损（W8A8F8+80%稀疏） | 49.9 | 43.855 | 0.877 | 50 | 1.241 | — | 2.482 | 0.381 | 49.811 |
| T2VA | 1344×768 | 243 | 10 | 有损（W8A8F8+80%稀疏） | 128.071 | 116.862 | 2.337 | 50 | 1.226 | — | 4.843 | 0.689 | 50.221 |
| T2VA | 1344×768 | 362 | 15 | 有损（W8A8F8+80%稀疏） | 239.449 | 224.182 | 4.484 | 50 | 1.231 | — | 7.075 | 0.918 | 50.553 |
| FL2VA | 1344×768 | 124 | 5 | 有损（W8A8F8+80%稀疏） | 54.901 | 48.611 | 0.972 | 50 | 1.333 | — | 2.488 | 0.374 | 49.791 |
| FL2VA | 1344×768 | 243 | 10 | 有损（W8A8F8+80%稀疏） | 135.798 | 124.679 | 2.494 | 50 | 1.331 | — | 4.818 | 0.611 | 50.201 |
| FL2VA | 1344×768 | 362 | 15 | 有损（W8A8F8+80%稀疏） | 243.95 | 228.291 | 4.566 | 50 | 1.358 | — | 7.093 | 0.927 | 50.67 |
| Ref2VA | 1344×768 | 124 | 5 | 有损（W8A8F8+80%稀疏） | 140.521 | 128.569 | 2.571 | 50 | 1.574 | 3.61 | 2.579 | 0.369 | 49.928 |
| Ref2VA | 1344×768 | 243 | 10 | 有损（W8A8F8+80%稀疏） | 430.815 | 408.709 | 8.174 | 50 | 2.567 | 7.086 | 4.939 | 0.662 | 50.26 |
| Ref2VA | 1344×768 | 362 | 15 | 有损（W8A8F8+80%稀疏） | 857.189 | 822.143 | 16.443 | 50 | 3.688 | 10.471 | 7.231 | 0.861 | 51.168 |

更多昇腾硬件平台的性能测试数据请参考 [benchmark.md](./benchmark.md)。

## 7. 后续计划

- 分布式稀疏注意力、量化通信及 W4A4 量化等能力正在接入中。
- 针对 MiniMax-H3 的更多性能优化特性将持续更新，请关注。

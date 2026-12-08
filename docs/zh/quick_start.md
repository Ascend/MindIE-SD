# 快速开始

本文以 MiniMax-H3 为例，介绍在 Ascend 950PR&950DT系列产品上使用 MindIE SD + vLLM-Omni 生成音视频的完整流程。

## 环境准备

### 模型权重

从 [Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3) 下载权重，也可从 [ModelScope](https://modelscope.cn/models) 获取同一份权重。

```bash
export MODEL=/path/to/MiniMax-H3
hf download MiniMaxAI/MiniMax-H3 --local-dir "${MODEL}"
```

下载完成后，`MiniMax-H3` 目录下应包含 `FL2VA/`（T2VA/FL2VA 任务共用权重）、`Ref2VA/`（Ref2VA 任务权重）与 `model_index.json`。下面我们以 T2VA 任务为例介绍文生视频过程。

### 拉取镜像

```bash
docker pull quay.io/ascend/vllm-omni:v0.33.0rc1-a5
```

>[!NOTE] 说明
>
> - `-a5` 镜像面向 Ascend 950PR&950DT系列产品，已内置配套的 vllm、vllm-ascend、vllm-omni 与 MindIE SD，无需另行安装。
> - 镜像标签可在 [vllm-omni 镜像仓库](https://quay.io/repository/ascend/vllm-omni?tab=tags) 查询。
> - 镜像中的 CANN 版本与宿主机 Ascend HDK 驱动存在配套关系，跨 CANN 版本更换镜像前需先确认二者是否配套。镜像内置的 CANN 版本参见 [vLLM-Omni Ascend NPU 镜像版本矩阵](https://github.com/vllm-project/vllm-omni/issues/11049)；CANN 与 Ascend HDK 驱动的配套关系参见 [昇腾版本配套查询助手](https://www.hiascend.com/zh/developer/download/compatibility)，查询时需先选择产品系列（Ascend 950PR&950DT系列产品），并同时确认“版本配套”与“版本兼容”两项结果。

### 创建容器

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

>[!NOTE] 说明
>
> 启动容器时需添加 `--privileged=true` 参数以获取 NPU 访问权限。

## 启动在线服务

以下命令均在容器内执行，按实际环境修改 `MODEL` 与 `PORT`。服务默认只监听本机 `127.0.0.1`，如需对外提供服务，请改绑内网地址并配置 `--api-key` 或网络访问限制。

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

其中 MindIE SD 生效的两个参数决定加速效果：

| 参数 | 含义 |
| :--- | :--- |
| `--diffusion-attention-config` | 稀疏注意力配置。`backend` 指定后端为 `RAINFUSION_ATTN`；`block_sparse` 设置稀疏率 `sparsity=0.8`、计算精度 `precision=mix`，并限定该策略只在第 8～12 步生效（`start_step` / `end_step`）。 |
| `--diffusion-quantization-config` | 线性层量化配置。`mxfp8` 表示权重与激活均量化为 8 bit（W8A8_MXFP8），用于降低显存占用、提升算力利用率。 |

## 发送请求

日志出现 `Application startup complete.` 表示服务就绪，随后在容器内发起请求，生成的视频保存为 `t2va.mp4`。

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

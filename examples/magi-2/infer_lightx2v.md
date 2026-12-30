# MAGI-2

## 简介

MAGI-2 支持文本生成音视频（T2VA）。本文使用 LightX2V 的 `magi2` 模型在 Atlas 850 上配置在线量化的 W8A8 MXFP8 推理，输出带音轨的 MP4。[LightX2V 仓库](https://github.com/ModelTC/LightX2V)

## 目标机型

| 产品 | 推荐规模 | 任务 | 输出档位 |
| --- | --- | --- | --- |
| Atlas 850 | 单机 8 卡（SP8 + EP8） | T2VA | 10 秒 / 720P / 16 步 |

## 环境准备

### 模型权重

在宿主机上安装 Hugging Face CLI，下载模型各组件的权重。请预留约 955 GB 磁盘空间，确认权重目录包含下表中的子目录。

```bash
export MODEL_DIR=/path/to/MAGI-2
hf download sand-ai/MAGI-2 --local-dir "$MODEL_DIR/base"
hf download Qwen/Qwen3.5-27B --local-dir "$MODEL_DIR/text_encoder"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$MODEL_DIR/vae"
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir "$MODEL_DIR/ear_vae"
hf download sand-ai/MAGI-2-TurboVAED --local-dir "$MODEL_DIR/turbo_vae"
```

| 子目录 | 内容 |
| --- | --- |
| `base/` 和 `turbo_vae/` | MAGI-2 Transformer 权重分片、音频潜变量统计数据和 Turbo 视频解码器 |
| `text_encoder/` | Qwen3.5-27B 权重、处理器和带对话模板的分词器 |
| `vae/` | Wan2.2 图像编码器权重（`Wan2.2_VAE.pth`） |
| `ear_vae/pretrained_weight/` | EAR 音频编解码器权重（`ear_vae_44k.pyt`） |

### 部署环境

#### 官方 MindIE-SD 镜像

本文选用 MindIE-SD 官方镜像（镜像内已预装 MindIE-SD、torch_npu 与推理依赖）。按宿主机 CPU 架构选择对应镜像拉取。

##### x86_64 架构

```bash
docker pull swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindiesd:v3.4.1-a5-ubuntu22.04-py3.12-x86_64
```

##### arm64 架构

```bash
docker pull swr.cn-north-4.myhuaweicloud.com/atlas-ci/mindiesd:v3.4.1-a5-ubuntu22.04-py3.12-arm64
```

在宿主机进入自选工作目录，沿用上一步的模型绝对路径 `MODEL_DIR`。以下命令将当前目录挂载为容器工作目录 `/workspace`，将权重只读挂载到 `/weights`：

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

示例映射八张 NPU。设备节点按宿主机驱动配置调整：若没有 `/dev/ummu` 或 `/dev/uburma`，移除相应映射。驱动目录的只读挂载包含 `topo`。x86_64 宿主机请将 `IMAGE` 中的 `arm64` 替换为 `x86_64`。

>[!NOTE] 说明
>
> 上述命令不使用特权模式。若宿主机未配置 `ascend-docker-runtime`，容器内访问 NPU 会失败（`npu-smi` 报 `dcmi model initialized failed, because the device is used. ret is -8020`），此时启动容器时请添加 `--privileged=true` 参数；需要让其他容器加入同一 IPC 命名空间时可添加 `--ipc=shareable`（该参数只影响 IPC 命名空间共享，不涉及大页内存共享）。
>
> 需要按上述方式重建容器时，请先删除已存在的同名容器（`docker rm -f "$CONTAINER_NAME"`），再重新执行 `docker run` 命令，避免容器名称冲突。

#### 源码安装 LightX2V

在容器内执行以下命令，克隆 LightX2V 源码并安装：

```bash
cd /workspace
if [ ! -d /workspace/LightX2V/.git ]; then
  git clone --depth 1 https://github.com/ModelTC/LightX2V.git
fi
cd /workspace/LightX2V
pip install -v -e . --no-deps --no-build-isolation
```

镜像已预装与 NPU 匹配的 PyTorch、torch_npu、MindIE-SD 及推理依赖，因此安装时跳过多余的依赖解析，避免替换镜像内的 PyTorch。安装完成后 `lightx2v` 模块可直接从 `/workspace/LightX2V` 运行。本文使用的推理配置为仓库内的 `configs/magi2/platforms/ascend_npu/magi2_npu_sp8_ep8_mindie_w8a8_rainfusion_mix.json`，克隆最新源码即可获得该配置。

## 启动服务

在容器内 `/workspace/LightX2V` 目录执行以下命令，以源码方式启动 8 卡推理服务。配置中的 `request_defaults` 已指定默认任务参数，请求时可通过字段覆盖。`--config_json` 指定的预设开启了本次推理所需的特性：在线 W8A8 MXFP8 量化与 80% 稀疏度的 EQBSA 注意力。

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

服务首次启动需从磁盘加载基础权重并完成 W8A8 MXFP8 在线量化，实测约 15～18 分钟。当日志文件 `server.log` 中出现 `Application startup complete` 和 `Uvicorn running on http://127.0.0.1:8000` 后服务就绪。

## 发送请求

服务就绪后，在容器内直接执行以下命令提交文本生成音视频（T2VA）任务。示例生成一段 10 秒的带声视频，使用 16 步去噪：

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

接口返回任务 ID，例如：

```json
{"task_id": "91S0-CV0E-FY4G-D6VK-Y9N5", "task_status": "pending", "save_result_path": "magi2-t2va-720p.mp4"}
```

将返回的 `task_id` 填入以下命令查询任务状态：

```bash
export TASK_ID="<返回的 task_id>"
curl -sS "http://127.0.0.1:8000/v1/tasks/${TASK_ID}/status"
```

任务运行中状态为 `processing`，完成后变为 `completed`。任务完成后通过结果接口下载视频：

```bash
curl -f "http://127.0.0.1:8000/v1/tasks/${TASK_ID}/result" -o magi2-t2va-720p.mp4
```

`save_result_path` 为相对路径时，视频生成在服务缓存目录中，由结果接口返回；指定绝对路径时直接写入该路径。

容器使用 host 网络，容器内外访问的是同一个 `127.0.0.1:8000`，因此上述命令也可以在宿主机终端执行。在容器内执行时，下载的视频落在当前目录（`/workspace/LightX2V`），宿主机对应 `$WORKSPACE/LightX2V`。

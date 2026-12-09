# MiniMax-H3 4 步推理（FlashGen 在线 LoRA / SLA 与 QAT）

本文档介绍 MiniMax-H3 的 4 步加速推理方案，包括 FlashGen 4 步在线 LoRA 推理以及面向 Ascend 950（A5）的 SLA（Sparse Linear Attention，稀疏线性注意力）与 QAT（Quantization-Aware Training，量化感知训练；原生 C7 W4A4）组合推理。SLA 可单独使用，推理步数与调度应匹配模型权重，不限于四步。

基础环境准备、模型权重下载及 50 步基座推理请参考 [infer.md](./infer.md)。

## FlashGen 4 步在线 LoRA

FlashGen 4 步权重为 native-layout LoRA 单文件（`key_format=minimax-h3-native`），通过 vLLM-Omni **运行时加载**，无需合并到基座。

T2VA 和 FL2VA 共用基座。每个场景需加载该场景专用的 LoRA 文件。

| 场景 | 基座目录（相对于 `MODEL_ROOT`） | 启动参数 `--task-type` | 请求中的 `extra_params.task` | 示例参考输入 |
| ------ | ------ | ------ | ------ | ------ |
| T2VA 文生音视频 | `FL2VA/` | `fl2va` | `t2va` | 无 |
| FL2VA 首帧生成音视频 | `FL2VA/` | `fl2va` | `fl2va` | 一张首帧图像 |
| Ref2VA（R2VA）参考生成音视频 | `Ref2VA/` | `ref2va` | `ref2va` | 一张参考图像 |

### 准备 LoRA

T2VA 权重可从 ModelScope 的 [FlashGen/Minimax-H3-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-4step-lora-flashgen) 下载。

```bash
pip install modelscope
export FLASHGEN_DIR=/path/to/minimax-h3-flashgen-lora
export FLASHGEN_FILE=minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

FL2VA 权重从独立的 [FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen) 仓库下载：

```bash
export FLASHGEN_FILE=minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

Ref2VA 权重从独立的 [FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen) 仓库下载。注意仓库名使用 `Re2VA`，权重文件名使用 `ref2va`：

```bash
export FLASHGEN_FILE=minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

按场景选择对应的下载命令，并将 `FLASHGEN_DIR` 设为服务容器内可访问的绝对路径。下方启动示例使用该目录中的场景专用 LoRA 文件。

在以下启动命令中，将 `MODEL_ROOT` 设为[模型权重](./infer.md#21-模型权重)小节下载的 MiniMax-H3 根目录。

### 启动 T2VA 服务

相对 [推荐有损（INT8+80%稀疏）优化配置（Atlas 800I A2推理服务器 / Atlas 800I A3超节点服务器）](./infer.md#322-推荐有损int880稀疏优化配置)，在 `--trust-remote-code` 之后追加 LoRA 参数，并将该配置中的

```bash
  --diffusion-attention-config '{"default": {"backend": "RAINFUSION_ATTN",
      "block_sparse": {"sparsity": 0.8, "start_step": 12}}}'
```

替换成

```bash
  --diffusion-attention-backend FLASH_ATTN
```

追加 LoRA 参数：

```bash
  --lora-backend peft \
  --lora-path "${FLASHGEN_LORA}" \
```

其余参数（USP8、DLO、VAE tile 等）与推荐配置相同。

Atlas 800I A2推理服务器 / Atlas 800I A3超节点服务器完整示例：

```bash
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export MODEL_ROOT=/path/to/MiniMax-H3
export MODEL="${MODEL_ROOT}/FL2VA"

vllm serve "${MODEL}" \
  --omni \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --lora-backend peft \
  --lora-path "${FLASHGEN_LORA}" \
  --num-gpus 8 \
  --usp 8 \
  --ring 1 \
  --text-encoder-tp-size 8 \
  --enable-distributed-layerwise-offload \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 8 \
  --enable-diffusion-pipeline-profiler \
  --diffusion-attention-backend FLASH_ATTN
```

说明：

- `--lora-backend peft` 启用运行时 LoRA manager；native 布局由 LoRA 文件 metadata 自动识别，无需单独 backend。
- 不支持 `--enable-cpu-offload` 或 `--enable-layerwise-offload`（普通逐层卸载）。

若启用 DLO 后，服务在初始化阶段出现 `aclrtMallocHostWithCfg` 返回 `207001`，并伴随 `torch.OutOfMemoryError: allocate_host_memory_slowpath`，可在保留 `--enable-distributed-layerwise-offload` 的同时，追加以下参数：

```bash
--dlo-no-use-allgather
```

该参数关闭 DLO 权重重建的 AllGather，改为传输各 rank 的本地权重。

### 启动 FL2VA 或 Ref2VA 服务

以 [Ascend 950PR 推荐无损（BF16）优化配置](./infer.md#311-推荐无损bf16优化配置) 为基础。先按场景设置以下变量，再将原启动命令中的 `--task-type fl2va` 替换为 `--task-type "${TASK_TYPE}"`，并在命令末尾追加 `--lora-backend peft --lora-path "${FLASHGEN_LORA}"`。

执行 768p、5 秒预检时使用 `MINDIE_SD_FA_TYPE=fused_attn_score`，并可按需省略 `--enable-diffusion-pipeline-profiler`；8 卡推荐配置已通过 `--diffusion-offload-config` 仅对 `text_encoder` 开启逐层卸载（不使用 DLO）。

```bash
export MODEL_ROOT=/path/to/MiniMax-H3

# FL2VA
export MODEL="${MODEL_ROOT}/FL2VA"
export TASK_TYPE=fl2va
export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors"

# 启动 Ref2VA 时，使用下面三行替换 FL2VA 配置
# export MODEL="${MODEL_ROOT}/Ref2VA"
# export TASK_TYPE=ref2va
# export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors"
```

### 发送 4 步 T2VA 请求

在 [T2VA 文生视频](./infer.md#41-t2va-文生视频) 基础上，`num_inference_steps` 改为 `4`，并传入 `lora` 字段：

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
  -F 'num_inference_steps=4' \
  -F "seed=1101" \
  -F 'extra_params={"task":"t2va","duration":5.2}' \
  -F "lora={\"name\":\"h3-flashgen-v1.0\",\"path\":\"${FLASHGEN_LORA}\",\"scale\":1.0}" \
  -o "t2va_4step.mp4"
```

### 发送 4 步 FL2VA 请求

上传首帧图像，使用 `extra_params.frame_indices=[0]` 指定首帧位置。`FLASHGEN_LORA` 使用 FL2VA 服务启动时的路径。

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="镜头缓慢向前推进，保留首帧构图，背景有轻微风声。"
export FIRST_FRAME=/path/to/first_frame.png

curl --fail-with-body -sS "${API_URL}" \
  --form-string "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=4' \
  -F 'seed=1101' \
  -F 'extra_params={"task":"fl2va","duration":5.0,"frame_indices":[0]}' \
  -F "input_references=@${FIRST_FRAME};type=image/png" \
  --form-string "lora={\"name\":\"h3-flashgen-fl2va\",\"path\":\"${FLASHGEN_LORA}\",\"scale\":1.0}" \
  -o fl2va_4step.mp4
```

### 发送 4 步 Ref2VA（R2VA）请求

上传一张参考图像。`FLASHGEN_LORA` 使用 Ref2VA 服务启动时的路径，请求任务名为 `ref2va`。

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="以参考图像中的主体为中心，生成环绕镜头，并加入轻微的环境声。"
export REF_IMAGE=/path/to/reference.png

curl --fail-with-body -sS "${API_URL}" \
  --form-string "prompt=${PROMPT}" \
  -F 'short_edge=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_inference_steps=4' \
  -F 'seed=2101' \
  -F 'extra_params={"task":"ref2va","duration":5.0}' \
  -F "input_references=@${REF_IMAGE};type=image/png" \
  --form-string "lora={\"name\":\"h3-flashgen-ref2va\",\"path\":\"${FLASHGEN_LORA}\",\"scale\":1.0}" \
  -o ref2va_4step.mp4
```

### 三个场景的请求参数

| 参数 | 取值 | 说明 |
| ------ | ------ | ------ |
| `extra_params.task` | `t2va` / `fl2va` / `ref2va` | 必须与请求加载的 LoRA 对应 |
| `num_inference_steps` | `4` | 调度包含 5 个边界点，对应 4 次去噪 |
| `aspect_ratio` | 如 `16:9`；T2VA 必选 | T2VA 即使指定 `width`/`height` 也须显式提供；FL2VA 由输入图像确定，Ref2VA 可省略 |
| `lora.scale` | `1.0` | 按原始强度应用 LoRA |
| `flow_shift` / `audio_flow_shift` | 可省略 | T2VA v1 沿用基座的音视频 shift；FL2VA/Ref2VA v2 使用 LoRA 元数据中的 shift。四步 sigma 边界由各自 LoRA 的 `base_schedule` 提供 |

### T2VA RTF<1

在 8 卡 Ascend 950PR 上验证 FlashGen 4 步 T2VA 的 RTF<1。使用原始浮点 `FL2VA/` 权重、提供 `mindiesd.quant_attention` 的 MindIE SD。

#### 启动低时延 T2VA 服务

将 `MODEL_ROOT` 设为 MiniMax-H3 根目录，并按前文准备 T2VA 专用的 `FLASHGEN_LORA`。此配置让 DiT 和 VAE 权重常驻 NPU，RainFusion 从第 0 步启用。

```bash
export MODEL_ROOT=/path/to/MiniMax-H3
export PORT=9098
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True HCCL_NPU_SOCKET_PORT_RANGE=auto
unset VLLM_OMNI_MINIMAX_H3_DISABLED_AUDIO_TCONV_CONV1D

vllm serve "${MODEL_ROOT}/FL2VA" --omni --host 0.0.0.0 --port "${PORT}" \
  --trust-remote-code --task-type fl2va \
  --num-gpus 8 --usp 8 --ring 1 --text-encoder-tp-size 8 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --lora-backend peft --lora-application startup-merge \
  --lora-path "${FLASHGEN_LORA}" --lora-scale 1.0 \
  --diffusion-attention-config '{"default":{"backend":"RAINFUSION_ATTN","block_sparse":{"sparsity":0.8,"precision":"mix","start_step":0}}}' \
  --diffusion-quantization-config '{"transformer":{"method":"mxfp8"},"video_vae":{"method":"mxfp8"}}' \
  --additional-config '{"video_vae_fused_ops":true}'
```

#### 发送 4 步 T2VA 请求并测量 RTF

LoRA 已在服务启动时固定，请求省略 `lora` 字段。新增流式掩盖配置 `preencode_mp4`。服务就绪后先发送一次预热，再用相同请求测量。端到端 RTF 为 HTTP 请求总耗时除以生成的 MP4 实际时长。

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
  -F 'num_inference_steps=4' \
  -F "seed=1101" \
  -F 'extra_params={"task":"t2va","duration":15.0,"preencode_mp4":true}' \
  -o "t2va_4step_rtf1.mp4"
```

## SLA 与 QAT 推理

SLA 选择注意力后端，C7 配置线性层权重和激活的量化；两者可分别启用或组合使用。

### 环境要求

基础环境准备沿用 [infer.md](./infer.md#2-环境准备)。运行环境需提供相应的 SLA/C7 推理后端及配套算子：

- SLA 使用 MindIE SD 的 `SparseLinearAttention`；FP8 模式还需量化 `BlockSparseAttention` 的 scale 接口与配套 triton-ascend。
- 原生 C7 需要支持 FP4 `npu_quant_matmul` 的 TorchNPU/CANN，本地 K 维须能被 64 整除。
- 下文使用 Ascend 950 四卡、纯 Ulysses（`ring=1`）和 VAE tile 并行；不同模式的文本编码器卸载及并行配置见启动示例。

### 准备离线合并的 transformer

基座目录沿用[模型权重](./infer.md#21-模型权重)小节下载的 MiniMax-H3 根目录。T2VA/FL2VA 使用其中的 `FL2VA/`，Ref2VA 使用 `Ref2VA/`。选择与任务匹配的权重：

| 模式 | 权重要求 | 加载方式 |
| --- | --- | --- |
| SLA | 完整 transformer，包含 SLA 所需的每层 `proj_l` 参数 | 将 `MODEL` 指向准备好的完整模型目录 |
| C7 W4A4 | 架构与任务匹配的 BF16 transformer | 官方模型提供公共组件，`transformer_checkpoint` 指定合并后的 transformer |
| W4A4 + FP8 SLA | 支持组合推理的 BF16 transformer，包含匹配的 SLA 投影 | 使用独立 transformer 加载配置，同时启用量化和 SLA |

SLA 模型目录沿用官方布局，保留文本编码器、tokenizer、processor 和音视频 VAE，使用包含 SLA 参数的完整 transformer。每层投影参数的 checkpoint 名称为：

```text
blocks.<层号>.attn.sla_module.proj_l.weight
blocks.<层号>.attn.sla_module.proj_l.bias
```

SLA 推理需要主干与 `proj_l` 参数相匹配，不能仅添加任意投影参数。已合并的 transformer 可直接加载；使用 LoRA 时，应先完成离线合并，避免重复应用。模型的任务、量化配置和采样调度应保持一致。

`transformer_checkpoint` 指向单个 native 分区的合并产物，需显式设置对应 `--task-type`，并提供下文要求的采样元数据。该路径不接受启动时或后续动态加载的 LoRA。H3 的原生 C7、伪量化参考和已序列化 MXFP4 路径同样要求先离线合并，文件适配器和内存张量适配器均受此限制；普通浮点 H3 的在线 LoRA 用法不受影响。

对于前文 FlashGen native-layout 四步 LoRA，可使用同目录的 `merge_flashgen_lora.py` 离线合并。以下命令在仓库根目录执行，`MODEL_ROOT` 为[模型权重](./infer.md#21-模型权重)小节下载的 MiniMax-H3 根目录，`FLASHGEN_LORA` 为对应场景的四步 LoRA 文件：

```bash
export MERGED_DIR=/path/to/h3-fl2va-merged
python examples/minimax-h3/merge_flashgen_lora.py \
  --base "${MODEL_ROOT}/FL2VA" \
  --adapter "${FLASHGEN_LORA}" \
  --output "${MERGED_DIR}" \
  --task fl2va
export TRANSFORMER_DIR="${MERGED_DIR}/transformer"
```

| 场景 | `--base` | `--task` |
| --- | --- | --- |
| T2VA | `${MODEL_ROOT}/FL2VA` | `t2va` |
| FL2VA | `${MODEL_ROOT}/FL2VA` | `fl2va` |
| Ref2VA | `${MODEL_ROOT}/Ref2VA` | `ref2va` |

各场景使用对应的 LoRA 和独立输出目录，输出目录须不存在。脚本生成 transformer 分片、索引、配置及父目录 `model_index.json`，写入四步调度与音视频 shift，并记录合并结果和 SHA-256。此脚本适用于 native-layout、grouped QKV、合并 scale 为 1 且调度为 `[1.0, 0.7, 0.4, 0.15, 0.0]` 的四步 LoRA。

T2VA v1 LoRA 未声明的 `video_shift`、`audio_shift` 从所选基座 `model_index.json` 的 `_minimax_h3.sigma_shift_scales` 读取；已声明的值保持不变。FL2VA/Ref2VA v2 须在 LoRA 元数据中声明这两个值。缺少来源、数值无效或非正数时，脚本报错。Ref2VA v2 的全局 rank 为 128，`rank_overrides={"attn.qkv_proj":384}` 将主干及 token refiner 的 QKV rank 设为 384，其余层仍使用全局 rank；脚本按目标层校验 A/B 维度后合并。

上述命令用于合并前文公开的 FlashGen 四步 LoRA，不进行量化或新增 SLA 投影。合并产物也可用于 C7 W4A4 量化推理；若未包含 SLA 投影参数，可设置 `zero_init=true`，由推理后端将缺失投影置零，以验证 SLA 投影初始化与算子执行链路，也可同时启用 C7 量化。零初始化投影仅用于链路验证。已有完整 transformer 时，无需重复执行 LoRA 合并。

独立 transformer 的目录结构如下，文本编码器及音视频 VAE 仍由 `MODEL` 指定的官方模型提供：

```text
h3-qat-merged/
├── model_index.json
└── transformer/
    ├── config.json
    ├── model.safetensors.index.json
    └── model-*.safetensors
```

`config.json` 保持与目标分区兼容的架构。父目录 `model_index.json` 的 `_minimax_h3` 必须声明权重对应的 `partition`、`tasks`、有效的 `base_schedule`，以及有限正数的 `sigma_shift_scales.video` 和 `sigma_shift_scales.audio`，其余字段保持原样。T2VA 的任务为 `t2va`、分区为 `fl2va`；Ref2VA 的任务与分区均为 `ref2va`。量化排除清单须与模型对应的量化配置一致，解析规则见下文“配置原生 C7 W4A4”。

`transformer_checkpoint` 入口不允许省略 `base_schedule` 后回退到官方默认调度；上述合并脚本会写入四步调度。普通 50 步 SLA 按下文完整 `MODEL` 目录方式加载，沿用该模型的步数与调度，不套用四步合并产物的配置。

### 配置 SLA

将启动服务使用的 `MODEL` 指向准备好的完整 SLA 模型分区目录（例如 `/path/to/h3-sla/FL2VA`），其中包含完整主干、匹配的 `proj_l` 及所需公共组件。通过 `--diffusion-attention-config` 配置注意力后端：主干 self-attention 使用 `SLA_ATTN`，token refiner 保持 `FLASH_ATTN`。配置如下：

```bash
  --diffusion-attention-config '{
    "default":{"backend":"FLASH_ATTN"},
    "per_role":{
      "self":{"backend":"SLA_ATTN","sla":{
        "topk":0.05,"blkq":64,"blkk":64,
        "feature_map":"softmax","precision":"bf16","zero_init":false
      }},
      "minimax_h3.token_refiner":{"backend":"FLASH_ATTN"}
    }
  }'
```

`precision` 默认为 `bf16`；设置为 `fp8` 可使能块缩放 E4M3 稀疏分支，输入、输出及线性修正仍使用 BF16。FP8 模式需要 MindIE SD 提供量化 `BlockSparseAttention` 及对应 scale 接口，并安装配套 triton-ascend；head dimension 须为 64 或 128。

SLA 仅接入 H3 主干的 `minimax_h3.dit` 角色。配置中的 `per_role.self` 仍有效，也可在 `per_role` 中使用精确键 `"minimax_h3.dit"`；H3 会处理旧式 `self` 调用的兼容。token refiner 保持普通注意力，不要将全局 `default` 后端改为 `SLA_ATTN`，也不要在去噪过程中切换注意力后端。

加载已有投影参数时使用 `zero_init=false`，缺少参数会报错。`zero_init=true` 仅用于缺失投影时的链路检查，只将缺失参数置零，已有投影仍正常加载。块大小及特征映射应与权重配置一致；`topk=0.05` 表示稀疏分支名义保留 5% 的 KV 块，线性修正仍执行。当前实现仅支持本地注意力或纯 Ulysses（`ring=1`），不接受自定义 attention mask，以及导致 Q/KV 长度不一致的紧凑 reference-KV 配置。

默认按有效序列的全部 KV 块选取 top-k，保留块数向下取整。若结果为零会报错，例如 `topk=0.05`、`blkk=64` 至少需要 1217 个有效 token。结构性尾部 padding 不参与选块、量化或线性修正。

#### 可选：保护文本与音频前缀

`protect_prefix_kv` 控制 SLA 稀疏分支是否强制保留文本与音频前缀的 KV 块，避免这些块被 top-k 筛选丢弃。这里的前缀指 H3 单次请求中打包排列的 token 序列，边界由模型提供，无需手工填写前缀长度。

| 项目 | 说明 |
| --- | --- |
| 参数位置 | `--diffusion-attention-config` 中的 `per_role.self.sla.protect_prefix_kv`；使用精确角色 `per_role["minimax_h3.dit"].sla` 时同样有效 |
| 类型与取值 | JSON 布尔值 `true` 或 `false`，不能写成字符串 `"true"`、`"false"` 或数字 |
| 默认值 | `false`；省略该字段即关闭，选择 `SLA_ATTN` 不会自动开启 |
| 生效时机 | 服务启动时配置，修改后需重启服务；不是生成请求中的参数 |
| 适用对象 | MiniMax-H3 主干的 BF16/FP8 SLA，任务及布局限制见下文“适用范围” |

##### 开启与关闭

沿用本文的模型准备、并行配置和启动方式，将已有 `--diffusion-attention-config` 参数设置为以下内容。示例使用 BF16；使用 FP8 时，仅将 `precision` 改为 `"fp8"`，并满足 FP8 算子要求。

```bash
  --diffusion-attention-config '{
    "default":{"backend":"FLASH_ATTN"},
    "per_role":{
      "self":{"backend":"SLA_ATTN","sla":{
        "topk":0.05,"blkq":64,"blkk":64,
        "feature_map":"softmax","precision":"bf16",
        "zero_init":false,"protect_prefix_kv":true
      }},
      "minimax_h3.token_refiner":{"backend":"FLASH_ATTN"}
    }
  }'
```

关闭时将 `protect_prefix_kv` 改为 `false`，或删除该字段，保留其余配置。本文其余启动示例均未设置该字段，默认关闭前缀保护。Ref2VA（R2VA）暂不支持前缀保护，应保持 `protect_prefix_kv=false`。前缀保护不改变 `proj_l` 的加载方式，也不替代 `zero_init`：示例要求已有投影参数；缺少投影时的链路检查沿用前文 `zero_init=true` 的规则。

##### 保护范围与选块规则

启用后，所有 query 都可访问文本与音频前缀的 KV 块；跨前缀与视频边界的块整块保留。`topk` 仅作用于剩余视频 KV 块，存在剩余块时至少保留一块。尾部 padding 不参与选块。

##### 适用范围

仅对 MiniMax-H3 主干的 `SLA_ATTN` 生效。支持本地注意力或纯 Ulysses（`ring=1`），输入须为“非空前缀 + 单个目标视频尾段”，Q/K/V 有效长度相同。

| 任务 | 使用条件 |
| --- | --- |
| T2VA | 满足上述单目标视频布局时可启用 |
| FL2VA | 满足上述单目标视频布局时可启用 |
| Ref2VA（R2VA） | 暂不支持前缀保护，保持 `protect_prefix_kv=false` |

BF16 前缀保护要求 Ascend A5，head dimension 为 64 或 128；FP8 要求 head dimension 为 64 或 128，以及前文说明的 FP8 量化与稀疏算子接口。不支持 Ring/AllGather-KV、自定义 attention mask 或紧凑 reference-KV 复用。

##### 验证与排查

启用后首次命中保护选块时会记录类似日志，具体数字随输入变化：

```text
SLA prefix KV protected: kv_blocks=100 protected_blocks=2 video_kept=4 kept_blocks=6
```

| 日志字段 | 含义 |
| --- | --- |
| `kv_blocks` | 有效 KV 块总数 |
| `protected_blocks` | 强制保留块数，含跨前缀与视频边界的块 |
| `video_kept` | 从剩余视频块中选取的块数 |
| `kept_blocks` | 前缀保护块与选中视频块的总数 |

用 `kept_blocks / kv_blocks` 核对块级保留比例。该日志采用首次命中打印，不要求每层、每步或每个请求重复出现；它表示已生成保护选块，还需结合 `Executed MindIE-SD SparseLinearAttention` 确认算子成功执行。FP8 还需检查 FP8 专用执行日志，完整请求的 HTTP 状态与解码检查见[发送请求与检查结果](#发送请求与检查结果)。

| 报错或现象 | 检查与处理 |
| --- | --- |
| `sla.protect_prefix_kv must be a boolean.` | 使用 JSON 布尔值，不要加引号 |
| `requires the packed H3 video layout` / `requires the target video start and grid` | 当前路径没有提供保护所需布局，检查模型及输入路径；不满足时关闭保护 |
| `requires one target video tail` / `inconsistent packed video boundary` | 检查是否有多个视频段、非目标视频尾段或无效边界；不支持的参考布局应关闭保护 |
| BF16 报 `requires Ascend A5 and head dimension 64 or 128`，或 FP8 算子接口缺失 | 检查设备、head dimension 及配套算子；依赖不满足时会报错，不会自动改成其他精度或普通注意力 |
| 未看到保护日志 | 检查启动配置是否含 `protect_prefix_kv=true`、是否已重启服务并发送请求，以及首次命中的服务日志；仅看到通用 SLA 日志不能证明已开启保护 |

SLA 不要求使用四步模型，推理步数及调度应与模型权重匹配。

### 配置原生 C7 W4A4

使用离线合并后的 BF16 transformer，准备方法见本节“准备离线合并的 transformer”。基座沿用[模型权重](./infer.md#21-模型权重)小节的模型目录，按任务设置 `--task-type fl2va` 或 `--task-type ref2va`。C7 在加载时编码权重、在线性层调用时编码激活，并使用原生 FP4 矩阵乘；需要支持 FP4 `npu_quant_matmul` 的 torch-npu/CANN，每个量化线性层的本地 K 维须能被 64 整除。

量化配置如下。使用前，将 `ignored_layers` 替换为模型对应的量化排除清单；仅在无需排除任何层时保留空列表。若 checkpoint 已声明该清单，运行时配置必须与其一致。

原生 C7 和伪量化参考模式均读取 checkpoint 的 `quantization_config`，兼容 `ignored_layers` 与 `modules_to_not_convert`。非空 `ignored_layers` 优先，否则使用别名；任一字段已声明、但两者均为空或 `null` 时，表示不排除任何层。两个字段均缺失时保留运行时清单。CLI 统一使用 `ignored_layers`，并与解析后的清单保持一致；不一致会在加载权重前报错。

```bash
export TRANSFORMER_DIR=/path/to/h3-qat-merged/transformer
export QUANTIZATION_CONFIG='{
  "transformer": {
    "method": "mxfp4",
    "mxfp4_recipe": "mxfp4_c7",
    "ignored_layers": []
  },
  "default": null
}'
```

在启动命令中设置以下参数。已有 `--diffusion-quantization-config` 时替换原值；已有 `--additional-config` 时，将 `transformer_checkpoint` 合并到原配置中，保留其他字段，避免重复追加同名参数。

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

与在线 MXFP4 配置相同，删除 `--enable-distributed-layerwise-offload` 及其相关 `--dlo-*` 参数，不启用运行时 LoRA、DiT 的 CPU offload 或普通逐层 offload。单独卸载文本编码器与卸载量化 DiT 是不同配置；下方 C7 示例使用文本编码器 TP4，不启用卸载。C7 使用 BF16 合并权重，不接受 FP16 权重或激活、预序列化 MX 权重或 W4A8 fallback。`method` 与 `quant_method` 均为合法 CLI 键名；本示例统一使用 `method`。

使用 C7 编码规则时，应显式设置 `mxfp4_recipe=mxfp4_c7`，仅设置 `method=mxfp4` 不等价。`mxfp4_fake` 为浮点 QDQ 参考路径，不是原生 FP4 执行。

checkpoint 未声明 recipe 时保留显式选择的 C7；声明不同 `mxfp4_recipe` 时会报错，不会静默切换算法。只有训练侧的伪量化标记并不会自动启用 C7。C7 保持 `mxfp4_scale_alg=0`，且 `w4a8_fallback_layers`、`w4a8_fallback_steps` 均为空，不与 OCP/UOS 的缩放配置混用。

如需显式关闭 H3 transformer 量化，将启动命令中已有的 `--diffusion-quantization-config` 替换为以下配置；没有该参数时再添加，避免重复：

```bash
  --diffusion-quantization-config '{"transformer":null,"default":null}'
```

该配置不同于省略量化参数：省略时仍允许按 checkpoint 元数据自动识别量化方式；显式关闭时，若 checkpoint 声明了冲突的运行时量化策略，会报错而不是静默使用 BF16。同时加载 FL2VA 与 Ref2VA 时，禁用配置对两个 DiT 生效，各自的 checkpoint 元数据均需满足要求。

使用与量化及 SLA 配置匹配的完整模型，同时应用上述 C7 量化配置与 SLA 注意力配置，并将 SLA 的 `precision` 改为 `fp8`。该组合的线性层使用 W4A4，SLA 稀疏分支使用 FP8，`proj_l` 线性修正保持 BF16。

### 启动推理服务

以下为 Ascend 950 四卡 BF16 SLA 的完整启动示例，使用 `FL2VA/` 分区提供 T2VA/FL2VA 服务。先完成前文环境与权重准备，再将 `MODEL` 替换为完整模型分区目录。此配置采用纯 Ulysses，并仅对文本编码器启用 rank-local 逐层卸载，不启用 DLO。

```bash
export MODEL=/path/to/h3-sla/FL2VA
export PORT=9098
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=4000
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=3600
export VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=3600
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export HCCL_ALGO=mesh

vllm serve "${MODEL}" \
  --omni \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --task-type fl2va \
  --num-gpus 4 \
  --usp 4 \
  --ring 1 \
  --text-encoder-tp-size 1 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size 4 \
  --init-timeout 1800 \
  --stage-init-timeout 1800 \
  --diffusion-offload-config '{
    "mode":"layer","components":["text_encoder"],
    "layer_options":{"text_encoder":{"weight_transfer":"rank-local"}}
  }' \
  --diffusion-attention-config '{
    "default":{"backend":"FLASH_ATTN"},
    "per_role":{
      "self":{"backend":"SLA_ATTN","sla":{
        "topk":0.05,"blkq":64,"blkk":64,
        "feature_map":"softmax","precision":"bf16","zero_init":false
      }},
      "minimax_h3.token_refiner":{"backend":"FLASH_ATTN"}
    }
  }'
```

FP8 SLA 将上述 `precision` 改为 `fp8`。使用 C7 时，按下表调整同一启动命令，并设置前文的 `TRANSFORMER_DIR` 和 `QUANTIZATION_CONFIG`；不要叠加其他小节的 INT8、MXFP8、DLO 或在线 LoRA 参数。

| 模式 | `MODEL` | 注意力配置 | 其他启动参数 |
| --- | --- | --- | --- |
| C7 W4A4 | `${MODEL_ROOT}/FL2VA` | `'{"default":{"backend":"FLASH_ATTN"}}'` | 删除 `--diffusion-offload-config`，将 `--text-encoder-tp-size` 改为 `4`，追加下方两项参数 |
| C7 W4A4 + FP8 SLA | `${MODEL_ROOT}/FL2VA` | 保留 SLA 配置并设置 `precision=fp8`；独立 transformer 须包含匹配的投影，或显式使用 `zero_init=true` 检查链路 | 删除 `--diffusion-offload-config`，将 `--text-encoder-tp-size` 改为 `4`，追加下方两项参数 |

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

Ref2VA 使用 `Ref2VA/` 分区及对应 transformer，并将 `--task-type` 改为 `ref2va`。

### 发送请求与检查结果

服务就绪后，在另一终端发送以下 15 秒 T2VA 请求。`PORT` 与启动服务时保持一致；示例使用 50 步、固定种子和 1344×768 分辨率，将响应头与音视频分别保存。

```bash
export PORT=9098
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="A locked-off cinematic view of a calm lake at sunset. Fine ripples cross the water, reflecting orange clouds and a dark line of trees. Quiet water laps against the shore. No subtitles or added on-screen text."

curl --fail-with-body -sS -D response.headers -X POST "${API_URL}" \
  -F "prompt=${PROMPT}" \
  -F 'width=1344' \
  -F 'height=768' \
  -F 'aspect_ratio=16:9' \
  -F 'fps=24' \
  -F 'num_frames=360' \
  -F 'num_inference_steps=50' \
  -F 'flow_shift=12.0' \
  -F 'seed=42' \
  -F 'extra_params={"task":"t2va","duration":15.0,"audio_flow_shift":3.0,"preencode_mp4":true}' \
  -o output.mp4
```

FL2VA 与 Ref2VA 沿用[发送请求](./infer.md#4-发送请求)中的对应示例，传入参考图像、视频或音频。采用离线合并权重时，删除启动命令中的 `--lora-*` 参数，并从请求中移除 `lora` 字段。

仅在使用四步蒸馏权重时，将 `num_inference_steps` 改为 `4`，并使用权重对应的 `flow_shift`、`audio_flow_shift` 和采样调度。普通 SLA 权重沿用其自身的步数及调度；视频时长与采样步数独立设置。

SLA 实际执行后，日志包含 `Executed MindIE-SD SparseLinearAttention`；原生 C7 实际执行后，日志包含 `Executed native C7 MXFP4 W4A4 npu_quant_matmul`。组合推理应同时出现两条记录。检查 `response.headers` 中的 HTTP 状态为 `200`，并使用 FFmpeg 完整解码检查音视频输出：

```bash
ffmpeg -v error -xerror -i output.mp4 -map 0:v:0 -map 0:a:0 -f null -
```

验证 FP8 SLA 时，还需确认日志包含 `Executed MindIE-SD FP8 SparseLinearAttention sparse branch; linear correction is BF16`；通用 SLA 日志不能单独证明使用了 FP8。启用前缀保护时应额外出现 `SLA prefix KV protected`，其中记录 `kv_blocks`、`protected_blocks`、`video_kept` 和 `kept_blocks`，可据此核对实际选块比例。

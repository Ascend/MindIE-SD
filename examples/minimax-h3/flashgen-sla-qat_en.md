# MiniMax-H3 4-Step Inference (FlashGen Online LoRA / SLA and QAT)

This document describes the 4-step accelerated inference solution of MiniMax-H3, including FlashGen 4-step online LoRA inference and the combined SLA (Sparse Linear Attention) and QAT (Quantization-Aware Training; native C7 W4A4) inference for Ascend 950 (A5). SLA can be used alone; the number of inference steps and the schedule must match the model weights and are not limited to four steps.

For basic environment preparation, model weight download, and 50-step base inference, refer to [infer.md](./infer_en.md).

## FlashGen 4-Step Online LoRA

FlashGen 4-step weights are a single native-layout LoRA file (`key_format=minimax-h3-native`), **loaded at runtime** through vLLM-Omni without merging into the base model.

T2VA and FL2VA share the same base model. Each scenario must load the LoRA file dedicated to that scenario.

| Scenario | Base directory (relative to `MODEL_ROOT`) | Startup parameter `--task-type` | `extra_params.task` in the request | Example reference input |
| ------ | ------ | ------ | ------ | ------ |
| T2VA text-to-audio/video | `FL2VA/` | `fl2va` | `t2va` | None |
| FL2VA first-frame-to-audio/video | `FL2VA/` | `fl2va` | `fl2va` | One first-frame image |
| Ref2VA (R2VA) reference-to-audio/video | `Ref2VA/` | `ref2va` | `ref2va` | One reference image |

### Prepare the LoRA

T2VA weights can be downloaded from [FlashGen/Minimax-H3-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-4step-lora-flashgen) on ModelScope.

```bash
pip install modelscope
export FLASHGEN_DIR=/path/to/minimax-h3-flashgen-lora
export FLASHGEN_FILE=minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

FL2VA weights are downloaded from the separate [FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen) repository:

```bash
export FLASHGEN_FILE=minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

Ref2VA weights are downloaded from the separate [FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen) repository. Note that the repository name uses `Re2VA` while the weight file name uses `ref2va`:

```bash
export FLASHGEN_FILE=minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

Choose the download command for your scenario, and set `FLASHGEN_DIR` to an absolute path accessible inside the service container. The startup examples below use the scenario-specific LoRA file in that directory.

In the startup commands below, set `MODEL_ROOT` to the MiniMax-H3 root directory downloaded in the [Model Weights](./infer_en.md#21-model-weights) section.

### Start the T2VA Service

Relative to the [recommended lossy (INT8 + 80% sparse) configuration (Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server)](./infer_en.md#322-recommended-lossy-int880-sparse-configuration), add the LoRA parameters after `--trust-remote-code`, and replace

```bash
  --diffusion-attention-config '{"default": {"backend": "RAINFUSION_ATTN",
      "block_sparse": {"sparsity": 0.8, "start_step": 12}}}'
```

in that configuration with

```bash
  --diffusion-attention-backend FLASH_ATTN
```

Add the LoRA parameters:

```bash
  --lora-backend peft \
  --lora-path "${FLASHGEN_LORA}" \
```

The remaining parameters (USP8, DLO, VAE tile, and so on) are the same as those in the recommended configuration.

Complete example for the Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server:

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

Notes:

- `--lora-backend peft` enables the runtime LoRA manager; the native layout is recognized automatically from the LoRA file metadata, and no separate backend is needed.
- `--enable-cpu-offload` or `--enable-layerwise-offload` (ordinary layer-wise offload) is not supported.

If DLO is enabled and the service returns `207001` from `aclrtMallocHostWithCfg` during initialization, accompanied by `torch.OutOfMemoryError: allocate_host_memory_slowpath`, add the following parameter while keeping `--enable-distributed-layerwise-offload`:

```bash
--dlo-no-use-allgather
```

This parameter disables the AllGather for DLO weight reconstruction and transfers the local weights of each rank instead.

### Start the FL2VA or Ref2VA Service

Base the setup on the [Ascend 950PR recommended lossless (BF16) configuration](./infer_en.md#311-recommended-lossless-bf16-configuration). First set the following variables for your scenario, then replace `--task-type fl2va` in the original startup command with `--task-type "${TASK_TYPE}"`, and append `--lora-backend peft --lora-path "${FLASHGEN_LORA}"` at the end of the command.

For 768p, 5-second pre-checks, use `MINDIE_SD_FA_TYPE=fused_attn_score` and optionally omit `--enable-diffusion-pipeline-profiler`; the 8-card recommended configuration already enables layer-wise offload for `text_encoder` only through `--diffusion-offload-config` (without DLO).

```bash
export MODEL_ROOT=/path/to/MiniMax-H3

# FL2VA
export MODEL="${MODEL_ROOT}/FL2VA"
export TASK_TYPE=fl2va
export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors"

# When starting Ref2VA, use the following three lines to replace the FL2VA configuration
# export MODEL="${MODEL_ROOT}/Ref2VA"
# export TASK_TYPE=ref2va
# export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors"
```

### Send a 4-Step T2VA Request

Based on [T2VA text-to-video](./infer_en.md#41-t2va-text-to-audio-video), change `num_inference_steps` to `4` and pass in the `lora` field:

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

### Send a 4-Step FL2VA Request

Upload a first-frame image, and use `extra_params.frame_indices=[0]` to specify the first-frame position. `FLASHGEN_LORA` uses the path from the FL2VA service startup.

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="*The camera slowly pushes forward, keeping the first-frame composition, with a slight wind sound in the background.*"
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

### Send a 4-Step Ref2VA (R2VA) Request

Upload a reference image. `FLASHGEN_LORA` uses the path from the Ref2VA service startup, and the request task name is `ref2va`.

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="*Center on the subject in the reference image, generate an orbiting shot, and add slight ambient sound.*"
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

### Request Parameters for the Three Scenarios

| Parameter | Value | Description |
| ------ | ------ | ------ |
| `extra_params.task` | `t2va` / `fl2va` / `ref2va` | Must correspond to the LoRA loaded for the request |
| `num_inference_steps` | `4` | The schedule contains 5 boundary points, corresponding to 4 denoising passes |
| `aspect_ratio` | For example `16:9`; mandatory for T2VA | T2VA must provide it explicitly even when `width`/`height` are specified; FL2VA derives it from the input image, and Ref2VA can omit it |
| `lora.scale` | `1.0` | Applies the LoRA at its original strength |
| `flow_shift` / `audio_flow_shift` | Optional | T2VA v1 keeps the audio/video shift of the base model; FL2VA/Ref2VA v2 use the shift in the LoRA metadata. The four-step sigma boundaries are provided by the `base_schedule` of each LoRA |

### T2VA RTF<1

RTF<1 for FlashGen 4-step T2VA is verified on an 8-card Ascend 950PR. It uses the original floating-point `FL2VA/` weights and a MindIE SD that provides `mindiesd.quant_attention`.

#### Start the Low-Latency T2VA Service

Set `MODEL_ROOT` to the MiniMax-H3 root directory, and prepare the T2VA-specific `FLASHGEN_LORA` as described above. This configuration keeps the DiT and VAE weights resident on the NPU and enables RainFusion from step 0.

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

#### Send a 4-Step T2VA Request and Measure RTF

The LoRA is fixed at service startup, so requests omit the `lora` field. The streaming masking configuration `preencode_mp4` is newly added. After the service is ready, send one warm-up request first, and then measure with the same request. The end-to-end RTF is the total HTTP request time divided by the actual duration of the generated MP4.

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

## SLA and QAT Inference

SLA selects the attention backend, and C7 configures the quantization of linear-layer weights and activations; the two can be enabled separately or combined.

### Environment Requirements

Basic environment preparation follows [infer.md](./infer_en.md#2-environment-preparation). The runtime must provide the corresponding SLA/C7 inference backends and supporting operators:

- SLA uses `SparseLinearAttention` of MindIE SD; FP8 mode also requires the scale interface for the quantized `BlockSparseAttention` and the matching triton-ascend.
- Native C7 requires TorchNPU/CANN with FP4 `npu_quant_matmul` support, and the local K dimension must be divisible by 64.
- The following uses Ascend 950 with four cards, pure Ulysses (`ring=1`), and VAE tile parallelism; see the startup examples for the text-encoder offload and parallelism configurations of the different modes.

### Prepare the Offline-Merged Transformer

The base directory is the MiniMax-H3 root directory downloaded in the [Model Weights](./infer_en.md#21-model-weights) section. T2VA/FL2VA uses `FL2VA/` within it, and Ref2VA uses `Ref2VA/`. Select the weights that match the task:

| Mode | Weight requirements | Loading method |
| --- | --- | --- |
| SLA | A complete transformer containing the per-layer `proj_l` parameters required by SLA | Point `MODEL` to the prepared complete model directory |
| C7 W4A4 | A BF16 transformer whose architecture matches the task | The official model provides the common components, and `transformer_checkpoint` specifies the merged transformer |
| W4A4 + FP8 SLA | A BF16 transformer that supports combined inference, containing matching SLA projections | Use the standalone transformer loading configuration, with quantization and SLA enabled at the same time |

The SLA model directory follows the official layout, keeping the text encoder, tokenizer, processor, and audio/video VAEs, and uses the complete transformer with SLA parameters. The checkpoint names of the per-layer projection parameters are:

```text
blocks.<*layer index*>.attn.sla_module.proj_l.weight
blocks.<*layer index*>.attn.sla_module.proj_l.bias
```

SLA inference requires the backbone to match the `proj_l` parameters; arbitrary projection parameters cannot simply be added. A merged transformer can be loaded directly; when using LoRA, complete the offline merge first to avoid repeated application. The task, quantization configuration, and sampling schedule of the model must stay consistent.

`transformer_checkpoint` points to the merged artifact of a single native partition. The corresponding `--task-type` must be set explicitly, and the sampling metadata required below must be provided. This path does not accept LoRA loaded at startup or dynamically later. The native C7, pseudo-quantization reference, and serialized MXFP4 paths of H3 likewise require an offline merge first; both file adapters and in-memory tensor adapters are subject to this restriction. The online LoRA usage of ordinary floating-point H3 is unaffected.

For the FlashGen native-layout four-step LoRA described above, use `merge_flashgen_lora.py` in the same directory for an offline merge. Run the following command from the repository root, where `MODEL_ROOT` is the MiniMax-H3 root directory downloaded in the [Model Weights](./infer_en.md#21-model-weights) section, and `FLASHGEN_LORA` is the four-step LoRA file for the corresponding scenario:

```bash
export MERGED_DIR=/path/to/h3-fl2va-merged
python examples/minimax-h3/merge_flashgen_lora.py \
  --base "${MODEL_ROOT}/FL2VA" \
  --adapter "${FLASHGEN_LORA}" \
  --output "${MERGED_DIR}" \
  --task fl2va
export TRANSFORMER_DIR="${MERGED_DIR}/transformer"
```

| Scenario | `--base` | `--task` |
| --- | --- | --- |
| T2VA | `${MODEL_ROOT}/FL2VA` | `t2va` |
| FL2VA | `${MODEL_ROOT}/FL2VA` | `fl2va` |
| Ref2VA | `${MODEL_ROOT}/Ref2VA` | `ref2va` |

Each scenario uses the corresponding LoRA and a separate output directory, which must not already exist. The script generates the transformer shards, index, configuration, and the parent `model_index.json`, writes the four-step schedule and audio/video shifts, and records the merge result and SHA-256. This script applies to four-step LoRA files that are native-layout, grouped QKV, merged with a scale of 1, and use the schedule `[1.0, 0.7, 0.4, 0.15, 0.0]`.

For a T2VA v1 LoRA, `video_shift` and `audio_shift` not declared in it are read from `_minimax_h3.sigma_shift_scales` of the selected base `model_index.json`; declared values are kept unchanged. FL2VA/Ref2VA v2 must declare both values in the LoRA metadata. The script raises an error when a value is missing, invalid, or non-positive. The global rank of Ref2VA v2 is 128; `rank_overrides={"attn.qkv_proj":384}` sets the QKV rank of the backbone and token refiner to 384 while the other layers keep the global rank. The script validates the A/B dimensions of the target layers before merging.

The commands above merge the publicly released FlashGen four-step LoRA and perform no quantization or additional SLA projections. The merged artifact can also be used for C7 W4A4 quantized inference; if SLA projection parameters are not included, set `zero_init=true` and let the inference backend zero the missing projections to verify the SLA projection initialization and the operator execution path, optionally with C7 quantization enabled at the same time. Zero-initialized projections are for path verification only. When a complete transformer already exists, the LoRA merge does not need to be redone.

The directory structure of the standalone transformer is as follows, and the text encoder and audio/video VAEs are still provided by the official model specified by `MODEL`:

```text
h3-qat-merged/
├── model_index.json
└── transformer/
    ├── config.json
    ├── model.safetensors.index.json
    └── model-*.safetensors
```

`config.json` keeps an architecture compatible with the target partition. The `_minimax_h3` of the parent `model_index.json` must declare the `partition`, `tasks`, and valid `base_schedule` for the weights, plus finite positive `sigma_shift_scales.video` and `sigma_shift_scales.audio`; the other fields stay unchanged. T2VA has the task `t2va` and the partition `fl2va`; Ref2VA has both the task and the partition as `ref2va`. The quantization exclusion list must match the quantization configuration of the model; parsing rules are described in Configure Native C7 W4A4 below.

The `transformer_checkpoint` entry does not allow omitting `base_schedule` and falling back to the official default schedule; the merge script above writes the four-step schedule. A regular 50-step SLA is loaded through the complete `MODEL` directory as described below, following that model's step count and schedule, not the configuration of the four-step merged artifact.

### Configure SLA

Point `MODEL` used to start the service to the prepared complete SLA model partition directory (for example, `/path/to/h3-sla/FL2VA`), which contains the complete backbone, the matching `proj_l`, and the required common components. Configure the attention backend through `--diffusion-attention-config`: the backbone self-attention uses `SLA_ATTN`, and the token refiner keeps `FLASH_ATTN`. The configuration is as follows:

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

`precision` defaults to `bf16`; setting it to `fp8` enables the block-scaled E4M3 sparse branch, while the input, output, and linear correction still use BF16. FP8 mode requires MindIE SD to provide the quantized `BlockSparseAttention` and the corresponding scale interface, with the matching triton-ascend installed; the head dimension must be 64 or 128.

SLA plugs into only the `minimax_h3.dit` role of the H3 backbone. `per_role.self` in the configuration still works, and the exact key `"minimax_h3.dit"` can also be used in `per_role`; H3 handles the compatibility of the legacy `self` key. The token refiner keeps ordinary attention. Do not change the global `default` backend to `SLA_ATTN`, and do not switch attention backends during denoising.

Use `zero_init=false` when loading existing projection parameters; missing parameters raise an error. `zero_init=true` is only for path checks when projections are missing: it zeroes only the missing parameters while existing projections still load normally. The block sizes and feature map must match the weight configuration; `topk=0.05` means the sparse branch nominally keeps 5% of the KV blocks, and the linear correction still runs. The current implementation supports local attention or pure Ulysses (`ring=1`) only, and does not accept custom attention masks or compact reference-KV configurations that make the Q/KV lengths inconsistent.

By default, top-k is selected from all KV blocks of the valid sequence, with the retained block count rounded down. A zero result raises an error; for example, `topk=0.05` and `blkk=64` require at least 1217 valid tokens. Structural tail padding does not participate in block selection, quantization, or linear correction.

#### Optional: Protect the Text and Audio Prefix

`protect_prefix_kv` controls whether the SLA sparse branch forcibly retains the KV blocks of the text and audio prefixes, preventing them from being dropped by top-k selection. The prefix here refers to the packed token sequence of a single H3 request; the boundaries are provided by the model, and the prefix length does not need to be filled in manually.

| Item | Description |
| --- | --- |
| Parameter location | `per_role.self.sla.protect_prefix_kv` in `--diffusion-attention-config`; also valid with the exact role `per_role["minimax_h3.dit"].sla` |
| Type and value | A JSON boolean, `true` or `false`; do not use the strings `"true"` or `"false"`, or a number |
| Default | `false`; omitting the field disables it, and selecting `SLA_ATTN` does not enable it automatically |
| When it takes effect | Configured at service startup; a change requires a service restart. It is not a generation request parameter |
| Applies to | BF16/FP8 SLA of the MiniMax-H3 backbone; task and layout restrictions are described in Applicable Scope below |

##### Enabling and Disabling

Keep the model preparation, parallelism configuration, and startup method of this document, and set the existing `--diffusion-attention-config` parameter to the following. The example uses BF16; for FP8, change only `precision` to `"fp8"` and satisfy the FP8 operator requirements.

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

To disable it, change `protect_prefix_kv` to `false` or delete the field, keeping the other configuration. The remaining startup examples in this document do not set the field, so prefix protection is disabled by default. Ref2VA (R2VA) does not support prefix protection yet and must keep `protect_prefix_kv=false`. Prefix protection does not change how `proj_l` is loaded and does not replace `zero_init`: the examples require existing projection parameters; for path checks without projections, follow the `zero_init=true` rule described earlier.

##### Protection Scope and Block Selection Rules

When enabled, all queries can access the KV blocks of the text and audio prefixes; blocks spanning the prefix and video boundaries are retained as whole blocks. `topk` applies only to the remaining video KV blocks, and at least one block is retained when any remain. Tail padding does not participate in block selection.

##### Applicable Scope

It takes effect only for `SLA_ATTN` of the MiniMax-H3 backbone. Local attention or pure Ulysses (`ring=1`) is supported, the input must be a "non-empty prefix + a single target video tail", and the effective Q/K/V lengths are the same.

| Task | Usage condition |
| --- | --- |
| T2VA | Can be enabled when the single-target-video layout above is satisfied |
| FL2VA | Can be enabled when the single-target-video layout above is satisfied |
| Ref2VA (R2VA) | Prefix protection is not supported yet; keep `protect_prefix_kv=false` |

BF16 prefix protection requires Ascend A5 with a head dimension of 64 or 128; FP8 requires a head dimension of 64 or 128 plus the FP8 quantization and sparse operator interfaces described above. Ring/AllGather-KV, custom attention masks, and compact reference-KV reuse are not supported.

##### Verification and Troubleshooting

When protected block selection is hit for the first time after enabling, a log similar to the following is recorded; the actual numbers vary with the input:

```text
SLA prefix KV protected: kv_blocks=100 protected_blocks=2 video_kept=4 kept_blocks=6
```

| Log field | Meaning |
| --- | --- |
| `kv_blocks` | Total number of valid KV blocks |
| `protected_blocks` | Number of forcibly retained blocks, including those spanning the prefix and video boundaries |
| `video_kept` | Number of blocks selected from the remaining video blocks |
| `kept_blocks` | Total of prefix-protected blocks and selected video blocks |

Verify the block-level retention ratio with `kept_blocks / kv_blocks`. The log is printed on first hit only and is not required to appear for every layer, step, or request; it indicates that protected block selection was generated, and `Executed MindIE-SD SparseLinearAttention` is still needed to confirm that the operator executed successfully. FP8 also requires the FP8-specific execution log; for the HTTP status and decoding checks of a complete request, see [Send Requests and Check Results](#send-requests-and-check-results).

| Error or symptom | Check and handling |
| --- | --- |
| `sla.protect_prefix_kv must be a boolean.` | Use a JSON boolean without quotes |
| `requires the packed H3 video layout` / `requires the target video start and grid` | The current path does not provide the layout required by protection; check the model and input path, and disable protection when the requirements are not met |
| `requires one target video tail` / `inconsistent packed video boundary` | Check whether there are multiple video segments, a non-target video tail, or invalid boundaries; disable protection for unsupported reference layouts |
| BF16 reports `requires Ascend A5 and head dimension 64 or 128`, or the FP8 operator interface is missing | Check the device, head dimension, and supporting operators; unsatisfied dependencies raise an error instead of silently switching to another precision or ordinary attention |
| No protection log | Check whether the startup configuration contains `protect_prefix_kv=true`, whether the service was restarted and a request sent, and the service log of the first hit; seeing only generic SLA logs does not prove that protection is enabled |

SLA does not require a four-step model; the number of inference steps and the schedule must match the model weights.

### Configure Native C7 W4A4

Use the offline-merged BF16 transformer; see Prepare the Offline-Merged Transformer in this section for the preparation method. The base is the model directory from the [Model Weights](./infer_en.md#21-model-weights) section, with `--task-type fl2va` or `--task-type ref2va` set by task. C7 encodes the weights at loading, encodes the activations at linear-layer invocation, and uses the native FP4 matrix multiplication; torch-npu/CANN with FP4 `npu_quant_matmul` support is required, and the local K dimension of each quantized linear layer must be divisible by 64.

The quantization configuration is as follows. Before use, replace `ignored_layers` with the quantization exclusion list for the model; keep the empty list only when no layer needs to be excluded. If the checkpoint already declares the list, the runtime configuration must match it.

Both native C7 and the pseudo-quantization reference mode read `quantization_config` of the checkpoint, compatible with `ignored_layers` and `modules_to_not_convert`. A non-empty `ignored_layers` takes precedence, and the alias is used otherwise; when either field is declared but both are empty or `null`, no layer is excluded. When both fields are absent, the runtime list is kept. The CLI uses `ignored_layers` uniformly and stays consistent with the parsed list; an inconsistency raises an error before the weights are loaded.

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

Set the following parameters in the startup command. Replace the existing `--diffusion-quantization-config` value when present; when `--additional-config` exists, merge `transformer_checkpoint` into the original configuration, keep the other fields, and avoid appending a same-named parameter again.

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

As with the online MXFP4 configuration, remove `--enable-distributed-layerwise-offload` and its related `--dlo-*` parameters, and do not enable runtime LoRA, DiT CPU offload, or ordinary layer-wise offload. Offloading only the text encoder is a different configuration from offloading the quantized DiT; the C7 example below uses text-encoder TP4 with no offload. C7 uses BF16 merged weights and does not accept FP16 weights or activations, pre-serialized MX weights, or a W4A8 fallback. Both `method` and `quant_method` are valid CLI keys; this example uses `method` consistently.

When using the C7 encoding rules, set `mxfp4_recipe=mxfp4_c7` explicitly; setting only `method=mxfp4` is not equivalent. `mxfp4_fake` is the floating-point QDQ reference path, not native FP4 execution.

When the checkpoint does not declare a recipe, the explicitly selected C7 is kept; a different declared `mxfp4_recipe` raises an error instead of silently switching algorithms. A training-side pseudo-quantization flag alone does not enable C7 automatically. C7 keeps `mxfp4_scale_alg=0` with both `w4a8_fallback_layers` and `w4a8_fallback_steps` empty, and is not mixed with the OCP/UOS scaling configurations.

To explicitly disable H3 transformer quantization, replace the existing `--diffusion-quantization-config` in the startup command with the following; add it only when absent to avoid duplication:

```bash
  --diffusion-quantization-config '{"transformer":null,"default":null}'
```

This configuration differs from omitting the quantization parameter: omission still allows the quantization method to be recognized automatically from the checkpoint metadata; with explicit disabling, a checkpoint that declares a conflicting runtime quantization policy raises an error instead of silently using BF16. When FL2VA and Ref2VA are loaded at the same time, the disabling configuration applies to both DiTs, and the checkpoint metadata of each must satisfy the requirements.

Use the complete model matching the quantization and SLA configurations, apply the C7 quantization configuration and the SLA attention configuration above at the same time, and change the SLA `precision` to `fp8`. In this combination, the linear layers use W4A4, the SLA sparse branch uses FP8, and the `proj_l` linear correction stays BF16.

### Start the Inference Service

The following is a complete startup example of four-card BF16 SLA on Ascend 950, using the `FL2VA/` partition to provide the T2VA/FL2VA service. Complete the environment and weight preparation above, and then replace `MODEL` with the complete model partition directory. This configuration uses pure Ulysses with rank-local layer-wise offload for the text encoder only and no DLO.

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

For FP8 SLA, change `precision` above to `fp8`. When using C7, adjust the same startup command as shown in the table below and set `TRANSFORMER_DIR` and `QUANTIZATION_CONFIG` as described above; do not stack the INT8, MXFP8, DLO, or online LoRA parameters from the other sections.

| Mode | `MODEL` | Attention configuration | Other startup parameters |
| --- | --- | --- | --- |
| C7 W4A4 | `${MODEL_ROOT}/FL2VA` | `'{"default":{"backend":"FLASH_ATTN"}}'` | Remove `--diffusion-offload-config`, change `--text-encoder-tp-size` to `4`, and append the two parameters below |
| C7 W4A4 + FP8 SLA | `${MODEL_ROOT}/FL2VA` | Keep the SLA configuration with `precision=fp8`; the standalone transformer must contain matching projections, or explicitly use `zero_init=true` for a path check | Remove `--diffusion-offload-config`, change `--text-encoder-tp-size` to `4`, and append the two parameters below |

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

Ref2VA uses the `Ref2VA/` partition and the corresponding transformer, with `--task-type` changed to `ref2va`.

### Send Requests and Check Results

After the service is ready, send the following 15-second T2VA request from another terminal. Keep `PORT` consistent with the service startup; the example uses 50 steps, a fixed seed, and 1344x768 resolution, and saves the response headers and the audio/video separately.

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

FL2VA and Ref2VA follow the corresponding examples in [Sending Requests](./infer_en.md#4-sending-requests), passing in reference images, videos, or audio. With offline-merged weights, remove the `--lora-*` parameters from the startup command and the `lora` field from the request.

Only when using four-step distilled weights, change `num_inference_steps` to `4` and use the `flow_shift`, `audio_flow_shift`, and sampling schedule corresponding to the weights. Regular SLA weights keep their own step count and schedule; the video duration and the number of sampling steps are set independently.

After SLA actually executes, the log contains `Executed MindIE-SD SparseLinearAttention`; after native C7 actually executes, the log contains `Executed native C7 MXFP4 W4A4 npu_quant_matmul`. Combined inference should show both records. Check that the HTTP status in `response.headers` is `200`, and fully decode the audio/video output with FFmpeg:

```bash
ffmpeg -v error -xerror -i output.mp4 -map 0:v:0 -map 0:a:0 -f null -
```

When verifying FP8 SLA, also confirm that the log contains `Executed MindIE-SD FP8 SparseLinearAttention sparse branch; linear correction is BF16`; the generic SLA log alone does not prove FP8 usage. When prefix protection is enabled, `SLA prefix KV protected` should additionally appear, recording `kv_blocks`, `protected_blocks`, `video_kept`, and `kept_blocks`, from which the actual block selection ratio can be verified.

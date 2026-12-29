# MiniMax-H3 4-step Inference (FlashGen Online LoRA / SLA and QAT)

This document describes FlashGen 4-step online LoRA inference, and SLA (Sparse Linear Attention) and QAT (Quantization-Aware Training; native C7 W4A4) inference for the Ascend 950 (A5). SLA can be used on its own; the number of inference steps and the schedule should match the model weights and are not limited to four steps.

For basic environment setup, model weight download, and 50-step base inference, see [infer.md](infer_en.md).

## FlashGen 4-step online LoRA

The FlashGen 4-step weights are a single native-layout LoRA file (`key_format=minimax-h3-native`) that is **loaded at runtime** through vLLM-Omni, with no need to merge into the base model.

T2VA and FL2VA share the same base model. Each scenario must load its own scenario-specific LoRA file.

| Scenario | Base directory (relative to `MODEL_ROOT`) | Launch parameter `--task-type` | `extra_params.task` in the request | Example reference input |
| ------ | ------ | ------ | ------ | ------ |
| T2VA text-to-audio-video | `FL2VA/` | `fl2va` | `t2va` | None |
| FL2VA first-frame-to-audio-video | `FL2VA/` | `fl2va` | `fl2va` | One first-frame image |
| Ref2VA (R2VA) reference-to-audio-video | `Ref2VA/` | `ref2va` | `ref2va` | One reference image |

### Prepare the LoRA

The T2VA weights can be downloaded from FlashGen/Minimax-H3-4step-lora-flashgen on ModelScope: [FlashGen/Minimax-H3-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-4step-lora-flashgen).

```bash
pip install modelscope
export FLASHGEN_DIR=/path/to/minimax-h3-flashgen-lora
export FLASHGEN_FILE=minimax_h3_t2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

The FL2VA weights are downloaded from a separate [FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen) repository:

```bash
export FLASHGEN_FILE=minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-FL2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

The Ref2VA weights are downloaded from a separate [FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen](https://modelscope.cn/models/FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen) repository. Note that the repository name uses `Re2VA` while the weight file name uses `ref2va`:

```bash
export FLASHGEN_FILE=minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors
modelscope download FlashGen/Minimax-H3-Re2VA-4step-lora-flashgen \
  --local_dir "${FLASHGEN_DIR}" \
  --include "${FLASHGEN_FILE}"
export FLASHGEN_LORA="${FLASHGEN_DIR}/${FLASHGEN_FILE}"
```

Choose the download command for your scenario and set `FLASHGEN_DIR` to an absolute path accessible inside the service container. The launch examples below use the scenario-specific LoRA file from this directory.

In the launch commands below, set `MODEL_ROOT` to the MiniMax-H3 root directory downloaded in the [Model weights](infer_en.md#21-model-weights) section.

### Launch the T2VA service

Compared with the [Recommended lossy (INT8 + 80% sparsity) optimized configuration (Atlas 800I A2 / Atlas 800I A3)](infer_en.md#322-recommended-lossy-int880-sparse-configuration), append the LoRA parameters after `--trust-remote-code`, and replace the following in that configuration.

```bash
  --diffusion-attention-config '{"default": {"backend": "RAINFUSION_ATTN",
      "block_sparse": {"sparsity": 0.8, "start_step": 12}}}'
```

with

```bash
  --diffusion-attention-backend FLASH_ATTN
```

Append the LoRA parameters:

```bash
  --lora-backend peft \
  --lora-path "${FLASHGEN_LORA}" \
```

All other parameters (USP8, DLO, VAE tiling, and so on) are the same as in the recommended configuration.

Full example for Atlas 800I A2 / Atlas 800I A3:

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

- `--lora-backend peft` enables the runtime LoRA manager; the native layout is detected automatically from the LoRA file metadata, so no separate backend is needed.
- `--enable-cpu-offload` and `--enable-layerwise-offload` (regular layerwise offload) are not supported.

If, after enabling DLO, the service reports that `aclrtMallocHostWithCfg` returns `207001` during initialization, together with `torch.OutOfMemoryError: allocate_host_memory_slowpath`, keep `--enable-distributed-layerwise-offload` and append the following parameters:

```bash
--dlo-no-use-allgather
```

This parameter disables AllGather for DLO weight reconstruction and instead transfers the local weights of each rank.

### Launch the FL2VA or Ref2VA service

Use the [Ascend 950PR recommended lossless (BF16) optimized configuration](infer_en.md#311-recommended-lossless-bf16-configuration) as the base. First set the following variables for your scenario, then replace `--task-type fl2va` in the original launch command with `--task-type "${TASK_TYPE}"`, and append `--lora-backend peft --lora-path "${FLASHGEN_LORA}"` at the end of the command.

For the 768p, 5-second precheck, use `MINDIE_SD_FA_TYPE=fused_attn_score` and omit `--enable-diffusion-pipeline-profiler` as needed; the recommended 8-card configuration already enables layerwise offload only for `text_encoder` through `--diffusion-offload-config` (without using DLO).

```bash
export MODEL_ROOT=/path/to/MiniMax-H3

# FL2VA
export MODEL="${MODEL_ROOT}/FL2VA"
export TASK_TYPE=fl2va
export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_fl2va_flashgen_4step_v1.0_768p_bf16.safetensors"

# To launch Ref2VA, replace the FL2VA configuration with the following three lines
# export MODEL="${MODEL_ROOT}/Ref2VA"
# export TASK_TYPE=ref2va
# export FLASHGEN_LORA="${FLASHGEN_DIR}/minimax_h3_ref2va_flashgen_4step_v1.0_768p_bf16.safetensors"
```

### Send a 4-step T2VA request

Based on [T2VA text-to-video](infer_en.md#41-t2va-text-to-audio-video), set `num_inference_steps` to `4` and pass a `lora` field:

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

### Send a 4-step FL2VA request

Upload the first-frame image and use `extra_params.frame_indices=[0]` to specify the first-frame position. Set `FLASHGEN_LORA` to the path used when the FL2VA service was launched.

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="The camera slowly pushes forward, keeping the first-frame composition, with a faint sound of wind in the background."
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

### Send a 4-step Ref2VA (R2VA) request

Upload one reference image. Set `FLASHGEN_LORA` to the path used when the Ref2VA service was launched, and use `ref2va` as the task name in the request.

```bash
export API_URL="http://127.0.0.1:${PORT}/v1/videos/sync"
export PROMPT="Center the subject from the reference image, generate an orbiting camera shot, and add faint ambient sound."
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

### Request parameters for the three scenarios

| Parameter | Value | Description |
| ------ | ------ | ------ |
| `extra_params.task` | `t2va` / `fl2va` / `ref2va` | Must match the LoRA loaded for the request |
| `num_inference_steps` | `4` | The schedule contains 5 boundary points, corresponding to 4 denoising steps |
| `aspect_ratio` | For example `16:9`; required for T2VA | For T2VA it must be provided explicitly even when `width`/`height` are specified; for FL2VA it is determined by the input image, and for Ref2VA it can be omitted |
| `lora.scale` | `1.0` | Applies the LoRA at its original strength |
| `flow_shift` / `audio_flow_shift` | Optional | T2VA v1 inherits the base audio and video shift; FL2VA/Ref2VA v2 uses the shift in the LoRA metadata. The four-step sigma boundaries are provided by each LoRA's `base_schedule` |

### T2VA RTF<1

Validates RTF<1 for FlashGen 4-step T2VA on 8 Ascend 950PR cards. Uses the original floating-point `FL2VA/` weights and a MindIE SD that provides `mindiesd.quant_attention`.

#### Start the low-latency T2VA service

Set `MODEL_ROOT` to the MiniMax-H3 root directory and prepare the T2VA-specific `FLASHGEN_LORA` as described earlier. This configuration keeps the DiT and VAE weights resident on the NPU, with RainFusion enabled from step 0.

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

#### Send a 4-step T2VA request and measure RTF

The LoRA is already fixed at service startup, so the request omits the `lora` field. A new streaming masking option, `preencode_mp4`, is added. Once the service is ready, send one warm-up request first, then measure with the same request. The end-to-end RTF is the total elapsed time of the HTTP request divided by the actual duration of the generated MP4.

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

## SLA and QAT inference

SLA selects the attention backend, and C7 configures quantization of linear-layer weights and activations; the two can be enabled separately or combined.

### Environment requirements

Basic environment setup follows [infer.md](infer_en.md#2-environment-preparation). The runtime environment must provide the corresponding SLA/C7 inference backends and their supporting operators:

- SLA uses MindIE SD's `SparseLinearAttention`; FP8 mode additionally requires the quantized `BlockSparseAttention` scale interface and the matching triton-ascend.
- Native C7 requires TorchNPU/CANN that supports FP4 `npu_quant_matmul`, and the local K dimension must be divisible by 64.
- The examples below use four Ascend 950 cards, pure Ulysses (`ring=1`), and VAE tile parallelism; for the text-encoder offloading and parallelism configuration of each mode, see the startup examples.

### Prepare the offline-merged transformer

The base directory is the MiniMax-H3 root downloaded in the [model weights](infer_en.md#21-model-weights) section. T2VA/FL2VA use its `FL2VA/`, and Ref2VA uses `Ref2VA/`. Select the weights that match the task:

| Mode | Weight requirement | Loading method |
| --- | --- | --- |
| SLA | Full transformer, including the per-layer `proj_l` parameters that SLA requires | Point `MODEL` to the prepared full model directory |
| C7 W4A4 | BF16 transformer whose architecture matches the task | The official model provides the common components, and `transformer_checkpoint` specifies the merged transformer |
| W4A4 + FP8 SLA | BF16 transformer that supports combined inference, including the matching SLA projections | Use the standalone transformer loading configuration, enabling both quantization and SLA |

The SLA model directory follows the official layout, keeping the text encoder, tokenizer, processor, and audio and video VAE, and uses a full transformer that includes the SLA parameters. The checkpoint names of the per-layer projection parameters are:

```text
blocks.<layer number>.attn.sla_module.proj_l.weight
blocks.<layer number>.attn.sla_module.proj_l.bias
```

SLA inference requires the backbone and the `proj_l` parameters to match; you cannot simply add arbitrary projection parameters. A merged transformer can be loaded directly; when using a LoRA, complete the offline merge first to avoid applying it twice. The model's task, quantization configuration, and sampling schedule must remain consistent.

`transformer_checkpoint` points to the merged artifact of a single native partition; you must explicitly set the corresponding `--task-type` and provide the sampling metadata required below. This path does not accept a LoRA loaded at startup or later dynamically. The native C7, fake-quantization reference, and serialized MXFP4 paths for H3 likewise require an offline merge first, and both the file adapter and the in-memory tensor adapter are subject to this restriction; the online LoRA usage for ordinary floating-point H3 is unaffected.

For the FlashGen native-layout four-step LoRA described earlier, you can merge it offline with `merge_flashgen_lora.py` in the same directory. Run the following commands in the repository root, where `MODEL_ROOT` is the MiniMax-H3 root downloaded in the [model weights](infer_en.md#21-model-weights) section and `FLASHGEN_LORA` is the four-step LoRA file for the corresponding scenario:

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

Each scenario uses its corresponding LoRA and a separate output directory, which must not already exist. The script generates the transformer shards, index, and configuration as well as the parent `model_index.json`, writes the four-step schedule and the audio and video shift, and records the merged result and the SHA-256. This script applies to a four-step LoRA with native layout, grouped QKV, a merged scale of 1, and a schedule of `[1.0, 0.7, 0.4, 0.15, 0.0]`.

For the T2VA v1 LoRA, the `video_shift` and `audio_shift` that are not declared are read from `_minimax_h3.sigma_shift_scales` in the selected base's `model_index.json`; declared values are left unchanged. FL2VA/Ref2VA v2 must declare these two values in the LoRA metadata. The script reports an error when the source is missing or the value is invalid or non-positive. The Ref2VA v2 global rank is 128, and `rank_overrides={"attn.qkv_proj":384}` sets the QKV rank of the backbone and the token refiner to 384 while the remaining layers still use the global rank; the script merges after validating the A/B dimensions of each target layer.

The preceding command merges the publicly released FlashGen four-step LoRA described earlier, without quantization or new SLA projections. The merged artifact can also be used for C7 W4A4 quantized inference; if it does not contain the SLA projection parameters, set `zero_init=true` so that the inference backend zeroes the missing projections, which lets you verify the SLA projection initialization and operator execution path, and C7 quantization can also be enabled at the same time. Zero-initialized projections are for path verification only. When a full transformer is already available, there is no need to repeat the LoRA merge.

The directory structure of a standalone transformer is as follows; the text encoder and the audio and video VAE are still provided by the official model specified by `MODEL`:

```text
h3-qat-merged/
├── model_index.json
└── transformer/
    ├── config.json
    ├── model.safetensors.index.json
    └── model-*.safetensors
```

`config.json` keeps an architecture compatible with the target partition. The `_minimax_h3` field in the parent `model_index.json` must declare the `partition` and `tasks` corresponding to the weights, a valid `base_schedule`, and finite positive `sigma_shift_scales.video` and `sigma_shift_scales.audio`; the remaining fields stay unchanged. For T2VA, the task is `t2va` and the partition is `fl2va`; for Ref2VA, both the task and the partition are `ref2va`. The quantization exclusion list must match the model's quantization configuration; see "Configure native C7 W4A4" below for the parsing rules.

The `transformer_checkpoint` entry does not allow omitting `base_schedule` and falling back to the official default schedule; the merge script above writes the four-step schedule. An ordinary 50-step SLA is loaded in the full `MODEL` directory manner described below, reusing that model's step count and schedule, without applying the four-step merged artifact's configuration.

### Configure SLA

Point the `MODEL` used to start the service to the prepared full SLA model partition directory (for example `/path/to/h3-sla/FL2VA`), which contains the full backbone, the matching `proj_l`, and the required common components. Configure the attention backend through `--diffusion-attention-config`: the backbone self-attention uses `SLA_ATTN`, and the token refiner stays on `FLASH_ATTN`. The configuration is as follows:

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

`precision` defaults to `bf16`; setting it to `fp8` enables the block-scaled E4M3 sparse branch, while the inputs, outputs, and linear correction still use BF16. FP8 mode requires MindIE SD to provide the quantized `BlockSparseAttention` and its corresponding scale interface, and to install the matching triton-ascend; the head dimension must be 64 or 128.

SLA is integrated only into the `minimax_h3.dit` role of the H3 backbone. `per_role.self` in the configuration is still valid, and you can also use the exact key `"minimax_h3.dit"` under `per_role`; H3 handles compatibility for legacy `self` calls. The token refiner keeps ordinary attention; do not change the global `default` backend to `SLA_ATTN`, and do not switch the attention backend during denoising.

Use `zero_init=false` when the projection parameters already exist; missing parameters cause an error. `zero_init=true` is only for path checks when projections are missing; it zeroes only the missing parameters, and existing projections are still loaded normally. The block size and feature map should match the weight configuration; `topk=0.05` means the sparse branch nominally keeps 5% of the KV blocks, while the linear correction still runs. The current implementation supports only local attention or pure Ulysses (`ring=1`), and does not accept a custom attention mask or compact reference-KV configurations that make the Q/KV lengths inconsistent.

By default, top-k is selected over all KV blocks of the effective sequence, and the number of kept blocks is rounded down. An error is raised if the result is zero; for example, `topk=0.05` and `blkk=64` require at least 1217 valid tokens. Structural trailing padding is not involved in block selection, quantization, or the linear correction.

#### Optional: protect the text and audio prefix

`protect_prefix_kv` controls whether the SLA sparse branch force-keeps the KV blocks of the text and audio prefix, so that these blocks are not discarded by top-k selection. The prefix here refers to the packed token sequence of a single H3 request; its boundaries are provided by the model, so you do not need to fill in the prefix length manually.

| Item | Description |
| --- | --- |
| Parameter location | `per_role.self.sla.protect_prefix_kv` within `--diffusion-attention-config`; it is equally valid when using the exact role `per_role["minimax_h3.dit"].sla` |
| Type and values | JSON boolean `true` or `false`; it cannot be written as the strings `"true"` or `"false"` or as a number |
| Default value | `false`; omitting the field disables it, and selecting `SLA_ATTN` does not enable it automatically |
| When it takes effect | Configured at service startup; the service must be restarted after a change; it is not a parameter in a generation request |
| Applies to | BF16/FP8 SLA of the MiniMax-H3 backbone; for the task and layout restrictions, see "Applicable scope" below |

##### Enabling and disabling

Reusing this document's model preparation, parallelism configuration, and startup method, set the existing `--diffusion-attention-config` parameter to the following. The example uses BF16; when using FP8, change only `precision` to `"fp8"` and meet the FP8 operator requirements.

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

To disable it, change `protect_prefix_kv` to `false`, or delete the field while keeping the rest of the configuration. The other startup examples in this document do not set this field, so prefix protection is off by default. Ref2VA (R2VA) does not yet support prefix protection and should keep `protect_prefix_kv=false`. Prefix protection does not change how `proj_l` is loaded and does not replace `zero_init`: the example requires the projection parameters to already exist; for a path check when projections are missing, follow the earlier `zero_init=true` rules.

##### Protection scope and block-selection rules

When enabled, every query can access the KV blocks of the text and audio prefix; blocks that span the prefix and video boundary are kept in full. `topk` applies only to the remaining video KV blocks, and at least one block is kept when remaining blocks exist. Trailing padding is not involved in block selection.

##### Applicable scope

Takes effect only for `SLA_ATTN` of the MiniMax-H3 backbone. It supports local attention or pure Ulysses (`ring=1`); the input must be "a non-empty prefix followed by a single target video tail", and Q/K/V have the same effective length.

| Task | Conditions for use |
| --- | --- |
| T2VA | Can be enabled when the single-target-video layout described above is met |
| FL2VA | Can be enabled when the single-target-video layout described above is met |
| Ref2VA (R2VA) | Prefix protection is not yet supported; keep `protect_prefix_kv=false` |

BF16 prefix protection requires Ascend A5 with a head dimension of 64 or 128; FP8 requires a head dimension of 64 or 128 and the FP8 quantization and sparse operator interfaces described earlier. Ring/AllGather-KV, a custom attention mask, and compact reference-KV reuse are not supported.

##### Verification and troubleshooting

After it is enabled, the first hit of protected block selection logs a line like the following; the exact numbers vary with the input:

```output
SLA prefix KV protected: kv_blocks=100 protected_blocks=2 video_kept=4 kept_blocks=6
```

| Log field | Meaning |
| --- | --- |
| `kv_blocks` | Total number of valid KV blocks |
| `protected_blocks` | Number of force-kept blocks, including blocks that span the prefix and video boundary |
| `video_kept` | Number of blocks selected from the remaining video blocks |
| `kept_blocks` | Total number of prefix-protected blocks and selected video blocks |

Use `kept_blocks / kv_blocks` to verify the block-level retention ratio. This log is printed on the first hit; it is not required to repeat for every layer, step, or request; it indicates that protected block selection was produced, and you must also check for `Executed MindIE-SD SparseLinearAttention` to confirm that the operator ran successfully. FP8 additionally requires checking the FP8-specific execution log; for the HTTP status of the full request and the decoding check, see [Send a request and check the result](#send-a-request-and-check-the-result).

| Error or symptom | Check and action |
| --- | --- |
| `sla.protect_prefix_kv must be a boolean.` | Use a JSON boolean; do not add quotes |
| `requires the packed H3 video layout` / `requires the target video start and grid` | The current path does not provide the layout needed for protection; check the model and input path; disable protection when it is not met |
| `requires one target video tail` / `inconsistent packed video boundary` | Check for multiple video segments, a non-target video tail, or an invalid boundary; disable protection for unsupported reference layouts |
| BF16 reports `requires Ascend A5 and head dimension 64 or 128`, or the FP8 operator interface is missing | Check the device, head dimension, and supporting operators; when a dependency is not satisfied it reports an error and does not silently switch to another precision or to ordinary attention |
| No protection log is seen | Check whether the startup configuration contains `protect_prefix_kv=true`, whether the service was restarted and a request was sent, and the first-hit service log; seeing only the generic SLA log does not prove that protection is enabled |

SLA does not require the four-step model; the inference step count and schedule should match the model weights.

### Configure native C7 W4A4

Use the offline-merged BF16 transformer; for the preparation method, see "Prepare the offline-merged transformer" in this section. The base follows the model directory of the [model weights](infer_en.md#21-model-weights) section, with `--task-type fl2va` or `--task-type ref2va` set per task. C7 encodes the weights at load time, encodes activations on linear-layer calls, and uses native FP4 matrix multiplication; it requires TorchNPU/CANN that supports FP4 `npu_quant_matmul`, and the local K dimension of each quantized linear layer must be divisible by 64.

The quantization configuration is as follows. Before using it, replace `ignored_layers` with the quantization exclusion list corresponding to the model; keep an empty list only when no layer needs to be excluded. If the checkpoint already declares this list, the runtime configuration must match it.

Both native C7 and the fake-quantization reference mode read the checkpoint's `quantization_config` and support both `ignored_layers` and `modules_to_not_convert`. A non-empty `ignored_layers` takes precedence; otherwise the alias is used. If either field is declared but both are empty or `null`, no layer is excluded. When both fields are absent, the runtime list is kept. The CLI uses `ignored_layers` consistently and matches the parsed list; a mismatch reports an error before the weights are loaded.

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

Set the following parameters in the startup command. If `--diffusion-quantization-config` is already present, replace its value; if `--additional-config` is already present, merge `transformer_checkpoint` into the existing configuration, keep the other fields, and avoid appending a duplicate same-named parameter.

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

As with the online MXFP4 configuration, remove `--enable-distributed-layerwise-offload` and its related `--dlo-*` parameters, and do not enable a runtime LoRA, DiT CPU offload, or ordinary per-layer offload. Offloading the text encoder separately and offloading the quantized DiT are different configurations; the C7 example below uses text-encoder TP4 and does not enable offloading. C7 uses BF16 merged weights and does not accept FP16 weights or activations, pre-serialized MX weights, or a W4A8 fallback. Both `method` and `quant_method` are valid CLI key names; this example uses `method` consistently.

When using the C7 encoding recipe, set `mxfp4_recipe=mxfp4_c7` explicitly; setting only `method=mxfp4` is not equivalent. `mxfp4_fake` is the floating-point QDQ reference path, not native FP4 execution.

When the checkpoint does not declare a recipe, the explicitly chosen C7 is kept; if a different `mxfp4_recipe` is declared, an error is reported and the algorithm is not switched silently. A fake-quantization marker on the training side alone does not automatically enable C7. C7 keeps `mxfp4_scale_alg=0`, and both `w4a8_fallback_layers` and `w4a8_fallback_steps` are empty; it is not mixed with the scaling configurations of OCP/UOS.

To explicitly disable quantization of the H3 transformer, replace the existing `--diffusion-quantization-config` in the startup command with the following configuration; add it only when the parameter is absent, avoiding duplication:

```bash
  --diffusion-quantization-config '{"transformer":null,"default":null}'
```

This configuration differs from omitting the quantization parameters: when omitted, the quantization method can still be auto-detected from the checkpoint metadata; when explicitly disabled, a checkpoint that declares a conflicting runtime quantization policy reports an error instead of silently using BF16. When both FL2VA and Ref2VA are loaded, the disabled configuration applies to both DiTs, and each checkpoint's metadata must meet the requirement.

Use a full model that matches both the quantization and SLA configurations, apply the C7 quantization configuration and the SLA attention configuration above at the same time, and change SLA's `precision` to `fp8`. For this combination, the linear layers use W4A4, the SLA sparse branch uses FP8, and the `proj_l` linear correction stays BF16.

### Start the inference service

The following is a complete startup example for four-Ascend-950 BF16 SLA, using the `FL2VA/` partition to serve T2VA/FL2VA. First complete the environment and weight preparation described earlier, then replace `MODEL` with the full model partition directory. This configuration uses pure Ulysses and enables rank-local per-layer offloading only for the text encoder, without DLO.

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

For FP8 SLA, change the `precision` above to `fp8`. When using C7, adjust the same startup command per the table below and set the earlier `TRANSFORMER_DIR` and `QUANTIZATION_CONFIG`; do not stack the INT8, MXFP8, DLO, or online LoRA parameters from other sections.

| Mode | `MODEL` | Attention configuration | Other startup parameters |
| --- | --- | --- | --- |
| C7 W4A4 | `${MODEL_ROOT}/FL2VA` | `'{"default":{"backend":"FLASH_ATTN"}}'` | Remove `--diffusion-offload-config`, change `--text-encoder-tp-size` to `4`, and append the two parameters below |
| C7 W4A4 + FP8 SLA | `${MODEL_ROOT}/FL2VA` | Keep the SLA configuration and set `precision=fp8`; the standalone transformer must include the matching projections, or explicitly use `zero_init=true` to check the path | Remove `--diffusion-offload-config`, change `--text-encoder-tp-size` to `4`, and append the two parameters below |

```bash
  --diffusion-quantization-config "${QUANTIZATION_CONFIG}" \
  --additional-config "{\"transformer_checkpoint\":\"${TRANSFORMER_DIR}\"}"
```

Ref2VA uses the `Ref2VA/` partition and its corresponding transformer, and changes `--task-type` to `ref2va`.

### Send a request and check the result

Once the service is ready, send the following 15-second T2VA request in another terminal. Keep `PORT` consistent with the startup; the example uses 50 steps, a fixed seed, and a 1344×768 resolution, and saves the response headers and the audio and video separately.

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

FL2VA and Ref2VA follow the corresponding examples in [Send a request](infer_en.md#4-sending-requests), passing in the reference image, video, or audio. When using offline-merged weights, remove the `--lora-*` parameters from the startup command and drop the `lora` field from the request.

Only when using the four-step distilled weights, change `num_inference_steps` to `4` and use the `flow_shift`, `audio_flow_shift`, and sampling schedule that match the weights. Ordinary SLA weights keep their own step count and schedule; the video duration and sampling step count are set independently.

After SLA actually runs, the log contains `Executed MindIE-SD SparseLinearAttention`; after native C7 actually runs, the log contains `Executed native C7 MXFP4 W4A4 npu_quant_matmul`. Combined inference should show both records. Check that the HTTP status in `response.headers` is `200`, and use FFmpeg to fully decode and inspect the audio and video output:

```bash
ffmpeg -v error -xerror -i output.mp4 -map 0:v:0 -map 0:a:0 -f null -
```

When verifying FP8 SLA, also confirm that the log contains `Executed MindIE-SD FP8 SparseLinearAttention sparse branch; linear correction is BF16`; the generic SLA log alone cannot prove that FP8 was used. When prefix protection is enabled, `SLA prefix KV protected` should also appear, recording `kv_blocks`, `protected_blocks`, `video_kept`, and `kept_blocks`, from which you can verify the actual block-selection ratio.

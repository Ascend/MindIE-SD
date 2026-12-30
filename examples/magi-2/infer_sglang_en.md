# MAGI-2 Ascend Inference Guide (SGLang Platform Deployment)

This document describes how to deploy [MAGI-2 Base](https://huggingface.co/sand-ai/MAGI-2) (482B) with SGLang on a single node with 8 Ascend 950 cards, generating MP4 files with synchronized audio from text, first-frame images, or multimodal reference materials. The example resolution is 1280x720 at 25 fps.

For a first deployment, use the **MXFP8 tiered offload** recommended by the [SGLang Cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#ascend-950) and generate a 250-frame (10-second) video with the text-to-video example. Other configurations can be selected based on the video duration and memory requirements.

| Inference configuration | DiT layers resident per card | Recommended frames | Use case |
| --- | ---: | ---: | --- |
| MXFP8 tiered offload | 32/40 | 250 | Generates a 10-second video; the other 8 layers are loaded from host memory on demand |
| MXFP8 + MXFP4 mixed precision | 40/40 | 250 | Generates a 10-second video and reduces weight movement during denoising |
| Full-resident MXFP8 | 40/40 | 102 | Generates a short video of about 4 seconds while keeping MXFP8 precision |

## 01 Prepare the Environment

### 1. Get the SGLang Image

Follow the [SGLang Ascend installation guide](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) to prepare HDK 26.2.0, Docker, and Ascend Docker Runtime on the host. Run the following commands in the same Bash terminal on the host until you enter the container.

```bash
export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B091
docker pull "$IMAGE"
```

The image supports x86_64 and AArch64, and bundles CANN 9.2.0, Python 3.12, PyTorch and `torch_npu` 2.13.0, `triton-ascend` 3.6.0.post3, and `sgl-kernel-npu` 2026.12.0.test6.

### 2. Download Model Weights

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) on the host, and confirm that the Base and [Turbo VAE](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) weights are accessible. Reserve about 1 TB of disk space for the models and the download cache, excluding the image and output files.

Run the following commands from the MindIE SD repository root. Change `MODEL_PATH` and `WORK_DIR` to writable absolute paths on your machine. If you already have the complete weights, point `MODEL_PATH` to the common parent directory of the five components and skip the `hf download` commands.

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
<summary>Check key files in the weights directory (optional)</summary>

If a file is reported as missing, rerun the corresponding download command.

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

### 3. Create the Container

Start the container from the MindIE SD repository root on the host. The example allocates devices 0 through 7 and mounts the weights and the [reference image directory](./assets) of the repository read-only to `/weights` and `/inputs`, respectively. Source code and logs are stored in `WORK_DIR` on the host.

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

### 4. Install MindIE SD

This example uses the quantized block-sparse attention and multi-head mixture-of-experts (MH-MoE) operators of MindIE SD. Follow the [NPU installation instructions](https://github.com/sgl-project/sglang/blob/38721553c1eedc4686e3a39ad336f48129e5ef17/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx#mindie-sd-for-diffusion) for the selected SGLang version to install MindIE SD 3.4.0 **inside the container**. Skip this step if the image already includes that version.

```bash
python3 -m pip install 'mindiesd==3.4.0'
```

To install from source, refer to the [MindIE SD installation guide](../../docs/en/installation.md#source-build).

### 5. Prepare the SGLang Ascend Adaptation

Inside the container, get the [SGLang MAGI-2 Ascend adaptation code](https://github.com/sgl-project/sglang/pull/62576). The example uses commit `38721553c1`, loads that version through `PYTHONPATH`, and sets `MODEL_PATH` to the weights directory inside the container.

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

Confirm that the printed SGLang path is under `/workspace/sglang-magi2/python`. After re-entering the container, set `PYTHONPATH` and `MODEL_PATH` again in the terminal that starts the service.

## 02 Deployment Guide

### 1. Start the Service

Set the common parameters in a Bash terminal inside the container, then choose one startup command. All three configurations use 8-way Ulysses sequence parallelism, MXFP8 online quantization, and block-sparse attention with a sparsity of 0.8. The service listens only on the loopback address of the host, and local reference materials are limited to the `/inputs` directory of the container.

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

For a 250-frame video, **MXFP8 tiered offload** is recommended. Each card keeps 32 DiT layers resident, and the other 8 layers are prefetched from host memory on demand. Stop the current service before switching to another configuration.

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
<summary>MXFP8 + MXFP4 mixed precision (250 frames)</summary>

Quantizes the routed experts of layers 10 through 25 (0-based numbering) to MXFP4, leaving room for all 40 DiT layers of weights to stay resident in device memory. Attention, shared experts, and modality projections keep MXFP8. The environment variable applies to this startup only.

```bash
SGLANG_MAGI2_EXPERT_MXFP4=gate_up_down:16 \
sglang serve "${common_args[@]}" \
  --component-residency transformer=resident text_encoder=component-offload \
    vae=component-offload turbo_vae=component-offload audio_vae=component-offload \
  2>&1 | tee magi2-mixed.log
```

</details>

<details>
<summary>Full-resident MXFP8 (102 frames)</summary>

All 40 DiT layers of weights stay resident in device memory at MXFP8 precision. With this configuration, set `num_frames` in the text-to-video example to `102`.

```bash
sglang serve "${common_args[@]}" \
  --dit-cpu-offload false --component-residency text_encoder=component-offload \
  2>&1 | tee magi2-mxfp8-resident.log
```

</details>

### 2. Text-to-Video Example (T2VA)

After the service is ready, open **another Bash terminal on the same host** with `curl`, `jq`, and `ffprobe` from FFmpeg available. The following example generates a 250-frame video with 16 denoising steps and Cache-DiT disabled. With the full-resident MXFP8 configuration, change `num_frames` to `102`. At 25 fps, the frame count must satisfy `4n + 2`, where the last frame is repeated once.

After you run the following code, the client submits the request, polls the job status every 5 seconds, and downloads the MP4 to the current directory when it completes. To test only the first-frame or multimodal reference input, copy and run just the `generate_magi2_video` function definition, and then run the example in step 3 or step 4 in the same terminal.

```bash
generate_magi2_video() (
  set -euo pipefail
  api=http://127.0.0.1:30000/v1/videos
  job=$(curl -fsS "$api" -H 'Content-Type: application/json' --data "${1:?*please provide the request body*}")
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

The first request may trigger compilation. If the wait times out, keep polling with the printed job address. After success, check the `ffprobe` output: the video stream should be 1280x720 with `avg_frame_rate` of `25/1`, and `nb_read_frames` should match the requested frame count. The audio stream should have `sample_rate` of `44100` and `channels` of `2`.

<details>
<summary>Check MindIE SD operators and weight residency</summary>

On the host, enter the working directory specified when the container was created (`/data/magi2-run` in the example) and run the following command. The log files of the mixed-precision and full-resident MXFP8 configurations are `magi2-mixed.log` and `magi2-mxfp8-resident.log`, respectively.

```bash
grep -E 'W4A4 routed experts in|using mhMoE|declined input|using EagleQBSA|packed MXFP8 Ulysses|DiT resident blocks' magi2-mxfp8-offload.log
```

- `using EagleQBSA mix, sparsity=0.8` indicates that the MindIE SD quantized block-sparse attention was executed.
- `W4A4 routed experts in 16/36 MoE blocks` indicates that 16 mixed-precision layers were selected. `using mhMoE w4a4` and `using mhMoE w8a8` indicate that the corresponding local expert operators were executed. When `declined input` appears, the corresponding computation falls back to grouped matrix multiplication.
- `DiT resident blocks` indicates the number of DiT layers resident on the device: `32/40` with tiered offload, and `40/40` with mixed precision and full-resident MXFP8.

For operator invocation and fallback conditions, see the [SGLang MAGI-2 Ascend implementation](https://github.com/sgl-project/sglang/blob/38721553c1eedc4686e3a39ad336f48129e5ef17/python/sglang/multimodal_gen/runtime/models/dits/magi2_npu.py).

</details>

### 3. First-Frame Image-to-Video Example (I2VA)

`input_reference` uses a path readable by the server. The example uses the [red fox image](./assets/fox-in-snow.png) from the repository as the first frame, and the model crops it centered on the target aspect ratio.

```bash
generate_magi2_video '{
  "prompt": "The fox takes a few steps through the snow. Wind shakes the pine branches and snow crunches under its paws.",
  "input_reference": "/inputs/fox-in-snow.png",
  "size": "1280x720", "fps": 25, "num_frames": 102,
  "num_inference_steps": 16, "seed": 42, "guidance_scale": 1,
  "quality": "high", "enable_cache_dit": false
}'
```

### 4. Reference Audio/Video Generation Example (Ref2VA)

Materials in `reference_groups` correspond in order to `ref_1`, `ref_2`, and so on in the prompt. Here the same image specifies the appearance of the red fox, and the first-frame composition is generated by the model. You can also reference videos or audio mounted under `/inputs` through `video_path` or `audio_path` in subsequent groups.

```bash
generate_magi2_video '{
  "prompt": "The fox from ref_1 crosses a frozen lake at sunrise. The shot starts wide, with the sound of wind over the ice.",
  "reference_groups": [{"image_path": "/inputs/fox-in-snow.png"}],
  "size": "1280x720", "fps": 25, "num_frames": 102,
  "num_inference_steps": 16, "seed": 42, "guidance_scale": 1,
  "quality": "high", "enable_cache_dit": false
}'
```

### 5. Cache-DiT Acceleration Configuration (Optional)

Adaptive Cache-DiT decides whether to reuse computation results based on residual changes. The following command enables the cache on top of the `t2va_payload` from step 2, changes the number of denoising steps to 100, and keeps the prompt and frame count of the original request. Per the [Ascend request configuration of the Cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#ascend-request), tiered offload and mixed precision use 250 frames, and full-resident MXFP8 uses 102 frames.

```bash
cached_payload=$(jq '.num_inference_steps = 100 | .enable_cache_dit = true |
  .cache_dit_params = {
    "enable_adaptive_rdt": true, "residual_diff_threshold": 0.4,
    "Fn_compute_blocks": 2, "Bn_compute_blocks": 1, "max_warmup_steps": 4,
    "max_continuous_cached_steps": 2, "enable_taylorseer": true, "taylorseer_order": 2
  }' <<< "${t2va_payload:?*set the T2VA request body first*}") &&
  generate_magi2_video "$cached_payload"
```

Change `100` above to `16` to compare the effect of enabling and disabling the cache at the same step count. Do not use the `magi2_*` cache presets, which apply to 16 steps only, for 100-step requests.

To test MXFP8 Ulysses communication separately, add `"ulysses_comm_quantization": "fp8"` at the top level of a request with `quality` set to `high`. When it takes effect, the log contains `packed MXFP8 Ulysses executed`.

### 6. Performance Reference

The following data is quoted from the [Ascend 950 tests in the SGLang Cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#text-to-video-with-audio) and is for estimating resource requirements only. The official tests use a single node with 8 cards, 1280x720, 25 fps, 250 frames, seed 42, attention sparsity 0.8, and adaptive Cache-DiT. Each entry is the server-side pipeline time of a single request after warm-up and the peak reserved memory per card, excluding client polling and download time.

| Denoising steps | Configuration | Pipeline time (seconds) | Peak reserved memory (GiB/card) |
| ---: | --- | ---: | ---: |
| 16 | MXFP8 tiered offload | 114.65 | 87.95 |
| 16 | MXFP8 + MXFP4 mixed precision | 106.63 | 88.33 |
| 100 | MXFP8 tiered offload | 521.67 | 88.33 |
| 100 | MXFP8 + MXFP4 mixed precision | 395.21 | 88.51 |

Both configurations change the expert precision and the number of resident layers at the same time. When reproducing the results, use the prompt and cache parameters from the official requests. The first run of the example has the cache disabled by default, so the time differs.

Quantization, sparse attention, and caching may affect the generation results. When comparing configurations, fix the prompt, input materials, random seed, and step count, and check the image, motion, and audio quality separately.

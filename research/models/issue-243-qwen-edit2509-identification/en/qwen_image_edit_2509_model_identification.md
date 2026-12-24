# Qwen-Image-Edit-2509 model identification

This document accompanies [Issue #243](https://gitcode.com/Ascend/MindIE-SD/issues/243).

## Source and versions

- Model: `Qwen/Qwen-Image-Edit-2509`
- Pinned revision: `d3968ef930e841f4c73640fb8afa3b306a78167e`
- Inference pipeline: `QwenImageEditPlusPipeline`
- Diffusers reference: `v0.36.0`

This identification downloaded configuration, tokenizer, and processor files only. Full weights were not downloaded. Configuration source: [pinned model revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e). Inference source: [pinned Diffusers commit](https://github.com/huggingface/diffusers/tree/9380e58821092ad05e618fa8a259030136ba43c0/src/diffusers/pipelines/qwenimage).

## Inference path

1. `Qwen2VLProcessor` processes the prompt and one or more reference images.
2. `Qwen2_5_VLForConditionalGeneration` produces the last hidden state. Image placeholders are inserted into the text template.
3. `AutoencoderKLQwenImage` encodes reference images into 16-channel latents. The pipeline normalizes and packs each latent with 2×2 patches.
4. `QwenImageTransformer2DModel` receives text conditioning and the concatenated image latents. It uses double-stream joint attention.
5. `FlowMatchEulerDiscreteScheduler` updates the denoising latents.
6. The pipeline keeps the output tokens for the generated image, unpacks them, and calls the VAE decoder.

For a 1024×1024 input image, the VAE latent spatial size follows the configured downsampling path. The transformer input has 64 channels: 16 latent channels multiplied by four positions from the 2×2 packing. The configured `out_channels=16` describes the unpacked channels. `proj_out` produces `2 × 2 × 16 = 64` values per token, giving `[B, S, 64]`. A 1024×1024 output corresponds to VAE latents `[B, 16, 1, 128, 128]` and 4096 packed tokens. Reference tokens follow the generated-image tokens.

## Modules, tensors, and operators

| Module | Configuration or tensor | Key operations |
| --- | --- | --- |
| Processor | 3136 minimum pixels, 12845056 maximum pixels, patch size 14, merge size 2 | image preprocessing and visual-token alignment |
| Text encoder | hidden size 3584, 28 layers, 28 heads, 4 KV heads | masked hidden state, padding, and conditioning |
| Transformer | 60 layers, 24 heads, head dim 128, joint condition 3584 | QKV, QK RMSNorm, RoPE, joint attention, and AdaLN modulation |
| VAE | 16 latent channels, `base_dim=96`, 2 residual blocks | latent normalization, encoding, and decoding |
| Scheduler | 1000 training timesteps, dynamic shift, maximum image sequence 8192 | flow-matching timesteps and latent updates |

The transformer inner width is `24 × 128 = 3072`. Double-stream attention computes QKV for text and image separately, concatenates them as `[text, image]`, runs joint attention, and splits the two streams again.

## MindIE-SD integration and optimization points

These are integration candidates identified from source. The component script establishes an unmodified Diffusers numerical reference; it does not enable these MindIE-SD features. After enabling each feature, compare outputs again, check pattern-match counts, and collect actual NPU kernels.

1. **Joint-attention backend.** Diffusers `QwenDoubleStreamAttnProcessor2_0` calls `dispatch_attention_fn`. MindIE-SD already provides `mindiesd.layers.flash_attn` and the `FLASH_ATTN` backend. Check the joint sequence mask, head layout, text/image split, and NPU kernel selection.
2. **Qwen RoPE fusion.** See `mindiesd/compilation/patterns/qwen_rope_pattern.py`. The original path uses complex RoPE. MindIE-SD rewrites it into real-domain arithmetic and calls `npu_rotary_mul`. Check pair-interleaved ordering, half-to-full dimension expansion for `cos/sin`, and input dtype.
3. **Residual-gate fusion.** Transformer blocks use `x + gate * branch`. See `mindiesd/compilation/patterns/qwen_residual_gate_pattern.py`. Check `[B, 1, D]` gate broadcasting and pattern matching so the matcher does not consume the RoPE multiply-add chain.
4. **Compute precision and quantization.** `examples/dummy_run/qwen_image_infer.py` already provides BF16 and W8A8 paths. 2509 can investigate reusing this path and check dtype boundaries in the text encoder, transformer, and VAE. BF16 and W8A8 change numerical behavior and need separate image-quality validation.
5. **Caching and parallelism.** When `true_cfg_scale > 1` and negative conditioning is provided, the pipeline runs conditional and unconditional transformer calls. Later validation can check the reuse boundary at `cache_context("cond")`, `cache_context("uncond")`, and CFG/Ulysses paths.

## Minimal component validation

The repository provides a reduced, random-weight component script at `research/models/issue-243-qwen-edit2509-identification/qwen_image_edit_2509_transformer_smoke.py`. It requires Diffusers 0.36.0. It keeps the real Diffusers transformer structure, reduces the model to 2 layers, 4 heads, head dim 32, joint attention dim 32, and RoPE axes dims `(8, 12, 12)`, and covers `img_shapes` for one and two reference images.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python research/models/issue-243-qwen-edit2509-identification/qwen_image_edit_2509_transformer_smoke.py
```

The script checks that:

- CPU and NPU output shapes match.
- Outputs are finite for one and two reference images.
- CPU/NPU maximum absolute error is below `0.002`.
- Repeating the same NPU input produces error `0`.

The CPU reference replaces the NPU-only RMSNorm call observed in Diffusers with equivalent `torch.nn.functional.rms_norm`. This is only a CPU reference and does not change the NPU path.

## Verified result

The reduced component test passed on openEuler aarch64 with 910B3, CANN 9.1.0, Python 3.11.6, torch/torch_npu 2.9.0, and Diffusers 0.36.0:

| Reference images | Transformer input | CPU/NPU maximum absolute error | Repeated NPU error |
| ---: | --- | ---: | ---: |
| 1 | `[1, 32, 64]` | `9.54e-7` | `0` |
| 2 | `[1, 44, 64]` | `7.15e-7` | `0` |

These results show that the reduced transformer component runs with the identified structure and data flow. They do not cover full weights, the text encoder, VAE decoding, a long scheduler loop, image quality, or full-model performance.

The script uses random reference-image latents and synthetic text conditioning. It does not invoke the visual processor. The text mask is fully visible; variable padding masks, different image layouts within a batch, and full true CFG still require validation.

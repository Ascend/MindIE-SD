# HunyuanVideo Model Identification

Related task: [Issue #246](https://gitcode.com/Ascend/MindIE-SD/issues/246).

## Conclusion and Version Scope

Original HunyuanVideo uses text encoders, dual-stream and single-stream transformers, and a video VAE.
Dual-stream blocks maintain separate video and text features, then compute joint attention.
Single-stream blocks share attention and feed-forward projections.

This report covers the original `HunyuanVideoTransformer3DModel` in Diffusers 0.35.1.
The model configuration comes from `hunyuanvideo-community/HunyuanVideo`,
revision `e8c2aaa66fe3742a32c11a6766aecbf07c56e773`.
The Issue has not resolved whether the task covers the original model or 1.5.
Their layer counts, interfaces, and fusion conclusions are kept separate.

## From Text to Video

For 129 frames, height 720, and width 1280,
the following shapes are derived from configuration and compression rules.
This full resolution was not executed.

| Stage | Shape | Purpose |
| --- | --- | --- |
| Llama text features | `[B,T_text,4096]` | Token conditioning; default maximum text length 256 |
| CLIP pooled features | `[B,768]` | Global text conditioning |
| Video latent input | `[B,16,33,90,160]` | Compressed noisy video |
| `Conv3d` patch embedding | `[B,118800,3072]` | Patch size `(1,2,2)` |
| 20 dual-stream blocks | Video `[B,S_v,3072]`, text `[B,T_text,3072]` | Separate modulation/FFN and joint attention |
| 40 single-stream blocks | Joint length `S_v+T_text` | Shared attention and FFN projections |
| Output reshape | `[B,16,33,90,160]` | Prediction used by the scheduler |
| Video VAE decode | `[B,3,129,720,1280]` | Pixels |

`B` is batch size, `T_text` is text token count, and `S_v` is video token count.
A token represents a flattened sequence position.
The VAE compresses time by 4 and space by 8.
Thus `T_lat=(F-1)//4+1` and `S_v=T_lat*(H/16)*(W/16)`.
Here `S_v=33*45*80=118800`.

The transformer uses 24 heads of size 128.
Dual-stream blocks concatenate video and text Q/K/V along the sequence axis.
Joint attention length is `S_v+T_text`.
Text padding masks must be preserved.
The output stage restores only video tokens.

## Core Modules and Dependencies

| Module | Identification | Check |
| --- | --- | --- |
| Text encoding | LlamaModel with hidden size 4096; CLIPTextModel with hidden size 768 | Prompt template, crop position, padding mask |
| Token refiner | 2 layers; projects text to model width | Timestep conditioning and text mask |
| Condition embedding | Timestep, pooled text, guidance embedding | Guidance embedding differs from the CFG branch controlled by `true_cfg_scale` |
| Dual-stream block | Two AdaLayerNorm paths, joint attention, two FFNs | Separate gates, modulation, and residuals |
| Single-stream block | Concatenated streams; attention/MLP outputs concatenated before projection | Concatenation axes and split boundaries |
| Q/K RMSNorm | Per-head normalization over 128 after head splitting | Distinguish it from Wan's full-hidden-size normalization |
| Three-axis RoPE | Temporal, height, width partitions `(16,56,56)` | Video rotation; text features bypass that rotation |
| VAE | 16 latent channels; causal 3D convolution, normalization, up/downsampling | Temporal boundaries, tiling, decoded output order |

RMSNorm normalizes by the root mean square.
RoPE is rotary positional encoding.
The small model test covers only transformer forwards.
Text encoding, scheduler iterations, and VAE decode were not executed.

The runtime uses Python 3.11.6, torch/torch_npu 2.9.0,
diffusers 0.35.1, transformers 4.56.2, and accelerate 1.10.1.
The original configuration directory and the official HunyuanVideo-1.5 `hyvideo` entry are separate.
The repository's 1.5 support-matrix entry is not evidence of a 1.5 run in this report.

## Exploratory Capture and Candidates

The capture uses a small initialized random-weight model.
It has 2 dual-stream blocks, 2 single-stream blocks, 1 refiner block, `D=128`, and FP32 weights.
The input is `[1,16,3,8,8]`, with 48 video tokens and 16 text tokens.
Five warmups occur outside the capture; an explicit schedule captures one forward.
Settings are `Level1` and `PipeUtilization`.

| Operator type | Calls | Share of summed kernel duration |
| --- | ---: | ---: |
| Transpose | 30 | 16.66% |
| Mul | 55 | 12.04% |
| MatMulV2 | 60 | 10.11% |
| RmsNorm | 12 | 7.71% |
| LayerNormV3 | 13 | 6.34% |
| ConcatD | 26 | 6.26% |
| FlashAttentionScore | 5 | 5.84% |

There are 429 kernel rows; summed `Duration(us)` across streams is 2000.96 microseconds.
Six artifact checks passed, including execution order, utilization, columns, row count, and freshness.
These shares describe the small model only, without a full-model latency or speedup claim.

| Candidate | Reusable capability | Next step |
| --- | --- | --- |
| Q/K RMSNorm | torch_npu RMSNorm and MindIE-SD normalization interfaces | Eager capture already contains native RmsNorm; identify any remaining decompositions |
| Three-axis RoPE | MindIE-SD RoPE interfaces | Check interleaved rotation, partitions, layout, dtype |
| AdaLayerNorm and gated residual | MindIE-SD `layernorm_scale_shift` and compilation | Check video/text modulation and broadcast shapes separately |
| Transpose / Concat / Slice | Existing graph compilation | Preserve dual/single-stream semantics before reducing layout movement |
| Long joint attention | MindIE-SD attention and parallelism | Validate memory, correctness, performance at real lengths and masks |
| Video VAE | Convolution and normalization capabilities | Capture the pretrained VAE before selecting optimization scope |

[PR !617](https://gitcode.com/Ascend/MindIE-SD/merge_requests/617)
discussed HunyuanVideo-1.5 RoPE and Q/K RMSNorm.
It is closed and unmerged.
Its analysis is a reference; available code must be checked on the current target branch.
This run did not test `MindieSDBackend` fusion matching or benefits.

## Reproducible Validation

Environment: Linux aarch64/openEuler, Ascend910B3 64 GB, CANN 9.1.0.
MindIE-SD baseline: `44fbd543133ea8ced34b63c7579e78776c236108`.
Date: 2026-10-04.

| Latent frames | Output | CPU/NPU maximum absolute error | Repeated NPU maximum absolute error |
| ---: | --- | ---: | ---: |
| 2 | `[1,16,2,8,8]` | 0.0003108978 | 0 |
| 3 | `[1,16,3,8,8]` | 0.0002762824 | 0 |

The threshold is `rtol=0.002, atol=0.002`.
The input masks four text positions.
Latent frame counts 2 and 3 correspond to 5 and 9 pixel frames under the standard compression rule.
No pixel-video decode was executed.

In this runtime, Diffusers RMSNorm calls an NPU operator even for CPU inputs.
The example uses PyTorch `rms_norm` only for the CPU baseline.
NPU forwards retain native NPU RMSNorm.

The initial NPU forward rejected broadcast attention masks of shape `[B,1,1,K]`.
The example expands the query axis to `[B,1,Q,K]`, preserving padding semantics.
This expansion is only for small inputs.
Full long sequences need dedicated mask handling to avoid quadratic memory.
Both failed logs were retained; both corrected comparisons passed.

Source the target CANN `set_env.sh`, then execute this code in an independent directory.

```python
import copy
import json
from unittest.mock import patch

import torch
import torch_npu
from diffusers import HunyuanVideoTransformer3DModel

base_sdpa = torch.nn.functional.scaled_dot_product_attention


def sdpa_with_expanded_mask(query, key, value, attn_mask=None, **kwargs):
    if attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[-2] == 1:
        attn_mask = attn_mask.expand(-1, -1, query.shape[-2], -1).contiguous()
    return base_sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

torch.set_num_threads(4)
torch.manual_seed(246)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
config = dict(in_channels=16, out_channels=16, num_attention_heads=4,
              attention_head_dim=32, num_layers=2, num_single_layers=2,
              num_refiner_layers=1, mlp_ratio=4, patch_size=2,
              patch_size_t=1, qk_norm="rms_norm", guidance_embeds=True,
              text_embed_dim=64, pooled_projection_dim=32,
              rope_axes_dim=(8, 12, 12))
cpu = HunyuanVideoTransformer3DModel(**config).eval()
npu = copy.deepcopy(cpu).to("npu:0")
torch.manual_seed(246)
text = torch.randn(1, 16, 64)
pooled = torch.randn(1, 32)
mask = torch.ones(1, 16, dtype=torch.bool)
mask[:, -4:] = False
inputs = dict(timestep=torch.tensor([500.0]), encoder_hidden_states=text,
              encoder_attention_mask=mask, pooled_projections=pooled,
              guidance=torch.tensor([6000.0]), return_dict=False)
with torch.inference_mode():
    for latent_frames in (2, 3):
        hidden = torch.randn(1, 16, latent_frames, 8, 8)
        with patch("torch_npu.npu_rms_norm",
                   lambda x, weight, epsilon: (torch.nn.functional.rms_norm(
                       x, (x.shape[-1],), weight, epsilon), None)):
            golden = cpu(hidden_states=hidden, **inputs)[0]
        npu_inputs = {key: value.to("npu:0") if isinstance(value, torch.Tensor)
                      else value for key, value in inputs.items()}
        with patch("torch.nn.functional.scaled_dot_product_attention", sdpa_with_expanded_mask):
            actual = npu(hidden_states=hidden.to("npu:0"), **npu_inputs)[0]
            repeated = npu(hidden_states=hidden.to("npu:0"), **npu_inputs)[0]
        torch.npu.synchronize()
        actual, repeated = actual.cpu(), repeated.cpu()
        assert actual.shape == golden.shape == hidden.shape
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        print(json.dumps({"latent_frames": latent_frames,
                          "shape": list(actual.shape),
                          "max_abs_error": (actual - golden).abs().max().item(),
                          "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                          "passed": True}))
```

## Limitations and Follow-Up

- The community still needs to confirm original-model versus 1.5 task scope.
- The test uses random weights and synthetic text/pooled features.
- No full pretrained model, real prompt, or VAE decode acceptance result is provided.
- The small-input mask expansion is not a full-model performance solution.
- Full performance, generated-video quality, and fusion matching require separate validation.

## Sources

- [Original configuration snapshot](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773)
- [Official HunyuanVideo code](https://github.com/Tencent-Hunyuan/HunyuanVideo)
- [Official HunyuanVideo-1.5 code](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- Diffusers 0.35.1: `transformer_hunyuan_video.py`, `pipeline_hunyuan_video.py`, `autoencoder_kl_hunyuan_video.py`
- [MindIE-SD interfaces](../../../../docs/en/features/core_layers.md) and [support matrix](../../../../docs/en/features/supported_matrix.md)

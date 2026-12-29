# Wan2.2 Model Identification

Related task: [Issue #245](https://gitcode.com/Ascend/MindIE-SD/issues/245).

## Conclusion and Scope

Wan2.2 performs text encoding, video latent denoising, and VAE decoding.
A latent tensor is the compressed video representation used by the VAE.
This report distinguishes the single TI2V-5B transformer from the A14B expert routing.

A scaled random-weight pipeline passed CPU/NPU comparisons.
Two pretrained TI2V-5B blocks completed NPU forwards and an exploratory capture.
Full prompt-to-video generation, image conditioning, quality, and fusion benefits remain unverified.

## From Input to Video

For TI2V-5B at 81 frames, height 704, and width 1280,
the following shapes are derived from configuration and source.

| Stage | Shape | Purpose |
| --- | --- | --- |
| Text encoding | `[B,512,4096]` | Text conditioning |
| Video latent input | `[B,48,21,44,80]` | Noisy video representation |
| `Conv3d` patch embedding | `[B,18480,3072]` | Patch `(1,2,2)` and flatten |
| 30 transformer blocks | `[B,18480,3072]` | Video self-attention, text cross-attention, feed-forward |
| Output projection and reshape | `[B,48,21,44,80]` | Prediction consumed by the scheduler |
| VAE decoding | `[B,3,81,704,1280]` | Video pixels |

`B` is batch size, `S` is the number of video tokens, and `D` is hidden size.
A token represents one flattened video position.
The TI2V-5B VAE compresses time by 4 and space by 16.
Thus `T_lat=(F-1)//4+1` and `S=T_lat*(H_lat/2)*(W_lat/2)`.
Here `S=21*22*40=18480`.
The scheduler updates the latent from each prediction and repeats denoising.

TI2V-5B uses 24 attention heads of size 128 and an FFN width of 14336.
Its output projection weight is `[192,3072]`.
192 is `48*1*2*2`; unpatchifying restores 48 latent channels.

## Variants and Execution Boundaries

| Object | Verified behavior |
| --- | --- |
| TI2V-5B | One dense transformer: 48 latent channels, 30 blocks, `D=3072`. |
| T2V/I2V-A14B | High-noise and low-noise experts switch by timestep. |
| Repository dummy entry | `examples/dummy_run/wan_infer.py` defaults to `Wan-AI/Wan2.2-T2V-A14B-Diffusers`. |
| Checkpoint used here | Original Wan-format `Wan-AI/Wan2.2-TI2V-5B`, with FP32 weights. It is not the default example's Diffusers component directory. |
| Scaled model | Two independent experts with 2 blocks each, `D=128`, 16 latent channels, and VAE spatial compression 8. |

The scaled model checks the framework pipeline.
The cropped pretrained model checks TI2V-5B shapes.
The configurations and evidence are recorded separately.

## Attention, Time, and VAE

The pretrained probe input is `[1,48,3,8,8]`, giving `S=48`.

| Position | Shape | Evidence |
| --- | --- | --- |
| Block video / text | `[1,48,3072]` / `[1,512,3072]` | NPU forward hooks |
| Self-attention Q/K/V | `[B,S,24,128]` | Source; execution may use `[B,24,S,128]` |
| Cross-attention Q / K/V | `[B,S,24,128]` / `[B,512,24,128]` | Source |
| RoPE cos/sin | `[1,48,1,128]` | NPU forward hooks |
| Scalar timestep modulation / gate | `[1,6,3072]` / `[1,1,3072]` | NPU forward hooks |
| Tokenwise timestep modulation / gate | `[1,48,6,3072]` / `[1,48,3072]` | NPU forward hooks |

RMSNorm normalizes by the root mean square.
Wan normalizes Q/K over the full `D` before splitting attention heads.
RoPE is rotary positional encoding.
Video self-attention uses separate temporal, height, and width RoPE partitions.
Text cross-attention does not use that RoPE path.

The VAE uses causal convolution and temporal feature caches.
The first chunk and later chunks take different cache paths.
Convolution fusion and data movement changes must preserve these semantics.
Diffusers 0.35.1 adjusts invalid frame counts to `(F//4)*4+1`.
For example, 8 becomes 9.
Only valid 5-frame and 9-frame cases were tested here.

## Exploratory Capture and Integration Candidates

These numbers are exploratory.
The capture contains two TI2V-5B blocks at `S=48`, BF16, in eager mode.
Five warmups occur outside the window; one forward is captured.
Settings are `Level1`, `PipeUtilization`, and an explicit single-step schedule.

| Operator type | Calls | Share of summed kernel duration |
| --- | ---: | ---: |
| MatMulV2 | 26 | 35.32% |
| Transpose | 19 | 9.86% |
| Cast | 82 | 8.78% |
| Mul | 44 | 8.65% |
| StridedSlice | 32 | 7.40% |
| ViewCopy | 8 | 7.21% |
| FlashAttentionScore | 4 | 3.17% |

There are 338 kernel rows.
The denominator is the sum of `Duration(us)` across streams: 3841.08 microseconds.
The union of kernel intervals is 3841.0 microseconds; the device window is 12509.0 microseconds.
These values are not full-model latency or a speedup.
Long-sequence attention needs a new capture at actual video dimensions.

| Position | Existing MindIE-SD capability | Next validation |
| --- | --- | --- |
| Q/K RMSNorm | `enable_wan_rmsnorm` | Full-`D` normalization and compiled graph matching |
| Video RoPE | `enable_wan_rope` | Three-axis partition and interleaved rotation |
| Post-LayerNorm affine modulation | `enable_wan_adalayernorm` | Tokenwise shapes and dtype |
| Gated residual `x+y*gate` | `enable_wan_residual_gate` | Predicate accepts `[B,1,D]` and rejects observed `[B,S,D]`; evaluate shape generalization |
| Cast / Transpose / ViewCopy | Present in the capture | Verify layout and FP32 boundaries before removing redundancy |
| VAE convolution, normalization, upsampling | Scaled VAE decode executed | Capture the full VAE and preserve causal caches |
| Long-sequence attention | Attention, quantization, sparse capabilities | Check hardware/layout and generated-video quality |

The four Wan fusion flags already default to enabled.
They are existing capabilities.
This run did not execute `MindieSDBackend` or verify full graph replacement.
The gate result is an isolated shape-predicate check using FP32 metadata tensors.

## Run Record and Reproduction

Environment: Linux aarch64/openEuler, Ascend910B3 64 GB, CANN 9.1.0,
Python 3.11.6, torch/torch_npu 2.9.0, diffusers 0.35.1,
transformers 4.56.2, accelerate 1.10.1.
MindIE-SD baseline: `44fbd543133ea8ced34b63c7579e78776c236108`.
Date: 2026-10-04.

| Check | Result |
| --- | --- |
| Scaled model, 5 frames | `[1,5,3,64,64]`; CPU/NPU maximum absolute error `1.5497208e-6` |
| Scaled model, 9 frames | `[1,9,3,64,64]`; CPU/NPU maximum absolute error `1.6689301e-6` |
| Expert routing | High-noise expert called once; low-noise expert called twice per case |
| Repeated NPU forward | Zero maximum absolute error in both video cases |
| Two TI2V-5B pretrained blocks | Strict load of 69 tensors, 417400000 parameters; finite outputs for both timestep paths |
| Repeated tokenwise forward | Zero maximum absolute error |
| Capture artifacts | Six checks passed, including execution order, utilization, columns, row count, and freshness |

The pretrained probe uses Diffusers' `convert_wan_transformer_to_diffusers`.
It retains blocks 0 and 1 plus input, conditioning, and output weights.
Scalar and tokenwise timestep outputs differ by at most `0.0234375`.
This difference is recorded without an equivalence acceptance claim.

In the runtime listed above, source the target CANN `set_env.sh`.
Place the following code in an independent task directory as `smoke.py`, then run `python smoke.py`.
It uses initialized random weights, synthetic text embeddings, and explicit latents.
It downloads no pretrained weights.

```python
import copy
import json

import torch
import torch_npu
from diffusers import (
    AutoencoderKLWan, FlowMatchEulerDiscreteScheduler,
    WanPipeline, WanTransformer3DModel,
)

torch.set_num_threads(4)
torch.manual_seed(245)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
config = dict(num_attention_heads=4, attention_head_dim=32,
              in_channels=16, out_channels=16, text_dim=64,
              freq_dim=64, ffn_dim=512, num_layers=2,
              rope_max_seq_len=64)
high = WanTransformer3DModel(**config).eval()
low = WanTransformer3DModel(**config).eval()
vae = AutoencoderKLWan(base_dim=16, z_dim=16, num_res_blocks=1).eval()
scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
cpu = WanPipeline(tokenizer=None, text_encoder=None, transformer=high,
                  transformer_2=low, vae=vae, scheduler=scheduler,
                  boundary_ratio=0.875)
cpu.set_progress_bar_config(disable=True)
npu = copy.deepcopy(cpu).to("npu:0")
torch.manual_seed(245)
prompt = torch.randn(1, 16, 64)
def count_calls(counter, key):
    def hook(*_args):
        counter[key] += 1
    return hook


with torch.inference_mode():
    for frames in (5, 9):
        latents = torch.randn(1, 16, (frames - 1) // 4 + 1, 8, 8)
        outputs = []
        for pipe, device in ((cpu, "cpu"), (npu, "npu:0"), (npu, "npu:0")):
            expert_calls = {"high": 0, "low": 0}
            handles = [
                pipe.transformer.register_forward_hook(count_calls(expert_calls, "high")),
                pipe.transformer_2.register_forward_hook(count_calls(expert_calls, "low")),
            ]
            try:
                output = pipe(prompt_embeds=prompt.to(device),
                              latents=latents.to(device).clone(),
                              height=64, width=64, num_frames=frames,
                              num_inference_steps=3, guidance_scale=1.0,
                              output_type="pt").frames
            finally:
                for handle in handles:
                    handle.remove()
            if device != "cpu":
                torch.npu.synchronize()
            assert expert_calls == {"high": 1, "low": 2}, expert_calls
            assert tuple(output.shape) == (1, frames, 3, 64, 64)
            assert torch.isfinite(output).all()
            outputs.append(output.cpu())
        golden, actual, repeated = outputs
        torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        print(json.dumps({"frames": frames, "shape": list(actual.shape),
                          "expert_calls": expert_calls,
                          "max_abs_error": (actual - golden).abs().max().item(),
                          "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                          "passed": True}))
```

## Limitations and Follow-Up

- The original TI2V-5B checkpoint has not been assembled into a complete Diffusers pipeline.
- The tokenizer download was incomplete, so synthetic text embeddings were used.
- The pretrained test omits blocks 2 through 29, the text encoder, and the pretrained VAE.
- Image conditioning, first-frame encoding, and timestep masks remain untested.
- The single small-input capture on a shared device is exploratory.
- Full performance, fusion benefits, and VBench quality remain unverified.
- The first run hit `AF_UNIX path too long`; a short `TMPDIR` resolved it.
- The first default-schedule capture reported a stop-state warning; the explicit-schedule capture passed all six artifact checks.

## Sources

- [Official Wan2.2 model](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
- Diffusers 0.35.1: `transformer_wan.py`, `autoencoder_kl_wan.py`, `pipeline_wan.py`, `single_file_utils.py`
- Repository: `examples/dummy_run/model/wan_model.py`, `mindiesd/compilation/patterns/wan_*_pattern.py`
- [Core interfaces](../../../../docs/en/features/core_layers.md) and [profiling workflow](../../../../docs/en/developer_guide/benchmark_and_profiling.md)

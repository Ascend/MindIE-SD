# HunyuanImage-3.0 Model Identification

Related task: [Issue #247](https://gitcode.com/Ascend/MindIE-SD/issues/247).
Reference task: [Issue #130](https://gitcode.com/Ascend/MindIE-SD/issues/130).

## Conclusion and Scope

HunyuanImage-3.0 processes text tokens and image tokens in one backbone.
Text generation follows an autoregressive path.
Image generation denoises a latent tensor over multiple steps, then decodes it with a VAE.

This report checks official configuration, inference entries, attention, MoE, and repository integration points.
A scaled official decoder layer completed CPU/NPU comparison and exploratory capture.
Full pretrained image generation and fusion benefits remain unverified.

The official source snapshot is `tencent/HunyuanImage-3.0`,
revision `36f21fe74b65614451cc50ffd8a35a5f662dac70`.
The publisher specifies 80B total parameters and about 13B active parameters per token.
These are published specifications; this run did not measure the full model.

## From Input to Image

For 1024×1024 text-to-image generation,
the following shapes are derived from configuration and source.

| Stage | Shape or content | Purpose |
| --- | --- | --- |
| Tokenizer | Text, size, timestep, image placeholder tokens | Joint sequence and segment indices |
| Image latent input | `[B,32,64,64]` | Spatial compression 16 |
| Timestep and patch embedding | Image segment `[B,4096,4096]` | Patch 1×1, projected to backbone width |
| Joint backbone | `[B,L,4096]` | Text, metadata, image segments |
| Image output head | `[B,32,64,64]` | Scheduler prediction |
| Scheduler | Same latent shape | Iterative updates |
| VAE decode input | `[B,32,1,64,64]` | Singleton temporal axis added |
| Pixels | `[B,3,1,1024,1024]` | Postprocessing removes temporal axis |

`B` is batch size.
`L` includes text, metadata, and image tokens.
A token represents one sequence position.
The VAE has 32 latent channels.
The image token count is `(H/16)*(W/16)`, giving 4096 here.

`generate_image` can first generate think/recaption text.
With `image_size="auto"`, it also generates an aspect-ratio token.
It then switches to `mode="gen_image"`.
A fixed size supplies the size condition directly.

The first denoising step fills timestep and image placeholders in the full sequence.
Later steps construct timestep/image features and update positions and KV cache.
KV cache stores previously computed Key/Value tensors.
Optimization must preserve first-step, later-step, and conditional-image cache semantics.

## Modules and Key Shapes

| Module | Official configuration or source behavior |
| --- | --- |
| Backbone | 32 layers, hidden size 4096 |
| Attention | 32 query heads, 8 KV heads, head size 128; grouped-query attention |
| Q/K/V | Q `[B,32,L,128]`; K/V `[B,8,L,128]` |
| QKV projection | Combined width `(32+2*8)*128=6144` |
| Q/K RMSNorm | Per-head size 128 after RoPE; backbone also has hidden-size RMSNorm |
| RoPE | Mixed text and 2D image positions, using `rotate_half` |
| MoE | 64 routed experts per layer, top-8 per token, plus one shared expert |
| Router logits | Flatten `[B,L,4096]` to produce `[B*L,64]` |
| Expert FFN | Width 3072, SwiGLU, combined projection width 6144 |
| VAE | Causal 3D convolution; image inference uses temporal length 1 |
| Conditional image | VAE and SigLIP2 ViT paths; generation retains image-condition indices |

RMSNorm normalizes by the root mean square.
RoPE is rotary positional encoding.
MoE selects a few experts from router scores to compute the feed-forward result.
The shared expert runs for all tokens and remains separate from routed top-k experts.

The original eager MoE creates dispatch/combine masks of shape `[N,E,C]`.
`N=B*L`, `E` is expert count, and `C` is expert capacity.
It obtains capacity with `bincount` and `max(...).item()`.
It then runs projections in a loop over experts and combines outputs.
This structure can introduce data movement, host synchronization, and multiple launches.

## Reusing Previous Work

| Material | State | Reusable content and boundary |
| --- | --- | --- |
| [Issue #130](https://gitcode.com/Ascend/MindIE-SD/issues/130) | DONE / closed | Maintainer closed it through !618 analysis conclusions; it is not current end-to-end acceptance evidence |
| [PR !618](https://gitcode.com/Ascend/MindIE-SD/merge_requests/618) | Closed, unmerged | `rotated_half` RoPE, fusion registration order, pretrained layer-0 probe method |
| [PR !278](https://gitcode.com/Ascend/MindIE-SD/merge_requests/278) | Merged | HunyuanImage-3.0 dummy entry and builder |
| [PR !317](https://gitcode.com/Ascend/MindIE-SD/merge_requests/317) | Merged | Dummy configuration download and execution fixes |
| Current target branch | Report baseline | Existing `fused_moe`, normalization, RoPE, compilation interfaces; no dedicated `hunyuan_rope_pattern.py` described by !618 |

Historical PR numbers and tests belong to their authors' evidence.
This report does not treat those numbers as validation of the current source.
`--skip-vae` selects latent output; VAE memory during construction still needs checking.
Truncating layer count alone retains vocabulary, expert width, and some components.

## Exploratory Capture and Next Steps

The run uses one official `HunyuanImage3DecoderLayer`.
It scales to `D=128`, 4 query heads, 2 KV heads, head size 32,
4 routed experts, top-2, one shared expert, and expert width 96.
Input is `[1,20,128]`, with four text positions and a 4×4 image grid.
The test uses FP32, a fully visible attention mask, and no KV cache.
It does not cover the real generation mask/cache protocol.

Five warmups occur outside the window; an explicit schedule captures one forward.
Settings are `Level1` and `PipeUtilization`.

| Operator type | Calls | Share of summed kernel duration |
| --- | ---: | ---: |
| Transpose | 13 | 19.19% |
| Mul | 21 | 12.86% |
| Bincount | 1 | 10.19% |
| MaskedFill | 2 | 9.33% |
| Cumsum | 1 | 6.42% |
| Slice | 17 | 4.91% |
| MatMulV2 | 13 | 4.19% |

There are 159 kernel rows; summed `Duration(us)` across streams is 841.16 microseconds.
All six capture artifact checks passed.
The small input highlights routing and movement overhead without establishing full-80B hotspot shares.

| Priority | Integration | Validation |
| --- | --- | --- |
| Expert dispatch and computation | Evaluate MindIE-SD `fused_moe` | Preserve softmax top-k, renormalization, shared expert, weight layout |
| Weight format | Original combined weight `[6144,4096]`; interface expects `[E,4096,6144]` | Check transpose and projection-half order |
| SwiGLU | Original computes `x1*SiLU(x2)` | Identify the gate half rather than relying on weight names |
| Q/K and backbone RMSNorm | Existing normalization and compilation | Preserve epsilon, axis, FP32 boundaries |
| Full-dimensional RoPE | !618 analysis and current RoPE API | Check `rotated_half`, head layout, dtype, registration order |
| Grouped-query attention | Source `repeat_kv` repeats KV heads four times | Evaluate backend grouping support while preserving mask/cache |
| Image VAE / conditional ViT | Convolution, normalization, attention capabilities | Capture pretrained components separately before selecting scope |

Current `fused_moe` falls back to the non-fused operator path when `use_fused_op=True`.
The function name does not imply that every stage uses one fused operator.
This run did not call that interface or measure integration benefits.
The official top-k renormalization branch ignores routed-scaling multiplication.
Integration parameters must follow that branch.

## Run Record and Reproduction

Environment: Linux aarch64/openEuler, Ascend910B3 64 GB, CANN 9.1.0,
Python 3.11.6, torch/torch_npu 2.9.0, torchvision 0.24.0,
diffusers 0.35.1, transformers 4.56.2, accelerate 1.10.1.
MindIE-SD baseline: `44fbd543133ea8ced34b63c7579e78776c236108`.
Date: 2026-10-04.

Output is `[1,20,128]`; CPU/NPU maximum absolute error is `3.5762787e-7`.
Comparison passed at `rtol=0.002, atol=0.002`.
Repeated NPU maximum absolute error is zero.

In an environment with model-file access, obtain the pinned source/configuration.
This command downloads no weights.
Read and verify the pinned custom code before the first execution.

```shell
hf download tencent/HunyuanImage-3.0 \
  --revision 36f21fe74b65614451cc50ffd8a35a5f662dac70 \
  --include '*.py' config.json --local-dir sources
```

Source the target CANN `set_env.sh`, then execute this code from the parent of `sources/`.
The example replaces only CUDA device selection and NVTX markers.
The outer code explicitly selects NPU 0.
Official attention, RoPE, MoE, and normalization computations retain their implementations.

```python
import copy
import contextlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

source = Path("sources").resolve()
sys.path.insert(0, str(source.parent))
from sources.configuration_hunyuan import HunyuanImage3Config
from sources.hunyuan import HunyuanImage3DecoderLayer, build_batch_2d_rope

torch.set_num_threads(4)
torch.manual_seed(247)
torch.npu.set_device(0)
torch.npu.config.allow_internal_format = False
torch.npu.matmul.allow_hf32 = False
config = HunyuanImage3Config.from_dict(json.loads((source / "config.json").read_text()))
config.hidden_size = 128
config.num_attention_heads = 4
config.num_key_value_heads = 2
config.attention_head_dim = 32
config.intermediate_size = 96
config.moe_intermediate_size = 96
config.num_experts = 4
config.moe_topk = 2
config.num_shared_expert = 1
config._attn_implementation = "sdpa"
config.moe_impl = "eager"
cpu = HunyuanImage3DecoderLayer(config, layer_idx=0).eval()
npu = copy.deepcopy(cpu).to("npu:0")
hidden = torch.randn(1, 20, 128)
cos, sin = build_batch_2d_rope(seq_len=20, n_elem=32,
                              image_infos=[[(slice(4, 20), (4, 4))]],
                              device="cpu", base=config.rope_theta)
attention_mask = torch.ones(1, 1, 20, 20, dtype=torch.bool)
with torch.inference_mode(), patch("torch.cuda.set_device", lambda *args: None), \
        patch("torch.cuda.nvtx.range", lambda *args: contextlib.nullcontext()):
    golden = cpu(hidden, attention_mask=attention_mask, custom_pos_emb=(cos, sin))[0]
    values = dict(attention_mask=attention_mask.to("npu:0"),
                  custom_pos_emb=(cos.to("npu:0"), sin.to("npu:0")))
    actual = npu(hidden.to("npu:0"), **values)[0]
    repeated = npu(hidden.to("npu:0"), **values)[0]
    torch.npu.synchronize()
    actual, repeated = actual.cpu(), repeated.cpu()
    assert actual.shape == golden.shape == hidden.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, golden, rtol=0.002, atol=0.002)
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
    print(json.dumps({"shape": list(actual.shape),
                      "max_abs_error": (actual - golden).abs().max().item(),
                      "repeat_max_abs_error": (actual - repeated).abs().max().item(),
                      "passed": True}))
```

### Exploratory Capture Reproduction

To reproduce the exploratory kernel capture reported above (5 warmups outside
the capture window, 1 active forward under an explicit schedule with
`ProfilerLevel.Level1` and `AiCMetrics.PipeUtilization`, and aggregation of
`ASCEND_PROFILER_OUTPUT/kernel_details.csv` by operator `Type` over summed
`Duration(us)` across streams), append the following block to the script above
using the same `npu`, `hidden`, and `values`:

```python
from collections import defaultdict
import csv
from torch_npu.profiler import (
    AiCMetrics,
    ProfilerActivity,
    ProfilerLevel,
    _ExperimentalConfig,
    profile,
    schedule,
    tensorboard_trace_handler,
)

profile_dir = Path("profile_hunyuanimage3")
hidden_npu = hidden.to("npu:0")
with torch.inference_mode(), patch("torch.cuda.set_device", lambda *args: None), \
        patch("torch.cuda.nvtx.range", lambda *args: contextlib.nullcontext()):
    for _ in range(5):
        _ = npu(hidden_npu, **values)[0]
    torch.npu.synchronize()
    exp_config = _ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        experimental_config=exp_config,
        on_trace_ready=tensorboard_trace_handler(
            str(profile_dir), worker_name="hunyuanimage3_layer0", analyse_flag=True
        ),
        schedule=schedule(wait=0, warmup=0, active=1, repeat=1),
    ) as prof:
        _ = npu(hidden_npu, **values)[0]
        torch.npu.synchronize()
        prof.step()

kernel_csvs = sorted(profile_dir.glob("**/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
assert len(kernel_csvs) == 1, kernel_csvs
with kernel_csvs[0].open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
by_type = defaultdict(lambda: {"calls": 0, "duration_us": 0.0})
for row in rows:
    entry = by_type[row["Type"]]
    entry["calls"] += 1
    entry["duration_us"] += float(row["Duration(us)"])
total_us = sum(item["duration_us"] for item in by_type.values())
summary = [
    {
        "type": op_type,
        "calls": item["calls"],
        "duration_us": round(item["duration_us"], 2),
        "share_percent": round(100.0 * item["duration_us"] / total_us, 2),
    }
    for op_type, item in sorted(
        by_type.items(), key=lambda pair: pair[1]["duration_us"], reverse=True
    )
]
print(json.dumps({
    "kernel_rows": len(rows),
    "summed_duration_us": round(total_us, 2),
    "top_operator_types": summary[:7],
}, indent=2))
```

## Limitations and Failed Runs

- Full 80B weights were not loaded; the single 64 GB device test uses a scaled configuration.
- No tokenizer, text autoregression, real image conditioning, scheduler iteration, or VAE decoding run is provided.
- The fully visible small-layer mask is not the real generation mask/cache protocol.
- The first import lacked torchvision; task-local 0.24.0 installation resolved it.
- Remote Hugging Face connections were reset; the mirror API returned HTTP 403.
- Pinned reference files were then read from the official API locally and transferred through the connection center.
- Full-model quality, performance, and compiled fusion benefits remain unverified.

## Sources

- [Official source snapshot](https://huggingface.co/tencent/HunyuanImage-3.0/tree/36f21fe74b65614451cc50ffd8a35a5f662dac70)
- Snapshot: `config.json`, `hunyuan.py`, `hunyuan_image_3_pipeline.py`, `tokenizer_wrapper.py`
- Repository: `examples/dummy_run/hunyuan_image3_infer.py`, `examples/dummy_run/model/hunyuan_image3_model.py`
- [MindIE-SD fused_moe](../../../../docs/en/features/fused_moe.md) and [core interfaces](../../../../docs/en/features/core_layers.md)

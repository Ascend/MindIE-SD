# Sparse

## Sparse Attention Overview

The attention mechanism is the core computational bottleneck in DiT-class models. During inference, the Q-K attention score matrix contains significant redundant computation --- some token pairs have extremely low correlation and contribute almost nothing to the output. The basic idea of sparse attention is to skip these unimportant computations, retaining only the attention interactions between critical token pairs, thereby reducing computation and inference latency.

There are two core challenges in implementing sparse attention:

1. **How to determine which computations can be skipped** --- i.e., the sparse mask generation method.
2. **How to achieve real hardware acceleration from skipping computations** --- i.e., whether the sparse pattern aligns with hardware compute units.

## Technical Features

This repository provides the following sparse approaches through the `sparse_attention` API.

### rf_v2 (RainFusion2.0)

RainFusion2.0 is an online adaptive block-sparse attention scheme that addresses the above challenges through three techniques:

**Block Representative Token Prediction** (Solving "How To Determine")

Instead of computing the full attention score matrix to generate sparse masks, Q and K are partitioned into blocks by spatial shape, and the mean of each block is taken as a representative token. Sparse masks are predicted through similarity between representative tokens, significantly reducing mask prediction overhead.

**Spatio-Temporal Token Reordering** (Solving "How To Align")

Tokens at the same spatial position in adjacent video frames are highly similar, but become far apart after raster-scan flattening, breaking block self-similarity. RainFusion2.0 reorders tokens by `[t, h, w]` 3D windows, making tokens within blocks more similar and improving sparse mask hit rate and hardware efficiency.

**First-Frame Sink Mechanism**

In video generation models, first-frame tokens have a decisive impact on final generation quality (similar to the attention sink phenomenon in LLMs). RainFusion2.0 forces the first frame to participate in full attention computation, maintaining near-lossless generation quality at 80% sparsity.

These three techniques together enable RainFusion2.0 to achieve 1.5--1.8x end-to-end acceleration at 80% sparsity on Ascend NPU, with generation quality metrics nearly matching full attention.

For detailed technical description, see the [RainFusion2.0 Technical Report](../../tech_report/RainFusion2.0.pdf).

<!-- npu="950" id1 -->
### rf_v3 (RainFusion3.0 / BSA)

A block sparse attention solution for 950PR&950DT products. Mask generation and spatio-temporal reordering reuse rf_v2's strategy (representative token prediction, spatio-temporal aware reordering, and first-frame protection). On the operator side, block sparse computation is performed by the `aclnnBlockSparseAttention` kernel family, and the kernel version is probed as V3 -> V2 -> V1 at load time with fallback. The `precision` parameter accepts six values. Setting `bsa_backend="eagle"` limits the choice to `bf16`, `fp16`, and `mix`.

- `"bf16"` (default): no quantization, plain BF16 sparse attention.
- `"fp16"`: unquantized attention with FP16 inputs.
- `"mix"`: EagleQBSA mixed precision (block-wise INT8 for Q/K plus per-channel FP8 for V).
- `"fp8"`: apply Hadamard rotation to Q/K first to spread out outliers, then block-quantize Q/K/V to FP8 (requires V2 or later kernels).
- `"mxfp8"` rotates Q/K and quantizes Q/K/V to FP8 E4M3 in sequence blocks. Each block uses a power-of-two scale stored in FP32. This path requires Ascend 950PR/950DT. The distributed API provides a separate [native MXFP8 path](usp.md).
- `"mxfp4"`: takes the MXFP4 path of `aclnnBlockSparseAttentionV3` -- Q/K are Hadamard-rotated and then quantized to FP4 E2M1 data with E8M0 scales (grouped by 32 elements along the head dimension for Q/K and along the sequence dimension for V). `mxfp4_dst_type_max` selects the range policy: `0` for OCP (quantMode=2, floor), a positive value (6 to 12 in practice) for CX (quantMode=3, ceil, with 7.25 recommended for range calibration). Supported only on 950PR&950DT products.

For API parameters and usage examples, see the [sparse_attention section in Core Acceleration API](core_layers.md#sparse_attention).
<!-- end id1 -->

### ada_bsa (Adaptive Block Sparse Attention)

Dynamically estimates the sparse block set through CDF thresholding, suitable for scenarios requiring flexible sparsity granularity.

**Recommended approach:**

- **Prefer rf_v2 (RainFusion2.0)**: 1.5--1.8x end-to-end acceleration, near-lossless quality, covering image and video models.
<!-- npu="950" id2 -->
- **Use rf_v3 on 950PR&950DT products**: rf_v2 automatically routes to rf_v3 on 950PR&950DT products; select `precision="fp8"` or `"mxfp4"` when quantized acceleration is needed.
<!-- end id2 -->
- **ada_bsa as fallback**: Try when rf_v2 does not meet model compatibility requirements.
- **Default sparsity suggestion**: Start from 0.6 for image tasks, 0.8 for video tasks, fine-tune based on generation quality.

## API Reference

Sparse attention is exposed through the `sparse_attention` API. For complete parameter descriptions, see the [sparse_attention section in Core Acceleration API](core_layers.md#sparse_attention).

Both image examples use a single frame with 4,096 tokens in a 64 × 64 grid. On the native `rf_v2` path, first-frame protection keeps all 32 × 32 block pairs per head at the default block size of 128, even with `sparsity=0.8` or `0.6`.

```python
from mindiesd import sparse_attention

out = sparse_attention(q, k, v, head_num=24, input_layout="BNSD", sparse_type="rf_v2", sparsity=0.8, latent_shape_q=[1, 64, 64], latent_shape_k=[1, 64, 64])
```

### Quick Parameter Reference

| Parameter | Required | Description |
| ------ | ------ | ------ |
| sparse_type | No | Sparse strategy: `None` (full attention), `"rf_v2"`, `"rf_v3"`, `"ada_bsa"` |
| sparsity | No | Target drop ratio `[0, 1)` for RainFusion top-k KV block selection. `0` keeps all blocks at this step. Text and protected first-frame blocks are also kept dense, so the actual drop ratio may be lower |
| video_spans | No | Video span list; each entry is `{"start": int, "latent_shape": [T, H, W]}`. Supports multiple video clips |
| image_spans | No | Reference-image span list; each entry is `{"start": int, "latent_shape": [H, W]}`. Requires both `video_spans` and `image_sparsity` |
| image_sparsity | No | Independent reference-image sparsity in `[0, 1]`; `0` keeps all reference-image blocks. Defaults to `None` |
| txt_len | No | Text token length, used in the single-video layout with `rf_v2` or `rf_v3` |
| latent_shape_q | Conditional | Latent grid `[t, h, w]` required by `rf_v2` and `rf_v3` when `video_spans` is omitted. Native `rf_v2` uses this grid for Q, K, and V |
| latent_shape_k | No | Optional key grid for the single-video layout. Native `rf_v2` derives the key grid from `latent_shape_q` even when this argument is supplied. In `rf_v3`, it defaults to `latent_shape_q` |
| keep_sink | No | Whether to keep sink tokens, only effective when `sparse_type="ada_bsa"` |
| keep_recent | No | Whether to keep recent tokens, only effective when `sparse_type="ada_bsa"` |
| cdf_threshold | No | CDF threshold, only effective when `sparse_type="ada_bsa"` |
| precision | No | rf_v3 execution precision. Defaults to `"bf16"`. See the rf_v3 section above for supported values and backend restrictions. |

### Usage Examples

Image model:

```python
import torch
from mindiesd import sparse_attention

q = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
k = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
v = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)

out = sparse_attention(q, k, v, head_num=24, input_layout="BNSD", sparse_type="rf_v2", sparsity=0.6, latent_shape_q=[1, 64, 64], latent_shape_k=[1, 64, 64])
```

This video example uses four frames of 32 × 32 latent tokens each, with no text tokens.

```python
import torch
from mindiesd import sparse_attention

t, h, w = 4, 32, 32
q = torch.randn(1, 24, t * h * w, 128, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn_like(q)

out = sparse_attention(
    q, k, v,
    head_num=24,
    input_layout="BNSD",
    sparse_type="rf_v2",
    sparsity=0.8,
    latent_shape_q=[t, h, w],
    latent_shape_k=[t, h, w],
)
```

### Multi-Video and Reference-Image Configuration

For `rf_v2` and `rf_v3`, use `video_spans` to describe video clips in a packed sequence, and `image_spans` with `image_sparsity` to configure reference-image sparsity independently. `sparsity` still controls video sparsity.

- `start` is the token offset in the original Q/K/V sequence; the span length is the product of its latent dimensions. Spans must be ordered by start, non-overlapping, and within the unpadded effective sequence.
- When using `video_spans`, omit `txt_len`, `latent_shape_q`, and `latent_shape_k`. This mode supports self-attention with equal Q/K/V sequence lengths.
- Provide both `image_spans` and `image_sparsity`, or omit both (default: `None`). Omit both when no reference image is present. Other non-video tokens remain dense unless configured separately.
- Reference-image sparsity controls video queries attending to reference-image key blocks. First-frame protection is preserved, and at least one block per reference image is retained.

For example, the effective sequence contains 256 text tokens, 256 reference-image tokens, and 1024 video tokens, in that order:

```python
out = sparse_attention(
    q, k, v,  # Q/K/V sequence lengths are all 1536
    head_num=24,
    input_layout="BNSD",
    sparse_type="rf_v2",
    sparsity=0.8,
    video_spans=[{"start": 512, "latent_shape": [4, 16, 16]}],
    image_spans=[{"start": 256, "latent_shape": [16, 16]}],
    image_sparsity=0.5,
)
```

### Notes

- The sparsity rate requires balancing acceleration and generation quality. Reference experimental data: 1.5–1.8x end-to-end acceleration at `sparsity=0.8` with quality metrics nearly matching full attention; start debugging at 0.6 for image tasks and 0.8 for video tasks.
- The `block_size` parameter currently only supports 128.
- This API only provides forward inference; backward gradient computation is not supported.

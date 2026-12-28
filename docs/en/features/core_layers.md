<!-- markdownlint-disable MD024 -->
# Core Acceleration API

This document describes the interfaces exposed by the `mindiesd` package through the `layers` module. All interfaces can be imported directly using `from mindiesd import <interface_name>`.

## FA Series

The FA (Flash Attention) series interfaces provide Ascend-optimized attention computation capabilities, covering standard attention, variable-length sequence attention, and sparse attention scenarios.

| Interface Name | Type | Description |
|--------|------|----------|
| attention_forward | Function | Standard attention forward computation, supports automatic operator tuning |
| block_causal_attention | Function | Self-attention with bidirectional spans in a causal sequence |
| attention_forward_varlen | Function | Variable-length sequence attention forward computation |
| sparse_attention | Function | Sparse attention forward computation, supports rf_v2 / rf_v3 / ada_bsa sparse strategies |
| sol_attn | Function | Noncausal BF16 self-attention with exact and approximate KV blocks |

### attention_forward

Standard attention forward computation interface, supports multiple underlying operators (PFA, FASCore, LaserAttention, etc.) and automatic tuning.

```python
from mindiesd import attention_forward
```

#### Function Signature

```python
attention_forward(
    query, key, value,
    attn_mask=None,
    scale=None,
    fused=True,
    head_first=False,
    *,
    fused_preprocess=False,
    **kwargs
) -> torch.Tensor
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|query| `torch.Tensor` | Yes | - | Query tensor, 4D, layout `[B,S,N,D]` or `[B,N,S,D]` |
|key| `torch.Tensor` | Yes | - | Key tensor, 4D, same layout as `query` |
|value| `torch.Tensor` | Yes | - | Value tensor, 4D, same layout as `query` |
|attn_mask| `torch.Tensor` | No | `None` | Attention mask |
|scale| `float` | No | `None` | Scaling factor, defaults to `head_dim ** -0.5` when `None` |
|fused| `bool` | No | `True` | Whether to use fused operator, falls back to native computation when `False` |
|head_first| `bool` | No | `False` | Whether the head dimension precedes the sequence dimension. `True` means `[B,N,S,D]`, `False` means `[B,S,N,D]` |
|fused_preprocess| `bool` | No | `False` | Keyword only. When LaserAttention is selected, set to `True` to try native `la_preprocess` fused layout conversion and sequence padding for contiguous BSND inputs outside graph capture, with no gradients and a storage offset that is a multiple of the number of elements per token (`N × D`), including zero. Supports FP16 with head dimension 128, and also supports BF16 (preserving BF16 Q/K while casting V to FP16) and head dimension 256 (requiring at most 122 heads for BF16 with head dimension 256) when the installed native `la_preprocess` supports explicit output dtypes. Unsupported inputs fall back to the original preprocessing. This option does not force operator selection. |
|kwargs.opt_mode| `str` | No | `"runtime"` | Operator scheduling mode, supports `"runtime"`, `"static"`, `"manual"` |
|kwargs.op_type| `str` | No | `"fused_attn_score"` | Operator type, only effective when `opt_mode="manual"`. Supports `"prompt_flash_attn"`, `"fused_attn_score"`, `"ascend_laser_attention"` |
|kwargs.layout| `str` | No | `"BNSD"` | Operator layout, only effective when `opt_mode="manual"`. Supports `"BNSD"`, `"BSND"`, `"BSH"` |

#### Return Value

`torch.Tensor`: Attention computation result, layout matches the input.

#### Usage Example

```python
import torch
from mindiesd import attention_forward

query = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
key = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
value = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)

out = attention_forward(query, key, value)
```

#### Migration Guide

- When migrating from `torch.nn.functional.scaled_dot_product_attention`, the input layout needs to be adjusted from `[B,N,S,D]` to `[B,S,N,D]`, and the `transpose` operation should be removed.
- When migrating from `flash_attn.flash_attn_func`, the input layout is already `[B,S,N,D]` and can be directly replaced.
- This interface only provides forward inference and does not support backward gradient computation. When migrating, remove `dropout` and set the input tensor's `requires_grad` to `False`.

### block_causal_attention

Compute unpadded self-attention on a single device with matching Q/K/V shapes. Each token can attend to itself, earlier tokens and every token within its own span. Pass sorted, disjoint half-open token intervals shared across the batch. Use `spans=[]` for ordinary causal order.

```python
from mindiesd import block_causal_attention

block_causal_attention(
    query, key, value, *, spans, backend="piecewise", scale=None, fused=True, head_first=False
) -> torch.Tensor
```

Input and output use BSND by default or BNSD with `head_first=True`. The default scale is `head_dim ** -0.5`. The default backend, `"piecewise"`, runs segmented FA Score. Set `fused=False` with this backend to use PyTorch operations.

```python
spans = [(8, 72), (80, 144)]
with torch.inference_mode():
    out = block_causal_attention(query, key, value, spans=spans)
    out = block_causal_attention(query, key, value, spans=spans, backend="auto")
    out = block_causal_attention(query, key, value, spans=spans, backend="flex")
```

In eager inference on 950PR&950DT products, auto considers Flex at **28,000 tokens or more and at least eight piecewise calls**. Each span and each nonempty causal gap counts as one call, including the leading and trailing gaps. The thresholds were calibrated on 950PR with BF16. Flex supports FP16 and BF16 with head dimension 128. Auto uses piecewise when these conditions are unmet or a matching packaged executor is unavailable. Forcing Flex bypasses the performance thresholds and raises for unsupported inputs or a missing executor. Flex loads precompiled kernels during inference. Kernel execution errors propagate to the caller.

### attention_forward_varlen

Variable-length sequence attention forward computation interface, suitable for scenarios where sequence lengths vary within the same batch.

```python
from mindiesd import attention_forward_varlen
```

#### Function Signature

```python
attention_forward_varlen(
    q, k, v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=None,
    alibi_slopes=None,
    deterministic=None,
    return_attn_probs=None,
    block_table=None
) -> torch.Tensor
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|q| `torch.Tensor` | Yes | - | Query tensor, 3D, layout `[T, N, D]` (T is the total number of tokens across all sequences) |
|k| `torch.Tensor` | Yes | - | Key tensor, 3D, layout `[T, N, D]` |
|v| `torch.Tensor` | Yes | - | Value tensor, 3D, layout `[T, N, D]` |
|cu_seqlens_q| `list[int]` | Yes | - | Cumulative query boundaries, with length `batch_size + 1` and first entry 0 |
|cu_seqlens_k| `list[int]` | Yes | - | Cumulative key boundaries, with length `batch_size + 1` and first entry 0 |
|max_seqlen_q| `int` | No | `None` | Reserved, must be `None` |
|max_seqlen_k| `int` | No | `None` | Reserved, must be `None` |
|dropout_p| `float` | No | `0.0` | Dropout probability, currently only supports `0.0` |
|softmax_scale| `float` | No | `None` | Scaling factor, defaults to `head_dim ** -0.5` when `None` |
|causal| `bool` | No | `False` | Whether to use causal attention mask |
|window_size| `int` | No | `None` | Reserved, must be `None` |
|softcap| `float` | No | `None` | Reserved, must be `None` |
|alibi_slopes| `torch.Tensor` | No | `None` | Reserved, must be `None` |
|deterministic| `bool` | No | `None` | Reserved, must be `None` |
|return_attn_probs| `bool` | No | `None` | Reserved, must be `None` |
|block_table| `torch.Tensor` | No | `None` | Reserved, must be `None` |

#### Return Value

`torch.Tensor`: Attention computation result, shape `(total, nheads, headdim)`.

#### Usage Example

```python
import torch
from mindiesd import attention_forward_varlen

q = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
k = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
v = torch.randn(8192, 24, 128, device="npu", dtype=torch.float16)
cu_seqlens_q = [0, 2048, 4096, 6144, 8192]
cu_seqlens_k = [0, 2048, 4096, 6144, 8192]

out = attention_forward_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, causal=False)
```

#### Migration Guide

- When migrating from `flash_attn.flash_attn_varlen_func`, convert cumulative-length tensors to Python integer lists and omit the reserved arguments or pass `None`, including `max_seqlen_q` and `max_seqlen_k`.

### sparse_attention

Sparse attention forward computation interface, supports two sparse strategies: RainFusion (rf_v2 / rf_v3) and adaptive block sparse attention (ada_bsa).

With the Eagle backend (`bsa_backend="eagle"` or `exec_kernel="eagle_bsa"`), only `bf16`, `fp16`, and `mix` are available. See the [sparse attention guide](sparse.md) for precision formats and hardware requirements.

```python
from mindiesd import sparse_attention
```

#### Function Signature

```python
sparse_attention(
    q, k, v,
    attn_mask=None,
    scale=None,
    is_causal=False,
    head_num=1,
    input_layout="BNSD",
    inner_precise=0,
    sparse_type=None,
    txt_len=0,
    block_size=128,
    latent_shape_q=None,
    latent_shape_k=None,
    video_spans=None,
    keep_sink=True,
    keep_recent=True,
    cdf_threshold=1.0,
    sparsity=0.0,
    precision="bf16",
    mxfp4_dst_type_max=0.0,
    mxfp4_scale_alg=None,
    bsa_backend=None,
    exec_kernel=None,
    pre_rearranged=False,
    image_spans=None,
    image_sparsity=None,
    *,
    num_key_value_heads=None,
    return_lse=False,
    **kwargs
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|q| `torch.Tensor` | Yes | - | Query tensor, 4D, layout determined by `input_layout` |
|k| `torch.Tensor` | Yes | - | Key tensor, 4D, layout determined by `input_layout` |
|v| `torch.Tensor` | Yes | - | Value tensor, 4D, layout determined by `input_layout` |
|attn_mask| `torch.Tensor` | No | `None` | Attention mask, reserved parameter |
|scale| `float` | No | `None` | Scaling factor, defaults to `head_dim ** -0.5` when `None` |
|is_causal| `bool` | No | `False` | Whether to use a causal attention mask; effective only for `ada_bsa` |
|head_num| `int` | No | `1` | Number of attention heads |
|input_layout| `str` | No | `"BNSD"` | Tensor layout, supports `"BNSD"` or `"BSND"` |
|inner_precise| `int` | No | `0` | `0` for high precision, `1` for high performance. Use `4` for RF-v3 on Ascend 950. Eagle INT8 Q/K also accepts `6` with matching native operators. |
|sparse_type| `str` | No | `None` | Sparse type, supports `None`, `"rf_v2"`, `"rf_v3"`, `"ada_bsa"` |
|txt_len| `int` | No | `0` | Text prefix length for `rf_v2` or `rf_v3`. Must be `0` when `video_spans` is provided |
|block_size| `int` | No | `128` | Block size, currently only supports `128` |
|latent_shape_q| `list` | Conditional | `None` | Grid `[t, h, w]` for the legacy single-video layout of `rf_v2` and `rf_v3` without `video_spans`. The product counts video tokens only. Omit this grid for GQA, explicit `num_key_value_heads` or LSE. |
|latent_shape_k| `list` | No | `None` | Optional key grid for the legacy single-video layout. Native `rf_v2` always uses `latent_shape_q`. Legacy `rf_v3` defaults to it. Omit this grid for GQA, explicit `num_key_value_heads` or LSE. |
|video_spans| `list` | Conditional | `None` | List of video regions, each with `start` and `latent_shape=[T, H, W]`. For GQA, explicit `num_key_value_heads` or LSE, provide spans when `sparsity > 0` and omit them at zero to preserve token order. With spans, omit both grids and keep `txt_len=0`. |
|image_spans| `list` | No | `None` | Reference-image regions. Requires `video_spans` and `image_sparsity`. Supports GQA. |
|image_sparsity| `float` | No | `None` | Independent reference-image sparsity in `[0, 1]`. Requires `image_spans`. |
|keep_sink| `bool` | No | `True` | Whether to keep sink tokens, only effective when `sparse_type="ada_bsa"` |
|keep_recent| `bool` | No | `True` | Whether to keep recent tokens, only effective when `sparse_type="ada_bsa"` |
|cdf_threshold| `float` | No | `1.0` | CDF threshold, only effective when `sparse_type="ada_bsa"` |
|sparsity| `float` | No | `0.0` | Target drop ratio `[0, 1)` for RainFusion top-k KV block selection. `0` retains all video blocks. Reference images follow `image_sparsity` independently. Text and protected first-frame blocks are also kept dense, so the actual drop ratio may be lower |
|precision| `str` | No | `"bf16"` | Kernel precision mode for `sparse_type="rf_v3"`: `"bf16"` (default) no quantization, pure BF16 sparse attention; `"mix"` EagleQBSA mixed precision (Q/K per-block INT8 + V per-channel FP8); `"fp8"` BSA FP8 path (Hadamard rotation + full FP8 block quantization) Also supports `fp16`, `mxfp8`, and `mxfp4`; available combinations depend on the backend operator and hardware. |
|bsa_backend| `str` | No | `None` | Optional RF-v3 backend. Omit for automatic selection. For GQA, explicit K/V heads, LSE or layout-free RF-v3, BF16 on A2/A3 uses CANN BSA and mix on Ascend 950 uses Eagle EQBSA. Conflicting overrides raise an error. Legacy dispatch is unchanged. |
|num_key_value_heads| `int` | No | `None` | RainFusion K/V heads, inferred from K. Must divide `head_num`. |
|return_lse| `bool` | No | `False` | Request the FP32 log-sum-exp from the same BSA operation. |

When calling `torch.ops.mindiesd.eagle_quant_block_sparse_attention` directly on Ascend 950 with INT8 Q/K and FP8 E4M3 V, use `inner_precise` to select how softmax probabilities are encoded for PV.
The default `4` retains the original approximation. Mode `6` uses two FP16 multiplies, preserves zero and subnormals, and rounds ties away from zero.
Both modes use the same row sums and LSE calculation. The parameter constraints of `sparse_attention` are unchanged.

#### Return Value

By default the result is one tensor with the layout of Q. With `return_lse=True`, the result is `(out, lse)`. The FP32 tensor `lse[1, Hq, T]` stores the natural log of the sum of exponentials over exactly the visible keys for each query. Both outputs follow the original token order. See [RainFusion](sparse.md) for restrictions and an example.

#### Usage Example

```python
import torch
from mindiesd import sparse_attention

q = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
k = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)
v = torch.randn(2, 24, 4096, 128, device="npu", dtype=torch.float16)

out = sparse_attention(
    q, k, v,
    head_num=24,
    input_layout="BNSD",
    sparse_type="ada_bsa",
    sparsity=0.5
)
```

#### Learnable Sink in the EQBSA operator

On Ascend 950, the low-level `torch.ops.mindiesd.eagle_quant_block_sparse_attention` operator accepts an optional `learnable_sink`. Each query head receives an extra softmax logit whose value vector is zero. This is independent of `keep_sink`, which preserves existing tokens in `sparse_attention`.

- Use QMode1, BNSD, D128, INT8 Q/K, FP8 E4M3 V and BF16 output with `inner_precise=4` and `softmax_lse_flag=0`. Build the plugin and operator together.
- Pass an FP32 tensor of shape `[Hq]` on the query device. In GQA, query heads sharing one KV head can use different logits. A tensor of zeros still changes the denominator. Omit the argument or pass `None` to preserve the original computation.
- The operator updates the denominator on the last KV block. Given the original output and natural-log LSE for the same mask, the fused result is equivalent to `out * sigmoid(lse - learnable_sink[None, :, None, None])`. Use the first return value directly without further scaling. The second return value contains no valid data when LSE is disabled.

### sol_attn

On Ascend 910B and 950 with CANN 9 or later, Sol-Attn takes contiguous BF16 `q`, `k`, and `v` on the same NPU, each with BSND shape `[B, T, H, 128]`. It computes exact attention for selected 64-token KV blocks and uses block summaries for the other blocks.

Prepare and attention run in a single kernel launch, with routing metadata in internal workspace.

`scale` defaults to `128**-0.5`. `tau` defaults to `1.0` and controls the diagonal-statistics routing threshold. `sink_tokens` defaults to zero. When positive, it marks the KV blocks intersecting the specified token range for exact attention. `sink_start` is the start of that range and defaults to `T - sink_tokens`.

The output has the same shape and dtype as `q`. With `return_lse=True`, the function returns the output and FP32 base-2 log-sum-exp with shape `[B, H, T]`.

```python
from mindiesd import sol_attn

out, lse = sol_attn(q, k, v, return_lse=True)
```

## Fused Operators

The fused operator series interfaces provide Ascend high-performance fused operators, covering basic computations such as positional encoding, normalization, and activation functions.

| Interface Name | Type | Description |
|--------|------|----------|
| rotary_position_embedding | Function | Rotary Position Embedding (RoPE) fused operator |
| apply_rotary_pos_emb | Function | Fused, in-place RoPE for query and key via PTA |
| add_layer_norm | Function | Fused residual Add and LayerNorm operator |
| add_rms_norm | Function | Fused residual Add and RMSNorm operator |
| RMSNorm | Class | RMS normalization fused operator |
| channel_rms_norm_act | Function | Channel RMSNorm with optional SiLU or ReLU |
| group_norm_silu | Function | Fused GroupNorm and SiLU operator |
| dist_group_norm | Function | VAE GroupNorm across spatial shards with optional fused SiLU |
| fast_layernorm | Function | High-performance LayerNorm fused operator |
| layernorm_scale_shift | Function | Adaptive LayerNorm (AdaLayerNorm) fused operator |
| rms_norm_indexed_scale_shift_dynamic_mx_quant | Function | Fused RMSNorm, indexed AdaLN affine and dynamic MX quantization operator |
| indexed_gate_rms_norm_scale_shift_dynamic_mx_quant | Function | Fused indexed gate residual RMSNorm, indexed AdaLN affine and dynamic MX quantization operator |
| split_qkv_norm_rope_concat | Function | Fused Split QKV, Q/K RMSNorm, partial RoPE, and optional V copy |
| get_activation_layer | Function | Get activation function instance (with NPU-accelerated versions) |
| transpose_dynamic_quant | Function | Transpose + dynamic quantization fused operator (FP8 output, configurable quant axis) |

### rotary_position_embedding

Rotary Position Embedding (RoPE) fused operator, injects positional information into query and key tensors via rotation matrices.

```python
from mindiesd import rotary_position_embedding
```

#### Function Signature

```python
rotary_position_embedding(
    x, cos, sin,
    rotated_mode="rotated_half",
    head_first=False,
    fused=True
) -> torch.Tensor
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
| ------|------|------|--------|------|
| x| `torch.Tensor` | Yes | - | Query or key tensor, 4D, supports layouts `[B,N,S,D]`, `[B,S,N,D]`, and `[S,B,N,D]` |
|cos| `torch.Tensor` | Yes | - | Precomputed cosine frequency tensor, 2D `[S,D]` or 4D `[1,1,S,D]`/`[1,S,1,D]`/`[S,1,1,D]` |
|sin| `torch.Tensor` | Yes | - | Precomputed sine frequency tensor, dimensions match `cos` |
|rotated_mode| `str` | No | `"rotated_half"` | Rotation mode: `"rotated_half"` for half rotation, `"rotated_interleaved"` for interleaved rotation |
|head_first| `bool` | No | `False` | Whether the head dimension precedes the sequence dimension |
|fused| `bool` | No | `True` | Whether to use fused operator |

#### Return Value

`torch.Tensor`: Tensor with rotary position encoding applied, shape matches input `x`.

#### Usage Example

```python
import torch
from mindiesd import rotary_position_embedding

x = torch.randn(2, 4096, 24, 128, device="npu", dtype=torch.float16)
cos = torch.randn(1, 4096, 1, 128, device="npu", dtype=torch.float16)
sin = torch.randn(1, 4096, 1, 128, device="npu", dtype=torch.float16)

out = rotary_position_embedding(x, cos, sin, rotated_mode="rotated_half", head_first=False, fused=True)
```

#### Rotation Mode Description

- **rotated_half**: Suitable for models like OpenSoraPlan, Stable Audio, etc. Splits `x` into front and back halves for rotation.
- **rotated_interleaved**: Suitable for models like HunyuanDiT, OpenSora, Flux, CogVideoX, etc. Rotates `x` by interleaving adjacent elements.

### apply_rotary_pos_emb

Applies RoPE to query and key together, updating both tensors in place. This API directly wraps `torch_npu.npu_apply_rotary_pos_emb`; it does not register a separate MindIE SD C++ operator.

```python
from mindiesd import apply_rotary_pos_emb
```

The same function is also available from `mindiesd.layers`.

#### Function Signature

```python
apply_rotary_pos_emb(
    query, key, cos, sin,
    layout="BSND",
    rotary_mode="half"
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|query| `torch.Tensor` | Yes | - | NPU query tensor, overwritten in place |
|key| `torch.Tensor` | Yes | - | NPU key tensor, overwritten in place; its head count may differ from query |
|cos| `torch.Tensor` | Yes | - | NPU cosine cache with a shape compatible with the selected layout |
|sin| `torch.Tensor` | Yes | - | NPU sine cache with the same shape and dtype as `cos` |
|layout| `str` | No | `"BSND"` | One of `BSND`, `SBND`, `BNSD`, `TND`; availability depends on the device and backend |
|rotary_mode| `str` | No | `"half"` | One of `half`, `interleave`, `quarter`; availability depends on the device and backend |

Use tensors on the same NPU with the same dtype. Supported floating-point types depend on the device and backend; see the constraints below. The wrapper explicitly passes `layout` to TorchNPU: its default is `BSND`, not TorchNPU's `BSH`. This wrapper does not accept `BSH`.

`B` is batch size, `S` is sequence length, `Nq`/`Nk` are query/key head counts, `D` is the dimension of each head (not the total hidden size), and `T` is the token count in packed layout. Query and key share all dimensions except the head count. Non-broadcast cache shapes are:

| Layout | Query shape | Key shape | `cos` / `sin` shape |
|------|------|------|------|
|BSND| `[B,S,Nq,D]` | `[B,S,Nk,D]` | `[B,S,1,D]` |
|SBND| `[S,B,Nq,D]` | `[S,B,Nk,D]` | `[S,B,1,D]` |
|BNSD| `[B,Nq,S,D]` | `[B,Nk,S,D]` | `[B,1,S,D]` |
|TND| `[T,Nq,D]` | `[T,Nk,D]` | `[T,1,D]` |

The cache head dimension is 1 and is broadcast over attention heads. On 950PR&950DT products, its batch dimension may also be 1; on Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server, it must match the input batch size. Unlike `rotary_position_embedding`, this wrapper does not reshape a 2D `[S,D]` cache automatically.

#### Rotation Modes

For each of query and key, the computation is `x * cos + rotate(x) * sin`. The following descriptions apply along the last dimension:

- `half`: split `x` into equal halves `[x1, x2]`; `rotate(x) = [-x2, x1]`.
- `interleave`: rotate each adjacent pair `[a, b]` into `[-b, a]`.
- `quarter`: split `x` into equal quarters `[x1, x2, x3, x4]`; `rotate(x) = [-x2, x1, -x4, x3]`.

`half` and `interleave` require an even `D`; `quarter` requires `D` divisible by 4. The caches must use the same coordinate pairing as the selected mode and the model. Backend-specific shape and alignment restrictions still apply.

#### Return Value and In-place Behavior

`tuple[torch.Tensor, torch.Tensor]`: Rotated query and key, in that order. Each result has the same shape, dtype and device as its corresponding input and **shares its storage**; the results are not independent copies.

**Calling this function overwrites both input tensors.** Existing aliases or views observe the update too. If the unrotated values are needed later, clone query and key before calling, or pass clones to the function. Calling it again on the same tensors applies RoPE again.

#### Device and Version Constraints

This is an **NPU-only API**. It has no `fused` switch and no CPU/reference fallback. The installed `torch_npu` must provide `npu_apply_rotary_pos_emb`; otherwise the wrapper raises `RuntimeError` with an upgrade hint. Invalid layout/mode names raise `ParametersInvalid`; tensor and device-specific restrictions are checked by TorchNPU/CANN.

The following summarizes the [CANN ApplyRotaryPosEmbV2 constraints](https://gitcode.com/cann/ops-transformer/blob/master/posembedding/apply_rotary_pos_emb/docs/aclnnApplyRotaryPosEmbV2.md) for Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server and 950PR&950DT products. These are backend capabilities, not a guarantee that every TorchNPU/CANN release exposes every combination.

| Product | Layouts | Rotation modes | Head dimension `D` | Data types |
|------|------|------|------|------|
| Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server | `BSND`, `TND` | `half` | 64 or 128 | `float16`, `bfloat16`, `float32` |
| 950PR&950DT products | `BSND`, `SBND`, `BNSD`, `TND` | `half`, `interleave`, `quarter` | At most 1024; subject to mode and backend restrictions | `float16`, `bfloat16`, `float32` |

Atlas 200I/500 A2 inference products are not included in the Atlas 800I A2 inference server / Atlas 800I A3 SuperPoD server row; the cited CANN interface does not support them. For other products and release-specific limits, consult the [TorchNPU API documentation](https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/custom_APIs/torch_npu/torch_npu-apply_rotary_pos_emb.md) and the CANN documentation matching the installed versions. Accepting a layout/mode in the Python wrapper does not bypass these restrictions.

The current RoPE regression cases were verified on 950PR with `TorchNPU 2.9.0.post4` and CANN 9.1. This does not establish coverage of every device, version, head dimension or layout/mode/dtype combination.

#### Comparison with rotary_position_embedding

| Aspect | `rotary_position_embedding` | `apply_rotary_pos_emb` |
|------|------|------|
| Inputs and outputs | One `x`, one result tensor | Query and key together, two result tensors |
| Input mutation | Returns a new result without overwriting `x` | Overwrites query/key; outputs share input storage |
| TorchNPU fused API | `torch_npu.npu_rotary_mul` | `torch_npu.npu_apply_rotary_pos_emb` |
| Mode argument | `rotated_mode`: `rotated_half`, `rotated_interleaved` | `rotary_mode`: `half`, `interleave`, `quarter` |
| Layout handling | 4D input with `head_first`; reshapes supported 2D caches | Explicit `layout`, including 3D `TND`; no automatic cache reshape |
| Reference path | Available with `fused=False` | Not available; NPU only |

These APIs are not drop-in replacements. When migrating, check input mutation, cache shape, mode names and device support, not just the mathematical RoPE formula.

#### Usage Example

The example uses `BSND`, FP16 and `D=64`. In a model, use the cosine/sine caches produced by its positional encoding configuration.

```python
import torch
import torch_npu
from mindiesd import apply_rotary_pos_emb

query = torch.randn(2, 8, 6, 64, device="npu", dtype=torch.float16)
key = torch.randn(2, 8, 2, 64, device="npu", dtype=torch.float16)
angles = torch.randn(2, 8, 1, 32, device="npu", dtype=torch.float16)
angles = torch.cat((angles, angles), dim=-1)
cos, sin = angles.cos(), angles.sin()

query_out, key_out = apply_rotary_pos_emb(
    query, key, cos, sin, layout="BSND", rotary_mode="half"
)
assert query_out.data_ptr() == query.data_ptr()
assert key_out.data_ptr() == key.data_ptr()
```

### norm_rope_concat

Fuse Q/K normalization, RoPE and optional encoder sequence concatenation. V is only concatenated and reordered.
Import with `from mindiesd import norm_rope_concat`. Inputs must share an NPU device and an FP16/BF16/FP32 dtype.
Q/K/V are 4D tensors with matching B/N/D and matching K/V sequence lengths; D must be even and at most 1024.

| Parameter | Default | Description |
| --- | --- | --- |
|input_layout| `"BSND"` | Shared Q/K/V and encoder input layout: BSND or BNSD |
|output_layout| `"BSND"` | Layout of the first three outputs: BSND or BNSD |
|norm_type| `0` | 0: none; 1: LayerNorm; 2: affine LayerNorm; 3: RMSNorm; 4: affine RMSNorm |
|norm_added_type| `0` | Encoder Q/K norm type; same values as `norm_type` |
|rope_type| `0` | 0: none; 1: interleaved channel pairs; 2: half-split pairs |
|concat_order| `0` | 0: main before encoder; 1: main after encoder |
|eps| `1e-5` | Positive finite epsilon |
|is_training| `False` | Whether to write applicable norm statistics |

`encoder_query/key/value` are optional; encoder K/V must appear together.
Use `norm_query/key_weight/bias` for the main branch and `norm_added_query/key_weight/bias` for the encoder,
all shaped `[D]`. Affine modes require weights; affine LayerNorm also requires biases.
`rope_sin/cos` must appear together and are required when RoPE is enabled. Their shape is `[S_rope,D]`;
only the first S_rope positions of the concatenated sequence are rotated.

```python
import torch
from mindiesd import norm_rope_concat

q = torch.randn(1, 17, 2, 128, device="npu", dtype=torch.bfloat16)
weight = torch.ones(128, device=q.device, dtype=q.dtype)
outputs = norm_rope_concat(
    q, q, q, norm_type=4,
    norm_query_weight=weight, norm_key_weight=weight,
    input_layout="BSND", output_layout="BNSD",
)
query_out, key_out, value_out = outputs[:3]
```

The 11 outputs are Q/K/V followed by mean/rstd pairs for main Q, main K, encoder Q and encoder K.
BSND outputs are views of BNSD storage and may be noncontiguous. The eight statistics retain their original
layouts and are only valid for the corresponding training/norm modes. Inputs are normalized to contiguous
BSND inside the API without changing the kernel layout contract. Invalid parameters raise `ParametersInvalid`;
operator execution errors propagate unchanged.

For legacy BSND-input/BNSD-output calls, explicitly pass `output_layout="BNSD"`.
Omitting both layout arguments selects BSND input and output.

### split_qkv_norm_rope_concat

Fuses packed-QKV split, per-head Q/K RMSNorm, partial NeoX RoPE, tail concatenation, and an optional V copy into one Triton kernel. Q/K normalization and rotation use FP32 arithmetic and round back to the input dtype.

```python
from mindiesd import split_qkv_norm_rope_concat
```

The API is also available from `mindiesd.layers`. The `torch.ops.mindiesd.split_qkv_norm_rope_concat` operator allocates Q/K/V and provides fake/meta support; the Python wrapper retains the optional `v_out` zero-copy path.

```python
split_qkv_norm_rope_concat(
    qkv, q_weight, k_weight, cos_sin_cache, positions,
    *, num_heads, head_dim, rope_dim, eps=1e-5, validate_values=False, v_out=None, out_dtype=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
```

- `qkv`: `[T, 3*N*D]`; `q_weight`/`k_weight`: `[D]`; `cos_sin_cache`: `[maxPos, R]` containing `concat(cos, sin)` rows; `positions`: int32 `[T]`.
- `N in [1,128]`; `D in [96,256]` and divisible by 8; `R` is even and `R <= D`; `T=0` is valid.
- All tensors must share a device; `qkv`, weights, cache, and `v_out` must be contiguous; positions must be contiguous int32. Only bf16/fp16 on Ascend NPU are supported.
- Returns `(q_out, k_out, v_out)`, each `[T,N,D]`; the third value is `None` when `v_out=None`.
- `validate_values=False` by default so only metadata is checked; set it to `True` for debugging or boundary checks. Leave it disabled to avoid full-tensor scans and host synchronization on hot paths.
- 950PR&950DT products reference stack: CANN 9.2.1, torch_npu 2.10.0.post7, triton-ascend 3.6.0.post2. A6 requires an available Ascend 960DT.

---

### add_layer_norm

Fuses residual addition with LayerNorm and returns both the normalized output and the residual sum.

```python
from mindiesd import add_layer_norm
```

#### Function Signature

```python
add_layer_norm(
    x, residual, weight, bias,
    eps=1e-5,
    fused=True
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|x| `torch.Tensor` | Yes | - | Input tensor with 2 to 8 dimensions |
|residual| `torch.Tensor` | Yes | - | Residual tensor with the same shape, dtype, and device as `x` |
|weight| `torch.Tensor` | Yes | - | One-dimensional weight matching the last dimension of `x` |
|bias| `torch.Tensor` | Yes | - | One-dimensional bias with the same shape as `weight` |
|eps| `float` | No | `1e-5` | Finite positive value used for numerical stability |
|fused| `bool` | No | `True` | Uses the NPU fused operator when `True`; uses the PyTorch reference implementation when `False` |

`x`, `residual`, `weight`, and `bias` support `float16`, `bfloat16`, and `float32`. Fused mode only supports NPU tensors.

#### Return Value

`tuple[torch.Tensor, torch.Tensor]`: Returns the normalized output followed by `x + residual`. Both tensors have the same shape, dtype, and device as `x`.

#### Usage Example

```python
import torch
from mindiesd import add_layer_norm

x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
residual = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float16)
bias = torch.zeros(1024, device="npu", dtype=torch.float16)
out, residual_out = add_layer_norm(x, residual, weight, bias)
```

### add_rms_norm

Fuses residual addition with RMSNorm and returns both the normalized output and the residual sum.

```python
from mindiesd import add_rms_norm
```

#### Function Signature

```python
add_rms_norm(
    x, residual, weight,
    eps=1e-6,
    fused=True
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|x| `torch.Tensor` | Yes | - | Input tensor with 2 to 8 dimensions |
|residual| `torch.Tensor` | Yes | - | Residual tensor with the same shape, dtype, and device as `x` |
|weight| `torch.Tensor` | Yes | - | One-dimensional weight matching the last dimension of `x` |
|eps| `float` | No | `1e-6` | Finite positive value used for numerical stability |
|fused| `bool` | No | `True` | Uses the NPU fused operator when `True`; uses the PyTorch reference implementation when `False` |

`x`, `residual`, and `weight` support `float16`, `bfloat16`, and `float32`. Fused mode only supports NPU tensors.

#### Return Value

`tuple[torch.Tensor, torch.Tensor]`: Returns the normalized output followed by `x + residual`. Both tensors have the same shape, dtype, and device as `x`.

#### Usage Example

```python
import torch
from mindiesd import add_rms_norm

x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
residual = torch.randn_like(x)
weight = torch.ones(1024, device="npu", dtype=torch.float16)
out, residual_out = add_rms_norm(x, residual, weight)
```

### RMSNorm

RMS normalization fused operator, equivalent to T5LayerNorm. Focuses on the root mean square of the input tensor without computing the mean.

```python
from mindiesd import RMSNorm
```

#### Class Signature

```python
RMSNorm(hidden_size, eps=1e-6)
```

#### Constructor Parameters

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|hidden_size| `int` | Yes | - | Hidden layer dimension size |
|eps| `float` | No | `1e-6` | Numerical stability parameter |

#### forward Method

```python
forward(hidden_states, if_fused=True) -> torch.Tensor
```

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|hidden_states| `torch.Tensor` | Yes | - | Input tensor, with 2~8 dimensions |
|if_fused| `bool` | No | `True` | Whether to use NPU fused operator |

#### Usage Example

```python
import torch
from mindiesd import RMSNorm

norm = RMSNorm(1024, eps=1e-6).to(device="npu", dtype=torch.float16)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
out = norm(x)
```

### channel_rms_norm_act

Normalize a nonempty video tensor of shape `[N, C, T, H, W]` across channels at each
temporal and spatial position. The operator computes the mean square in FP32, multiplies
by the reciprocal square root of the mean square plus `eps`, then rounds to the input
dtype before applying the optional activation. It has no affine parameters.

```python
import torch
from mindiesd import channel_rms_norm_act, is_channel_rms_norm_act_supported

x = torch.randn(1, 128, 3, 16, 16, dtype=torch.bfloat16, device="npu")
with torch.no_grad():
    supported = is_channel_rms_norm_act_supported(x, 1e-8, "silu")
    y = channel_rms_norm_act(x, eps=1e-8, activation="silu", fused=None)
```

- `x` supports BF16, FP16 and FP32. Output shape, dtype and device match the input.
- `eps` defaults to `1e-8` and must be a positive finite float in FP32 range.
  `activation` accepts `None` (default), `"silu"` or `"relu"`.
- `fused=None` selects Triton-Ascend for eligible eager BF16 NPU inputs with gradients
  disabled, 64, 128, 256 or 512 channels and fewer than 2³¹ elements per sample.
  The kernel wrapper makes noncontiguous inputs contiguous. Other valid calls use PyTorch.
- `fused=True` requires the fused path and raises if unavailable. `fused=False` forces
  PyTorch. Kernel execution errors propagate to the caller.

### group_norm_silu

With `fused=True`, combines GroupNorm and SiLU into one TorchNPU fused operator call. It is intended for channel-first tensors such as NCHW.

```python
from mindiesd import group_norm_silu
```

#### Function Signature

```python
group_norm_silu(input, weight, bias, group, eps=1e-5, fused=True) -> torch.Tensor
```

`weight` and `bias` may be `None`. The input rank must be 2 to 8, and its channel dimension (dimension 1) must be divisible by `group`. Supported dtypes and devices depend on the installed TorchNPU/CANN versions. The default `fused=True` requires an NPU; `fused=False` uses PyTorch GroupNorm followed by SiLU.

#### Usage Example

```python
import torch
from mindiesd import group_norm_silu

x = torch.randn(2, 320, 32, 32, device="npu", dtype=torch.float16)
weight = torch.ones(320, device="npu", dtype=x.dtype)
bias = torch.zeros(320, device="npu", dtype=x.dtype)
out = group_norm_silu(x, weight, bias, group=32, eps=1e-5)
```

When using `torch.compile(..., backend=MindieSDBackend())`, the compiler backend automatically fuses supported `GroupNorm → SiLU` graph patterns.

### dist_group_norm

Applies global GroupNorm to spatial shards in image or video VAEs. Each rank exchanges only the FP32 mean, centered sum of squares, and element count for each sample and group. One all-gather supplies the statistics for a count-weighted merge. Each rank returns its normalized local shard.

#### Function Signature

```python
def dist_group_norm(
    x, num_groups, weight, bias, eps, activation="identity",
    device_group=None, local_only=False, layout="NHWC", output_dtype=None,
    *, communication_guard=contextlib.nullcontext, activation_dtype=None,
) -> torch.Tensor: ...
```

| Parameter | Description |
| --- | --- |
| `x`, `layout` | A nonempty BF16, FP16, or FP32 input in `NCHW`, `NCTHW`, or `NHWC` layout. The default is `NHWC`. |
| `num_groups`, `eps` | A positive group count that divides the channel count. Use the epsilon of the GroupNorm layer being replaced. |
| `weight`, `bias` | Independently optional. When supplied, each is a BF16, FP16, or FP32 vector of shape `[C]` on the input device. |
| `device_group` | Process group for the spatial shards. Defaults to the global process group. Pass the spatial group explicitly when combining with other forms of parallelism. |
| `local_only` | Set to `True` to use local statistics for independent tiles. The operator also uses local statistics before distributed initialization or with a single-rank group. |
| `activation`, `activation_dtype` | `"identity"` applies GroupNorm alone. `"swish"` applies SiLU after the affine transform. The affine result can be rounded to `activation_dtype` before SiLU, and defaults to FP32. Pass `activation_dtype=x.dtype` to match the rounding order of BF16 GroupNorm followed by SiLU in a VAE. |
| `output_dtype` | Output dtype, which defaults to the input dtype. Accepts BF16, FP16, or FP32. The output has the shape, layout, and device of the local input. |
| `communication_guard` | Optional context manager factory that receives the stage name `"group norm statistics"` and wraps the all-gather. |

All ranks in the group must call in the same order and hold every channel of the same batch, with matching sample order and group count. Spatial shards may have different sizes. They must be disjoint and together cover the spatial domain to normalize. Exclude padding and convolution halos before calling.

This API is for inference. The NPU path uses Ascend Triton when available, and the CPU path uses PyTorch. The shared Triton implementation covers Ascend 910B3 and 950DT. Eligible small and medium BF16 NCHW shards on two Ascend 950 ranks merge the rank statistics in the apply kernel.

#### Usage Example

Save this script as `distgn_example.py` and run `torchrun --standalone --nproc-per-node=2 distgn_example.py` on two visible NPUs on the same host. The two ranks hold four and three rows respectively.

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from mindiesd import dist_group_norm

rank = int(os.environ["LOCAL_RANK"])
torch_npu.npu.set_device(rank)
device = torch.device("npu", rank)
dist.init_process_group("hccl")

try:
    generator = torch.Generator().manual_seed(42)
    full = torch.randn(1, 128, 7, 16, generator=generator)
    x = full.tensor_split(2, dim=2)[rank].contiguous().to(device, torch.bfloat16)
    weight = torch.ones(128, device=device, dtype=x.dtype)
    bias = torch.zeros_like(weight)
    with torch.inference_mode():
        out = dist_group_norm(
            x, 32, weight, bias, 1e-6,
            layout="NCHW", device_group=dist.group.WORLD,
            activation="swish", activation_dtype=x.dtype,
        )
finally:
    dist.destroy_process_group()
```

### fast_layernorm

High-performance LayerNorm fused operator, supports multiple computation precision modes.

```python
from mindiesd import fast_layernorm
```

#### Function Signature

```python
fast_layernorm(
    norm, x,
    impl_mode=0,
    fused=True
) -> torch.Tensor
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|norm| `torch.nn.LayerNorm` | Yes | - | PyTorch LayerNorm instance |
|x| `torch.Tensor` | Yes | - | Input tensor, 3D, layout `[B,S,H]` |
|impl_mode| `int` | No | `0` | Computation mode: `0` high precision, `1` high performance, `2` float16 mode (only available when all inputs are float16) |
|fused| `bool` | No | `True` | Whether to use fused operator, falls back to standard `torch.nn.LayerNorm` computation when `False` |

#### Return Value

`torch.Tensor`: LayerNorm computation result, shape matches input `x`.

#### Usage Example

```python
import torch
import torch.nn as nn
from mindiesd import fast_layernorm

norm = nn.LayerNorm(1024, eps=1e-5).to(device="npu", dtype=torch.float16)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)

out = fast_layernorm(norm, x, impl_mode=0, fused=True)
```

### layernorm_scale_shift

Adaptive LayerNorm (AdaLayerNorm) fused operator, adds adaptive scaling and shifting on top of LayerNorm.

Formula: `out = layernorm(x) * (1 + scale) + shift`

```python
from mindiesd import layernorm_scale_shift
```

#### Function Signature

```python
layernorm_scale_shift(
    layernorm, x, scale, shift,
    fused=True
) -> torch.Tensor
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|layernorm| `torch.nn.LayerNorm` | Yes | - | PyTorch LayerNorm instance |
|x| `torch.Tensor` | Yes | - | Input tensor, 3D, layout `[B,S,H]` |
|scale| `torch.Tensor` | Yes | - | Adaptive scaling parameter, 2D `[B,H]` or 3D `[B,1,H]` |
|shift| `torch.Tensor` | Yes | - | Adaptive shifting parameter, 2D `[B,H]` or 3D `[B,1,H]` |
|fused| `bool` | No | `True` | Whether to use fused operator |

#### Return Value

`torch.Tensor`: AdaLayerNorm computation result, shape matches input `x`.

#### Usage Example

```python
import torch
import torch.nn as nn
from mindiesd import layernorm_scale_shift

norm = nn.LayerNorm(1024, eps=1e-5).to(device="npu", dtype=torch.float16)
x = torch.randn(2, 4096, 1024, device="npu", dtype=torch.float16)
scale = torch.randn(2, 1024, device="npu", dtype=torch.float16)
shift = torch.randn(2, 1024, device="npu", dtype=torch.float16)

out = layernorm_scale_shift(norm, x, scale, shift, fused=True)
```

#### Constraints

- The last dimension of `x` must equal the last dimension of `scale` and `shift`.
- If `scale` or `shift` is a 3D tensor, its second dimension must be 1 or equal to the second dimension (sequence length) of `x`.

### rms_norm_indexed_scale_shift_dynamic_mx_quant

Fused RMSNorm, indexed AdaLN affine and dynamic MX (Microscaling) quantization (DynamicMxQuant): merges the three AdaLN block steps (normalization, adaptive modulation, and quantization) into a single call that emits the quantized activation and its block scales.

Formula:

1. `x_norm = rms_norm(x, weight, eps)`
2. `fused = x_norm * (1 + scale[indices]) + shift[indices]`
3. `y, mxscale = dynamic_mx_quant(fused, dst_type, block_size=32)`

On the single-kernel path, the modulation result stays in registers and is consumed directly by quantization. On the two-stage path, the result is written to a temporary HBM tensor and then read by the quantizer. Both paths return only the quantized values `y` and block scales `mxscale`. Call `rms_norm_indexed_scale_shift` when the floating-point activation itself is required.

```python
from mindiesd import rms_norm_indexed_scale_shift_dynamic_mx_quant
```

#### Function Signature

```python
rms_norm_indexed_scale_shift_dynamic_mx_quant(
    x, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn"
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|x| `torch.Tensor` | Yes | - | Input activation, 2D `[rows, hidden]`, `bfloat16` or `float16` |
|weight| `torch.Tensor` | Yes | - | RMSNorm weight, 1D `[hidden]`, same dtype as `x` |
|shift| `torch.Tensor` | Yes | - | Indexed AdaLN shift, 2D `[conditions, hidden]`, same dtype as `x` |
|scale| `torch.Tensor` | Yes | - | Indexed AdaLN scale, 2D `[conditions, hidden]`, same dtype as `x` |
|indices| `torch.Tensor` | Yes | - | Per-row condition index, 1D `[rows]`, `int32` or `int64` |
|eps| `float` | No | `1e-6` | Finite positive value added to the RMSNorm variance |
|dst_type| `str` | No | `"float8_e4m3fn"` | MX output type: `"float8_e4m3fn"`, `"float8_e5m2"`, `"float4_e2m1fn_x2"` or `"float4_e1m2fn_x2"`; aliases `"float4_e2m1"` and `"float4_e1m2"` are also accepted |

#### Return Value

Returns a tuple `(y, mxscale)`:

| Value | Type | Description |
|--------|------|------|
|y| `torch.Tensor` | Quantized result. `[rows, hidden]` for FP8 output; packed `uint8` of `[rows, hidden // 2]` for FP4 output |
|mxscale| `torch.Tensor` | `float8_e8m0fnu` block scale of 32 elements per group, shape `[rows, ceil(groups / 2), 2]` |

#### Usage Example

```python
import torch
from mindiesd import rms_norm_indexed_scale_shift_dynamic_mx_quant

rows, hidden, conditions = 1024, 2048, 8
x = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
weight = torch.randn(hidden, device="npu", dtype=torch.bfloat16)
shift = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
scale = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
indices = torch.randint(0, conditions, (rows,), device="npu", dtype=torch.int32)

y, mxscale = rms_norm_indexed_scale_shift_dynamic_mx_quant(
    x, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
)
```

#### Constraints

- `x` must be 2D; `weight` must be 1D with length `hidden`; `shift` and `scale` must both have shape `[conditions, hidden]` with `conditions > 0`.
- `x`, `weight`, `shift` and `scale` must share the same dtype, either `bfloat16` or `float16`; `indices` supports `int32`/`int64`, must have shape `[rows]`, and every value must satisfy `0 <= index < conditions`.
- Invalid indices are rejected on the device and reported as a device error on the next NPU synchronization. The operator does not introduce a host synchronization for index-range validation.
- All inputs must live on the same device.
- `dst_type` must be one of the four values above; MXFP4 output requires an even `hidden` size.
- Requires an Ascend NPU environment where Triton is available.

### indexed_gate_rms_norm_scale_shift_dynamic_mx_quant

Fuses indexed gate residual, RMSNorm, indexed AdaLN affine and dynamic MX (Microscaling) quantization (DynamicMxQuant): merges the gate residual, normalization, adaptive modulation and quantization into a single call.

Formula:

1. `updated = residual + gate[indices] * branch`
2. `modulated = rms_norm(updated, weight, eps) * (1 + scale[indices]) + shift[indices]`
3. `y, mxscale = dynamic_mx_quant(modulated, dst_type, block_size=32)`

```python
from mindiesd import indexed_gate_rms_norm_scale_shift_dynamic_mx_quant
```

#### Function Signature

```python
indexed_gate_rms_norm_scale_shift_dynamic_mx_quant(
    residual, gate, branch, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|residual| `torch.Tensor` | Yes | - | Input residual, 2D `[rows, hidden]`, `bfloat16` or `float16` |
|gate| `torch.Tensor` | Yes | - | Gate weight, 2D `[conditions, hidden]`, same dtype as `residual` |
|branch| `torch.Tensor` | Yes | - | Branch activation, 2D `[rows, hidden]`, same dtype as `residual` |
|weight| `torch.Tensor` | Yes | - | RMSNorm weight, 1D `[hidden]`, same dtype as `residual` |
|shift| `torch.Tensor` | Yes | - | Indexed AdaLN shift, 2D `[conditions, hidden]`, same dtype as `residual` |
|scale| `torch.Tensor` | Yes | - | Indexed AdaLN scale, 2D `[conditions, hidden]`, same dtype as `residual` |
|indices| `torch.Tensor` | Yes | - | Per-row condition index, 1D `[rows]`, `int32` or `int64` |
|eps| `float` | No | `1e-6` | Finite positive value added to the RMSNorm variance |
|dst_type| `str` | No | `"float8_e4m3fn"` | MX output type: `"float8_e4m3fn"`, `"float8_e5m2"`, `"float4_e2m1fn_x2"` or `"float4_e1m2fn_x2"`; aliases `"float4_e2m1"`, `"float4_e2m1fn"`, `"float4_e1m2"` and `"float4_e1m2fn"` are also accepted |

#### Return Value

Returns a tuple `(y, mxscale)`:

| Value | Type | Description |
|--------|------|------|
|y| `torch.Tensor` | Quantized result. `[rows, hidden]` for FP8 output; packed `uint8` of `[rows, hidden // 2]` for FP4 output |
|mxscale| `torch.Tensor` | `float8_e8m0fnu` block scale of 32 elements per group, shape `[rows, ceil(groups / 2), 2]` |

#### Usage Example

```python
import torch
from mindiesd import indexed_gate_rms_norm_scale_shift_dynamic_mx_quant

rows, hidden, conditions = 1024, 2048, 8
residual = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
gate = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
branch = torch.randn(rows, hidden, device="npu", dtype=torch.bfloat16)
weight = torch.randn(hidden, device="npu", dtype=torch.bfloat16)
shift = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
scale = torch.randn(conditions, hidden, device="npu", dtype=torch.bfloat16)
indices = torch.randint(0, conditions, (rows,), device="npu", dtype=torch.int32)

y, mxscale = indexed_gate_rms_norm_scale_shift_dynamic_mx_quant(
    residual, gate, branch, weight, shift, scale, indices,
    eps=1e-6,
    dst_type="float8_e4m3fn",
)
```

#### Constraints

- `residual` and `branch` must share the same 2D shape `[rows, hidden]`; `gate`, `shift` and `scale` must share the same 2D shape `[conditions, hidden]`; `weight` must be 1D with length `hidden`.
- `residual`, `gate`, `branch`, `weight`, `shift` and `scale` must share the same dtype, `bfloat16` or `float16`; `indices` supports `int32`/`int64` and must contain exactly `rows` values.
- All inputs must live on the same device.
- `dst_type` must be one of the values above; MXFP4 output requires an even `hidden` size.
- Requires an Ascend NPU environment where Triton is available.
- The operator picks, per input shape, either the single-kernel fused implementation or the Triton modulation kernel followed by `npu_dynamic_mx_quant`; both are byte-exact. Once Triton supports the AscendC quantization instructions, all shapes use the fused implementation.

### get_activation_layer

Get an activation function instance of the specified type. Some activation functions provide NPU-accelerated versions.

```python
from mindiesd import get_activation_layer
```

#### Function Signature

```python
get_activation_layer(act_type: str) -> nn.Module
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
|act_type| `str` | Yes | - | Activation function name, case-insensitive |

#### Supported Activation Functions

| Name | Implementation | Description |
|------|----------|------|
|"swish"| `nn.SiLU` | Swish activation function |
|"silu"| `nn.SiLU` | SiLU activation function (equivalent to swish) |
|"mish"| `nn.Mish` | Mish activation function |
|"gelu"| `GELU` | Standard GELU |
|"relu"| `nn.ReLU` | ReLU activation function |
|"gelu-tanh"| `GELU(approximate="tanh")` | Tanh-approximated GELU |
|"gelu-fast"| `GELU(approximate="fast")` | Fast GELU, accelerated using NPU's `npu_fast_gelu` operator |

#### Return Value

`nn.Module`: Instance of the corresponding activation function.

#### Usage Example

```python
from mindiesd import get_activation_layer

act = get_activation_layer("gelu-fast")
out = act(hidden_states)
```

### transpose_dynamic_quant

Fused transpose and dynamic quantization operator, equivalent to the `Transpose + DynamicQuantV2 + Transpose` small-op chain: per-group symmetric dynamic quantization along the quantization axis, producing FP8 quantized output and per-group scales. Both transposes are folded into index arithmetic with no extra transpose copies.

```python
from mindiesd import transpose_dynamic_quant
```

#### Function Signature

```python
transpose_dynamic_quant(
    x, smooth_scales, axis
) -> tuple[torch.Tensor, torch.Tensor]
```

#### Parameter Description

| Parameter | Type | Required | Default | Description |
|------|------|------|--------|------|
| `x` | `torch.Tensor` | Yes | - | Input tensor, ND, `float16` or `bfloat16`, at least 2 dims |
| `smooth_scales` | `torch.Tensor` / `None` | Yes | - | Smoothing scales; `None` means unused. Must be 1-D with length equal to the quant axis length `x.shape[axis]`, multiplied element-wise along that axis (aligned with the official `aclnnDynamicQuantV2` `smoothScalesOptional` constraint); dtype must match `x` and must be on the same device as `x` |
| `axis` | `int` | Yes | - | Quantization axis (the reduction axis for max); any axis is supported (negative axes included) |

#### Return Value

`tuple[torch.Tensor, torch.Tensor]`:

- `y`: quantized output, `float8_e4m3fn`; shape and layout are identical to `x`
- `scale`: per-group scales, `float32`, shape is `x` without the `axis` dim

#### Usage Example

```python
import torch
from mindiesd import transpose_dynamic_quant

x = torch.randn(14, 224905, 128, device="npu", dtype=torch.bfloat16)
y, scale = transpose_dynamic_quant(x, None, 1)
# y: [14, 224905, 128] float8_e4m3fn (same layout as x)
# scale: [14, 128] float32
```

#### Constraints

- The input tensor must reside on an Ascend NPU, with no more than 2^31 - 1 elements (int32 index limit)
- `smooth_scales` must be on the same device as `x`
- Quantization formula: `scale = max(|x * smooth|) / 448`, `y = fp8_rn(x * smooth / scale)`; the product is evaluated in fp32 and the quotient is cast to fp8_e4m3fn with a single RN rounding, bit-identical to `aclnnDynamicQuantV2`; all-zero groups output `scale = 0` and `y = 0`
- The operator requires Triton-Ascend; calls raise `RuntimeError` directly when the environment is unavailable — there is no CPU fallback implementation

#### Semantics

`smooth_scales` must be 1-D with length equal to the quant axis length (`x.shape[axis]`) and is multiplied element-wise along that axis — consistent with the official `aclnnDynamicQuantV2` constraint on `smoothScalesOptional` (1-D, matching the last dim of the DQ input, which corresponds to the original quantization axis in this fused chain). Each element is multiplied by its own smooth coefficient before the per-group absolute max produces `scale`, so coefficients vary along the quant axis index. This convention holds for any `axis` without special-casing.

### Linear

This version of `mindiesd` does not export `Linear`. Use `torch.nn.Linear`, which has no `op_type` argument.

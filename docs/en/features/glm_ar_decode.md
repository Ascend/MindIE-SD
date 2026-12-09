# GLM-Image-2 single-token decode

`mindiesd.glm_ar_decode` exposes seven Triton operations for the autoregressive decoder on Ascend 950. Each call processes one token. The caller owns expert computation, the attention matrix products and the compressed KV cache. Select this path using the availability check and retain the model's existing implementation on other devices.

```python
from mindiesd import glm_ar_decode

if glm_ar_decode.is_npu_triton_ar_available():
    logits = glm_ar_decode.npu_triton_router_m1_gemv(x, router_weight)
    expanded, counts, weights = glm_ar_decode.npu_triton_moe_m1_route(
        logits, expert_bias, x, top_k=4, scaling_factor=routed_scaling_factor
    )
```

All input tensors must be on the same NPU. The function names below share the prefix `npu_triton_`.

| Function | Inputs and observable result |
| --- | --- |
| `router_m1_gemv` | Projects one hidden vector `[1, H]` against expert weights `[E, H]` and returns FP32 logits `[1, E]`. |
| `moe_m1_route` | Ranks experts by sigmoid score plus bias. Returns `K` copies of the hidden vector, an int64 count (zero or one) per expert and FP32 weights in ascending expert-ID order. Weights are computed from the unbiased sigmoid scores. |
| `moe_m1_finalize` | Weights the `[K, H]` expert results, adds the shared expert output in FP32 and returns `[1, H]` in the expert output dtype. |
| `masked_softmax` | Applies one additive mask of width `L` to every head of `[heads, L]`, computes softmax in FP32 and returns the scores' dtype. An entirely masked row produces NaNs. |
| `mla_m1_qkv_norm_krope_scatter` | Splits the packed latent projection, RMS-normalizes Q and KV, applies interleaved RoPE to K, and writes one compressed cache row in place. Returns the normalized query. |
| `mla_m1_extract_qnope` | Extracts the non-rotary prefix of each projected query head into a contiguous `[1, heads, nope_dim]` tensor. |
| `mla_m1_pack_qfull_rope` | Concatenates the absorbed query and the interleaved rotary query suffix into `[heads, kv_rank + rope_dim]`. |

For cache writes, supply contiguous storage of shape `[capacity, kv_rank + rope_dim]` and one device-resident int32 or int64 slot index. A slot outside the cache leaves every row unchanged and the operator still returns the normalized query. The rotary width must be even. Warm up the selected shapes before capturing an NPU graph.

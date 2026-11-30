# Video VAE QBMM + SwiGLU

`mindiesd.layers._custom_ops.eagle_quant_batch_matmul_swiglu_vae` fuses INT8 matrix multiplication, FP32 dequantization and bias, FP16 projection rounding, and FP32 SwiGLU into one operator. It returns FP16 values with half the projection's channels. The existing `eagle_quant_batch_matmul_swiglu` entry continues to reject bias.

The input contract on Ascend 910B is:

| Input | Contract |
| --- | --- |
| `x1` | Contiguous INT8 ND activation, effective shape `[batch, M, K]` |
| `x2` | Contiguous INT8 ND or FRACTAL_NZ weight, effective shape `[batch, K, N]` |
| `scale` | FP32 `[N]` per-channel scale |
| `bias` | Required FP32 `[N]` bias |
| `pertoken_scale` | Required FP32 `[M]` activation scale |
| `output_dtype` | FP16; `None` also selects FP16 |
| `offset`, `group_size` | `None`, `0` |

All inputs must share one NPU. N must be positive and even; NZ weights additionally require N/2 aligned to 16. NZ weights use physical `[N,K]` dimensions and `transpose_x2=True`; pack the weight once on NPU with `torch_npu.npu_format_cast(weight, 29)`. After CPU residency restores ND weights, pack them again before reuse. Batch dimensions support equal batches or whole-matrix broadcasting.

The operator preserves the numerical boundary of `npu_quant_matmul(..., bias=bias, output_dtype=torch.float16)` followed by `npu_swiglu(..., dim=-1)`: add the bias after channel and token scaling, round each projected channel to FP16, promote to FP32 for SwiGLU, then round the result to FP16. Removing the intermediate rounding changes the computation. This contract describes fusion of an already quantized projection; INT8 quantization itself is not equivalent to the original floating-point linear.

For M up to 256, the entry calls the native quantized matmul and SwiGLU to retain CANN's scale multiplication order. Larger M uses the fused kernel. Small-M and boundary cases are included in the device regression suite.

Rebuild both the plugin and the `eagle_quant_batch_matmul_swiglu` OPP from the same revision. A plugin alone does not update the installed kernel. Run the standalone device tests with a physical device ID:

```shell
MINDIE_TEST_DEVICE_ID=15 python -m pytest --test-mode NPU -q tests/ops/qbmm_swiglu_vae/test_qbmm_swiglu_vae.py
```

The tests compare the fused result bit for bit with the split native operators for ND/NZ weights, M tails, distinct channel scales, and the Video VAE projection shape. CPU shape and input contracts are covered by `tests/UT/layers/test_qbmm_swiglu_vae_fake.py`.

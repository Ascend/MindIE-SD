# Issue 262: Dequant + Matmul

## Interface and boundary

MindIE-SD exposes dequantized output through `torch_npu.npu_weight_quant_batchmatmul`. The W8A16
path consumes an INT8 weight, an antiquant scale, an optional antiquant offset, and bias. The useful
fusion boundary is weight dequantization inside matmul, avoiding a full floating-weight
intermediate in global memory. Dequantization precedes multiplication; K-group scales
cannot generally be applied once to the final accumulator.

For the W8A16 contract exercised here, the reference is:

```text
Y = cast_D(X @ ((W_q + antiquant_offset) * antiquant_scale) + bias)
```

Antiquant scales are per tensor, per output channel, or per group; the group dimension is expanded
over K. Offsets follow the same layout and are added to the INT8 weight before scaling. These
parameters are distinct from dynamic activation scales and quantized bias in W8A8 paths.
An integer zero-point `z` maps to `antiquant_offset = -z`. Group values use
`[K / group_size, N]`, and channel values use `[N]`. The reference rounds the
dequantized weight to the activation dtype before its high-precision matmul.
BF16 bias uses FP32; FP16 bias uses FP16. Validation is tolerance-based.

## Validation

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pytest -q research/quantization/issue-262-dequant-matmul/test_dequant_matmul_contract.py
python research/quantization/issue-262-dequant-matmul/benchmark_dequant_matmul.py
```

Use an installed Torch/TorchNPU environment from this worktree. The formula is checked
against materialized dequantization. The benchmark compares explicit dequantization,
cached floating weights and `npu_weight_quant_batchmatmul` with matched inputs.
A 3% margin is a decision threshold, not proof of statistical significance.

The real-device extension `research/quantization/issue-262-dequant-matmul/test_dequant_matmul_contract.py` exercises
`npu_weight_quant_batchmatmul` on 910B with FP16/BF16, per-tensor/per-channel/per-group scales,
optional offsets, both contiguous and transposed layouts, and bias. The 24 cases passed on
2026-09-09. This validates the documented
W8A16 dequantization contract and layout of the existing API. No new kernel is claimed.
The 2026-09-10 rerun produced `24 passed in 8.72s` on the allocated 910B4 device.

## Benchmark evidence

`research/quantization/issue-262-dequant-matmul/benchmark_dequant_matmul.py` used seed 262, CANN 9.1.0, 910B4, five warmups,
and 20 synchronized samples. The latest rerun retained the same ordering: for FP16 at 16x512x512,
explicit/pre-dequantized/fused medians were `0.1319/0.0667/0.0904 ms`; max absolute error was
`0.00390625`. Historical medians (ms) were 0.133/0.068/0.095 at 16x512x512,
0.144/0.079/0.111 at 128x2048x2048, and 0.180/0.111/0.143 at 1024x2048x2048 for explicit
dequant+MM, pre-dequantized MM, and the fused API respectively. The API saves 20--29% versus
materializing weights each call, but is slower than retaining pre-dequantized weights; this is not
an end-to-end model claim. The fused API remains faster than materializing weights each call but
slower than retaining pre-dequantized weights.

## Decision

The latest complete rerun on 2026-09-10 (archived from the original `!611` run on
Ascend 910B4) produced these medians (ms), superseding the historical measurements above:

| M,K,N | Dtype | Explicit | Cached floating | Fused | Max absolute error |
| --- | --- | --- | --- | --- | --- |
| 16,512,512 | FP16 | 0.1201 | 0.0636 | 0.0828 | 0.00390625 |
| 16,512,512 | BF16 | 0.1266 | 0.0644 | 0.0848 | 0.03125 |
| 128,2048,2048 | FP16 | 0.1294 | 0.0664 | 0.0962 | 0.00390625 |
| 128,2048,2048 | BF16 | 0.1261 | 0.0643 | 0.0960 | 0.0078125 |
| 1024,2048,2048 | FP16 | 0.1616 | 0.0995 | 0.1324 | 0.0078125 |
| 1024,2048,2048 | BF16 | 0.1626 | 0.0996 | 0.1297 | 0.03125 |

Fused medians are about 18--33% lower than per-call materialization in this run.
The benchmark emits all samples and weight bytes, but does not measure allocator
peak or model latency. Timing covers channel scales without offset/bias and cannot
be generalized to all correctness-test combinations.

Recommend the existing W8A16 API at a quantized Linear weight-dequantization boundary
when avoiding persistent floating weights is useful. Preserve scale layout, additive
offset semantics, bias dtype and output rounding. Cached floating weights are a faster
alternative in these cases when memory permits. These measurements support conditional
integration, not unconditional enablement or a new automatic graph rewrite.

Environment: Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Torch 2.9.0,
TorchNPU 2.9.0, MindIE-SD baseline `ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.

## Alternative API audit

The installed TorchNPU also exposes `npu_quant_matmul_dequant`, which would be a
candidate for INT8 activation + INT8 weight dequantization in one operation.
Calling it with the documented tensor contract on this Ascend 910B4 returns
ACL error `161002`: support for Ascend910B is not implemented. It is therefore
not a usable replacement in this environment; the existing
`npu_weight_quant_batchmatmul` remains the only validated 910B W8A16 path.

## Real-model weight validation

ModelScope provided `Qwen2.5-0.5B-Instruct-GPTQ-Int8` was downloaded to
`/workspace/models/Qwen2.5-0.5B-Instruct-GPTQ-Int8` (611 MB). Its GPTQ packed
`qweight/qzeros/scales` tensors were unpacked for the first layer's
`model.layers.0.mlp.down_proj` (`K=4864`, `N=896`, group size 128), then passed
through the same `npu_weight_quant_batchmatmul` W8A16 interface. On Ascend 910B4,
the NPU output was finite and matched the materialized dequantization reference.
With the already dequantized floating weight cached, the plain Matmul median was
0.0753 ms and the fused operator median was 0.1127 ms for this small batch; the
fused path trades some latency for avoiding persistent floating-weight storage.

The archived historical numbers below came from the original `!611` run on Ascend
910B4 (before post-review alignment of `qwen_gptq_w8a16_probe.py` to round `dequant`
to `x.dtype` before the FP32 reference matmul per the interface contract above, so
those historical error figures include the FP16 weight-rounding difference). Re-running
the updated probe on 910B4 evaluates against the aligned `dequant.to(x.dtype).float()`
reference.

```text
max_abs_error: 0.0015132427215576172
mean_abs_error: 0.00028408723301254213
reference_norm: 53.56647872924805
output_norm: 53.565616607666016
cached_float_median_ms: 0.0753249041736126
fused_median_ms: 0.11267000809311867
```

Reproduce with (pass `--model-path` or set `QWEN_GPTQ_MODEL_PATH` if the checkpoint is
stored elsewhere):

```bash
python research/quantization/issue-262-dequant-matmul/qwen_gptq_w8a16_probe.py
```

This is a real checkpoint layer validation and confirms the GPTQ weight scales and
grouped antiquant offsets can reach the fused operator. It is intentionally a
single-layer model-weight probe, not a full autoregressive generation benchmark;
the downloaded GPTQ packing requires a model-specific loader before replacing an
entire Transformers model.

## Closeout

本 Issue 已完成 W8A16 反量化乘法的接口、布局、误差和性能验证。真实 GPTQ
层验证通过；合成形状的融合 API 相比每次物化浮点权重降低约 18%～33%，但不快于长期
缓存浮点权重，故结论为有条件接入，不做无条件图重写或端到端加速声明。

# Issue 258: Conv2D Quantization Fusion

## Decision

The direct `aclnnQuantConvolution` candidate is functionally usable through a
depth-one Conv3D adapter on the tested 910B/CANN 9.1 environment. The adapter
supplies the required NCDHW metadata, bias, and output-padding array, then
removes the depth dimension. It preserves the Conv2D shape and numerics as a
research probe, although A/B benchmarking shows the depth-one adapter is slower
than the floating baseline on the tested shape due to adapter and ACL metadata
overhead and should not be enabled by default. For positive speedup, TorchNPU's
native NCHW `torch_npu.npu_quant_conv2d` path is the viable candidate for
further VAE evaluation. The issue-level candidate, consistency validation and
synchronized performance measurement are complete; full VAE integration remains
a separate promotion gate before enabling any quantized Conv2D path by default.

## Candidate insertion point

The best model-level candidate is the first 3x3 convolution in VAE encode or
the final 3x3 convolution in VAE decode, immediately after activation quantize
and before the next convolution. The fused boundary must carry per-output-
channel scale and bias. SiLU/GELU must consume the dequantized floating result;
the activation cannot be applied to INT8 codes. NCHW/NHWC conversion must be
measured inside the candidate, not omitted from timing.

## Source contract

The CANN 9.1 `aclnnQuantConvolution` header and ops-nn documentation specify:

- input and weight: INT8/FP8/HIFLOAT8, NCHW/NCDHW depending on product;
- bias: BF16/FP16/FP32/INT32;
- scale: per-output-channel FP32/INT64/UINT64;
- offset is unsupported and `offsetx` must be zero;
- output is floating for INT8 input;
- on A2/A3, the documented direct `aclnnQuantConvolution` C-API constraints
  reject NCHW and require the 3D form (whereas TorchNPU's higher-level
  `torch_npu.npu_quant_conv2d` with `npu_trans_quant_param` executes NCHW
  directly, as measured in the native NCHW section below).

## Reproducible validation

Run from the repository root in an environment with MindIE-SD and `torch_npu`
installed:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q research/quantization/issue-258-conv2d-quant/test_conv2d_quant_contract.py
```

Historical result on Ascend 910B4, logical `npu:0`, CANN 9.1.0, Torch 2.9.0 and
TorchNPU 2.9.0 (for the original 5-test suite prior to adding the non-zero
per-channel bias and `stride=2` NPU adapter tests in this archive revision; no
new NPU rerun was executed for this archive revision):

```text
5 passed in 18.32s
```

The archived test suite covers the Conv2D reference shape, per-channel scale,
bias and SiLU boundary, zero-point handling around padding, and the direct ACL
call for zero/empty bias, non-zero per-channel bias, and `stride=2`. The NPU
adapter tests compare the returned FP16/BF16 tensor against the materialized
floating Conv2D reference with dtype-specific tolerances and verify finite
outputs and expected shapes (`[1, 16, 9, 11]` for `stride=1` and
`[1, 16, 5, 6]` for `stride=2`). CPU simulation is not presented as NPU
performance.

## Performance and feasibility

The reproducible warm-cache benchmark is:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/quantization/issue-258-conv2d-quant/benchmark_conv2d_quant.py --repeats 10
```

On Ascend 910B4, with input `[1, 16, 64, 64]`, INT8 weights `[16, 16, 3, 3]`
and FP16 output, 10 synchronized samples produced median `0.67157 ms` and
minimum `0.64867 ms`. This includes the depth unsqueeze/squeeze, ACL metadata
creation and synchronization, so it is a complete adapter-call measurement,
not an isolated kernel duration. A VAE quality comparison remains before
production enablement. The 950 resource in discussion 289 cannot establish
910B Conv2D model behavior, and no 950 result is claimed.

## Recommendation

Keep the adapter behind an explicit research boundary until VAE-level quality
and performance gates are complete. This is an operator-level implementation
and validation, not a claim that the issue is fully accepted.

## 前后 A/B（910B4）

相同输入、权重和 per-channel scale 下，浮点 `conv2d` 基线（含反量化）中位
**0.274465 ms**，Conv3D adapter 融合路径中位 **0.666685 ms**，输出最大
绝对误差 **0.0**。adapter 慢约 **142.9%**，主要来自 depth 扩展、ACL 元数据
创建和同步开销；当前形状不建议默认启用，需等待原生 2D kernel 或更大 VAE
形状复测。

## 接入边界

当前实现仅用于研究探针和契约测试，不接入默认推理路径。后续若要恢复
性能优化，应提供原生 NCHW Conv2D 量化 kernel，或将 ACL tensor/array
元数据与 workspace 做按 shape 缓存，并在真实 VAE block 上重新完成 A/B；
在此之前启用 adapter 会造成可测的回归。

## 原生 NCHW QuantConv2D 正优化

TorchNPU 的 `npu_quant_conv2d` 配合 `npu_trans_quant_param` 可直接执行 NCHW
量化卷积。`[1,128,64,64]` A/B：基线 **0.25744 ms**，原生路径 **0.24402 ms**，
提升 **5.21%**，最大绝对误差 **0.0078125**；相比 Conv3D adapter 降低约 **66.4%**。

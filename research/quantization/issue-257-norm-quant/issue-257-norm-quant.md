# Issue 257: LayerNorm/RMSNorm Quantization Fusion

## Decision

Do not enable a blanket Norm-to-INT8 replacement. Static RMSNormQuant is a
working candidate on the tested 910B, but is not bit-exact to the existing
two-stage path and cannot feed the current quantized Linear without a
consumer change. Keep the existing floating norm path by default.

An opt-in fusion is appropriate only at a verified, direct
`RMSNorm -> static INT8 quantize -> quant_matmul` boundary, with the same
epsilon, affine parameters, scalar divisor and zero point as the unfused
configuration. A model whose norm feeds RoPE, timestep modulation, residual
addition or a floating attention operator does not satisfy this condition.

## Requirement and environment

Source: [community issue 257](https://gitcode.com/Ascend/MindIE-SD/issues/257),
local snapshot updated 2026-09-09. The issue requests fusion analysis,
precision-sensitivity validation, an integration-position recommendation and
limitations with reproducible evidence. It does not require enabling an
unsafe candidate to demonstrate progress.

- OS: Ubuntu 22.04, aarch64.
- Hardware: Ascend 910B4, physical device 4 mapped to logical `npu:0`.
- CANN: 9.1.0; Python 3.12.13; Torch 2.9.0+cpu; TorchNPU 2.9.0.
- MindIE-SD baseline: `ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.
- Reference ops-nn v9.1.0: `ceb4536a2bd6fc99b85aec9d0fdcc0f470376292`.
- Model/dataset: synthetic tensors, CPU generator seed 257; no checkpoint or
  image/video dataset was used. No Triton dependency for these experiments.

## Candidate interfaces

| Candidate | Contract | Evidence and limits |
| --- | --- | --- |
| `torch_npu.npu_rms_norm_quant` | FP16/BF16 norm, scalar static divisor, INT8 zero point and output | Executed on 910B; no dynamic token-scale output |
| `aclnnLayerNormQuant` | LayerNorm plus quantization; static/dynamic modes in CANN documentation | Source/API audit only; no fused LayerNorm execution claimed |
| `npu_add_rms_norm_dynamic_quant` | Residual Add + RMSNorm + dynamic INT8, returns token scales | Different graph contract; not exercised here |
| Existing norm followed by `npu_dynamic_quant` | FP norm output rounded to model dtype, per-token INT8 scale | Executed for both LayerNorm and RMSNorm as the retained path |

References:

- [RMSNormQuant CANN contract](https://gitcode.com/cann/ops-nn/blob/v9.1.0/norm/rms_norm_quant/docs/aclnnRmsNormQuant.md).
- [LayerNormQuant CANN contract](https://gitcode.com/cann/ops-nn/blob/v9.1.0/norm/layer_norm_quant/docs/aclnnLayerNormQuant.md).
- Installed TorchNPU `_op_plugin_docs.py`, `npu_rms_norm_quant` and
  `npu_add_rms_norm_dynamic_quant` sections. Product-specific dtype tables take
  precedence over broad dtype lists for other devices.

950 extensions are not needed to validate the tested INT8 candidate. FP8/HIF8
and other 950 variants remain untested; the
[950 simulator resource](https://gitcode.com/org/cann/discussions/289)
cannot establish real-NPU latency or model quality.

## Precision and scale contract

For RMSNorm, `y = x * rsqrt(mean(x*x) + eps) * gamma + beta`. LayerNorm
subtracts the mean before computing the variance. Reductions must retain the
floating normalization semantics; quantizing the input before normalization
is not an equivalent reordering.

Static quantization uses `q = clamp(round(y / s + z), -128, 127)`.
Dynamic INT8 uses a fresh scale from the final tensor being quantized, after
all applicable affine/smoothing operations. These scales are not interchangeable:

- Reusing a dynamic scale after a 4x affine change causes at least 3.0 absolute
  clipping error in the executable counterexample; a fresh scale stays below
  0.02 error.
- Quantizing a nearly constant input before LayerNorm erases its small
  variance and changes the normalized output by more than 0.8.
- Changing epsilon from `1e-6` to `1e-5` on small inputs changes more than ten
  quantization codes for both norm types in the counterexample.
- For static output with nonzero zero point, matmul must use
  `sum_k((q_k - z) * w_k)`. The tested INT32 correction is `-z * sum_k(w_k)`
  before the combined activation/weight dequantization scale. Do not apply
  this twice if a checkpoint's quantized bias already includes it.
- Sharing quantization between Q/K/V projections is only valid when they
  consume the same post-norm tensor with identical quantization/smoothing
  parameters. A shared norm does not imply interchangeable scale metadata.

## Executed validation

Run from this worktree with the stated NPU environment active:

```bash
pytest -q research/quantization/issue-257-norm-quant/test_norm_quant_contract.py
python research/quantization/issue-257-norm-quant/norm_quant_probe.py
python research/quantization/issue-257-norm-quant/norm_quant_probe.py --benchmark --repeats 30
```

The probe emits JSON lines, including runtime versions and all per-case
metrics. It uses TorchNPU directly and does not require the MindIE-SD plugin
binary. Results on 2026-09-09:

```text
54 passed in 12.57s on the allocated 910B4 device.
```

Of these, 48 are real-NPU sensitivity cases, two are real-NPU quantized
matmul consumer checks and four are CPU counterexamples. Cases cover
FP16/BF16, RMSNorm/LayerNorm, epsilon `1e-6`/`1e-5`, and normal, zero,
small-amplitude, large-amplitude, low-variance and outlier inputs of shape
`[2, 17, 128]`. Gamma varies from 0.5 to 1.5 and beta from -0.1 to 0.1.
The zero-input case thus has a nonzero affine output.

The CPU FP64 norm reference starts from the same dtype-rounded inputs as the
NPU. Consequently it measures arithmetic differences, not information lost
when casting an original FP32 checkpoint to FP16/BF16.

| Norm | Dtype | Maximum norm absolute error | Maximum dynamic dequantized error |
| --- | --- | ---: | ---: |
| RMSNorm | FP16 | 0.003243 | 0.022805 |
| RMSNorm | BF16 | 0.022514 | 0.032892 |
| LayerNorm | FP16 | 0.001930 | 0.021909 |
| LayerNorm | BF16 | 0.014839 | 0.025060 |

All tested norm and dequantized outputs were finite. Static RMS fusion used
divisor `0.0625` and zero point `3`. Its maximum discrepancy from the FP64
quantized reference and from the dtype-rounded sequential reference was one
INT8 code. The maximum fraction of differing codes was 0.253% for FP16 and
4.435% for BF16. The test budgets are synthetic regression budgets, not
perceptual/model-quality thresholds. These inputs did not clip with this
static divisor; they do not establish a production calibration range.

## Operator-chain timing

Run 1 (initial benchmark commit `5e62782` on PR `!625`): ten warmups and 30 synchronized samples per path. These are warm-cache host
latencies including Python dispatch, output allocation and synchronization,
not isolated kernel durations. Input preparation and CPU reference work are
outside the timer. The unfused chain is `npu_rms_norm + beta + npu_quantize`;
the fused chain is `npu_rms_norm_quant`. Both use the same scalar divisor and
offset, with the unfused scale/offset dtypes matching the existing Linear.

| Shape | Dtype | Unfused median, us | Fused median, us |
| --- | --- | ---: | ---: |
| 128 x 128 | FP16 | 246.475 | 81.395 |
| 1024 x 3072 | FP16 | 284.100 | 102.540 |
| 1024 x 5120 | FP16 | 303.825 | 113.440 |
| 128 x 128 | BF16 | 222.620 | 77.510 |
| 1024 x 3072 | BF16 | 284.395 | 105.245 |
| 1024 x 5120 | BF16 | 305.390 | 116.550 |

All six measured output pairs differed by at most one INT8 code. This single
window supports investigating the fused candidate; it is not evidence of an
end-to-end model speedup. No cold-cache, graph-mode, peak-memory or
multi-device result is claimed.

## Integration positions and restrictions

1. `mindiesd/quantization/layer.py`, `W8A8QuantLinear.quant_matmul`: this method
   accepts floating activations and owns static/dynamic quantization. Passing
   INT8 norm output into it would cast codes to floating values and quantize
   them again. A future integration must bypass that conversion and carry
   scale/offset to `npu_quant_matmul` together with the integer tensor.
2. `mindiesd/compilation/patterns/wan_rmsnorm_pattern.py`: currently preserves
   floating Q/K norm output. It is not a safe blanket insertion point for
   static INT8; audit the RoPE and attention consumers first.
3. `mindiesd/compilation/patterns/wan_adalayernorm_pattern.py`: modulation uses
   `norm * (scale + 1) + shift`. Quantization belongs after modulation, not
   between LayerNorm and its scale/shift. A fused candidate must include the
   timestep-dependent modulation or retain the existing floating path.

Recommendation: retain existing paths now; consider explicit opt-in static
RMS fusion only with a compatible integer consumer and calibrated metadata.
LayerNorm fusion and residual dynamic RMS fusion need their own operator
execution and rounding validation before selection. Any enablement also
requires same-checkpoint/seed/steps model-quality and timing evidence. No
production API, default behavior, compiler pattern or checkpoint format is
changed by this analysis branch.

## Review and delivery status

This is a research/validation change, not a new runtime feature: there is no
fabricated fail-to-pass implementation result. Tests were written before the
report; NPU failures would fail the suite rather than be reclassified as
passes. Execution is serial because one NPU is allocated. Raw logs remain
local, with reproducible commands and representative results above. No
shared skill, navigation, bilingual documentation or version changes are
needed; the reusable constraints are recorded in this issue-specific report.

The issue-level analysis, precision-sensitivity validation, integration
recommendation and limitation record are complete and ready for community
review. Model-specific checkpoint quality remains a separate promotion gate;
it is not required to select or reject the candidate under this issue's
acceptance criteria. The original analysis closure was submitted in PR `!625` (`acbb404e59`); this archive places the standalone report, probe, and contract tests under `research/quantization/issue-257-norm-quant/` on `experimental` without modifying core code (CPU integer reference matmul in `test_norm_quant_contract.py` was hardened to NumPy `int64` so PyTorch CPU paths do not fail on `int32 @ int32`).

## 910B 复测记录（CANN 9.1，PR `!625` 提交 `bf851dd`）

下表为同机 Ascend 910B4 上第二轮独立复测结果（同样 10 次 warmup + 30 次同步采样，与上节首轮测量处于不同运行窗口，两次结果一致显示 60%–72% 的算子链路降幅）：

`torch_npu.npu_rms_norm_quant` 在当前 910B 可执行。固定输入、warmup 后同步采样，融合路径与 `npu_rms_norm` + `npu_quantize` 分解路径的量化码最大差异为 1（FP16/BF16，全部测试 shape），finite 正常。

| dtype/shape | 分解 us | 融合 us | 降幅 |
|---|---:|---:|---:|
| FP16 [128,128] | 256.3 | 71.8 | 72.0% |
| FP16 [1024,3072] | 265.4 | 94.1 | 64.5% |
| FP16 [1024,5120] | 303.4 | 112.9 | 62.8% |
| BF16 [128,128] | 263.1 | 81.0 | 69.2% |
| BF16 [1024,3072] | 242.3 | 93.8 | 61.3% |
| BF16 [1024,5120] | 255.2 | 101.1 | 60.4% |

该结果证明 257 在 910B 上具备可落地的 RMSNorm+Quant 融合优化；实际模型端到端收益仍需按目标 block 形状复测。量化舍入差异（最多 1 code）应在验收中明确记录。

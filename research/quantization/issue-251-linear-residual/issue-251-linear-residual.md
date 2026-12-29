# Issue 251: Linear + Residual Quantization

## Scope

This note evaluates fusing a quantized Linear output with the residual add in a transformer block.
The current MindIE-SD quantized Linear classes produce a dequantized `torch.float16` or
`torch.bfloat16` tensor before the caller performs residual addition. The candidate fusion point is
therefore the boundary after `npu_quant_matmul` and before the standalone add.

## Verified interface boundary

The candidate is `aclnnQuantBatchMatmulInplaceAdd`. Its
[official contract](https://gitcode.com/cann/ops-nn/blob/48ad126ce9db7f00cec520fcf23cc45b4253f92d/matmul/quant_batch_matmul_inplace_add/docs/aclnnQuantBatchMatmulInplaceAdd.md)
supports Ascend 950 only; Atlas A2/A3 are explicitly unsupported. The installed CANN 9.1.0
header `include/aclnnop/aclnn_quant_batch_matmul_inplace_add.h` confirms the interface.

| Property | Existing dynamic W8A8 Linear | Candidate fused interface |
| --- | --- | --- |
| Matrix dtype | INT8 | FP8 E4M3/E5M2 or HIFLOAT8 |
| Scales | Per-token activation, per-channel weight | MX E8M0 groups of 32 or HIFLOAT8 scalar scales |
| Destination | FP16/BF16 returned tensor | FP32 mutable `yRef` |
| Bias | Optional | No bias parameter |
| Layout | Flatten leading dimensions, weight transposed | 2D, `transposeX1=true`, `transposeX2=false` |
| Hardware | Current 910B validation | 950 only |

The candidate cannot directly replace the current INT8 path. Casting INT8 to FP8, widening the
residual, or changing output rounding would change both cost and numerical behavior. The mutable
destination also requires exclusive ownership or an explicit copy when another consumer needs the
original residual. Broadcasting accepted by a separate PyTorch add is not automatically supported.

For the dynamic W8A8 path the reference is
`cast_D((Qx @ Qw) * token_scale * weight_scale + bias) + residual_D`.
There is no nonzero zero-point in this symmetric dynamic path. Static quantization instead uses
`input_offset`, `quant_bias` and `deq_scale`; its correction must not be applied a second time.
The residual stays in its original real-value units and must not be multiplied by Linear's scales.

The output cast before addition is observable: for an FP32 accumulator `1 + 2**-12` and FP16
residual `-1`, rounding before the add produces zero; rounding only after adding produces `2**-12`.
BF16 has the same counterexample with `2**-9`. Keeping the accumulator at FP32 and casting once is
therefore not a bitwise-preserving transformation. A future fused epilogue must retain this rounding
point, or explicitly qualify the change with model-level quality validation.

## Reproducible validation

Run the rounding counterexamples and actual NPU reference comparisons:

```bash
pytest -q research/quantization/issue-251-linear-residual/test_linear_residual.py
```

Verified on 2026-09-09: Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Python 3.12.13,
Torch 2.9.0+cpu, TorchNPU 2.9.0, MindIE-SD base `ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.

Result (archived historical run from `!612` on 2026-09-09): **10 passed in 8.73s** on the allocated 910B4 device. Eight NPU cases cover FP16/BF16, inputs `[8,128]` and `[2,4,128]`,
64 output channels, nonuniform channel scales, and bias on/off. Tests call the real
`W8A8QuantLinear`, compare with a CPU exact integer (`int64`) matmul plus FP64 dequantization reference, and verify
shape, dtype and residual immutability. Following review, `test_linear_residual.py` was hardened so
`with_bias=False` omits `linear.bias` from the weight dictionary and the CPU reference matmul uses
NumPy `int64` to avoid PyTorch CPU `addmm_impl_cpu_` `Int` dispatch failures. FP16 tolerance is `rtol=atol=0.004`; BF16 is `0.03`,
allowing low-precision rounding near cancellation. These are regression tolerances, not image
quality acceptance thresholds. The two CPU cases expose the rounding difference exactly.

Using the [950 simulation procedure](https://gitcode.com/org/cann/discussions/289), the official
HIFLOAT8 sample at the pinned ops-nn commit was compiled against installed CANN 9.1.0. With all
matrix elements and scales equal to one, and the initial output equal to one, the expected output
is 17. The simulator reached Ascend950PR initialization but workspace preparation returned
`561103` (`ACLNN_ERR_INNER_NULLPTR`), before kernel execution. No numerical or performance pass
is claimed for that attempt.

The official `ops-nn` build was then attempted in a local prefix with:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/MindIE/.local/ops-nn   # ops-nn 克隆外的路径按本机实际位置替换
bash build.sh --pkg --soc=ascend950 --ops=quant_batch_matmul_inplace_add \
  --vendor_name=issue251 --no_force -j4 --ccache=off
```

Host tiling compiled successfully, but the 950 kernel source is rejected at compile time. The
header that fails is `print_tensor_debug_bus_impl.h`, which comes from the ops-nn checkout's
`third_party/ops-tensor` submodule rather than from the toolkit install directory: it references
`get_debug_bus_local_addr_shift` and `get_debug_bus_loop_steplen`, while the installed CANN 9.1.0
toolkit only provides the older debug-bus API. The
resulting missing object files make the package incomplete. This is a reproducible toolchain
compatibility blocker, not evidence that the interface is numerically correct or faster. A matching
950 CANN/AscendC toolchain is required before repeating simulation.

## Conclusion

Keep the existing W8A8 implementation on 910B. Evaluate the 950 interface only for a matching FP8
producer and an exclusively owned FP32 residual, with explicit bias and rounding handling.
The current contract tests do not establish a fused implementation or a speedup. Under the
issue's acceptance rule, the matched 950 baseline/fused performance comparison is explicitly
deferred because the available 910B hardware cannot execute the 950-only interface and the
installed CANN 9.1 AscendC headers cannot compile the pinned 950 kernel. The reproducible
infeasibility evidence above is the conclusion for this environment. Revisit performance only
after a matching 950 device and toolkit are provisioned; do not enable the candidate on 910B.

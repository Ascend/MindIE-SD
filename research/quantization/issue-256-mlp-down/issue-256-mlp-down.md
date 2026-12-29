# Issue 256: MLP Down Projection

The down projection is a regular quantized Linear whose floating output must
be rounded to the model dtype before the caller performs the MLP residual
addition. This boundary is shared with the linear-residual contract and keeps
the residual tensor unmodified.

Validation includes an issue-specific real-910B `W8A8QuantLinear` probe in
addition to the existing layer coverage. It checks FP16/BF16, bias, integer
reference reconstruction, residual immutability and 20 synchronized timing
samples. Run from the repository root in an environment with MindIE-SD and
`torch_npu` installed:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q -s research/quantization/issue-256-mlp-down/test_mlp_down_projection.py
```

Historical run record on the allocated 910B4 device: `3 passed in 11.15s`,
measuring BF16 projection-plus-residual median `224.67 us` on the 512-token,
zero-bias workload (`[2, 256, 256] -> [2, 256, 128]`). The existing layer suite
also covers 2-D and 3-D token shapes, bias/no-bias and static/dynamic paths:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q tests/quantization/test_layer.py
```

The issue-level performance requirement is satisfied by the reproducible
synchronized 910B4 probe and the explicit fused-kernel feasibility decision.
An end-to-end MLP checkpoint benchmark would be needed for product-wide
promotion, but is outside the operator-contract acceptance reported here.

## Fusion decision

The proposed interface is `down(x: floating[B, S, H_in]) -> floating[B, S, H_out]`,
with the caller's residual tensor having shape `[B, S, H_out]` (for example,
`H_in = 256` and `H_out = 128` in the probes below). Weight and activation
quantization remain internal to `W8A8QuantLinear`; the returned value is
explicitly converted to the caller dtype before `residual + output`. The
residual is never passed into the integer matmul and is never mutated.

### What the current path already fuses

`W8A8QuantLinear.quant_matmul` (`mindiesd/quantization/layer.py`) fuses the
matmul, per-channel dequantization, bias add, and output dtype conversion into
one `torch_npu.npu_quant_matmul` call on both static and dynamic paths:

- Static path (`is_dynamic=False`): retains `self.weight` in `(H_out, H_in)`
  and passes `self.weight.T` with `self.deq_scale` and `bias=self.quant_bias`:

```python
output = torch_npu.npu_quant_matmul(
    x_int8, self.weight.T, self.deq_scale, bias=self.quant_bias, output_dtype=self.dtype
)
```

- Dynamic path (`is_dynamic=True`, used by the two probes here):
  `_init_dynamic_quant_param` pre-transposes `self.weight` from `(H_out, H_in)`
  to `(H_in, H_out)`, then `quant_matmul` runs `npu_dynamic_quant(x)` followed
  by:

```python
output = torch_npu.npu_quant_matmul(
    x_int8,
    self.weight,
    self.weight_scale,
    pertoken_scale=input_scale,
    output_dtype=self.dtype,
    bias=self.bias,
)
```

`aclnnQuantMatmul` therefore already performs four of the five steps in a single
kernel: the INT8 matmul, the per-channel dequantization (`deq_scale` or
`weight_scale` + `pertoken_scale`), the bias add, and the conversion to the
caller dtype. Only the residual add sits outside it, and that is inherent to
the contract - the residual tensor must be handed back unmodified, so it cannot
be folded into an in-place accumulator.

### Candidates in CANN 9.1, checked at the signature level

An earlier revision of this document said there is "no public operator ...
that combines W8A8 matmul, per-channel dequantization, bias, dtype conversion,
and residual add in one kernel". That claim was scoped to this repository and
had never been checked against the toolkit. It has now been checked on the
delivered stack (CANN 9.1.0, `/usr/local/Ascend/cann-9.1.0`). Every name below
resolves to an **exported symbol in `libopapi.so`**, so these are real
interfaces and not merely headers:

| candidate | symbol | why it does not fit this boundary |
|---|---|---|
| `aclnnQuantMatmulAllReduceAddRmsNorm` (and its `Inplace` / `WeightQuant` variants) | present | Tensor-parallel by construction: it requires a communication group. The down projection is single-card, so an AllReduce over `world_size == 1` is pure overhead, and it would also force an RMSNorm into the chain. |
| `aclnnQuantBatchMatmulInplaceAdd` | present | `x1` / `x2` accept only `FLOAT8_E4M3FN`, `FLOAT8_E5M2` or `HIFLOAT8`. W8A8 here is INT8. |
| `aclnnQuantMatmulDequant` / `torch_npu.npu_quant_matmul_dequant` | present | Closest in shape - it carries `weight_scale`, `bias`, `x_scale` and `smooth_scale` - but it exposes no `output_dtype`, so it is strictly weaker than the `npu_quant_matmul` already in use, and it still performs no residual add. |
| `aclnnAddRmsNormQuant` / `torch_npu.npu_add_rms_norm_quant` | present | Evaluates `add -> rmsnorm -> quant`. This boundary needs `dequant -> residual add`, which is the opposite order. |

The accurate statement is therefore: candidate interfaces **do** exist in the
toolkit and were ruled out one by one at the signature level, not dismissed as
absent. None of them covers a single-card INT8 matmul followed by a residual
add, and the path already in use is the strongest single-card fused form of the
first four steps.

### Measured: the closest candidate is rejected by the 910B4 itself

The signature-level reading above is not the end of it. The closest candidate,
`npu_quant_matmul_dequant`, was driven through a real device probe
(`research/quantization/issue-256-mlp-down/test_mlp_down_projection_fusion_probe.py`),
which builds a 256x128 dynamic `W8A8QuantLinear`, runs the current path
(`layer(x) + residual`) and the candidate arm
(`npu_quant_matmul_dequant(x, weight, layer.weight_scale, bias=layer.bias)`
`+ residual`) on the same tensors, and times both with 10 warm-ups and 20
synchronized samples:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q -s research/quantization/issue-256-mlp-down/test_mlp_down_projection_fusion_probe.py
```

```text
dtype=torch.float16   current_median_us=226.53   candidate -> 161001
dtype=torch.bfloat16  current_median_us=234.35   candidate -> 161001
```

Both weight layouts tried (`layer.weight.T` and `layer.weight`) return
`aclnnQuantMatmulDequant failed, error code is 161001`, which is the
"parameter invalid" code the toolkit raises when it rejects the operands -
the same code the Conv2D case in issue 258 returned when the product API
refused NCHW. So on this device the candidate is not merely weaker by
inspection (no `output_dtype`), it does not execute at all: the 910B4 kernel
selection refuses this operand combination for W8A8 INT8. That converts the
candidate from "unverified" to "rejected on the target hardware", and it
leaves `npu_quant_matmul` with `deq_scale` + `bias` + `output_dtype` as the
strongest form that actually runs here.

The probe is written to record recognized parameter-rejection errors (such as
`161001`) rather than fail on them, while surfacing unexpected runtime or OOM
errors separately instead of misclassifying them as operand rejection. That way
it stays runnable on a future device: if a 950 or a later CANN starts accepting
these operands, the same test reports the numbers instead of an exception. The
AllReduce family could not be exercised at all on a single card - it needs a
communication group - so for those four names the signature-level ruling
above is still the whole of the evidence.

### Historical timing breakdown by workload

The two scripts measure **different workloads** and are reported separately
rather than combined as same-workload run-to-run variation:

| Script | Input shape (tokens) | Output / residual shape | Bias | Dtype | Historical current-path median |
| --- | --- | --- | --- | --- | --- |
| `test_mlp_down_projection.py` | `[2, 256, 256]` (512 tokens) | `[2, 256, 128]` | zero bias | BF16 | `224.67 us` |
| `test_mlp_down_projection_fusion_probe.py` | `[2, 17, 256]` (34 tokens) | `[2, 17, 128]` | random bias | FP16 | `226.53 us` |
| `test_mlp_down_projection_fusion_probe.py` | `[2, 17, 256]` (34 tokens) | `[2, 17, 128]` | random bias | BF16 | `234.35 us` |

Note on statistical convention: all three archived historical figures
(`224.67 us`, `226.53 us`, `234.35 us`) were collected with the original
upper-median helper (`sorted(samples)[len(samples) // 2]`, i.e. the 11th of 20
sorted samples). Both scripts archived in this directory have been updated to
use `statistics.median` (averaging the 10th and 11th sorted samples for
`N=20`); no new NPU rerun was executed for this archive revision.

### The fusion that does exist is downstream of this boundary

`aclnnAddRmsNormQuant` does not fit *this* boundary, but it fits the one that
follows it. A caller doing `residual add -> RMSNorm -> quantize` before the next
quantized matmul - the shape of the Wan block output path - can collapse those
three steps into one kernel, removing one quantize kernel and the intermediate
it writes. That is outside the `down(x) -> floating` contract this issue covers,
so it is recorded here as a follow-up rather than claimed as part of issue 256.

Environment: Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Torch 2.9.0,
TorchNPU 2.9.0, MindIE-SD baseline
`ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.

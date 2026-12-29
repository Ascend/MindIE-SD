# VV Residual-Gate Fusion Prototype

Issue [#249](https://gitcode.com/Ascend/MindIE-SD/issues/249) concerns fusion opportunities in video and vision workloads.
This example selects the elementwise residual + branch * gate chain in Wan FFN.
It reuses native CANN Addcmul. Product dispatch and existing Triton paths remain unchanged.

## Contract

Residual and branch have shape [B,S,D] and the same activation dtype.
Supported activation dtypes are float16, bfloat16, and float32.
Gate uses float32 and must broadcast to [B,S,D] without expanding the output shape.
Examples include [B,1,D], [B,S,D], [D], and a scalar.
The former [B,1,D] restriction followed an older Wan gate layout, not a torch.addcmul limitation.
All inputs must use the same device.
The Wan prototype computes in FP32 and casts the result back to the activation dtype.
It returns a separate contiguous tensor.

For example, BF16 inputs residual=-1, branch=1.015625, and gate=1.0078125
are promoted before multiplication and addition.
Do not replace the low-precision same-dtype chain without evaluating intermediate rounding differences.

## Reproduction

Use the [design and commands](../design.md) from the repository root.
The [validation report](../validation.md) records versions, accuracy, timings, and gate limitations.
The [performance analysis](../evidence/report.md) summarizes the cases. Keep raw data outside the source checkout.

Use a fresh output directory for every run. The benchmark rejects existing directories.
Keep logs and profiler output outside the source checkout. Run long tasks in tmux.

## Scope

This is an explicitly invoked prototype, tested inside the Wan2.2 FFN in a small end-to-end run.
Step latents and final video tensors matched bitwise. Profiling confirmed that Addcmul replaced Mul and Add.
The timing sample does not establish a stable end-to-end speedup. Historical microbenchmarks are reported separately.
Model quality, training, backward, compiled-pattern matching, cold-cache behavior, and 950 remain untested.

# Issue 255: MLP Up/Gate Fusion

The verified candidate in this archive targets **SwiGLU** MLPs: concatenate Up
and Gate weights along output channels, perform one W8A8 dynamic quantized
projection, split the result (`chunk(2, dim=-1)`), and apply `up * silu(gate)`.
This preserves each output-channel weight scale and avoids quantizing the
shared activation twice.

Run from the repository root in an environment with MindIE-SD and `torch_npu`
installed:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q -s research/quantization/issue-255-mlp-up-gate/test_up_gate_contract.py
```

## Historical Ascend 910B4 Verification Record

The traceable historical run recorded in PR `!620` (Ascend 910B4, logical
`npu:0`, CANN 9.1.0, Torch/TorchNPU 2.9.0, MindIE-SD baseline
`ff8eb69e5f5e323210e07362bb0e16759b8d1cad`) passed all five tests in `9.18s`:
FP16/BF16, bias/no-bias equivalence, and a 20-sample synchronized benchmark at
`[1, 256, 4096]` including `up * silu(gate)`. In the same process and device
window, the split path measured a median of `391.18 us` and the concatenated
path measured `295.01 us` (~`1.33x` operator-level speedup). These are
operator-level host timings including synchronization, not complete MLP or
model latency. The fused candidate output was elementwise equal to the split
path in the tested smaller cases.

Note on historical records and statistical convention:

- An earlier draft of this report cited an unarchived intermediate rerun
  (`5 passed in 10.20s`, split `350.52 us` / concatenated `258.20 us`) without
  retained raw per-sample logs. Because that intermediate rerun is not
  independently traceable, this archive treats the PR `!620` record
  (`391.18 us` vs `295.01 us`, ~`1.33x`) as the authoritative historical
  baseline.
- The archived historical timings (`391.18 us` / `295.01 us`) were computed
  with the original upper-median helper (`sorted(samples)[len(samples) // 2]`,
  i.e. the 11th of 20 sorted samples). The test script in this archive has been
  updated to use `statistics.median` for both arms and distinct per-channel
  scales for `up` vs `gate`; no new NPU rerun was executed for this archive
  revision.

## Activation Scope: SwiGLU vs GELU / GEGLU

- **SwiGLU (`up * silu(gate)`) — Verified in this archive**: Dual-branch
  projections (`up` and `gate`) consume the same input activation `x`, enabling
  W8A8 output-channel concatenation and single dynamic activation quantization.
- **Standard GELU (`gelu(up(x))`) — Single-branch, outside Up/Gate
  concatenation**: Non-gated GELU MLPs have only one up-projection branch and
  no parallel `gate` linear layer sharing the input, so Up/Gate weight
  concatenation does not apply. Acceleration on that path is separate (for
  example, post-dequant floating-point `npu_fast_gelu` via
  `get_activation_layer("gelu-fast")`).
- **GEGLU (`up * gelu(gate)`) — Analogous dual-branch candidate, not yet
  benchmarked here**: GEGLU shares the same dual-branch `up`/`gate` linear
  structure as SwiGLU, so the W8A8 output-channel concatenation and split
  interface is structurally analogous (replacing `silu` with `gelu` on the
  dequantized floating gate tensor). However, GEGLU equivalence and timing were
  not measured in this archive and require separate verification before any
  promotion claim.

## Scope Boundary

For the **SwiGLU (`up * silu(gate)`)** candidate, the operator-level
analysis, candidate interface, minimal correctness validation, and operator
performance comparison are complete. GELU/GEGLU paths are not claimed as
benchmarked here. Production integration still requires a model graph rewrite
and validation of activation ordering, checkpoint layout, residual path, and
model quality; no default compiler pattern is changed by this branch.

# Issue 254: Quantized Attention Output Boundary

The current FA path returns the attention result in the caller-selected
floating dtype. `FP8RotateQuantFA` dequantizes the fused result before the
residual/output projection, while the fused-infer wrapper normalizes the
operator result tuple. This is the correct boundary for residual addition;
adding an INT8/FP8 tensor directly to the residual would silently change
rounding and overflow behavior.

Validation includes a real-910B W8A8 output-projection probe. It checks
FP16/BF16, bias, integer reference reconstruction, residual immutability and
20 synchronized timing samples. Run from the repository root in an environment
with MindIE-SD and `torch_npu` installed:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
pytest -q -s research/quantization/issue-254-attention-output/test_attention_output_projection.py
```

Historical Ascend 910B4 verification records (10 warmups + 20 synchronized
samples on BF16 shape `[2, 256, 128] -> [2, 256, 64]`):

- Original PR `!619` record: `3 passed in 8.92s`, synchronized median
  `234.59 us`.
- Same-device follow-up rerun record: `3 passed in 8.69s`, synchronized median
  `226.25 us` (same-machine reruns fell within the `220-240 us` range).

Note on statistical convention: the archived historical figures (`234.59 us`
and `226.25 us`) were computed with the original upper-median helper
(`sorted(samples)[len(samples) // 2]`, i.e. the 11th of 20 sorted samples).
The script archived in this directory has been updated to use
`statistics.median(samples)` (the standard median averaging the 10th and 11th
sorted samples for `N=20`); no new NPU rerun was executed for this archive
revision. This satisfies the issue-level correctness and
performance-or-infeasibility requirement; full attention model quality remains
a separate promotion gate.

## Fusion decision

The safe boundary is `quantized output projection -> dequantized floating
output -> residual add`. The current `W8A8QuantLinear` already returns the
dequantized floating tensor, so inserting another dequant or adding integer
codes to the residual would be incorrect. No public CANN primitive in this
repository fuses projection, dequantization, bias, and residual add; therefore
no production fusion is enabled. A future fused primitive must be compared
against this exact sequence with identical output dtype and residual
immutability checks.

Environment: Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Torch 2.9.0,
TorchNPU 2.9.0, MindIE-SD baseline
`ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.

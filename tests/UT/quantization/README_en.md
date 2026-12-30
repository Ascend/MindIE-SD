# quantization Tests

This directory contains the unit tests of the quantization module and the large-shape `msprof op` collection entry for `FP8RotateQuantFA`. `msprof op` is the single-operator performance collection tool of CANN, used to measure the on-device kernel time of FIA (Fused Infer Attention Score).

## Unit Tests

```bash
pytest tests/quantization -q
```

## FP8RotateQuantFA Large-Shape `msprof op`

The scenario is consistent with the FIA large-shape precision test (DiT-Prof.xlsx / 0825-eaglefia-tiling512 / row 34): GQA (Grouped Query Attention), with 32 Q heads and 4 K/V heads. `FP8RotateQuantFA` passes `num_key_value_heads` to FIA according to the number of K heads.

| Tensor | Shape | dtype |
|------|-------|-------|
| Q | `[1,32,2304,128]` | BF16, quantized to FP8 E4M3 inside the layer |
| K/V | `[1,4,30757,128]` | BF16, quantized to FP8 E4M3 inside the layer |
| attention_out | `[1,32,2304,128]` | BF16 |

The layout is `BNSD`. The on-device kernel prefix is `EagleFusedInferAttentionScore`.

| `--mode` | Description |
|----------|------|
| `HIGH_PRECISION` | The original high-precision path, the performance baseline |
| `C8V16_TILING512` | C8V16 + V tiling 512 (`value_quant_mode=12`, V block 512x64) |

### Files

| File | Purpose |
|------|------|
| `profile_fp8_rotate_quant_fa.py` | Builds one input by `--mode` and calls `FP8RotateQuantFA` once |
| `run_fp8_rotate_quant_fa_msprof_op.sh` | Collects `HIGH_PRECISION` first, then `C8V16_TILING512`; one `msprof op` each |
| `../tools/select_npu_device.py` | Selects an idle physical NPU when no card ID is specified |

### Entry

```bash
unset ASCEND_RT_VISIBLE_DEVICES

bash tests/quantization/run_fp8_rotate_quant_fa_msprof_op.sh

bash tests/quantization/run_fp8_rotate_quant_fa_msprof_op.sh \
  --device-id 3 \
  --output-dir /data/fp8_rotate_quant_fa_msprof
```

The defaults are `warm-up=10` and `launch-count=5`. They can be overridden with environment variables:

```bash
MSPROF_WARMUP=5 MSPROF_LAUNCH_COUNT=20 \
bash tests/quantization/run_fp8_rotate_quant_fa_msprof_op.sh --device-id 3
```

Do not set `ASCEND_RT_VISIBLE_DEVICES`. The script clears the variable; when `--device-id` is not passed, it calls `tests/tools/select_npu_device.py` to select a physical card, and Python uses `torch.npu.set_device(device_id)`.

### Outputs

By default, results are written to `logs/msprof_fp8_rotate_quant_fa_<*timestamp*>/`. The mode subdirectories are `HIGH_PRECISION` and `C8V16_TILING512`. Use the FIA `Duration(us)` in `OpBasicInfo.csv` within the subdirectories. The speedup relative to high precision is:

```text
speedup = Duration(HIGH_PRECISION) / Duration(C8V16_TILING512)
```

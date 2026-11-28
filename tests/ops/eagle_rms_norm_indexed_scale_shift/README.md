# Testing Eagle indexed RMSNorm

Run the commands from the repository root with the MindIE-SD revision under test installed.

## Interface and kernel tests

```bash
python -m pytest -q --test-mode=CPU tests/UT/layers/index_modulation
MINDIE_TEST_DEVICE_ID=0 python -m pytest -q -rs --test-mode=NPU \
    tests/ops/eagle_rms_norm_indexed_scale_shift \
    tests/ops/layers/index_modulation/test_index_modulation_accuracy.py
```

The small-shape tests exercise the public and native interfaces, int32 and int64 indices,
row gaps, storage offsets, tail widths and repeated parameter slots. Invalid native indices
produce NaNs only in the affected rows. The public entry checks that floating inputs have
unit inner stride and accepts hidden widths from 1 to 8192.

## Production accuracy and stability

Use a physical device ID for the standalone scripts, with `ASCEND_RT_VISIBLE_DEVICES` unset.

```bash
suite=tests/ops/eagle_rms_norm_indexed_scale_shift
python "$suite/check_index_modulation_prod_accuracy.py" --suite production --list-scenes
bash "$suite/run_eagle_rms_norm_indexed_scale_shift_prod_accuracy.sh" --device-id 0 --suite production
```

The eight production shapes pair `(N, K) = (13640, 3)` or `(5672, 12)` with each width in
`2048, 5376, 6656, 7168`. Four shapes use normal inputs and four use uniform inputs.
On Ascend 950 the driver checks that each public call reaches
`torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift` once. It compares against an NPU
FP32 reference with cosine similarity ≥ 0.99 and norm ratio in [0.9, 1.1] and reports BF16
elementwise errors. Each fixed input is repeated 1000 times for bitwise stability.

## Performance

For per-kernel measurements use the same physical device and seed for all revisions.
The random pattern samples groups uniformly. The repeated pattern alternates groups 0 and 1,
so each physical parameter slot sees the same group on successive uses. With one available
group every index is zero.

```bash
suite=tests/ops/eagle_rms_norm_indexed_scale_shift
bash "$suite/run_eagle_rms_norm_indexed_scale_shift_msprof_op.sh" --device-id 0 --suite production --index-pattern random
bash "$suite/run_eagle_rms_norm_indexed_scale_shift_msprof_op.sh" --device-id 0 --suite production --index-pattern repeated
```

The driver collects `Task Duration(us)` for `EagleRmsNormIndexedScaleShift` with dense inputs.
Each shape defaults to 20 profiler warmups per capture and 20 independent captures.
Reports under `log/rms_norm_indexed_scale_shift/` list all captures and the per-shape minima.

For the row-strided public call, run the following separately on both revisions. It measures
`(N, H, K) = (13640, 5376, 3)` with X row stride `H + 7` and storage offset 3, checks the
output bits against a dense call, then measures synchronized wall time and peak allocated
NPU memory. The incremental peak uses the allocated input memory as its baseline. Inputs and
the reference are prepared outside the timed interval.

```bash
python "$suite/profile_index_modulation_prod.py" --device-id 0 --public-strided --iterations 20
```

The existing `run_index_modulation_prod_accuracy.sh` and `run_index_modulation_perf.sh`
launchers under `tests/UT/layers/index_modulation/_rms_norm_indexed_scale_shift_kernel/`
forward to the production drivers for Triton devices.

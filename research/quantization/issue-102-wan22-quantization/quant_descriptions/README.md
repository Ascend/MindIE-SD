# Wan2.2 Quantization Descriptor

See the [quantization example guide](../quantization.md) for pipeline loading,
online/BF16 execution and CPU/disk offload requirements.

`wan22_w8a8_rank0.json` is a rank-0 template for one Wan2.2 transformer. The
same descriptor schema is used for both high-noise and low-noise transformers;
pass separate files with `--quant-description` and `--quant-description-2`
when the checkpoint exposes separate descriptions. The keys below match the
real `WanTransformer3DModel` module layout; deeper block indices can be added
after checking the target checkpoint's `named_modules()` output. This repository
does not include model weights.

Validate the descriptor/API contract without weights:

```bash
pytest -q research/quantization/issue-102-wan22-quantization/tests/test_wan_quantization_example.py \
  tests/quantization/test_quantize.py
```

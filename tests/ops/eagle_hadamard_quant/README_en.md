# EagleHadamardQuant Tests

Run from the repository root. Device tests require a matching OPP and PyTorch plugin installed on an Ascend 950 environment.

```bash
python -m pytest -q --test-mode=CPU tests/UT/ops_reference/test_eagle_hadamard_quant_small_shape.py
MINDIE_TEST_DEVICE_ID=5 python -m pytest -q --test-mode=NPU tests/ops/eagle_hadamard_quant/test_eagle_hadamard_quant.py
```

The 950 small-shape cases check the shape, type, and all bytes of MXFP4, MXFP8 E4M3, and the E8M0 scale through the real operator.
They cover empty input, shared and per-block weights, ND/NZ, and Hadamard and permutation matrices. Inputs and weights with a stride of 2 cover the K32/K64 grouping conditions.
Graph capture runs fullgraph compile and export for both formats, and the same graph runs 3-row and 5-row inputs.

The original nine production configurations and run commands are in the [test report](eagle_hadamard_quant_test_report_en.md).
The shared ND reference uses BF16 activations generated with the same seed and one K128 weight.
The two OPPs use the same kernel source code. To disable reuse, set `MINDIESD_EAGLE_REUSE_L0B=0` before the build; to enable reuse, keep the default.
At runtime, point `ASCEND_CUSTOM_OPP_PATH` and `ASCEND_CACHE_PATH` to the corresponding OPP and a separate cache.
First save the two outputs with reuse disabled, then read and compare them byte by byte with reuse enabled. The two profiling runs use separate output directories.

```bash
cd tests/ops/eagle_hadamard_quant
bash run_eagle_hadamard_quant_prod_accuracy.sh --case shared-k128-fp4 --mode accuracy --device-id 5 --save-outputs /tmp/eagle-off
bash run_eagle_hadamard_quant_prod_accuracy.sh --case shared-k128-fp4 --mode accuracy --device-id 5 --compare-outputs /tmp/eagle-off
bash run_eagle_hadamard_quant_msprof_op.sh --case shared-k128-fp4 --device-id 5 --repeats 10 --output /tmp/eagle-profile
bash run_eagle_hadamard_quant_msprof_op.sh --case shared-k128-fp4 --device-id 5 --metrics MemoryL0 --repeats 1 --output /tmp/eagle-pmu
```

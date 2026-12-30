# eagle_block_sparse_attention Single-Operator Test

This directory is the three-layer suite for `eagle_block_sparse_attention` on 910B / 910_93: small-shape accuracy, large-shape accuracy, and large-shape `msprof op`. The layout is BNSD (Batch, Num heads, Seq, Dim). `block_shape` covers `[128, 128]` and `[128, 64]` (BlockK is `block_shape[1]` and must be a multiple of 16 on 910B). `inner_precise=0`. Data generation uses the open-source 50% $U[-5,5]$ + 50% normal mixture, with the seed fixed at `20260811`. The card selection script is not in this directory; see `tests/tools/select_npu_device.py` at the repository root.

The DUT (Device Under Test) is `mindiesd.layers._custom_ops.eagle_block_sparse_attention` in this repository. The overall gate uses cosine (cosine similarity) and the norm ratio (Euclidean norm ratio).

## Three-Layer Comparison

| Layer | Files | Shape | Reference | Metric |
|----|------|-------|------|------|
| Small-shape accuracy | `test_eagle_block_sparse_attention_accuracy.py` + `eagle_block_sparse_attention_accuracy_common.py` | Q/KV `[1,2,256,128]` (whole tiles) and `[1,2,257,128]` ($256+1$ tail block); FP16 and BF16; `block_shape` `[128,128]` and `[128,64]` | On CPU, block-wise `matmul` + masked softmax + `matmul`, with the last projection in the compute dtype | Mixed tolerance checked by compute dtype; cosine $\ge 0.99$; norm ratio $\in [0.9,1.1]$ |
| Large-shape accuracy | `check_eagle_block_sparse_attention_prod_accuracy.py` + `run_eagle_block_sparse_attention_prod_accuracy.sh` | Q `[1,32,32768,128]`, KV `[1,4,32768,128]`; FP16 and BF16; `block_shape` `[128,128]` and `[128,64]` | Same-device NPU small-operator composition (split by Q tile; materializing $S\times S$ is prohibited); no step-by-step CPU simulation | Same accuracy, still mixed tolerance by compute dtype; cosine $\ge 0.99$; norm ratio $\in [0.9,1.1]$ |
| Large-shape performance | `profile_eagle_block_sparse_attention_prod.py` + `run_eagle_block_sparse_attention_msprof_op.sh` | Same as the large-shape accuracy row (including BlockK=64) | First collect the CANN bridging `block_sparse_attention` (`--kernel-name` `BlockSparseAttention`, BlockK=128 only), then the local `eagle_block_sparse_attention` (`EagleBlockSparseAttention`, BlockK=128 and 64); the Duration of `cann_bsa` is the baseline | `msprof op` Duration |

$257=2\times 128+1$, used to cover the tail block beyond complete 128-token blocks. With BlockK=64, the same sequence is further cut into 64-token KV blocks: 256 is a whole number of blocks, and 257 is a $4\times 64+1$ tail block. The large-shape Q head count and KV head count are the GQA (Grouped Query Attention) $32/4$. The Q/KV tensor dimensions are the same as the BlockK=128 cases; only `block_shape[1]` and the 4th dimension of the mask (`ceil(kv_seq / BlockK)`) change.

When no `torch_npu` block-sparse operator with the same semantics exists, the large-shape reference uses `matmul` + `softmax` + `matmul` on the NPU; do not fall back to the CPU.

## Files

| File | Purpose |
|------|------|
| `eagle_block_sparse_attention_accuracy_common.py` | Data generation, block-sparse mask, CPU / NPU compose golden, mixed tolerance, cosine / norm ratio |
| `test_eagle_block_sparse_attention_accuracy.py` | pytest small-shape; device fixed to `npu:0` |
| `check_eagle_block_sparse_attention_prod_accuracy.py` | Large-shape argparse |
| `run_eagle_block_sparse_attention_prod_accuracy.sh` | Selects a card and runs the previous row |
| `profile_eagle_block_sparse_attention_prod.py` | Large-shape, single implementation, single dtype, single forward, for `msprof op`; `--impl cann_bsa` or `eagle_bsa` |
| `run_eagle_block_sparse_attention_msprof_op.sh` | Selects a card and collects `cann_bsa` first, then `eagle_bsa`; one process per impl x dtype |

## How to Run

From the repository root, in an environment where CANN `set_env.sh` has been sourced and `mindiesd` of this repository is importable:

```bash
unset ASCEND_RT_VISIBLE_DEVICES

# Small-shape accuracy (256 and 257, FP16 and BF16, block_shape [128,128] and [128,64]; device fixed to npu:0)
pytest tests/ops/eagle_block_sparse_attention/test_eagle_block_sparse_attention_accuracy.py -s --test-mode=NPU

# Large-shape accuracy (FP16/BF16 x BlockK 128/64 by default)
bash tests/ops/eagle_block_sparse_attention/run_eagle_block_sparse_attention_prod_accuracy.sh
bash tests/ops/eagle_block_sparse_attention/run_eagle_block_sparse_attention_prod_accuracy.sh \
  --device-id 3 -- --dtype all --block-kv all

# Large-shape performance (CANN bridging BlockK=128 first, then eagle BlockK=128 and 64; collected separately per dtype)
bash tests/ops/eagle_block_sparse_attention/run_eagle_block_sparse_attention_msprof_op.sh
bash tests/ops/eagle_block_sparse_attention/run_eagle_block_sparse_attention_msprof_op.sh \
  --device-id 3 --impls cann_bsa,eagle_bsa --dtypes float16,bfloat16 --block-kvs 128,64
```

Do **not** set `ASCEND_RT_VISIBLE_DEVICES`. The small-shape pytest fixes `npu:0`. To change the card for large shapes, use `--device-id` (the NPU ID from `npu-smi info`), with `torch.npu.set_device` inside Python. Both implementations pass `inner_precise=0` (consistent with the accuracy suite; the default 4 of the Python wrapper `block_sparse_attention` is not used) and pass no dequant scale. The `--kernel-name` of the reference operator is the on-device prefix `BlockSparseAttention` (overridable with `CANN_BSA_KERNEL_NAME`; change it to `block_sparse` when the prefix does not match); the local operator is `EagleBlockSparseAttention` (`EBSA_KERNEL_NAME` / `KERNEL_NAME`). The default collection order is `cann_bsa` then `eagle_bsa`, one process each, to avoid mixed records. The CANN bridging BSA collects BlockK=128 only; `eagle_bsa` additionally collects BlockK=64. The outputs are under the absolute path of `--output` (by default `logs/msprof_eagle_block_sparse_attention_<stamp>/<impl>/<dtype>/k<BlockK>/`), and the tool's own Operator Basic Information is authoritative. The Duration of `cann_bsa` is the performance baseline:

```text
speedup = Duration(cann_bsa) / Duration(eagle_bsa)
speedup_percent = (speedup - 1) * 100%
```

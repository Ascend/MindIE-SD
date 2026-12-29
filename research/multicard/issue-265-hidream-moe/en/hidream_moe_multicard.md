# HiDream-Style Multi-Card MoE Validation

This report validates routing, expert computation, and real HCCL communication through `fused_moe`. The test uses reduced structural layers with random weights. It does not load a HiDream checkpoint or generate an image. Passing the structural tests does not establish full-model quality or performance.

## Upstream Structure

The source is [this pinned HiDream-I1 revision](https://github.com/HiDream-ai/HiDream-I1/tree/5f92bab45f1dfb1e794ee357286a5b837eaf4400):

- `hi_diffusers/models/moe.py`: softmax top-k preserves raw probabilities by default. The MoE output includes routed experts and a shared expert.
- `hi_diffusers/models/transformers/transformer_hidream_image.py`: constructor defaults specify four routed experts and top-k=2. The default hidden size is `20 * 128 = 2560`.
- `hi_diffusers/models/attention.py`: the SwiGLU intermediate size is `int(2 * hidden_dim / 3)`, rounded up to a multiple of 256. The source defaults yield routed intermediate size 6912 and shared intermediate size 3584.

These values are source constructor defaults. They do not replace checkpoint configuration verification. The test reduces the hidden size while preserving the routing and shared-expert structure.

## Configurations

| Configuration | Experts | top-k | Hidden | Routed intermediate | Shared intermediate |
|---------------|---------|-------|--------|---------------------|---------------------|
| Reduced HiDream source-default layer | 4 | 2 | 128 | 512 | 256 |
| Reduced HiDream-style low-fanout layer | 8 | 1 | 256 | 768 | 512 |

Both configurations cover BF16 and FP16. Each dtype covers EP static, EP dynamic, EP auto, and TP static on two and four cards. Layouts include seven replicated tokens and equal shards of three tokens per rank. Skewed routing adds empty experts and zero communication splits.

A `fused_moe` call selects one communication mode. Active EP takes precedence over TP. This matrix does not claim combined TP×EP computation. EP shards the expert dimension. TP shards the intermediate dimension of gate and up separately, then shards the down-projection input dimension.

A `custom_routing_function` preserves HiDream raw softmax top-k probabilities. Separate native-router checks cover normalized softmax, grouped sigmoid, and scaling.

## Accuracy Criteria

The test fixes seed=20261010. It retains three references: independent staged CPU BF16/FP16, independent CPU FP32, and a single-NPU static forward with full weights. Routing IDs must match without a tie at the selection boundary. Tied selections must form a valid top-k score set. Padding rows are marked invalid using the original token count and excluded from real-token statistics. Repeated forward calls record `torch.equal` and errors under the frozen numerical gates. Bitwise equality and numerical equivalence are reported separately.

| dtype | rtol | atol |
|-------|------|------|
| BF16 | 0.03 | 0.002 |
| FP16 | 0.005 | 0.0005 |

Cross-card reduction uses these numerical gates. Reports retain maximum absolute error and relative L2 error for each reference. Passing a numerical gate is not described as bitwise equivalence. Routed output plus the shared expert is compared separately.

Exception checks cover dynamic without EP, invalid top-k, global experts not divisible by EP size, mismatched hidden size, invalid routing type, invalid grouping, and invalid dynamic local expert partitions. All ranks trigger the same exception together. Tests verify that these paths do not enter a collective.

## Reproduction

The entry point is `research/multicard/issue-265-hidream-moe/run_hidream_multicard.py`. `--plan-only` does not import torch or initialize a device.

```bash
python research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --plan-only
```

Use idle cards in the same interconnect domain. Source the matching formal CANN `set_env.sh` first. Test processes must load the PTA plugin built for the current source.

```bash
export OMP_NUM_THREADS=1 HCCL_EXEC_TIMEOUT=60
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --output-dir /TASK/evidence/265/run-2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc_per_node=4 research/multicard/issue-265-hidream-moe/run_hidream_multicard.py --output-dir /TASK/evidence/265/run-4
```

`/TASK` is the isolated task directory. Device IDs are logical devices in the current container. Verify their physical-card mapping first. Run the two commands sequentially. Use tmux for remote long-running tests. Each rank saves independent JSON, actual collective counts, split sizes, output SHA256, and gate results.

## Results

The two-card and four-card real-HCCL matrices both passed the frozen numerical gates. The four-card rerun also records bitwise repeat results so numerical equivalence is not presented as bitwise equivalence.

| Check | Status | Evidence |
|-------|--------|----------|
| Two-card real HCCL MoE matrix | PASS; 36 forwards, 4 routes, and 7 exceptions per rank; exit 0 | `evidence/265/run-2-v2/rank-{0,1}.json` |
| Four-card real HCCL MoE matrix | PASS (L2 numerical gate); 36 forwards, 4 routes, and 7 exceptions per rank; exit 0 | `evidence/265/run-4-v3/rank-{0,1,2,3}.json` |
| Four-card repeated forward bitwise result | 116 of 144 rank-case records satisfy `torch.equal`; 28 TP-static records have bounded reduction differences and pass the dtype numerical gates | `repeat_bitwise_equal` and `repeat_error` in the same reports |
| MoE CPU regression in a separate process | 41 passed, 16 skipped, 44 subtests | Recorded by controller |
| EPLB CPU regression in a separate process | 20 passed, 5 skipped, 14 subtests | Recorded by controller |

The four-card TP-static repeat differences come from multi-card reduction order. The maximum BF16 repeat absolute difference is 0.001953125. The maximum FP16 repeat absolute difference is 0.0001220703125. Repeated EP-static, EP-dynamic, and EP-auto forwards are bitwise equal. The four-card result is therefore reported as L2 numerical equivalence, without claiming complete L1 bitwise equivalence.

MoE and EPLB regressions use separate processes. Joint collection encountered an EPLB fault-mode test that replaces entries in `sys.modules`. This is recorded separately and does not establish a MoE multi-card implementation defect.

The initial two-card run failed at a top-k tie check on a dynamic padding row. Its evidence remains in `run-2`. The test oracle was corrected to accept valid tied selections. Product logic and frozen numerical gates were unchanged. The script SHA256 for that recorded NPU run was `ec0795ea586baa82b56311033c8ca641714308177b00ac4cdb2415fffe9dbff1` (subsequent review-fix edits tightened FP32 reference routing precision, tie-break validation, and skewed zero-split assertions and require NPU re-validation).

On two cards, routed-plus-shared output versus CPU FP32 had maximum absolute error 0.0036001 for BF16 and 0.0004042 for FP16. On four cards, the corresponding maximum absolute errors are 0.00532985 for BF16 and 0.000551105 for FP16. The four-card maximum relative L2 errors are 0.00481366 for BF16 and 0.000614895 for FP16. Every elementwise assertion passed the frozen gates.

## Scope Limits

This report covers random-weight structural layers. A real checkpoint, the full DiT, multi-step generation, and image quality require subsequent validation. Structural-layer timings check runtime stability. They do not establish a full HiDream speedup.

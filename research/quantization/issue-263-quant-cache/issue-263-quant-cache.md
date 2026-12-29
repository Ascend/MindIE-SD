# Issue 263: Quantized Cache Lifecycle

## Finding

Closeout rerun (Round 2 on PR `!613` prototype branch): 54 cache tests passed
(49 cache-suite tests plus 5 benchmark-fidelity regression tests; subsequent
review hardening added shape and prototype-guard tests in
`test_benchmark_fidelity.py`). The benchmark validates all eight outputs, not
just the first cache miss. The three synthetic shapes returned zero error on
both cached arms (`psnr_db = null`, `psnr_infinite = true` in strict JSON).
Copy/share speedup ratios in Round 2 were `0.91x / 1.11x`, `0.91x / 1.11x`, and
`1.20x / 1.44x` respectively (compared to Round 1 historical ratios
`0.91x / 1.10x`, `0.92x / 1.12x`, and `1.20x / 1.47x` archived below). These
replace the old first-output-only fidelity claim. A constant producer cannot
measure temporal approximation error when diffusion inputs change; no
model-quality claim follows. The current script reports `p50`, `median`, `mean`,
`min`/`max`, and `last-5 mean`, intentionally omitting `p95` because at
`SAMPLES = 20` p95 degenerates to the maximum.

MindIE-SD's `CacheAgent` stores the output of the selected attention or DiT block, not the
integer quantized input. For a quantized attention path this means the cache boundary is the
dequantized tensor returned by the block. Reusing it avoids repeating the block's quantization,
matmul, dequantization, and subsequent small epilogue, but it also means the cached tensor must
remain in the same real-value units as the caller's residual path.

`AttentionCache` indexes entries by block and updates them on the configured interval. The counter
advances after each block call and `_release` clears all entries when `steps_count` is reached.
`DiTBlockCache` stores a delta (`new_output - input`) and reconstructs the skipped output by adding
that delta to the current hidden state. Its two-output mode maintains separate hidden and encoder
state deltas.

## Quantization contract

Cache metadata must include dtype, shape, device, quantization format, scale layout, and zero-point
semantics. A symmetric W8A8 tensor has zero-point zero; per-token activation scales and per-channel
weight scales must be applied exactly once before caching. Static quantization's `input_offset`,
`quant_bias`, and `deq_scale` must not be applied again during reuse. Cache entries must not be
shared across incompatible shape, prompt/conditioning, device, or model-weight versions.

The cache API does not infer quantization metadata. Callers must provide an
opaque key when cross-request or mixed-precision reuse is possible; otherwise
the existing cache is suitable only when the caller guarantees those invariants.

The PR `!613` prototype (`feat/issue-263-quant-cache`, not merged into
`experimental` core `mindiesd/cache_agent/`) adds an optional opaque `cache_key`
to `CacheAgent.apply`. In that prototype, `AttentionCache` stores one key per
block and `DiTBlockCache` stores one key per complete delta window; a changed
key recomputes the producer instead of reusing an incompatible result. A DiT key
change inside a window is rejected because a partial delta cannot be mixed
safely. Callers that do not pass a key retain the existing behavior. Metadata
contents remain caller-owned and are intentionally not guessed by the cache.

## Environment

| Item | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS (Jammy Jellyfish), aarch64, kernel `5.10.0-60.18.0.50.oe2203.aarch64` |
| Accelerator | Ascend 910B4, 1 card, 32 GB HBM (idle baseline ~2.9 GiB) |
| CANN | 9.1.0 (`/usr/local/Ascend/cann-9.1.0`) |
| torch / torch_npu | 2.9.0+cpu / 2.9.0 |
| diffusers | 0.40.0 |
| Triton-Ascend | 3.2.0 (`SparseLinearAttention` unavailable, disabled) |
| Python | 3.11.0rc1, interpreter `/workspace/MindIE/.venv311/bin/python` |
| MindIE-SD | branch `feat/issue-263-quant-cache` @ `f846cc7`, base `ff8eb69` (= `dev`) |
| Model / dataset / image | none - every measurement below uses synthetic tensors, so no checkpoint or dataset version applies |

Two host quirks affect reproduction:

- The cgroup limit is `memory.limit_in_bytes = 34359738368` (32 GiB) even though
  `free -h` reports roughly 2 TiB. Do not size workloads from `free`.
- `umask 027` is required. `mindiesd/utils/file_utils.py:check_max_permission`
  rejects files with permissions above `0o640`, and root's default `0022`
  produces `0644`, which surfaces as spurious `PermissionError` failures.

## Reproducible validation

Prerequisites:

- **On unpatched `experimental` (no core `mindiesd/cache_agent/` changes)**:
  `test_benchmark_fidelity.py` runs directly on CPU without `torch_npu`. In
  `test_quant_cache_lifecycle.py`, baseline tests run as-is while tests
  requiring `cache_key` or `copy_on_hit` automatically skip with a diagnostic
  pointing to PR `!613`. Running `benchmark_quant_cache.py` against an unpatched
  `mindiesd/cache_agent/` fails fast with a `RuntimeError` naming the missing
  PR `!613` parameters rather than an opaque `TypeError`.
- **Full prototype reproduction (all 54 archived cache tests + NPU benchmark)**:
  apply the 4-file core prototype from closed
  [PR #613](https://gitcode.com/Ascend/MindIE-SD/merge_requests/613)
  (commit `914f20aa4e27b8a960a2f50256fe7f4f437329c4`) on an Ascend 910B4 host
  before running the commands below.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # required, or torch_npu import fails on libhccl.so
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
cd <this clone>                                      # mindiesd is a source package: cwd selects the code
/workspace/MindIE/.venv311/bin/python -m pytest -q research/quantization/issue-263-quant-cache
/workspace/MindIE/.venv311/bin/python research/quantization/issue-263-quant-cache/benchmark_quant_cache.py \
  --json /workspace/user_data/MindIE-SD/handoff-artifacts/logs/issue263-quant-cache-benchmark.json
```

(An earlier `source .local/activate.sh` line did not reproduce: `.local/` exists
only in the infrastructure tree `/workspace/MindIE`, not in this clone.)

The lifecycle tests cover two blocks and two steps, INT8 dynamic quantization
plus quantized matmul on NPU, key invalidation, DiT one/two-output deltas, and
cycle release. The full cache suite reports `49 passed in 9.75s` on the
allocated device; the focused `research/quantization/issue-263-quant-cache/test_quant_cache_lifecycle.py` run
reports `23 passed in 9.65s`. Three of those tests were added with the
`copy_on_hit` change below and pin the copy count, value equality against the
copying path, and the storage-sharing contract. This is a cache/operator probe,
not a full model latency claim.

An earlier revision of this document reported `1144.14 us` uncached versus
`838.76 us` cached for eight logical calls, a `1.364x` speedup, and `44 passed`.
Neither reproduced. The latency figure came from a single unwarmed window, which
this document now explains is not reportable, and the test count predates the
tests added since. Both are replaced by the measurements below.

## Measurement protocol

The benchmark follows `.agents/skills/compilation-dev/references/benchmark-guide.md`:
`WARMUPS = 5` windows are excluded, `SAMPLES = 20` windows are measured with an
NPU synchronization per window, and `p50`, `median`, `mean`, `min`/`max`, and
the last-five mean are reported. No `p95` is reported by the current script: at
`SAMPLES = 20` the 95th percentile degenerates to the sample maximum. The
guide's rule that a difference below 3% is noise is applied to every comparison
and the verdict is printed next to each ratio. The three arms are rotated within
the same sample loop so that no arm is systematically measured first.

The unit of measurement is one *window* of `BLOCKS x STEPS` = 8 logical block
calls, because that is what a diffusion loop executes. All arms call the same
producer the same number of logical times. The producer is dynamic INT8
quantization followed by a quantized matmul, matching issue 262.

## Measured results

Two NPU measurement rounds were recorded on `Ascend910B4` (`warmups=5`,
`samples=20`, 8 logical calls per window) on the PR `!613` prototype branch:

1. **Round 2 (closeout rerun, current protocol without `p95`, full 8-output
   fidelity check)**: all three synthetic shapes returned
   `max_abs_error = 0.000e+00` (`psnr_db = null`, `psnr_infinite = true`).
   Recorded speedup ratios vs uncached were:
   - `[512, 512]`: `copy_on_hit=True` **0.91x (slower)**, `copy_on_hit=False` **1.11x**
   - `[1024, 1024]`: `copy_on_hit=True` **0.91x (slower)**, `copy_on_hit=False` **1.11x**
   - `[2048, 2048]`: `copy_on_hit=True` **1.20x**, `copy_on_hit=False` **1.44x**
2. **Round 1 (historical detailed table from the earlier script revision)**:
   recorded before `p95` was removed (at `SAMPLES = 20`, that `max (old p95)`
   column degenerated to the sample maximum) and before post-review isolation
   moved reference-window allocation after peak memory measurement (so Round 1
   peak figures include the retained 8-tensor reference window). Kept for
   historical traceability only:

| shape | arm | p50 | max (old p95) | last-5 mean | producer calls | peak (Round 1) | vs uncached (Round 1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `[512, 512]` | uncached | 0.7 ms | 0.7 ms | 0.6 ms | 8 | 27.0 MiB | - |
| | `copy_on_hit=True` | 0.7 ms | 0.7 ms | 0.7 ms | 4 | 27.0 MiB | **0.91x (slower)** |
| | `copy_on_hit=False` | 0.6 ms | 0.6 ms | 0.6 ms | 4 | **26.5 MiB** | **1.10x** |
| `[1024, 1024]` | uncached | 0.7 ms | 0.7 ms | 0.7 ms | 8 | 58.0 MiB | - |
| | `copy_on_hit=True` | 0.7 ms | 0.7 ms | 0.7 ms | 4 | 58.0 MiB | **0.92x (slower)** |
| | `copy_on_hit=False` | 0.6 ms | 0.6 ms | 0.6 ms | 4 | **56.0 MiB** | **1.12x** |
| `[2048, 2048]` | uncached | 0.9 ms | 0.9 ms | 0.9 ms | 8 | 166.0 MiB | - |
| | `copy_on_hit=True` | 0.7 ms | 0.8 ms | 0.7 ms | 4 | 166.0 MiB | 1.20x |
| | `copy_on_hit=False` | 0.6 ms | 0.6 ms | 0.6 ms | 4 | **158.0 MiB** | **1.47x** |

Both rounds confirm the exact same ordering and conclusion (`1.11x–1.44x` in
Round 2; `1.10x–1.47x` in Round 1), with small run-to-run variance on NPU.
Value fidelity against the uncached window is `max_abs_error = 0.000e+00`
(infinite PSNR, serialized in strict JSON as `psnr_db = null` with
`psnr_infinite = true`) for both cached arms at every shape, so reuse returns
bit-identical values and the caching is transparent. Every ratio above exceeds
the 3% noise floor and is therefore reported as signal rather than noise.

Two results contradict the earliest draft revision. First, **with the default
`copy_on_hit=True` the cache is slower than not caching at `[512, 512]` and
`[1024, 1024]`** (0.91x in Round 2; 0.91x and 0.92x in Round 1). The hit path
copies the cached tensor, and on this device that copy costs about as much as
the producer call the hit saves, so at small shapes reuse trades one dispatch
for another and loses. The cache only becomes a net win at `[2048, 2048]`
(1.20x). Second, removing the copy turns those two losses into wins (1.11x,
1.11x, 1.44x in Round 2; 1.10x, 1.12x, 1.47x in Round 1) and lowers peak
allocation by 0.5, 2 and 8 MiB (relative delta between arms), because the copy
it skips was a real allocation.

The `copy_on_hit=False` numbers are the steady-state ceiling of the current
design. They are a speedup, not a cache benefit, in the sense that the cache
still performs no computation the uncached path would not; the gain comes
entirely from not paying for a copy that the ownership contract required.

## Cold-start attribution

Single-window timing of this path is not reportable, and the reason is measurand
attribution rather than noise. In a fresh process the first cached window costs
about `100 ms` against `0.75 ms` steady state. Isolating the cause by running
each variant in its own process gives:

| prelude before the first cached window | prelude cost | first window | steady state |
|---|---|---|---|
| none | - | 101935 us | 745 us |
| 5x producer | 100615 us | 3510 us | 768 us |
| 1x plain `clone()` | 3545 us | 100040 us | 744 us |
| 1x `_clone_cache_value` | 3454 us | 151619 us | 673 us |
| 8x producer | 107864 us | 3761 us | 667 us |

Warming the *producer* removes 97% of the penalty; warming the cache's own
clone path removes none of it, and warming nothing at all reproduces it. The
remaining share is settled by adding the cache's clone at the working tensor
shape (3510 -> 832 us) and then one whole window (832 -> 706 us).

So of the ~100 ms, roughly 99 ms belongs to the first call of the *producer*
(CANN kernel initialisation for `npu_dynamic_quant` and `npu_quant_matmul`,
which the benchmark guide's warmup rule already covers) and roughly 2 ms belongs
to the cache first touching its clone path at the working tensor shape. Neither
is a steady-state property of the cache, and an earlier draft of this document
mis-attributed the whole effect to the clone after measuring a warmup that had
already happened as a side effect of an earlier measurement in the same
process.

## Ownership: `copy_on_hit`

The hit path used to clone unconditionally. The PR `!613` prototype extends
`CacheConfig` with `copy_on_hit: bool = True`, which preserves that behaviour by
default, and a caller that can guarantee read-only consumption may set it to
`False` to take the measured 1.11x-1.44x (Round 2 closeout; 1.10x-1.47x in
Round 1) and the small memory reduction instead.

The contract is not cosmetic. A cached block is private to the cache, and the
default copy is what keeps a caller that mutates its result, such as
`result.add_(1)`, from corrupting later hits;
`test_attention_cache_does_not_expose_internal_tensor_storage` pins that. With
`copy_on_hit=False` the caller receives the cache's own storage and in-place
mutation of a hit is visible to the next read of that block. The three tests
added with this change pin the copy count (8 -> 4 for a four-hit window), value
equality against the copying path, and that sharing contract.

`DiTBlockCache` already lends its cache without copying (`_get_cache` returns
`self._cache`, and its consumers add it to `hidden_states` out of place), so
`copy_on_hit=False` makes the two implementations consistent rather than
introducing a new mode. This document makes no claim about which default a
real pipeline should adopt: there is no in-tree consumer of `AttentionCache`
that could be measured.

## Conclusion

Cache reuse is functionally viable for a fixed-shape, fixed-scale inference
stream: it removes duplicate quantize/dequantize work, returns bit-identical
values, and cuts producer calls per window from eight to four. Whether it is
also a latency win depends almost entirely on the ownership copy on the hit
path, which is worth about one producer call. With the default `copy_on_hit=True`
the branch is a net loss at `[512, 512]` and `[1024, 1024]` and a modest win at
`[2048, 2048]`; with `copy_on_hit=False` it is a win at all three. Cache
ownership is isolated from caller-side tensor mutation and metadata and key
validation remain caller responsibilities.

Still open: a real quantized model hit rate, and the same comparison on a hosted
diffusion loop rather than a synthetic producer. The peak memory,
`p50`/`min`/`max`/`last-5 mean` latency (intentionally omitting `p95` at
`SAMPLES = 20`), and full-window output fidelity gaps recorded in the earliest
revision of this document are now answered by `benchmark_quant_cache.py`.

## Experimental branch packaging

To keep this `experimental` PR conflict-free with core `mindiesd/cache_agent/` updates, core files are not modified directly here. The four-file prototype implementation adding opaque `cache_key` validation and `CacheConfig.copy_on_hit` (originally validated against `dev` baseline `ff8eb69e5f5e323210e07362bb0e16759b8d1cad`) is preserved in closed [PR #613](https://gitcode.com/Ascend/MindIE-SD/merge_requests/613) (commit `914f20aa4e27b8a960a2f50256fe7f4f437329c4`, files `mindiesd/cache_agent/cache.py`, `cache_agent.py`, `attention_cache.py`, `dit_block_cache.py`).

# Issue 126: Qwen-Image Fusion Audit

## Scope

The repository already contains Qwen-specific compilation support: `qwen_rope`
is registered before the generic residual-gate pattern, and `norm_out`
handles the `(1 + scale)[:, None]` modulation form used by Qwen-Image/FLUX.
This audit reports which of those insertions actually fire on the real
checkpoint graph, because a registered pattern is not the same as an enabled
fusion. The measured answer is in
[Real checkpoint pattern enablement](#real-checkpoint-pattern-enablement):
`norm_out` fires, and `qwen_rope` fires on every attention block once its bf16
cast is spelled the way the NPU graph spells it. Before that fix the registered
pattern matched nothing at all.

## Reproducible validation

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q tests/compilation/patterns/test_qwen_rope_pattern.py tests/compilation/patterns/test_norm_out_adalayernorm_pattern.py
```

The tests compare eager and replacement outputs for BF16 and FP32 fallback
paths, including the real-domain complex rotary shape. Both suites assert that
the pattern was actually replaced in the compiled graph rather than only
comparing numbers: the cosine tolerance is loose enough that an identity
rewrite would pass it, which is how the zero-hit `qwen_rope` pattern stayed
green. The norm-out suite also covers the mixed-dtype shape observed with a real
Qwen-Image checkpoint: FP32 normalized input with BF16 scale and shift. The
fused layer aligns AdaLayerNorm inputs to the input dtype before the CANN call.
This satisfies the installed AdaLayerNorm V1/V2 kernel contract, which defines
same-dtype FP32, FP16, and BF16 variants.

The repository dummy entry was also run with one transformer layer using the
public ModelScope configuration/tokenizer snapshot for
`Qwen/Qwen-Image-Edit-2509` (22 small metadata files; no model weight blobs):

```bash
python examples/dummy_run/qwen_image_infer.py --num_layers 1 --skip-vae --quant bf16
```

The eager NPU smoke passed after making the position-embedding patch compatible with
both Diffusers signatures (`max_txt_seq_len` and `txt_seq_lens`): build peak
memory was `4.98 GB`, timed one-step transformer latency was `12.84 ms`, and
the entry ended with `Qwen-Image dummy weight verification PASSED`. The run
uses randomly initialized model parameters from config, so it validates graph
construction and pattern plumbing, not image quality or checkpoint accuracy.

The same configuration was also run through the MindIE-SD compiler:

```bash
MINDIE_DISABLE_EXT_PATTERNS=1 python examples/dummy_run/qwen_image_infer.py \
  --config_cache /path/to/Qwen-Image-Edit-2509 --num_layers 1 --skip-vae \
  --quant bf16 --compile
```

The compiler path completed warmup and timed inference. Build peak memory was
`4.98 GB`, timed transformer latency was `12.99 ms` (`33.51 ms` overall), and
the compute-precision verifier reported no FP32/TF32/INT32 compute inputs in
the compiled graph. The warmup was `7899.26 ms`; this is compile/cache setup
and is not presented as steady-state latency. The run still uses random
weights and one denoising step, so it does not establish image quality or
full-checkpoint performance.

### Real checkpoint pattern enablement

The public Qwen-Image transformer checkpoint was downloaded and validated as
nine readable Safetensors shards. The complete checkpoint contains
20,430,401,088 BF16 parameters and loads with no missing or unexpected keys.

`research/optimization/issue-126-qwen-image-fusion/qwen_image_real_layer_probe.py`
is the committed, re-runnable probe behind the numbers below (reproducing the
enabled `qwen_rope` / `norm_out` numbers on `experimental` also requires the
core pattern and patch changes retained in PR `!615`, as indexed in
`README.md`). It builds the real
`QwenImageTransformer2DModel`, loads every required key the truncated
configuration expects (45 tensors at K=1, 269 at K=8, no missing keys), applies
the repository's own `apply_compute_precision(..., "bf16")` and
`replace_zero_dropout`, and then counts the pattern pass on the frozen graph of
an eager versus a `MindieSDBackend`-compiled forward.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/optimization/issue-126-qwen-image-fusion/qwen_image_real_layer_probe.py \
  --num-layers 1 --json .local/issue126-probe-k1.json
python research/optimization/issue-126-qwen-image-fusion/qwen_image_real_layer_probe.py \
  --num-layers 8 --json .local/issue126-probe-k8.json
```

| metric | K=1 | K=8 |
| --- | --- | --- |
| loaded tensors / elements | 45 / 380,354,624 | 269 / 2,759,173,696 |
| pattern replacements | 11 | 109 |
| `mindiesd.adaln.default` | 4 | 32 |
| `mindiesd.residual_gate_add.default` | 2 | 30 |
| `npu.npu_rotary_mul.default` | **4** | **32** |
| eager vs compiled max abs err | 0.25 | 0.046875 |
| eager vs compiled RMSE | 0.05493 | 0.00946 |
| eager vs compiled cosine | 1.0 | 1.0 |
| repeat compiled max abs err | 0.0 | 0.0 |
| eager / first compiled / repeat | 0.663 s / 5.839 s / 0.0081 s | 0.719 s / 23.18 s / 0.0453 s |
| peak allocated NPU | 1.628 GiB | 10.490 GiB |

The probe replaced the earlier ad-hoc one-layer figures in this file (seven
replacements, `0.78 GiB`, cosine `0.9999934`); it supersedes them because it is
committed, covers both `K=1` and `K=8`, and reports the per-target breakdown.
The truncated-configuration limitation from before is unchanged: layer 1 through
layer 59 keys are unused by design.

What the breakdown does and does not show:

- **`norm_out`/AdaLayerNorm is genuinely auto-enabled on the real graph.** The
  fused `mindiesd.adaln` target appears 4 times per layer and the count grows
  exactly linearly (`4 -> 32`), so this is a per-block insertion rather than a
  one-off match. This is the concrete result behind the mixed-dtype
  AdaLayerNorm fix.
- **`qwen_rope` now fires on the real graph.** The probe used to report
  `npu.npu_rotary_mul: 0` at both K=1 and K=8 while the generic residual-gate
  pattern silently consumed the same sites. The structure of the pattern was
  never the problem: the bf16 branch expressed the cos/sin downcast as
  `.to(x.dtype)`. A pattern body is traced with meta tensors and an empty
  decomposition table, so that call traces to `aten._to_copy`, while the same
  source line inside the model is traced on the NPU under torch_npu and lands on
  `npu._npu_dtype_cast`. Everything else in the chain matched node for node, so
  the pattern as a whole matched nothing and reported no error. The bf16 branch
  now spells `torch.ops.npu._npu_dtype_cast.default` explicitly, matching issue
  127's `hunyuanvideo_rmsnorm_pattern.py`; the fp32 branch keeps the cast-free
  form because the no-op cast is elided there. The rotary fusion then appears 4
  times per attention layer and scales linearly with depth (`4 -> 32`), exactly
  like `adaln`. Two independent checks that this is a real enablement: issue
  130's probe reports a non-zero `npu.npu_rotary_mul` on the same device with
  the same detection code, so the previous zero was a real zero and not a blind
  spot; and the unit test now asserts the fused target appears in the compiled
  graph, so a silently non-matching pattern can no longer pass on numerical
  tolerance alone.
- **The rope fusions were re-associated, not added.** The total replacement
  count is unchanged (`11 -> 11`, `109 -> 109`), and `residual_gate_add` falls by
  exactly the amount `npu_rotary_mul` gains (`6 -> 2` at K=1, `62 -> 30` at
  K=8). The generic pattern was matching `xr*sin + xi*cos` inside the rope chain
  before; now the rope pattern claims the whole chain first, as the registration
  order in `passes/__init__.py` intends. Both lower to the same arithmetic, and
  the error statistics below are unchanged within rounding, which is what a pure
  re-association should look like.
- **The fusions that do fire are numerically faithful here.** Cosine similarity
  is `1.0`, the repeated compiled forward is bit-identical
  (`repeat_max_abs_error = 0.0`), and the max abs error drops from `0.25` at
  K=1 to `0.047` at K=8 as the relative contribution of per-layer rounding
  shrinks — consistent with an equivalent graph rewrite rather than a
  precision loss.
- **The compile and latency columns are not a speedup claim.** The first
  compiled call carries `5.839 s` (K=1) / `23.18 s` (K=8) of compilation, and
  the single repeat sample is not a steady-state benchmark. Peak allocation
  grows `1.628 -> 10.490 GiB` because eight layers of real weights are resident,
  not because of the fusions.

This remains truncated-layer, real-weight evidence. Qwen-Image's DiT is
20.4 B BF16 parameters (about 40.9 GB), which fits neither the 32 GiB host
cgroup nor the single 32 GB HBM card, so no full-pipeline claim is made.

### Known limitation: a shape change between compiles skips shape-bearing patterns

Hardening the `qwen_rope` test surfaced a torch-side limitation that is worth
recording because it is silent and affects the whole pattern library:

| compiles in one process (bf16 unless noted) | `npu_rotary_mul` applied |
| --- | --- |
| 4096 tokens, then 4096 tokens | both |
| 4096 tokens, then 512 tokens | first only |
| bf16 4096 tokens, then fp32 512 tokens | first only |

Only a *different input signature* is needed — the dtype is irrelevant, and
repeating the same shape keeps the pattern working. `register_replacement`'s
`check_fn` re-traces the search function on the matched tensors' real shapes
before accepting a match. When those shapes come back symbolic it takes its
`sym_args` branch, which rebuilds `argnames` and renumbers placeholders; the
rebuilt pattern no longer matches the target graph nodes (measured: the match
that succeeds on the first compile is rejected in `check_fn` on the second,
with no warning and no error). Any pattern whose graph carries shape arguments
— `view`/`reshape`/`flatten` — is affected, so a pipeline that recompiles at a
second resolution or token count gets the fusions only for the first shape.
This is `torch._inductor.pattern_matcher` behaviour, not something the pattern
body can control, and changing it would touch every pattern in the repository,
so it is recorded here rather than fixed under this issue. Within the tested
truncated configurations (`K=1` and `K=8` at a fixed input shape), the
truncated transformer compiles into a single graph
(`pattern_apply_counts = [109, 0]` at `K=8`). Whether the full 60-layer
transformer likewise compiles into a single graph without graph breaks or
hitting recompilation limits is **unverified** here because the full 60-layer
model was not executed.
The unit test keeps its two dtype cases at the same sequence length so that
each case's graph assertion is deterministic.

## Recommendation

Keep the existing Qwen switches enabled — `norm_out`/AdaLayerNorm is confirmed
to auto-enable on the tested truncated real-weight graphs (`K=1` and `K=8`),
and `qwen_rope` matches every attention block in those truncated runs once the
PR `!615` core fixes are applied. Open items remain unverified and are not
claimed here: verify full 60-layer compiled graph count and recompilation
behavior, and measure compile/eager latency and image quality on the complete
60-layer pipeline with a fixed seed, resolution, prompt set and denoising step
count. End-to-end quality and performance evidence for Qwen-Image is still open.

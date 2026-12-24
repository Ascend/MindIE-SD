# Issue 127: HunyuanVideo 1.5 Fusion Audit

## Scope

Issue 127 asks for new callable fusion operators mined from the public CANN aclnn
interface and integrated into mindiesd, with the effect measured on the model
rather than only on a synthetic graph.

The HunyuanVideo 1.5 source is reachable at
`https://modelers.cn/MindIE/HunyuanVideo-1.5.git`, so the module-level graph
shapes below are read from that source (and confirmed by tracing the actual
classes), not guessed from a synthetic model that merely resembles it.

## What is delivered

### 1. `rotary_position_embedding_qk` — new aclnn operator wrapper (does not fire on this model)

`mindiesd/layers/rope.py` wraps `aclnnApplyRotaryPosEmb`, which rotates query and
key in a single operator launch instead of two `npu_rotary_mul` launches. Its
behaviour on Ascend 910B4 / CANN 9.1.0 / torch_npu 2.9.0 was measured and is
documented in-code (in-place, ignores `rotary_mode`, head dim 64/128 only, BSND
only, batch not broadcast); anything outside those limits falls back to two
`rotary_position_embedding` calls.

**This operator does not fire on HunyuanVideo 1.5.** The model calls
`rotary_position_embedding(..., rotated_mode="rotated_interleaved", ...)` in
`hyvideo/models/transformers/modules/posemb_layers.py`, while
`aclnnApplyRotaryPosEmb` implements the `rotated_half` permutation. The
interleaved permutation could be reached by transposing, repacking cos/sin and
transposing back, but that costs two extra copies to save one kernel launch, so
it was rejected as not worth it. The operator is a genuine contribution to
mindiesd; it is not a HunyuanVideo win, and this note does not claim otherwise.
The real-weight block forward below confirms it independently: the paired-QK
pattern's `rotary_position_embedding_qk` target never appears in the compiled
graph, with the fusions on or off.

### 2. `HunyuanVideoRmsNormPattern` — fires on the model's qk RMSNorm

`hyvideo/models/transformers/modules/norm_layers.py` computes:

```python
output = self._norm(x.float()).type_as(x)
if hasattr(self, "weight"):
    output = output * self.weight
```

with `_norm(x) = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)`. The
weight multiply therefore happens **after** the downcast, while all three
existing patterns (`rms_norm`, `wan_rmsnorm`, `minimax_h3_rmsnorm`) multiply in
the fp32 domain and downcast last. The graph shapes are mutually exclusive, so
the existing patterns cannot match this chain and the new one does not steal
theirs; registration order does not matter.

Verified against the real class, not a replica: compiling
`hyvideo...norm_layers.RMSNorm(dim=128, elementwise_affine=True, eps=1e-6)` with
`MindieSDBackend` replaces the 8-node chain
(`npu._npu_dtype_cast -> pow -> mean -> add -> rsqrt -> mul -> _to_copy -> mul`)
with a single `npu_rms_norm`, giving 1 hit and `max_abs_diff = 0.0` against
eager on the bf16 probe input. The model itself corroborates the replacement:
`RMSNorm.forward` has an `ENABLE_FUSED_DIT_RMSNORM` fast path that is exactly
`torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0]`.

Scale: `qk_norm_layer` is applied to img/model q and k, 4 sites per double
stream block, 54 blocks in the 480p/720p configurations — 216 sites per forward.

Two constraints are worth recording, both verified by experiment:

- **`torch.no_grad()` is required.** `pattern_matcher` demands exact equality
  between a pattern node's user count and the graph node's (`_match_users`). In
  grad mode AOTAutograd adds the normalized tensor to the forward graph outputs
  (the backward needs it for `weight`), so `aten._to_copy` has two users and the
  match is rejected with `multiple_users`. Under `no_grad` the graph has the
  8-node shape and the pattern fires. MindIE-SD runs inference under
  `no_grad`/`inference_mode`, so this is the operating condition, not a caveat
  worked around by the test.
- **Dtype casts must be spelled out.** `PatternMatchPass` traces patterns with
  `select_custom_decomp_table()`, which is empty — no decomposition happens. A
  pattern written as `x.float()` / `.type_as(x)` traces to `aten._to_copy`,
  whereas the model's `x.float()` under torch_npu traces to
  `npu._npu_dtype_cast`; the two never match. The pattern body therefore calls
  the same operators the target graph contains.

## Reproducible validation

Historical validation commands from PR `!617` (commit `dc125a3702`, where the
pattern prototypes and paired operator were registered under `mindiesd/` and
`tests/`):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

pytest -q research/optimization/issue-127-hunyuanvideo15-fusion/tests/test_hunyuanvideo_rmsnorm_pattern.py
pytest -q research/optimization/issue-127-hunyuanvideo15-fusion/tests/test_hunyuanvideo_qk_rope_pattern.py
pytest -q tests/layers/test_rope.py research/optimization/issue-127-hunyuanvideo15-fusion/tests/test_rope_qk.py
```

Note: on the unpatched `experimental` branch, the core operator and pattern
registrations (`rotary_position_embedding_qk`, `enable_hunyuanvideo_qk_rope`,
`enable_hunyuanvideo_rmsnorm`) remain in PR `!617` (`dc125a3702`). The archived
NPU compilation tests therefore require applying PR `!617`'s core registration
changes to exercise the fused NPU paths (on unpatched `experimental`, the
NPU-compiled pattern assertions skip with a diagnostic while the CPU
alias-safety and weight-check unit tests still run).

The RMSNorm pattern test asserts more than numerical agreement: it checks that
`npu_rms_norm` appears in the graph after the pass and that no `rsqrt` from the
decomposed chain survives, so a silently non-matching pattern fails the test.

Re-run on the allocated 910B4: `4 passed in 11.01s`. Both tests also print a
wall-clock comparison at their own probe shapes; the RMSNorm one uses
`[1, 1024, 16, 128]` (16384 rows x 128, the qk-norm width):

| dtype | fused | decomposed chain | hits |
| --- | --- | --- | --- |
| bfloat16 | 0.2 ms | 0.3 ms | 1 |
| float16 | 0.2 ms | 0.3 ms | 1 |

Two caveats on that table: the test's own benchmark helper prints four decimals,
so it resolves `0.1 ms` at best, and it times one isolated RMSNorm at one probe
shape — it is an operator-level comparison, not a model-level speedup. Both
QK-RoPE cases (`bfloat16`, `float32`) report `paired_hits=1`, i.e. the paired-QK
pattern does match and replace when the paired form is present in the graph; what
follows is that the real HunyuanVideo 1.5 block does not contain that pair.

The Wan RoPE test uses the pattern's registered `[1,16,40,128]` probe shape; the
previously used `[2,16,4,128]` shape is rejected by the installed
`aclnnRotaryPositionEmbedding` tiling (`rope_interleaved_tiling.cpp:TilingSplit`).
That shape correction validates the operator contract only.

## Real-weight block forward

The probes above compile the module in isolation.
`research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py`
closes that gap: it builds a real `HunyuanVideo_1_5_DiffusionTransformer` from the
`480p_t2v` config truncated to `--blocks 1` double-stream blocks, loads the
intersection of the real `480p_t2v_distilled` safetensors with the truncated
`state_dict` (97 tensors, 320,592,672 elements), and runs the **same** forward
under eager and under `MindieSDBackend` in one process.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
  --blocks 1 --json .local/issue127-block1.json
# 对照: 关掉本 issue 新增的两个 pattern（需先合入原 PR !617 的注册改动）, 其余保持默认
python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
  --blocks 1 --disable hunyuanvideo_qk_rope,hunyuanvideo_rmsnorm \
  --json .local/issue127-block1-off.json
```

The replaced-node histogram alone cannot say *which* pattern fired: four
registered patterns emit `npu.npu_rms_norm` and four emit `npu.npu_rotary_mul`.
Per-pattern counting is not available either — torch 2.9's
`ReplacementPatternEntry` stores a traced replacement graph, not the python
replacement callable. The second command is therefore the control: it flips
`CompilationConfig.fusion_patterns` for the two patterns this issue adds and
diffs the histogram.

| metric | default | `enable_hunyuanvideo_qk_rope` + `enable_hunyuanvideo_rmsnorm` off |
| --- | --- | --- |
| real tensors loaded / elements | 97 / 320,592,672 | 97 / 320,592,672 |
| pattern replacements | 17 | 13 |
| `npu.npu_rms_norm.default` | 4 | **0** |
| `npu.npu_rotary_mul.default` | 2 | 2 |
| `mindiesd.adaln.default` | 5 | 5 |
| `mindiesd.residual_gate_add.default` | 6 | 6 |
| `rotary_position_embedding_qk` | 0 | 0 |
| eager first call (cold) | 1.2223 s | 0.9326 s |
| first compiled call | 8.7298 s | 8.1235 s |
| repeat compiled call | 20.6 ms | 20.8 ms |
| max abs err vs eager / RMSE | 0.0332 / 0.0089407 | 0.0332 / 0.0089594 |
| cosine vs eager | 0.99998856 | 0.99998844 |
| repeat compiled max abs err | 0.0 | 0.0 |
| peak allocated NPU | 0.7010 GiB | 0.7010 GiB |

- **All four `npu_rms_norm` nodes are this issue's pattern.** Disabling
  `enable_hunyuanvideo_rmsnorm` drops the histogram from 4 to 0 and the total
  from 17 to 13 while every other target is unchanged — one replacement per
  `qk_norm_layer` site, exactly the `img_q`/`img_k`/`txt_q`/`txt_k` four sites the
  second section predicts for a single double-stream block.
- **`rotary_position_embedding_qk` still does not fire**, in either arm. The two
  `npu_rotary_mul` nodes survive disabling both new patterns, so they come from an
  existing single-tensor rope pattern and not from this issue; the paired-QK
  pattern that consumes them never matches. That agrees with the operator finding
  above (the model asks for `rotated_interleaved`, `aclnnApplyRotaryPosEmb`
  implements `rotated_half`).
- **The fusions are numerically faithful at bf16.** Eager and compiled agree at
  `cosine 0.99999` with a maximum absolute error of `0.0332` in both arms, i.e.
  the four RMSNorm replacements add no error beyond bf16 rounding; the repeat call
  is bit-identical to the first (`0.0`).
- **The latency columns are not a speedup claim.** It is one truncated block, the
  first compiled call is dominated by compilation, and the two arms differ by less
  than run-to-run variance on this shared card.
- **A real defect was found and fixed along the way.** With the fusions enabled,
  the compiled forward aborted with `ValueError: x, y, and gate must be
  contiguous` from `mindiesd/layers/residual_gate_add.py`: the Wan residual-gate
  fusion raises on non-contiguous operands, but the real block hands it
  non-contiguous views, and a pattern replacement that raises takes the whole
  model forward down. The op now routes non-contiguous operands to its existing
  eager fallback (`residual_gate_op_calls` in the probe JSON: `triton 16,
  fallback 2` over the two compiled invocations, so the fallback path is
  exercised, not dead code). The pre-existing `_normalize_triton_inputs` contract
  and its `test_noncontiguous_input_raises` case are untouched.
- **What this does not cover**: the other 53 double-stream blocks, the single-stream
  blocks, the text/vision encoders, the VAE and the schedulers. This is a contract
  and numerics result on real weights, not a video-quality or end-to-end latency
  result.

## Steady-state A/B on eight real blocks

A single truncated block is too small to time — the table above reports the *first*
call in each arm, so it is dominated by compilation, and the two arms differ by
less than run-to-run variance on this shared card. The same probe with
`--blocks 8 --warmups 1 --samples 3` gives a median over three calls after one
warm-up, on 321 real tensors (1,377,990,944 elements) of `480p_t2v_distilled`:

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
  --blocks 8 --samples 3 --json .local/issue127-block8.json
python research/optimization/issue-127-hunyuanvideo15-fusion/hunyuanvideo_real_block_probe.py \
  --blocks 8 --samples 3 --disable hunyuanvideo_qk_rope,hunyuanvideo_rmsnorm \
  --json .local/issue127-block8-off.json
```

| metric | default | both 127 patterns off |
| --- | --- | --- |
| real tensors / elements | 321 / 1,377,990,944 | 321 / 1,377,990,944 |
| pattern replacements | 67 | 35 |
| `npu.npu_rms_norm.default` | 32 | **0** |
| `npu.npu_rotary_mul.default` | 16 | 16 |
| `mindiesd.adaln.default` | 21 | 21 |
| `mindiesd.residual_gate_add.default` | 10 | 10 |
| eager median (1 warm-up, 3 calls) | 49.910 ms | 52.454 ms |
| compiled median (1 warm-up, 3 calls) | **63.308 ms** | **71.869 ms** |
| max abs err vs eager / RMSE | 0.0859375 / 0.0166519 | 0.0859375 / 0.0165342 |
| cosine vs eager | 0.9999344 | 0.9999361 |
| repeat compiled max abs err | 0.0 | 0.0 |
| peak allocated NPU | 2.6705 GiB | 2.6705 GiB |

- **The two patterns make the compiled path 11.9 % faster**: 71.869 ms → 63.308 ms
  for the same eight blocks. This is a comparison *between two compiled arms*, not
  an end-to-end speedup, and the eager medians of the two arms themselves differ by
  5.1 % (49.910 vs 52.454 ms) across two processes on this shared card — so the
  effect is roughly twice the observed run-to-run noise, not an order of magnitude
  above it. Read it as "the fusion pays for itself inside the compiled graph", no
  more.
- **The compiled path is slower than eager at this scale** (63.308 ms vs
  49.910 ms in the default arm). Eight blocks is a graph too small to amortise
  compilation and dispatch; the same inversion shows up in the issue-130 layer
  probe. Nothing here is evidence that this issue makes the model faster end to
  end.
- **The switch does not change the numerics.** Both arms agree with eager to the
  same `max abs error 0.0859375` and to `cosine 0.99993`, and both repeat
  bit-identically (`0.0`). The RMSE differs only in the third significant digit
  (0.016650 vs 0.016534), which is bf16 rounding. Disabling the two patterns
  removes exactly the 32 `npu.npu_rms_norm` nodes and 32 of the 67 replacements,
  while the 16 `npu.npu_rotary_mul` and the `adaln`/`residual_gate_add` targets are
  unchanged — the same attribution the single-block table gives, now on eight
  blocks.
- **`rotary_position_embedding_qk` still does not fire** on eight blocks either,
  for the `rotated_interleaved` versus `rotated_half` reason given above.

## What is still not verified

A partial `tencent/HunyuanVideo-1.5` snapshot (129 GiB) is present locally:

- real transformer weights for four of the eleven variants — `480p_i2v`,
  `720p_i2v`, `480p_t2v_distilled` and `1080p_sr_distilled` (32 GiB each);
- the `vae` safetensors (`diffusion_pytorch_model.safetensors`);
- **only `config.json`** for the remaining seven transformer variants and for
  both `upsampler` variants;
- the Qwen2.5-VL-7B text encoder, since downloaded to
  `text_encoder/llm` (5 safetensors shards, 16.6 GB);
- **nothing** for the other pipeline components named in the top-level
  `config.json`: `byt5_tokenizer`, `scheduler` and `vision_encoder`.

Two environment adaptations were needed to get a real forward at all, both in the
probe rather than in third-party code: `hyvideo`'s `parallel_states.build_mesh`
hardcodes `"cuda"` (it fails at `torch._C._cuda_setDevice` on this build, so the
probe monkeypatches it to `"npu"`), and `MMDoubleStreamBlock.__init__`
unconditionally does `int(os.getenv("ENABLE_ASYNC_COMMUNICATION"))`, which the
probe defaults to `0` (single card, no async communication to enable).

Therefore: **no engine-level end-to-end latency and no video-quality result is
claimed here.** What remains is not a missing download but capacity — the
480p/720p transformer stack is 33.3 GiB in bf16 and the text/vision encoders are
on top of that, against a 32 GiB memory cgroup and a single 32 GB card — so the
executable maximum on this allocation is the truncated-block forward reported
above. The hit count and the numerics are now measured on a real forward with
real weights rather than on the module in isolation; assembling the full pipeline
needs a larger allocation.

# Issue 102: Wan2.2 Quantization API Audit

## Scope

This deliverable records the current MindIE-SD contract for Wan2.2 online and
offline quantization. It is an API and validation baseline; it does not claim
full model-quality or end-to-end performance acceptance.

## Current entry points

| Path | Interface | Expected artifact |
| --- | --- | --- |
| Offline/PTQ | `quantize(model, quant_des_path, quant_config=...)` | msmodelslim weight safetensors and description JSON |
| Config-only offline | `quantize(model, quant_config=QuantConfig(quant_des_path=...))` | same as above |
| Online | `quantize(model, online_config=OnlineQuantConfig(...))` | no pre-quantized weight file |
| Wan2.2 example | `examples/dummy_run/wan_infer.py --quant {bf16,w8a8,fp32}` | deterministic dummy model verification |

`QuantConfig` takes precedence when a field is supplied both by a description
JSON and by the caller. Legacy keyword arguments remain accepted and are
normalized into `QuantConfig`.

## Required Wan2.2 procedure

1. Build or load the floating-point Wan2.2 transformer and move it to the NPU.
2. For offline PTQ, keep the rank-specific description and safetensors files
   together and call `quantize` before the first forward pass.
3. For online quantization, pass `OnlineQuantConfig` and use a fixed activation
   dtype (`float16` or `bfloat16`) matching the model.
4. In every denoise iteration, call
   `TimestepManager.set_timestep_idx(i)` before invoking the transformer when a
   timestep policy is configured.
5. Run the same seed, dimensions, denoise schedule, and number of steps for
   floating, offline-unfused, and fused candidates.

## Validation evidence

The archive includes a rank-0 two-transformer descriptor template at
`research/quantization/issue-102-wan22-quantization/quant_descriptions/wan22_w8a8_rank0.json`
(historically `examples/wan/quant_descriptions/wan22_w8a8_rank0.json` in PR `!610`);
its keys are explicitly
marked as checkpoint-dependent examples rather than fabricated weight output.
The existing unit suite exercises descriptor parsing, config precedence,
online layer selection, unsupported combinations, and timestep behavior:

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q tests/quantization/test_config.py tests/quantization/test_quantize.py
```

The dummy Wan2.2 path provides a hardware smoke test without requiring model
weights:

```bash
source /workspace/MindIE/.local/activate.sh
python examples/dummy_run/wan_infer.py --quant w8a8
```

These checks establish API and operator wiring only. They do not substitute
for a real Wan2.2 checkpoint, VBench score, peak-memory measurement, or
end-to-end latency report.

The domestic ModelScope client was installed from the Tsinghua PyPI mirror and
successfully retrieved metadata, indexes and tokenizers for the exact
Wan2.2 repositories `Wan-AI/Wan2.2-T2V-A14B-Diffusers`,
`Wan-AI/Wan2.2-T2V-A14B` and `Wan-AI/Wan2.2-I2V-A14B`. The T2V Diffusers
transformer weight shards are now locally available and have been index- and
`safe_open`-validated. These resources establish the correct two-transformer/
config naming path but cannot by themselves provide Wan2.2 quality evidence.
Wan2.1 metadata probes were
also completed and are not treated as target-model evidence.

The real Wan2.2 Diffusers transformer config was also exercised without loading
weights:

```bash
python research/quantization/issue-102-wan22-quantization/wan22_config_smoke.py \
  /path/to/Wan2.2-T2V-A14B-Diffusers/transformer/config.json
```

Using the ModelScope config, the tiny graph constructed as
`WanTransformer3DModel` with `24,208` parameters. This validates the actual
Wan2.2 class/config contract, while deliberately making no checkpoint quality
or latency claim.

The descriptor keys were checked against that same tiny real-config model's
`named_modules()` output; all six `blocks.0.attn{1,2}.to_{q,k,v}` entries match.
Running the example suite from `tests/` with `PYTHONPATH=..` reports
`32 passed` when `MINDIE_WAN22_CONFIG` points at the ModelScope transformer
config, and `31 passed, 1 skipped` when the optional variable is unset. The
latter path is intentional: an unset variable must skip, while a configured
non-file path fails explicitly instead of being mistaken for the current
directory.

## Checkpoint validation

The current download contains all 12 readable Safetensors shards for the
primary `transformer`; each opens with `safetensors.safe_open` and exposes the
expected tensor metadata. Both transformer indexes now reference 12 existing shards,
and every shard in both directories opens successfully. This is
artifact-integrity evidence, not an NPU quality/performance result.

After installing `accelerate` from the Tsinghua mirror, the complete primary
transformer was loaded with Diffusers using `torch_dtype=torch.bfloat16` and
`low_cpu_mem_usage=True`. The load read all 12 shards and reported
`14,288,491,584` parameters with empty `missing_keys`, `unexpected_keys`, and
`mismatched_keys`. Parameters were on CPU with BF16 weights and the expected
FP32 keep modules. This proves the primary checkpoint/config/API contract;
the dual-transformer pipeline and end-to-end quality/performance remain open
until the device-sized pipeline run is available.

The completed `transformer_2` checkpoint was loaded with the same Diffusers
settings. It also read all 12 shards and reported `14,288,491,584` parameters
with empty `missing_keys`, `unexpected_keys`, and `mismatched_keys`; its
parameter dtype set was BF16 plus the expected FP32 keep modules. This
establishes real dual-transformer checkpoint/config/API compatibility on CPU.

### Full-depth NPU forward

`research/quantization/issue-102-wan22-quantization/tests/test_wan_checkpoint_npu.py`
(historically `tests/test_wan_checkpoint_npu.py` in PR `!610`) adds opt-in integration coverage for both
complete checkpoints on the allocated 910B4. No layers are removed and no
Diffusers precision methods are patched. The test preserves FP32 keep modules
and uses standard NPU BF16 autocast. Both components run sequentially on the
same device; they are never resident simultaneously.

```bash
source /workspace/MindIE/.venv311/bin/activate
export MINDIE_WAN22_CHECKPOINT=/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master
pytest -q -s research/quantization/issue-102-wan22-quantization/tests/test_wan_checkpoint_npu.py
```

Result: `2 passed in 188.38s`. Without the opt-in variable, the tests report
`2 skipped`. A configured missing or invalid checkpoint fails rather than
silently skipping. Each test checks loading diagnostics, 40 block hook calls
per forward, finite outputs, and exact repeatability over two forwards.

| Component | Timestep | Output shape | Second forward (ms) | Peak allocated (GiB) |
| --- | --- | --- | --- | --- |
| transformer | 900 | [1, 16, 2, 8, 8] | 121.67 | 26.82 |
| transformer_2 | 100 | [1, 16, 2, 8, 8] | 134.03 | 26.82 |

These are single synchronized forward measurements after one warmup, excluding
checkpoint loading, device transfer, and output transfer to CPU. They are not
formal latency benchmarks or speedup claims. Inputs are seeded synthetic
latents and 16 synthetic text tokens, not encoded prompts. No scheduler, VAE,
quantization, or video-quality evaluation participates in this test.

This phase adds regression coverage for existing behavior, not a new runtime
implementation; there is no implementation red/green claim. Validation is
serial because only one 32 GiB NPU is available. No public API, model source,
or shared workflow is changed. The example's full-pipeline `.to(device)`
still requires an offload strategy for this device: two BF16 transformers
alone exceed its HBM capacity.

The example entry was corrected so `WanPipeline.from_pretrained` remains on
CPU while `quantize_pipeline` constructs online/offline quantized layers; the
pipeline moves to NPU only after quantization. This avoids the previous
pre-quantization allocation of both 14B BF16 transformers on a 32 GiB device.
`research/quantization/issue-102-wan22-quantization/tests/test_wan_quantization_example.py`
(historically `tests/test_wan_quantization_example.py` in PR `!610`) reported
`31 passed, 1 skipped` (32 passed once `MINDIE_WAN22_CONFIG` is set) and locks this ordering. The change makes the W8A8 path feasible to attempt on
this device; it does not claim that a complete quantized video pipeline or
quality gate has passed.

### Real W8A8 forward

The same integration test optionally compares each BF16 checkpoint with its
online W8A8 conversion. It moves the model back to CPU before conversion,
keeps `*time_embedder*` in W16A16, and moves the converted model to NPU.
The two transformers are still evaluated sequentially, not as a pipeline.

```bash
source /workspace/MindIE/.venv311/bin/activate
export MINDIE_WAN22_CHECKPOINT=/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master
MINDIE_WAN22_TEST_QUANT=1 pytest -q -s research/quantization/issue-102-wan22-quantization/tests/test_wan_checkpoint_npu.py
```

Result: `2 passed in 192.80s`. For each component the test verifies that all
404 eligible Linear modules become `W8A8OnlineQuantLinear`, their weight
buffers are INT8, and the actual `npu_quant_matmul` API executes 808 times
across two forwards. It requires finite output and exact repeatability.
FA remains unquantized. Original Diffusers precision logic is preserved.

| Component | BF16 (ms) | W8A8 (ms) | W8A8 peak allocated (GiB) | MSE vs BF16 | Max absolute error |
| --- | --- | --- | --- | --- | --- |
| transformer | 129.06 | 149.88 | 13.55 | 0.00057316 | 0.083008 |
| transformer_2 | 136.12 | 154.68 | 13.55 | 0.00065078 | 0.088745 |

BF16 peak allocated memory in this run was 26.82 GiB per component. W8A8
reduces resident forward memory but is slower for this short synthetic
sequence. Timings are single synchronized samples after one warmup, excluding
loading, conversion, and transfers; no formal speedup is claimed. Reported
errors are diagnostic latent errors, not video-quality thresholds. No prompt
encoder, scheduler or VAE was evaluated, and offline PTQ was not exercised.
The entry-order regression test now invokes `main()` with mocked pipeline
and device interfaces, asserting load -> quantize -> move -> forward rather
than checking source text. No runtime implementation changes were necessary
for this validation extension.

## Acceptance gaps

### CPU-offloaded full pipeline attempt

`research/quantization/issue-102-wan22-quantization/tests/test_wan_pipeline_npu.py`
(historically `tests/test_wan_pipeline_npu.py` in PR `!610`) adds an opt-in real `WanPipeline` smoke test for
BF16 and online W8A8 modes. It loads the local dual-transformer checkpoint,
uses `enable_model_cpu_offload(device="npu:0")`, runs four denoising steps at
256x256 with five frames, and checks both transformer stages, VAE decode,
finite/non-constant output, and output shape. The default path skips without
`MINDIE_WAN22_TEST_PIPELINE=1`, so ordinary CI does not download or allocate
the model.

The BF16 run was attempted on the 910B4 with the complete checkpoint. The
first transformer loaded, but the second 14B transformer remained in CPU
checkpoint construction for over 27 minutes without entering inference and
was terminated without completing loading. The observed final process state
was `ptrace_stop`, not proof of an uninterruptible I/O wait. NPU
memory returned to 2.9 GiB driver baseline after cleanup. Therefore no
full-pipeline latency, video output, or quantized pipeline result is claimed
from this attempt. The existing serial full-depth transformer and W8A8
operator evidence above remains valid.

The subsequent resource audit found a concrete capacity mismatch:
`/sys/fs/cgroup/memory/memory.limit_in_bytes` is `34359738368` (32 GiB),
despite `free -h` showing roughly 2 TiB of host RAM. The two BF16 transformer
parameter sets alone require approximately 53.2 GiB. CPU model offload only
reduces NPU residency; it cannot make the initial full CPU load fit this
container. The cgroup reported 46,026,766 allocation-limit hits at the audit,
although this cumulative counter cannot be attributed exclusively to this run.

The opt-in test now accepts `MINDIE_WAN22_DISK_OFFLOAD` as a directory
for Accelerate disk offload. It loads and offloads each complete component
before loading the next, without truncating layers or changing model precision.
Use a fresh directory per checkpoint to avoid reusing stale offload weights;
the loader separates BF16 and online data into mode-specific subdirectories.
`load_offline_transformer` now enforces this rule by rejecting any existing
non-empty offload directory before model construction, preventing Accelerate's
silent `index.json` reuse. The regression is covered by
`research/quantization/issue-102-wan22-quantization/tests/test_wan_ptq_export.py`;
the complete export/offline round-trip suite
passes `6 tests` on the prepared NPU environment.
For online validation, it marks quantized Linear buffers persistent on the
disposable test model only, so Accelerate serializes and offloads INT8 weights
instead of keeping nonpersistent buffers on NPU. A real small-layer regression
verifies exact NPU outputs before/after disk offload and meta residency between
forwards. No production quantization serialization behavior is changed.

After installing `ftfy==6.3.1` from the Tsinghua mirror, the complete BF16
pipeline passed (`1 passed, 1 deselected in 254.03s`). It encoded the prompt,
executed two high-noise and two low-noise transformer steps, and decoded the
VAE once. Output shape was `[1,5,256,256,3]`, finite and nonconstant. The
single synchronized request took `119664.26 ms` and peak NPU allocation was
`1.9629 GiB`; this includes disk-to-device transfers and scheduler CPU fallback,
but excludes checkpoint loading. This is a four-step functional smoke, not a
warm steady-state benchmark or a VBench/visual quality pass. The BF16 artifact
is retained locally at `.local/validation/wan22-disk/bf16.npy`.

The online W8A8 run also passed (`1 passed, 1 deselected in 361.80s`), with
404 converted Linear layers in each transformer and exactly 1,616 real
`torch_npu.npu_quant_matmul` calls over four steps. It used the same prompt,
seed 102, CFG 1.0, five frames and 256x256 resolution. Text encoding, the two
noise stages and VAE decode had the same call counts as BF16. The request took
`64346.65 ms`, with `1.9629 GiB` peak NPU allocation. VAE/text encoder remain
floating point and FA is not quantized. Both runs include the scheduler's
`aten::_linalg_solve_ex` CPU fallback. Different file-cache states and single
unwarmed measurements preclude a formal speedup claim; peak memory is dominated
by non-transformer work with this layer-wise offload policy.

Aligned decoded frames have MSE `0.000139960`, MAE `0.00765944`, maximum absolute
error `0.265625`, and PSNR `38.540 dB` (data range 1). These compare online
quantization against BF16, not fusion against a quantized baseline. Both frame
strips were inspected and are visibly coarse/textured after only four steps;
no image/video quality gate is passed. The paired `.npy` files and frame-strip
PNGs are kept in `.local/validation/wan22-disk/`, outside Git.

Reproduction from the issue worktree. The checkpoint stores both transformers
in FP32 (`transformer/` and `transformer_2/` are 54 GB each, 92 F32 tensors in
the first shard of each), so a BF16 conversion pass is what the disk-offload
directory holds; budget tens of GiB of free space per run and run one mode at a
time on the single NPU:

```bash
source /workspace/MindIE/.venv311/bin/activate
export MINDIE_WAN22_CHECKPOINT=/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master
export MINDIE_WAN22_TEST_PIPELINE=1
export MINDIE_WAN22_DISK_OFFLOAD=/path/to/fresh/checkpoint-specific-offload
pytest -q -s research/quantization/issue-102-wan22-quantization/tests/test_wan_pipeline_npu.py -k bf16
pytest -q -s research/quantization/issue-102-wan22-quantization/tests/test_wan_pipeline_npu.py -k online
```

The real runs preceded the final mode-subdirectory isolation change and used
separate temporary roots. Regression tests validate mode isolation and component
load/offload ordering. Their initial failures (missing loader and incorrect
mode path) were observed before implementation. A separate NPU regression
requires identical quantized output and meta-device storage between forwards.
The experiment is serial because only one NPU is allocated. No public API,
production quantization persistence, navigation, or version metadata changed.
Future model load diagnostics must inspect cgroup limits, not host `free` alone.

### Matched BF16 versus online W8A8 benchmark

The first acceptance bullet asks for a fixed prompt/seed comparison of peak NPU
memory and synchronized latency against the floating-point baseline. On
2026-09-12 both modes ran the same user-facing entry
(historically `examples/wan/quantization_example.py` in PR `!610`, now archived at
`research/quantization/issue-102-wan22-quantization/quantization_example.py`) on the same 910B4, against the same
checkpoint, with the same prompt (`a red kite over a mountain lake`), seed
`102`, four denoising steps, 256x256 and 17 frames. Only `--mode` differed;
both used the same disk-offload root layout and `--repeat 2`, which reports the
**first** attempt as a cold latency and the **last** as a warm one. Checkpoint
loading and the host-side quantization pass are outside the timed region.

| mode | warm latency | cold latency | peak allocated | peak reserved |
| --- | --- | --- | --- | --- |
| `bf16` | `99652.60 ms` | `100848.15 ms` | `2010.95 MiB` | `2916.0 MiB` |
| `online` (W8A8) | `59922.69 ms` | `69291.61 ms` | `2010.95 MiB` | `2946.0 MiB` |

Both modes produced the same output shape `[1, 17, 256, 256, 3]`; only the
`online` (W8A8) mode converts 404 Linear layers per transformer, whereas the
`bf16` baseline skips quantization (0 converted Linear layers and 0
`npu_quant_matmul` calls). Under these conditions the W8A8 warm
latency is `1.66x` lower and the cold latency `1.46x` lower than BF16; declared
peak allocation is identical at `2010.95 MiB` and reserved peak differs by
`30 MiB`. The identical allocation figure is expected rather than a bug: with
layer-wise disk offload the peak is reached by non-transformer work (VAE decode
and the text encoder, both still floating point), and FA is not quantized, so
weight precision does not move the reported peak. This is one paired
single-card measurement with two in-process attempts per mode, not a
statistically controlled benchmark: file-cache state, the scheduler's
`aten::_linalg_solve_ex` CPU fallback and allocator warm-up all remain
confounders, and neither mode is faster in a way that the repository should
quote as a performance guarantee. Only one `min_reserved`/offload policy was
measured.

### VBench comparison

Both modes produced pixels through the same VAE decode path: in the historical
2026-09-12 run the latents were decoded once by the VAE into RGB pixel `.npz`
files (in the current archived script, `--save-frames` defaults `--output-type`
to `np` and rejects `--output-type latent` so saved `.npz` files always contain
VAE-decoded RGB pixels directly), and
`research/quantization/issue-102-wan22-quantization/pack_frames_for_vbench.py`
adapted the two `.npz` files into the layout expected by the issue #282
harness. The adapter refuses runs whose prompt, seed, steps, frame count, or
resolution disagree (with `--fps` explicitly passed as the uniform output
encoding parameter), so the two videos evaluated are
provably the same configuration; the only lossy step is the documented
round-to-uint8 conversion. VBench then ran on CPU over the two 17-frame,
256x256, 8 fps videos (`elapsed_s: 303.2`); the videos and the raw
`summary.json` stay in `.local/vbench-102/`, outside Git.

| dimension | BF16 | online W8A8 | note |
| --- | --- | --- | --- |
| subject_consistency | 0.941180 | 0.953676 | |
| background_consistency | 0.935948 | 0.942562 | |
| aesthetic_quality | 0.432179 | 0.395537 | largest gap in this table |
| imaging_quality | 65.463302 | 64.038505 | 0-100 scale |
| temporal_style | 0.221739 | 0.206011 | |
| overall_consistency | 0.221739 | 0.206011 | same value as `temporal_style` in this build |
| temporal_flickering | 0.982259 | 0.982108 | |
| motion_smoothness | 0.991283 | 0.990869 | |
| human_action | not measured | not measured | evaluator returned `False` |
| dynamic_degree | not measured | not measured | evaluator returned `False` |

Two caveats must be read with the table:

- `human_action` and `dynamic_degree` returned the evaluator's boolean `False`
  for both videos. That is a *missing* measurement, not a score of zero, so it
  must not be reported as "both modes scored 0.0" or as a quality collapse.
  Likewise `overall_consistency` reproduces `temporal_style` exactly in this
  VBench build, so seven distinct dimensions were actually scored, not ten.
- One prompt and one seed cannot establish a tolerance for motion, text
  alignment or temporal consistency. Of the seven distinct scored dimensions,
  five favour BF16 and two favour W8A8, all by small margins except
  `aesthetic_quality` (`0.037`) and `imaging_quality` (`1.42` on a 0-100
  scale). That is consistent with "quantization did not collapse this
  configuration", and it is not evidence of quality parity, nor a passed
  quality gate. The four-step render is a functional smoke, and both videos
  were inspected and are visibly coarse.

### Batched prompt throughput

`--batch-size N` repeats the same prompt N times and reports both the batch
latency and `latency_ms_per_video`, so the throughput the acceptance bullet
asks for is measured rather than derived from the single-stream number. The
batched measurement is taken with the same prompt, seed, geometry and
disk-offload policy as the runs above, so batch size is the only variable.

Current archived command (run from the repository root; in historical PR `!610`
this was invoked as `python -m examples.wan.quantization_example`):

```bash
python research/quantization/issue-102-wan22-quantization/quantization_example.py \
  --model-config <Wan2.2-T2V-A14B-Diffusers> --mode bf16 \
  --disk-offload .local/offload-102 --steps 4 --seed 102 \
  --num-frames 17 --height 256 --width 256 --output-type latent \
  --repeat 2 --batch-size 1 --prompt "a red kite over a mountain lake"
```

| batch size | batch latency (warm) | first call | per video | peak allocated | peak reserved | output shape |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 90602.46 ms | 104066.28 ms | 90602.46 ms | 2011.26 MiB | 2262.0 MiB | `[1, 16, 5, 32, 32]` |
| 2 | 94588.14 ms | 104571.68 ms | **47294.07 ms** | 2016.52 MiB | 2420.0 MiB | `[2, 16, 5, 32, 32]` |

Batching two identical prompts **halves the per-video time (1.92x
throughput)** while the batch latency grows by only 4.4% and peak allocation
grows by 0.3% (2011.26 -> 2016.52 MiB). The denoising loop is therefore
batch-amortized: the per-step weight streaming, not the activation buffer, is
what dominates both time and memory under disk offload. Peak *reserved* memory
rises more (2262 -> 2420 MiB, 7.0%) than peak allocated, so a caller sizing HBM
should budget for the reserved pool.

Two limits apply. First, both rows repeat a **single** prompt, so this measures
batch amortization, not a multi-prompt serving mix. Second, `batch_size` is set
by the caller and is not admission-controlled: a batch of two is what fits the
validated 32 GiB cgroup, and larger batches were not attempted.

### User-facing disk-offload entry

The validated component loader is archived in
`research/quantization/issue-102-wan22-quantization/quantization_example.py`
(historically `examples/wan/quantization_example.py` in PR `!610`); the
integration test imports it rather
than maintaining a test-only implementation. The CLI accepts `--disk-offload`
for BF16, online, and offline modes, rejects combining it with `--cpu-offload`,
and applies BF16 NPU autocast during inference. Each invocation creates
a unique directory under the requested parent; old indexes are never reused.
Regression tests check repeat-call isolation, preservation of existing files,
component order, mode selection, the CPU generator and the main entry's
placement behavior. The new entry tests initially failed before implementation.

On 2026-09-10 the real user-facing command completed with exit code 0
(historical PR `!610` invocation used `python -m examples.wan.quantization_example`;
from this archive run `python research/quantization/issue-102-wan22-quantization/quantization_example.py`):

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python research/quantization/issue-102-wan22-quantization/quantization_example.py \
  --model-config /workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master \
  --mode online --disk-offload /workspace/wan22-cli-offload \
  --steps 4 --output-type np
```

```json
{"mode":"online","steps":4,"seed":102,"latency_ms":61300.76464,"peak_allocated_mb":2010.01123046875,"peak_reserved_mb":2028.0,"output_shape":[1,5,256,256,3]}
```

Both transformers reported 404 converted Linear layers and no quantized FA
layers. The scheduler again reported CPU fallback for `_linalg_solve_ex`.
This is an actual CLI smoke result, not a mock or a formal speedup benchmark.
The described suites pass; with the opt-in environment switches unset, the
skipped cases are exactly the real pipeline cases that need a checkpoint. Code checks pass
with the formatter skipped to preserve unrelated pre-existing formatting, and
the example guide passes Markdown lint. The guide documents dependencies,
capacity limits, file lifecycle and measurement boundaries. No library-wide
serialization, version metadata, or site navigation changes were required.

### Remaining acceptance requirements

- Capture fp16/bf16 baseline versus W8A8 (and any selected FP8 mode) using a
  fixed prompt/seed and report peak NPU memory and synchronized latency.
  **Covered for BF16 versus online W8A8** by the matched table above: fixed
  prompt/seed/geometry, cold and warm synchronized latency, peak allocated and
  reserved NPU memory. Not covered: an FP8/`--mode offline` arm and any
  statistically controlled repetition beyond the two in-process attempts.
- Run VBench or the community-approved quality set and publish tolerances for
  motion, text alignment, and temporal consistency. **Partially covered**: the
  two modes were scored with the issue #282 VBench harness under identical
  conditions, and the two dimensions the evaluator could not score are marked
  as unmeasured. **Not covered**: tolerances. Two videos from one prompt/seed
  cannot separate a real regression from evaluator noise, so no tolerance
  threshold or quality gate is declared.
- Report batched throughput, not a single-stream figure. **Covered for a
  batch of two under disk offload** by the batched table above: `47294.07 ms`
  per video at batch 2 against `90602.46 ms` at batch 1, 1.92x. **Not covered**:
  a multi-prompt serving mix, batch sizes above two, and any batch mode other
  than BF16+disk-offload.
- The offline export contract is now exercised end to end on a one-block Wan
  transformer: `msmodelslim` data-free W8A8 dynamic export, MindIE-SD reload,
  NPU Linear output comparison, and Accelerate meta-device offload all pass.
  The real 14B transformer exports were generated for both experts. A full
  four-step Wan pipeline reached component loading but OOMed at the first
  transformer forward on the 32 GiB 910B4 cgroup (`1.96 GiB` allocation requested
  with `1.60 GiB` free). A bounded disk schedule was subsequently completed on
  the same 910B4: all four denoising steps ran with both offline W8A8
  transformers, and the saved latent decoded through the VAE with finite values
  (`shape=[1,3,5,256,256]`, range `1.796875`, 1.16 GiB peak NPU). This is a
  functional smoke result; it does not claim VBench quality or speed improvement.
  The export attempt and the round-trip checks left logs under
  `.local/validation/wan22-ptq-export/` (`cli.log`, `cli-offline2.log`,
  `transformer_2.log`, `roundtrip-tests.log`). The exported transformer
  directories themselves were not retained, so the artifact sizes are not
  claimed here. These are local validation artifacts and are intentionally not
  committed to the repository.

The fp16/bf16-versus-W8A8 latency, memory and VBench evidence above is real
hardware evidence from the recorded configuration, but tolerances and a
statistically controlled throughput sweep are still missing. This branch should
therefore still be described as `Fix part of #102`.

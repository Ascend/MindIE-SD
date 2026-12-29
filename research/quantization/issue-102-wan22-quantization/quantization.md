# Wan2.2 Quantization Example

## Environment Setup

Run from the repository root with an installed MindIE-SD build, an Ascend NPU,
and a local Wan2.2 T2V A14B Diffusers checkpoint.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # CANN toolkit environment
export TORCH_DEVICE_BACKEND_AUTOLOAD=0               # required by MindIE-SD
python -m pip install ftfy                           # prompt cleaning dependency
```

- The checkpoint must be a complete Diffusers pipeline: both transformers, text
  encoder, tokenizer, scheduler and VAE. `--model-config` points at the snapshot
  directory, not at a single component.
- Validated versions: Python 3.11, Torch/TorchNPU 2.9.0, CANN 9.1.0,
  Diffusers 0.35.2, Accelerate 1.15.0.
- Check the container's cgroup memory limit rather than `free`: the validated
  machine has a 32 GiB host cgroup and a 32 GiB NPU. See
  [Limited Host Memory](#limited-host-memory) before choosing a mode.
- `--device` defaults to `npu:0`; set it explicitly when the visible device is
  not index 0.

## Limited Host Memory

`--cpu-offload` reduces NPU residency but initially loads the entire pipeline
on CPU. Two BF16 transformer parameter sets alone need about 53 GiB, excluding
the text encoder, VAE and loading overhead. Check the container's cgroup memory
limit, not just the host RAM reported by `free`.

Use `--disk-offload` when the pipeline cannot fit in host memory (run from the
repository root against the archived entry script):

```bash
OMP_NUM_THREADS=8 python research/quantization/issue-102-wan22-quantization/quantization_example.py \
  --model-config /path/to/Wan2.2-T2V-A14B-Diffusers \
  --mode online --disk-offload /path/to/scratch \
  --steps 4 --output-type np
```

(In the original closed PR `!610`, the historical module path was
`python -m examples.wan.quantization_example`.)

Use `--mode bf16` for the matching floating-point baseline. The loader reads
and offloads one complete component before loading the next; execution streams
weights from disk to `--device` (default `npu:0`). The 32 GiB host / 32 GiB NPU
environment has been used for the full four-step integration smoke. Each mode
still needs enough host memory to load one BF16 transformer before conversion.

Allow roughly 67 GiB of additional disk space for BF16 or 40 GiB for online
W8A8, plus headroom and the source checkpoint. Every invocation creates a new
directory beneath the given parent and prints its exact path to `stderr` (so
`stdout` remains a single parseable JSON report). Existing indexes
are never reused, including after a failed run, so different checkpoints or
quantization modes cannot silently load stale weights. The files remain after
exit and must be removed when no live pipeline needs them. They are derived
offload data, not an exported portable quantized model.

Disk offload and CPU model offload are mutually exclusive. Do not call
`pipe.to(...)`, install CPU offload hooks, or remove disk hooks while using this
loader: removing hooks can restore every weight to CPU and exceed host memory.
The disk loader makes online Linear weight buffers persistent only on the
loaded example instance so Accelerate can stream INT8 weights. MindIE-SD's
library-wide serialization behavior is unchanged.

## Quantization Modes

- `bf16`: no quantization.
- `online`: W8A8 dynamic Linear quantization for both noise-stage transformers;
  time embedders remain floating point, and FA, VAE and text encoder are not
  quantized. Disk mode uses a CPU random generator and NPU BF16 autocast.
- `offline`: loads the local Diffusers pipeline, then requires
  `--quant-description` and `--quant-description-2` with the corresponding
  calibrated quantized Safetensors beside each description. The
  [descriptor template](quant_descriptions/README.md) is not calibration data.
  This archive includes
  `research/quantization/issue-102-wan22-quantization/ptq_export.py` (originally
  `examples/wan/ptq_export.py` in historical PR `!610`) for data-free W8A8
  dynamic exports from a local Wan transformer checkpoint. During export it
  preserves the source checkpoint tensor dtype for non-Linear weights and
  time-embedding Linear layers (marking them `FLOAT` in the descriptor) and
  writes the MindIE-SD `quant_model_description_w8a8_dynamic.json` plus matching
  Safetensors file. When `load_offline_transformer` reloads the export, floating
  weights are cast to BF16 while retaining Diffusers' `_keep_in_fp32_modules` in
  FP32. Export each transformer separately:

  ```shell
  python research/quantization/issue-102-wan22-quantization/ptq_export.py \
    --checkpoint /path/to/transformer \
    --output /path/to/offline/transformer
  python research/quantization/issue-102-wan22-quantization/ptq_export.py \
    --checkpoint /path/to/transformer_2 \
    --output /path/to/offline/transformer_2
  ```

  Offline disk loading maps both quantized transformers with Accelerate. On a
  910B4 with a 32 GiB cgroup, a bounded run completed all four denoising steps
  and decoded the saved latent through the VAE; this is a functional smoke
  result, not an image-quality or speed claim. CPU offload remains available on
  hosts with sufficient memory.

## Interpreting Results

The example emits one JSON report with mode, placement options, seed, steps,
prompt, geometry, synchronized request latency (cold and warm) and peak
allocated/reserved NPU memory. Resolution defaults to 256x256, length to five
frames, CFG is fixed at 1.0. `--height`/`--width` must be multiples of 16 and
`--num-frames` must satisfy `num_frames % 4 == 1`, matching the VAE's 8x spatial
and 4x temporal compression.

`--save-frames <path.npz>` stores the generated RGB frames together with the
prompt, seed, steps and mode that produced them, so an external evaluator can
score the exact pixels and trace them back to their configuration. When
`--save-frames` is specified, `--output-type` defaults to `np` (VAE-decoded RGB
pixels) and explicit `--output-type latent` is rejected. The example itself does
not run an evaluator; pack the `.npz` files into the VBench harness input layout
with the archived adapter and score them with the issue #282 harness:

```bash
python research/quantization/issue-102-wan22-quantization/pack_frames_for_vbench.py \
  --run bf16:.local/vbench-frames/bf16/frames.npz \
  --run online:.local/vbench-frames/online/frames.npz \
  --out-dir .local/vbench-102
```

Run the archived unit tests from the repository root:

```bash
pytest -q research/quantization/issue-102-wan22-quantization/tests/
```

Four steps exercise both noise stages but are only a functional smoke, not a
quality preset.

Disk transfer and any scheduler CPU fallback are included in request time;
checkpoint loading and online conversion are excluded. File-cache differences
make single-run timing unsuitable for a formal speedup claim.

`--repeat N` runs the same request N times (resetting the random generator to
`--seed` before every timed attempt so saved frames remain replayable from that
seed) and reports the first attempt as a cold latency and the last as a warm
one, so the steady-state number does not carry the first-request overhead.
Single-stream throughput can be derived from the warm latency
(`3600000 / warm_latency_ms` videos per hour, e.g. `90602.46 ms` corresponds to
about `39.73` videos per hour); it is a derived single-stream figure, not a
measured batched one.

`--batch-size N` repeats the prompt N times in one request and reports
`latency_ms_per_video` next to the batch latency. Measured under disk offload on
the validated 32 GiB cgroup with `--steps 4 --seed 102 --num-frames 17
--height 256 --width 256 --repeat 2`, a batch of two took `94588.14 ms` for two
videos against `90602.46 ms` for one, i.e. `47294.07 ms` per video and 1.92x
throughput, with peak allocation rising only from `2011.26` to `2016.52 MiB`
(reserved `2262.0` -> `2420.0 MiB`). Both rows repeat the same prompt, so this
is batch amortization rather than a multi-prompt serving mix, and batch size is
caller-set with no admission control — larger batches were not attempted. A
quality gate and statistically controlled latency remain separate requirements;
see the [validation report](issue-102-wan22-api.md).

## Troubleshooting

- **`OutOfMemoryError` at the first transformer forward** even though loading
  succeeded: host memory, not NPU memory, is the limit. A full four-step run
  without offload requested `1.96 GiB` with `1.60 GiB` free on the 32 GiB
  cgroup. Use `--disk-offload`, and make sure no other pipeline holds the same
  cgroup.
- **`ModuleNotFoundError: No module named 'tbe'` / `AclSetCompileopt` failures**:
  the CANN toolkit puts its own Python paths in `PYTHONPATH`. Prepending the
  repository with `PYTHONPATH=..:$PYTHONPATH` in a context where `$PYTHONPATH`
  stays a literal string drops those paths. Export it so the variable expands.
- **Prompt encoding fails**: `ftfy` is missing. Install it as shown above.
- **The run refuses to start with an existing offload directory**: by design.
  Offload directories are never reused, including after a failed run, so a
  different checkpoint or mode cannot silently load stale weights. Each
  invocation prints the new directory it created. Remove old ones manually once
  no live pipeline needs them.
- **Weights come back to CPU memory mid-run**: `pipe.to(...)`, CPU offload hooks
  and disk-offload hooks are mutually exclusive. Do not call `pipe.to(...)` and
  do not remove disk hooks while the loader is active.
- **Timing looks too good on a repeated run**: the second run reads the on-disk
  weights from page cache. Compare modes with the same cache state and report
  the warm number, or treat the difference as a functional smoke only.

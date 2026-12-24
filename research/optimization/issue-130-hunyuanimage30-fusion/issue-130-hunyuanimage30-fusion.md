# Issue 130: HunyuanImage 3.0 Fusion Audit

## Scope

HunyuanImage 3.0 is an image transformer and can potentially share the
existing AdaLayerNorm, residual-gate and RoPE replacement boundaries. The
repository has a dummy HunyuanImage 3 model builder for architecture
compatibility.

The full community checkpoint is present on the allocated host at
`models/HunyuanImage-3.0`, 158 GiB on disk, and the Safetensors index lists
5161/5161 tensors with every referenced shard readable. Checkpoint availability
is therefore not the blocker. The blocker is capacity: the checkpoint is already
stored in BF16 (all `model.layers.0.*` tensors in the shard headers report
`BF16`; layer 0 totals 137 tensors / 2,495,881,472 elements in the index), so
the 158 GiB on disk is within rounding of what the parameters
occupy once loaded. The host is limited to a 32 GiB memory cgroup and the Ascend
910B4 card has 32 GB of HBM.
A single layer holds 4.65 GiB of BF16 weights (2,495,881,472 elements) and its
forward peaks at 9.77 GiB of HBM, so only a couple of layers can be resident at
once and the 32-layer stack cannot be run end to end on this allocation.

## Reproducible validation

The first real checkpoint shard probe initially showed that the generic
`wan_residual_gate` candidate consumed Hunyuan's `rotate_half` subgraph. A
dedicated full-dimension `rotated_half` pattern was added and registered before
that generic candidate. The shape-safe MiniMax SwiGLU candidate also avoids
unpacking a single chunk when its fixed width is incompatible.

Using the first real transformer layer (137 tensors, 2,495,881,472 elements,
BF16) on Ascend 910B4, the compiled layer produced two
`npu.npu_rotary_mul` replacements. Eager and compiled outputs had cosine
similarity `1.0`, maximum absolute error `0.0`, RMSE `0.0`, and repeated compile
maximum error `0.0`. Peak NPU allocation was `9.77 GiB`; the compiled repeat
step took `27.5 ms` after a `12.59 s` first compile. This is a real-layer graph
and numerical result; full 32-layer image quality and end-to-end performance
remain to be measured.

The committed probe reproduces that layer-0 measurement (reproducing the
`enable_hunyuan_rope` fusion results on `experimental` requires applying the
core registration changes retained in PR `!618` / commit `43db9a3b45`, as
indexed in `README.md`):

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/optimization/issue-130-hunyuanimage30-fusion/hunyuan_image3_real_layer_probe.py \
  --layer 0 --json .local/issue130-probe-l0.json
```

| metric | first run | committed probe re-run |
| --- | --- | --- |
| replacements / `npu.npu_rotary_mul.default` | 2 / 2 | 2 / 2 |
| eager vs compiled cosine | 1.0 | 1.0 |
| max abs err / RMSE | 0.0 / 0.0 | 0.0 / 0.0 |
| repeat compiled max abs err | 0.0 | 0.0 |
| eager latency | not recorded | 0.4277 s (cold first call; steady state 14.996 ms) |
| first compiled call | 12.59 s | 12.239 s |
| repeat compiled call | 27.5 ms | 23.485 ms |
| peak allocated NPU | 9.77 GiB | 9.771 GiB |
| weights loaded | 137 tensors, 2,495,881,472 elements | 137 tensors, 2,495,881,472 elements |

The two runs agree except for the compile and repeat timings, which vary
run-to-run by about 3% and 15% respectively on this shared card; neither is
reported as a performance result. Build and weight load took `278.9 s`.

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q tests/compilation/patterns/test_wan_adalayernorm_pattern.py tests/compilation/patterns/test_wan_residual_gate_pattern.py tests/compilation/patterns/test_qwen_rope_pattern.py
```

The pattern tests compare eager and fused outputs at the operator boundary.
Re-run on the allocated 910B4 device: `7 passed` in 12.15 seconds, including
the Wan RoPE probe at the registered `[1,16,40,128]` shape.

The two pattern files this branch touches were also run separately:
`test_hunyuan_rope_pattern.py` passes (1 passed, 10.58 s), and the added
shape-safety case `test_other_swiglu_shape_does_not_break_compilation` passes
(1 passed, 9.57 s). The pre-existing MiniMax case
`test_minimax_h3_swiglu_pattern_bfloat16` at the real `half=14336` shape
segfaults inside Triton's compiler (`triton/compiler/code_generator.py`,
deeply nested `visit_BinOp` recursion). That crash reproduces on the untouched
baseline checkout `ff8eb69e5f5e323210e07362bb0e16759b8d1cad` with no branch
changes applied, so it is an environment/Triton limit rather than a regression
from this work, and no claim is made that the file passes as a whole.

They do not prove HunyuanImage 3.0 graph matching, image quality, memory or
end-to-end latency. The checkpoint is available locally, but a matched prompt
set and seed protocol plus a 32 GiB cgroup / 32 GB HBM budget large enough for
168.5 GB of transformer weights would be required for those measurements.

The bundled dummy entry was run with one layer and VAE disabled using a
ModelScope configuration snapshot for `Tencent-Hunyuan/HunyuanImage-3.0`
(15 metadata/code files; no model weight blobs):

```bash
python examples/dummy_run/hunyuan_image3_infer.py \
  --config_cache /path/to/Tencent-Hunyuan-HunyuanImage-3.0 \
  --num_layers 1 --skip-vae
```

The entry honors the checkpoint `auto_map`, dynamically loads the remote
`HunyuanImage3Config`/`HunyuanImage3ForCausalMM` classes, and completes one
warmup plus one timed latent forward. On the allocated 910B4 it built the
random-weight model with 5.24B parameters (1 requested transformer layer),
used 9.77 GB peak NPU memory, and measured `1344.12 ms` for the timed step.
This is architecture/runtime compatibility evidence only: no checkpoint
weights, compiler fusion hit count, or image-quality result is claimed.

## Local before/after on one real layer

The full stack cannot be measured here: the 32-layer transformer is 158 GiB of
weights against a 32 GiB host cgroup and a 32 GB card. What can be measured is a
**before/after on the same real layer-0** - the same real weights (137 tensors,
2,495,881,472 elements), the same forward, separate processes, with only
`CompilationConfig.fusion_patterns.enable_hunyuan_rope` flipped
(`--disable hunyuan_rope`). Each arm is one warm-up pass plus the median of
three samples.

| metric | default (pattern on) | `--disable hunyuan_rope` |
| --- | --- | --- |
| eager median (no pattern involved; the noise floor) | 14.996 ms | 15.423 ms |
| compiled steady-state median | **21.050 ms** | **22.537 ms** |
| `npu.npu_rotary_mul` nodes | 2 | **0** |
| total pattern replacements | 2 | 2 |
| replacement attribution | `npu.npu_rotary_mul` x2 | `mindiesd.residual_gate_add` x2 |
| cosine vs eager | 1.0000000000 | 1.0000000000 |
| max abs err / RMSE | 0 / 0 | 0 / 0 |
| repeated compiled call, bitwise error | 0 | 0 |
| peak allocated NPU | 9.771 GiB | 9.771 GiB |

- **The attribution is tight.** The default arm carries 2 `npu.npu_rotary_mul`
  nodes; disabling `enable_hunyuan_rope` takes them to 0. Both arms still
  perform **2** pattern replacements, because with the dedicated rotated_half
  pattern out of the way the generic `mindiesd.residual_gate_add` candidate
  consumes the same subgraph (the control arm shows `residual_gate_add` x2).
  That is the behaviour the design predicts: the dedicated pattern has to be
  registered ahead of the generic candidate or it never sees this subgraph.
- **Local timing.** The compiled steady-state median moves 21.050 → 22.537 ms（+7.1%）, i.e. the
  pattern being on is **6.6% faster** than the control arm. The two arms' *eager* medians - which
  do not touch the patterns - differ by +2.8%, a cross-process noise floor;
  the effect is about 2.5x that floor.
- **Numerically faithful.** Both arms agree with eager (cosine 1.000000 /
  1.000000, max abs err 0 / 0, RMSE 0 / 0, repeated
  call 0 / 0). The fusion adds no error beyond bf16 rounding, and
  disabling it does not make the result more accurate.
- **This is a single before/after round** (three samples per arm, one run each).
  The cross-process eager spread is already 2.8%, so 6.6% is not a
  precise figure; a firmer number needs alternating repeated rounds. What it does
  establish is that the pattern is matched, the numerics are unchanged, and the
  direction is favourable.
- **Eager beats the compiled path on a single layer.** Steady-state eager median
  is only 14.996 ms, *faster* than the compiled path's 21.050 ms. The
  `0.4277 s` eager figure in the earlier table above was a **cold first call**
  (lazy init included) and must not be compared with a repeated compiled call.
- **Not an end-to-end claim.** One real layer, compiled path only. Full 32-layer
  image quality and end-to-end latency remain blocked by the host memory cgroup
  and card HBM.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/optimization/issue-130-hunyuanimage30-fusion/hunyuan_image3_real_layer_probe.py \
  --layer 0 --num-layers 1 --samples 3 --json .local/issue130-ab-on.json
# 对照: 关掉 enable_hunyuan_rope（需先合入原 PR !618 / 43db9a3b45 的核心注册改动）
python research/optimization/issue-130-hunyuanimage30-fusion/hunyuan_image3_real_layer_probe.py \
  --layer 0 --num-layers 1 --samples 3 --disable hunyuan_rope \
  --json .local/issue130-ab-off.json
```

## Recommendation

Use the dummy builder for architecture compatibility, then profile one-step
eager/compile runs and verify fusion hit
counts before enabling any additional pattern. `enable_hunyuan_rope` ships
enabled by default, matching `enable_qwen_rope` and the issue's requirement that
the new fusion take effect automatically; the pattern must stay registered ahead
of the generic residual-gate candidate, and the default should be revisited if
image-quality or synchronized latency results later argue otherwise. The
pattern-level issue evidence is complete; what remains open is the full-stack
image-quality and performance measurement, which is blocked by the host memory
cgroup and card HBM rather than by checkpoint availability.

Environment: Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Torch 2.9.0,
TorchNPU 2.9.0, MindIE-SD baseline
`ff8eb69e5f5e323210e07362bb0e16759b8d1cad`.

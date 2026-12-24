# Issue 264: End-to-End Quantized Fusion Validation

## Scope

Closeout scope: issue 264 requests an end-to-end validation design, coverage of
at least three candidate classes, metrics, a summary and priorities. It does not
require all fourteen candidates to pass model-level evaluation. Fourteen
quality-gate tests pass; these validate the comparison tool, not model quality.

Evidence refresh: 262 has real GPTQ layer weights but no complete generation A/B/C;
263 now checks every output in an eight-call synthetic cache window (54 cache tests),
not a changing-input diffusion quality run. Issues 259/260 have floating real-Wan
VAE probes; neither provides a validated full quantized-VAE A/B/C comparison.
The matrix's model-promotion deferrals remain, but must not be read as absence of
those partial real-weight experiments. Prioritize candidate-specific manifests
and model quality over adding unrelated operator test counts.

This plan turns the 14 quantized-fusion candidates in the August task pool into comparable
end-to-end experiments. It covers three representative classes: Linear epilogues (Linear+Residual,
Linear+Activation), attention (QKV/score/output), and convolution/VAE paths. The unclaimed
candidates 250, 252, and 261 remain in the matrix as reference rows so that prioritization does
not silently omit a candidate.

## Fixed comparison contract

Each candidate is compared with the same model, prompt set, seed, resolution, frame count, step
count, precision, batch size, and NPU topology. Only the candidate switch changes. Every run must
record the git commit, CANN/Torch/TorchNPU versions, device IDs, input shapes, quantization format,
scale/zero-point layout, warmup count, and timed iterations. Five warmup iterations are excluded;
the following ten synchronized NPU iterations are timed and reported as median and mean. A difference
below 3% is noise and is not promoted as a speedup.

Every quality run records three references where applicable: (A) FP16/BF16 eager output, (B) the
quantized eager output with fusion disabled, and (C) the quantized output with the candidate enabled.
The A-to-B delta measures quantization loss; B-to-C measures fusion-only loss. A candidate cannot
pass by comparing C directly with A when B already differs from A.

## Quality and performance gates

| Gate | Measurement | Promotion rule |
| --- | --- | --- |
| Artifact | output tensors or frames, manifest, technical counters | all required artifacts exist |
| Functional | shape, dtype, finite values, residual/cache immutability | zero unexpected failures |
| Numeric | max absolute error, mean absolute error, cosine similarity; image PSNR/SSIM when applicable | freeze FP16/BF16 reference thresholds before comparison; fusion-only delta must stay within the quantization budget |
| Performance | synchronized p50/p95 latency, throughput, peak NPU memory | candidate faster than baseline by >=3%, or explicitly infeasible |
| Attribution | optimization off/on and fallback path | off restores baseline behavior |
| Visual | aligned image seeds or video frames reviewed with the artifact rubric | no medium/high new artifact; video temporal gate required |

The quality-gate contract is defined in this document (see "Fixed comparison contract",
"Quality and performance gates", and "Environment and traceability"); on `experimental`
where `evals/` is absent, `quality_compare.py` in this directory implements the frame-level
comparison rule. Image runs use fixed same-seed pairs and video runs use aligned frame
indices. PSNR/SSIM are regression evidence, not an absolute quality claim, until a
model-specific threshold is calibrated.

## Candidate matrix and priority

The rows below are the per-candidate closeout contract. “Operator evidence” means focused
contract tests only; it is not a full-model quality claim. Issues 250, 252, and 261 are retained
as reference candidates and are not represented as completed work in this checkout.

| Issue | Candidate / priority | Model entry | Off/on switch | Functional gate | Quality gate | Performance gate | Current evidence | Status / blocker |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 251 | Linear+Residual / P0 | Qwen image + Wan transformer | fusion flag | residual shape/dtype, rounding | A-B and B-C PSNR/SSIM | p50/p95 >=3% | operator contract only | deferred: no model run |
| 250 | Linear+Activation / reference P0 | Qwen image | fusion flag | activation and scale contract | same-seed 21 images | p50/p95 >=3% | not claimed | reference/unclaimed |
| 252 | QKV Projection / reference P0 | attention entry | fusion flag | layout/scale/mask | image/video aligned outputs | p50/p95 >=3% | not claimed | reference/unclaimed |
| 253 | Attention Score / P0 | attention score entry | fusion flag | mask, scale, softmax | A/B/C delta | p50/p95 >=3% | 14 focused tests | no model weights in evidence |
| 254 | Attention Output / P1 | attention output entry | fusion flag | projection/residual | A/B/C delta | p50/p95 >=3% | 3 focused tests | no model weights in evidence |
| 255 | MLP Up/Gate / P1 | Wan/Qwen MLP | fusion flag | SwiGLU/GELU contract | A/B/C delta | combined vs split p50/p95 | 5 tests; combined/split medians are recorded in the #255 report | no full-model run |
| 256 | MLP Down / P0 | Wan/Qwen MLP | fusion flag | dequant/epilogue | A/B/C delta | p50/p95 >=3% | 3 focused tests | no model weights in evidence |
| 257 | Norm Quant / P1 | transformer norm | fusion flag | norm error/finite | A/B/C delta | p50/p95 >=3% | 54 focused tests | no model weights in evidence |
| 258 | Conv2D Quant / P2 | VAE encoder/decoder | fusion flag | layout and dtype | image PSNR/SSIM | p50/p95 >=3% | 5 focused tests | no model weights in evidence |
| 259 | VAE Decode / P2 | Wan VAE decode | fusion flag | latent-to-frame shape | video visual + aligned metrics | p50/p95 >=3% | 4 chain tests | no VBench/quality run |
| 260 | VAE Encode / P2 | Wan VAE encode | fusion flag | frame-to-latent shape | reconstruction metrics | p50/p95 >=3% | 4 chain tests | no model quality run |
| 261 | RoPE/Position / reference P2 | image/video attention | fusion flag | cache shape/device | aligned output delta | p50/p95 >=3% | not claimed | reference/unclaimed |
| 262 | Dequant+Matmul / P1 | quantized Linear path | fusion flag | scale/zero-point contract | A/B/C delta | p50/p95 >=3% | 24 focused tests + real Qwen GPTQ single-layer probe | real layer weights validated; no complete generation A/B/C record |
| 263 | Quant Cache / P1 | transformer cache | fusion flag | lifecycle/immutability | deterministic output | reuse p50/p95 >=3% | 23 lifecycle tests | no model quality run |

## Model matrix

| Model class | Representative entry point | Candidate coverage | Quality artifact |
| --- | --- | --- | --- |
| Image | Qwen-Image dummy/infer entry | Linear, attention, norm, RoPE | 21 same-seed PNG pairs; PSNR/SSIM + visual rubric |
| Video | Wan2.2 `examples/wan/infer_t2v.sh` | Linear, attention, Conv2D, VAE | aligned frames; temporal rubric; a Wan2.2 VBench run exists under the #282 worktree |
| Image | HunyuanImage3.0 dummy/infer entry | Linear, attention, MLP, VAE | 21 same-seed PNG pairs; visual rubric |

The dummy entries are suitable for contract and graph checks; real-weight runs are required for
quality and model-level latency claims. A candidate is marked `explicitly_deferred` when its model
weights or VBench dependency is unavailable, with the missing artifact recorded in the report.

## Reproducible commands

```bash
source .local/activate.sh
python -m pytest -q research/quantization/issue-264-e2e-validation/test_quality_compare.py
# Quality gate mode (replace <calibrated_ssim_threshold> with the model-specific frozen threshold):
python research/quantization/issue-264-e2e-validation/quality_compare.py --baseline runs/<baseline>/frames \
  --config runs/<candidate>/frames --metric ssim --threshold ssim=<calibrated_ssim_threshold> \
  --output runs/<candidate>/quality.json
```

Omitting `--threshold` runs measurement-only mode and reports
`threshold_result: "unjudged"` (rather than `"pass"`). The quality-gate CLI was
verified with `quality_compare.py --help` and its behavioral test suite
(`test_quality_compare.py`, 14 tests), covering identical-frame strict-JSON
`"inf"` PSNR handling, below-threshold failure, unrounded median boundary checks
(`0.9499996` vs `0.95`), invalid/non-finite threshold rejection, frame count
mismatch, same-count filename mismatch, resolution mismatch rejection, LPIPS
upper-bound rule, single-init AlexNet reuse across frames, partial-frame LPIPS
fail-closed rejection, offline `URLError` skip handling, unjudged measurement
mode, multi-frame aggregation, and `--output` JSON file creation. No synthetic
image pair is reported as model evidence; real-weight runs must provide aligned
frame trees and a manifest before this gate is meaningful.

For each candidate, add a focused correctness test before implementation, then run the same test
with the switch disabled and enabled. NPU timing must use `torch.npu.synchronize()` around each
sample and exclude compilation/JIT warmup. CPU-only or cannsim results may validate contracts but
must not be presented as real-device performance.

## Current evidence and limitations

The Linear+Residual probe currently has 10 passing tests on Ascend 910B4 (two rounding counterexamples
and eight W8A8 NPU reference cases). It demonstrates a visible rounding boundary but does not prove
a fused speedup. The focused evidence counts in the matrix are similarly not end-to-end evidence.
The model weights are host-level shared resources, not checkout-local: HunyuanImage-3.0
(158 GiB, Safetensors index 5161/5161 complete), HunyuanVideo-1.5 (129 GiB), Qwen-Image
(9 shards, 20,430,401,088 BF16 parameters) and Wan2.2 (both 12-shard transformers) are all
readable from this host, and a real Wan2.2 VBench run (10 dimensions) already exists under the
`#282` worktree. What this checkout does **not** have is a candidate-specific A/B/C artifact
manifest frozen against those weights, so no row below can be promoted yet.
Therefore every row remains deferred for promotion until its model run supplies aligned artifacts,
quality JSON, synchronized p50/p95 timing, and an off-identity check.

## Environment and traceability

Validation was prepared on Ubuntu 22.04 aarch64, Ascend 910B4, CANN 9.1.0, Python 3.11,
Torch/TorchNPU 2.9.0, and Triton-Ascend 3.2.0. Record the exact branch commit and `npu-smi info`
in each run manifest. The 950 reference discussion is [CANN discussion 289](https://gitcode.com/org/cann/discussions/289).

Threshold semantics are fixed: PSNR/SSIM pass when the unrounded median is at least the calibrated
threshold (with zero missing frames); LPIPS passes when the unrounded median is at most its calibrated
threshold (with zero missing frames). `video_chaos` has no absolute PSNR/SSIM gate and instead requires
visual review plus off-identity. `image_seed_deterministic` requires 21 same-seed pairs with a frozen
model-specific threshold. A timing delta strictly below 3% (`< 3%`) is noise; a speedup of at least 3%
(`>= 3%`) is required to pass the performance gate.

## Experimental branch packaging

Because `evals/` is not present on the current `experimental` baseline, the standalone `quality_compare.py` script (enforcing strict matching filename alignment, fail-closed thresholds, and strict JSON output) and its 14 behavioral tests are packaged directly under `research/quantization/issue-264-e2e-validation/`. The original diff against `dev` (`ff8eb69e5f5e323210e07362bb0e16759b8d1cad`) is preserved in closed [PR #614](https://gitcode.com/Ascend/MindIE-SD/merge_requests/614) (commit `e151dc8455ac4d7f946b041163199958056ae1a1`).

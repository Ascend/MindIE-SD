# Issue 260: VAE Encode Subchain

## Scope and candidate

The candidate encode subchain is `Conv2D(stride=2, bias) -> SiLU`, repeated in
the VAE encoder before latent projection. It is the natural location for
activation/weight quantization. Issue 258 now has a working depth-one Conv3D
adapter for the CANN quantized convolution on the tested 910B, but this issue
has not yet integrated that adapter into a full VAE encoder or measured
reconstruction quality.

## Reproducible validation

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q research/quantization/issue-260-vae-encode/test_vae_encode_chain.py
```

Note: this archived test lives under `research/quantization/issue-260-vae-encode/`
(outside `tests/`), so default pytest collection does not run it automatically.

The synthetic test uses seed 260, FP16/BF16, a stride-2 3x3 convolution with
bias and SiLU, and compares output with a FP64 CPU reference. It checks the
expected spatial downsampling, finite values and dtype-specific tolerances.
The timing case uses 10 warmups and 20 synchronized NPU samples and includes
dispatch/synchronization. It is not a full VAE or image-quality benchmark.

Rerun on the allocated 910B4 device: `4 passed in 15.17s` (72 CANN/TBE
deprecation warnings). The synchronized timing probe reported a median of
`166.71 us` over 20 samples. The warnings are environmental diagnostics from
the probe and are not treated as performance or quality evidence.

The added symmetric INT8 fake-quant latent gate uses the fixed seed and reports
MSE `1.3958125e-05`, PSNR `52.06801 dB` and maximum absolute error `0.01781225`
on the tested shape. PSNR uses the synthetic floating reference peak, so it is
not a full VAE reconstruction metric. This is a reproducible encode-subchain
quantization budget that provides the baseline needed before wiring issue 258's
Conv2D adapter into a model encoder.

## Real checkpoint round trip

`research/quantization/issue-260-vae-encode/vae_encode_checkpoint_probe.py` runs the real
`AutoencoderKLWan` weights from the local Wan2.2 T2V A14B checkpoint
(`vae/`, 126.89 M parameters) over the 17-frame 256x256 sequence that issue
`#102`'s four-step Wan2.2 pipeline actually generated on the 910B4
(`[1, 3, 17, 256, 256]`, values in `[-1.0, 0.875]`). It reports two separate
quantities, which must not be conflated:

- **latent consistency** — the NPU latent against a fully FP32 **CPU** encode
  of the same frames (a dtype-precision measurement); and
- **round-trip reconstruction** — the frames after encode-then-decode on the
  same device, against the input frames (a reconstruction measurement that the
  VAE's own 8x spatial / ~3.4x temporal compression dominates).

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/quantization/issue-260-vae-encode/vae_encode_checkpoint_probe.py \
  --input <path to issue-102 frames.npz>
```

Latent: `[1, 16, 5, 32, 32]`, mean `0.00647`, std `1.2137`,
range `[-4.077, 4.490]`.

| arm | latent PSNR vs CPU FP32 | latent max abs err | reconstruction PSNR | reconstruction SSIM | encode median | round trip median | peak NPU alloc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 (NPU) | 52.9402 dB | 0.024883 | 17.5569 dB | 0.555092 | 126.99 ms | 332.16 ms | 1.089 GiB |
| FP16 (NPU) | 71.8292 dB | 0.002829 | 17.5240 dB | 0.554916 | 125.98 ms | 328.45 ms | 1.118 GiB |
| FP32 (CPU reference) | — | — | 17.5234 dB | 0.554802 | 68.104 s (single run) | not measured | n/a |

Each NPU latency cell (`BF16` and `FP16`) is the median of 5 synchronized
samples after 2 warmups. The `FP32 (CPU reference)` encode figure (`68.104 s`)
is a single-run measurement, not a 5-sample median. The archived table values
above were recorded during the historical 910B4 run prior to updating the probe
script to wrap `timed()` in `torch.no_grad()` and release the previous dtype
arm's NPU reconstruction tensor before measuring the next arm; re-run the
updated probe on 910B to refresh NPU latency and FP16 peak-memory baselines.

What these numbers do and do not support:

- **FP16 agrees with the FP32 latent far better than BF16** (71.83 dB versus
  52.94 dB; 8.8x smaller maximum absolute error). The encoder's activations sit
  in a narrow range where FP16's 10-bit mantissa is well spent and BF16's 8 bits
  are not — the same effect issue 259 found on the decode side.
- **The reconstruction column does not discriminate between the arms, and that
  is the honest reading.** The NPU BF16/FP16 round trips score `17.5569` and
  `17.5240` dB against `17.5234` dB for the CPU FP32 round trip itself. The VAE's
  own compression sets that ~17.5 dB ceiling, so a dtype change of this size is
  invisible at the frame level. Reconstruction PSNR/SSIM is therefore reported
  as context, not as a quality gate, and no arm is claimed to be
  reconstruction-superior.
- **The CPU comparison is context, not a speedup claim.** The `68.104 s` CPU
  figure is a single-process FP32 reference on this host; the `126.99 ms` NPU
  figure is BF16 on the 910B4. They are different implementations on different
  hardware and are not a like-for-like benchmark.
- **This is still not a quantized result.** The encoder is floating point; issue
  258's quantized Conv2D adapter is not wired into it. The numbers above are the
  floating baseline that such an integration would have to beat.
- The results JSON, the per-case latency distributions and a four-panel PNG
  (input frame, CPU FP32 round trip, NPU BF16 round trip, NPU FP16 round trip)
  are written to `.local/issue260-vae/`, outside Git.

## Recommendation and limitation

Keep the current floating encode path on 910B. The issue-level requirement is
covered by the reproducible encode correctness test, synchronized timing, the
fixed-seed INT8 latent quality budget and the real-checkpoint round trip on
frames that the Wan2.2 pipeline actually generated. If the encoder dtype is
ever revisited, FP16 is the better-supported choice of the two: it costs no
measurable latency or memory here and agrees with the FP32 latent 8.8x more
closely than BF16. Revisit the quantized product path after the issue 258
adapter is integrated at the first encoder downsample with identical input
images, latent statistics, reconstruction error and end-to-end latency; that
is a separate model-promotion gate.

## Real encoder Conv2D quantization boundary

The first encoder downsample was also probed with the **real checkpoint
weights**, using `encoder.down_blocks.2.resample.1` (`96 -> 96`, `3x3`,
stride 2, with bias) and a fixed `[1,96,16,64]` FP16 input. Calibration uses a
per-tensor activation scale and per-output-channel weight scales; calibration
is outside the timed region. The timing includes the explicit bias add needed
by the current 910B interface.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/quantization/issue-260-vae-encode/real_conv2d_quant_probe.py --warmups 10 --samples 30
```

| path | median | max abs error | MSE |
| --- | ---: | ---: | ---: |
| FP16 `torch.nn.functional.conv2d` | 0.17785 ms | - | - |
| INT8 `npu_quant_conv2d` + FP16 bias add | 0.230885 ms | 0.0478516 | 8.9633e-05 |

The direct quantized path is **29.8% slower** at this shape. Passing the VAE's
FP16 bias directly to `npu_quant_conv2d` is rejected on 910B (the kernel only
advertises an int32 bias), so the measured path is not a claim of a complete
fused Conv2D+bias implementation. This is the reproducible infeasibility
boundary for the current hardware/API: keep the encoder in floating point and
revisit promotion only after a supported bias contract and compiled graph
fusion are available.

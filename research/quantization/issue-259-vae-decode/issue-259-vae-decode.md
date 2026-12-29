# Issue 259: VAE Decode Subchain

## Scope and candidate

The candidate decode subchain is `upsample -> Conv2D(+bias) -> SiLU -> clamp`
at a VAE decoder block. Issue 258 now has a working depth-one Conv3D adapter
for `aclnnQuantConvolution` on the tested 910B. This issue still does not
enable it in a full VAE: decoder integration, image-quality gates, and a
conversion-inclusive benchmark remain outstanding. The retained floating
subchain is measured as the current baseline.

Two evidence layers are reported below and must not be conflated:

- a **synthetic decode subchain** driven by the repository test suite, which is
  what carries the INT8 quantization budget; and
- a **real `AutoencoderKLWan` checkpoint** decode, which carries image quality
  (PSNR/SSIM against an FP32 CPU reference) and synchronized NPU performance for
  the current floating-point baseline.

Neither is an end-to-end text-to-video quality result: the real-checkpoint probe
feeds fixed-seed random latents, not sampled latents from the 14B transformer.

## Reproducible validation

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q research/quantization/issue-259-vae-decode/test_vae_decode_chain.py
```

Note: this archived test lives under `research/quantization/issue-259-vae-decode/`
(outside `tests/`), so default pytest collection does not run it automatically.

The test uses seed 259, FP16/BF16, NPU tensors, nearest-neighbor 2x upsample,
3x3 convolution with bias, SiLU, clamp and synchronized warm-cache timing.
It compares with a FP64 CPU reference and checks output shape, dtype, finite
values and numerical tolerance. It is a synthetic subchain, not a full VAE
checkpoint or image-quality score; the subchain test itself makes no VAE
PSNR/SSIM claim. The real-checkpoint numbers in the next section are a separate
measurement.

The timing test reports 20 synchronized samples after 10 warmups. It excludes
input generation and host reference work, but includes operator dispatch and
device synchronization. A quantized performance comparison is unavailable
because the adapter has not yet been integrated into a VAE decoder block.

Rerun on the allocated 910B4 device: `4 passed in 19.31s` (72 CANN/TBE
deprecation warnings). The warnings do not change the numerical result but are
recorded because this path launches TBE compilation helpers during the probe.

The added symmetric INT8 fake-quant quality gate, measured on NPU BF16 tensors,
reports MSE `1.0075361e-05`, PSNR `55.98799 dB` and maximum absolute error
`0.01934594` for the fixed seed. These values are NPU results, not CPU probes.
This is a quantization-budget probe over the decode subchain, not a full VAE
image-quality metric; it establishes a reproducible baseline for the Conv2D
adapter in issue 258.

## Real checkpoint validation

`research/quantization/issue-259-vae-decode/vae_decode_checkpoint_probe.py` decodes fixed-seed random
latents with the real `AutoencoderKLWan` weights from the local Wan2.2 T2V A14B
checkpoint (`vae/`, 126.89 M parameters, `z_dim=16`, 8x spatial / 4x temporal
compression). The latent construction follows the product path exactly
(`pipeline_wan.py`: `latents * latents_std + latents_mean`) and the output is
compared against a fully FP32 **CPU** decode of the same latent, so the PSNR
column is the precision cost of moving the whole decode to the NPU in that
dtype, not a quantization budget.

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/quantization/issue-259-vae-decode/vae_decode_checkpoint_probe.py
```

| case (latent) | output | dtype | PSNR vs FP32 CPU | SSIM | max abs err | median decode | peak NPU alloc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1x16x1x32x32` | 1 frame 256x256 | BF16 | 59.4092 dB | 0.999703 | 0.01962 | 19.15 ms | 0.749 GiB |
| | | FP16 | 77.1802 dB | 0.999995 | 0.00195 | 18.69 ms | 0.762 GiB |
| `1x16x3x32x32` | 9 frames 256x256 | BF16 | 59.2213 dB | 0.999665 | 0.02150 | 112.88 ms | 1.316 GiB |
| | | FP16 | 76.7990 dB | 0.999994 | 0.00313 | 112.21 ms | 1.342 GiB |
| `1x16x1x48x48` | 1 frame 384x384 | BF16 | 59.4256 dB | 0.999682 | 0.02944 | 31.83 ms | 1.075 GiB |
| | | FP16 | 77.2101 dB | 0.999994 | 0.00229 | 31.93 ms | 1.099 GiB |

The FP32 CPU reference itself took `11.4 s`, `86.4 s` and `371.7 s` for the
three cases; the peak NPU allocation across the whole probe was `1.342 GiB`.

Each latency cell is the median of 10 synchronized samples after 3 warmups,
with input generation and host reference work excluded; all outputs are finite
and the output ranges stay inside `[-1, 1]`.

The results JSON, the per-case latency distributions and the side-by-side
comparison PNGs (left: CPU FP32 reference, right: NPU BF16) are written to
`.local/issue259-vae/`, outside Git because they are multi-megabyte local
artifacts.

What these numbers do and do not support:

- **FP16 tracks the FP32 reference far more closely than BF16** on this decoder
  (77.2 dB versus 59.4 dB at the same shape; BF16 maximum absolute error is
  ~6.87x FP16's on the 9-frame case: `0.02150` vs `0.00313`). The VAE's
  activations live in `[-1, 1]`, where FP16's 10-bit mantissa is well spent and
  BF16's 8 bits are not.
- **Neither dtype is measurably faster.** Median decode times agree within
  run-to-run spread at every shape, so the probe provides no latency argument
  for changing the decoder's default dtype; see issue 140 for offload-level
  latency work.
- **Host memory, not NPU memory, bounds the comparison.** The CPU FP32
  reference decode of the 384x384 case alone takes 371.7 s and the decoder's cost
  grows quadratically with spatial size, which is why the 512x512x9-frame case
  is kept behind `--cases all`: an attempt to include it did not finish that
  case inside a 90-minute budget, so the default three cases are what is
  reported. No 512x512 claim is made.
- **This is not a quality gate and not an end-to-end result.** PSNR against a
  CPU reference measures numerical agreement, not perceptual quality of a
  generated video, and the latents are random rather than produced by the
  transformer. VAE decode stays floating point on 910B; promoting the quantized
  path is gated on FP16 bias support, full decoder integration, and end-to-end
  quality and performance verification.

## Recommendation

Keep VAE decode in floating FP16/BF16 on 910B; the real-checkpoint numbers above
give FP16 a precision argument but no latency one. The issue-level requirement is
covered by the reproducible decode subchain, the synchronized performance
measurement, the fixed-seed quantization quality gate and the real-checkpoint
decode. Revisit the product path after FP16 bias support and full decoder
integration are in place, then complete quality and performance verification on
the full decoder with identical latent, seed, output format and image-quality
metrics; that is a separate model-promotion gate.

## 真实 VAE Conv2D 量化验证

Wan2.2 真实权重 `decoder.mid_block.attentions.0.to_qkv`（384→1152，输入
`[1,384,32,32]`）在 910B4 上接入原生 `npu_quant_conv2d`。校准采用每张量
activation scale 与每输出通道 weight scale，校准不计入计时；该层的 FP16
bias 以显式加法保留并计入量化路径。30 次同步采样（10 次预热）结果为：

| path | median | max abs error | MSE |
| --- | ---: | ---: | ---: |
| FP16 `torch.nn.functional.conv2d` | 0.156575 ms | - | - |
| INT8 `npu_quant_conv2d` + FP16 bias add | 0.187050 ms | 0.0800781 | 1.3887e-04 |

因此当前 eager 量化路径**慢 19.5%**。将 checkpoint 的 FP16 bias 直接传给
`npu_quant_conv2d` 会被 910B kernel 拒绝（该接口只声明 int32 bias），所以
这里没有把不支持的 bias 参数伪装成融合成功。当前不支持默认替换 VAE
decoder；完整量化仍需支持 bias 的专用 kernel，并通过编译图 promotion gate。

复现命令：

```bash
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python research/quantization/issue-259-vae-decode/real_conv2d_quant_probe.py --warmups 10 --samples 30
```

补充：TorchAir 已提供 `npu_quant_conv2d` 的 QuantConv2D 图转换器，固定输出
FP16、4D NCHW、无 offset 时可下沉到 GE `QuantConv2D`。该图编译路径是后续
VAE block 优化的候选入口；当前单层 eager 实测整体延迟高出 19.5%（未做封装
耗时分项拆解），不能直接代表编译图融合后的最终性能。

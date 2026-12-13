# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import argparse
import functools
import hashlib
import json
import math
import statistics

import torch
import torch_npu


def _project(x, weight, scale, bias, transpose, fused):
    quantized, token = torch_npu.npu_dynamic_quant(x)
    if fused:
        return torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu_vae(
            quantized, weight, scale, bias=bias, pertoken_scale=token, transpose_x2=transpose
        )
    projected = torch_npu.npu_quant_matmul(
        quantized,
        weight.T if transpose else weight,
        scale,
        bias=bias,
        pertoken_scale=token,
        output_dtype=torch.float16,
    )
    return torch_npu.npu_swiglu(projected, dim=-1)


def main():
    parser = argparse.ArgumentParser(
        description="Paired warm QBMM + SwiGLU timing, including dynamic activation quantization"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--m", type=int, default=1797)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--layouts", nargs="+", choices=("new", "old"), default=["new"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--prefix", default="decoder.transformer_blocks.0.ff.w1")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = True
    from mindiesd.layers import _custom_ops  # noqa: F401

    generator = torch.Generator().manual_seed(9414)
    if args.checkpoint:
        from safetensors import safe_open

        with safe_open(args.checkpoint, framework="pt", device="cpu") as checkpoint:
            weight = checkpoint.get_tensor(args.prefix + ".weight").float()
            bias = checkpoint.get_tensor(args.prefix + ".bias").float()
        args.n, args.k = weight.shape
    else:
        weight = torch.randn(args.n, args.k, generator=generator) / math.sqrt(args.k)
        bias = torch.randn(args.n, generator=generator) * 0.001
    scale = weight.abs().amax(dim=1) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    quantized_weight = (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    scale, bias = scale.npu(), bias.npu()
    x = torch.randn(args.m, args.k, generator=generator, dtype=torch.float16).npu()
    calls = {}
    for layout in args.layouts:
        transpose = layout == "new"
        weight = quantized_weight if transpose else quantized_weight.T.contiguous()
        weight = torch_npu.npu_format_cast(weight.npu(), 29)
        for fused in (False, True):
            name = layout + ("-fused" if fused else "-split")
            calls[name] = functools.partial(_project, x, weight, scale, bias, transpose, fused)
    with torch.inference_mode():
        reference = next(iter(calls.values()))()
        hashes = {}
        for name, call in calls.items():
            output = call()
            assert torch.equal(output.view(torch.int16), reference.view(torch.int16)), name
            cpu = output.cpu().contiguous()
            hashes[name] = hashlib.sha256(memoryview(cpu.view(torch.uint8).numpy())).hexdigest()
        for _ in range(5):
            for call in calls.values():
                call()
        torch.npu.synchronize()
        samples = {name: [] for name in calls}
        names = list(calls)
        for index in range(8):
            order = names[index % len(names) :] + names[: index % len(names)]
            if index % 2:
                order.reverse()
            for name in order:
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                start.record()
                output = calls[name]()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end))
                del output
        print(
            json.dumps(
                {
                    "shape": [args.m, args.k, args.n],
                    "warmups": 5,
                    "samples": 8,
                    "event_ms": samples,
                    "median_ms": {name: statistics.median(values) for name, values in samples.items()},
                    "raw_output_sha256": hashes,
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                }
            )
        )


if __name__ == "__main__":
    main()

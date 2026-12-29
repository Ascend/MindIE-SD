#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Benchmark native QuantConv2D on a real Wan2.2 VAE encoder layer.

The probe deliberately keeps calibration outside the timed region. It compares
the same real layer and input between FP16 ``conv2d`` and the NPU native
``npu_quant_conv2d`` path, including the layer bias when the checkpoint has one.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from diffusers import AutoencoderKLWan


DEFAULT_MODEL = Path("/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master")
DEFAULT_LAYER = "encoder.down_blocks.2.resample.1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--layer", default=DEFAULT_LAYER)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=260)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    return parser.parse_args()


def resolve_layer(model, dotted_name):
    layer = model
    for part in dotted_name.split("."):
        layer = layer[int(part)] if part.isdigit() else getattr(layer, part)
    if not isinstance(layer, torch.nn.Conv2d):
        raise TypeError(f"{dotted_name} is {type(layer).__name__}, expected Conv2d")
    return layer


def timed(fn, warmups, samples):
    with torch.no_grad():
        for _ in range(warmups):
            fn()
    torch.npu.synchronize()
    values = []
    with torch.no_grad():
        for _ in range(samples):
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            output = fn()
            torch.npu.synchronize()
            values.append((time.perf_counter_ns() - start) / 1e6)
    return output, values


def main():
    args = parse_args()
    if args.samples < 1 or args.warmups < 0:
        raise ValueError("--samples must be >= 1 and --warmups must be >= 0")

    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    model = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float16).eval()
    layer = resolve_layer(model, args.layer)
    device = torch.device("npu:0")
    weight = layer.weight.detach().to(device)
    bias = layer.bias.detach().to(device) if layer.bias is not None else None
    x = torch.randn(
        (1, layer.in_channels, args.height, args.width),
        device=device,
        dtype=torch.float16,
    )

    # Symmetric per-tensor activation and per-output-channel weight calibration.
    activation_scale = x.abs().amax().clamp_min(torch.finfo(x.dtype).eps) / 127
    weight_scale = weight.abs().amax((1, 2, 3)).clamp_min(torch.finfo(weight.dtype).eps) / 127
    qx = (x / activation_scale).round().clamp(-128, 127).to(torch.int8)
    qw = (weight / weight_scale[:, None, None, None]).round().clamp(-128, 127).to(torch.int8)
    quant_scale = torch_npu.npu_trans_quant_param((activation_scale * weight_scale).float())
    # The 910B kernel accepts only an int32 bias. The VAE checkpoint stores an
    # FP16 bias, so keep it as an explicit post-convolution add until a matching
    # fused bias contract is available. The add remains inside the timed path.
    stride = list(layer.stride)
    padding = list(layer.padding)
    dilation = list(layer.dilation)

    def fp16_conv():
        return F.conv2d(x, weight, bias, stride, padding, dilation, layer.groups)

    def quant_conv():
        output = torch_npu.npu_quant_conv2d(
            qx,
            qw,
            quant_scale,
            stride,
            padding,
            dilation,
            layer.groups,
            0,
            "rint",
            torch.float16,
            None,
        )
        return output + bias.view(1, -1, 1, 1) if bias is not None else output

    fp_output, fp_samples = timed(fp16_conv, args.warmups, args.samples)
    quant_output, quant_samples = timed(quant_conv, args.warmups, args.samples)
    torch.npu.synchronize()
    error = (fp_output - quant_output).float()
    fp_median = statistics.median(fp_samples)
    quant_median = statistics.median(quant_samples)
    result = {
        "layer": args.layer,
        "input_shape": list(x.shape),
        "output_shape": list(fp_output.shape),
        "has_bias": bias is not None,
        "bias_mode": "explicit_fp16_add" if bias is not None else "none",
        "warmups": args.warmups,
        "samples": args.samples,
        "fp16_ms": fp_median,
        "quant_ms": quant_median,
        "speedup_percent": (1.0 - quant_median / fp_median) * 100.0,
        "max_abs_error": error.abs().max().item(),
        "mse": error.square().mean().item(),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(0),
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

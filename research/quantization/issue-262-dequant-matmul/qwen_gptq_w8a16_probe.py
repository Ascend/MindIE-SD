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

"""Validate a real Qwen GPTQ layer through MindIE's W8A16 NPU operator."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from safetensors.torch import load_file

DEFAULT_MODEL_PATH = "/workspace/models/Qwen2.5-0.5B-Instruct-GPTQ-Int8"


def unpack4(x):
    shifts = torch.arange(4, dtype=torch.int32).view(1, 4, 1) * 8
    return ((x.unsqueeze(1) >> shifts) & 0xFF).reshape(x.shape[0] * 4, x.shape[1])


def unpack4_columns(x):
    shifts = torch.arange(4, dtype=torch.int32).view(1, 1, 4) * 8
    return ((x.unsqueeze(2) >> shifts) & 0xFF).reshape(x.shape[0], x.shape[1] * 4)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.environ.get("QWEN_GPTQ_MODEL_PATH", DEFAULT_MODEL_PATH)),
        help="Path to the local Qwen2.5-0.5B-Instruct-GPTQ-Int8 checkpoint directory.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("A real Ascend NPU is required")

    root = args.model_path
    key = "model.layers.0.mlp.down_proj"
    tensors = load_file(str(root / "model.safetensors"), device="cpu")
    unsigned = unpack4(tensors[key + ".qweight"])
    qweight = (unsigned - 128).to(torch.int8)
    qzero = unpack4_columns(tensors[key + ".qzeros"]) + 1
    scale = tensors[key + ".scales"].to(torch.float16)
    group = 128
    # GPTQ stores one zero and scale per group and output channel.
    offset = (128 - qzero).to(torch.float16)
    g_idx = tensors[key + ".g_idx"].long()
    assert torch.equal(g_idx, torch.arange(qweight.shape[0]) // group)
    dequant = (unsigned.float() - qzero[g_idx].float()) * scale[g_idx].float()
    restored = (qweight.float() + offset[g_idx].float()) * scale[g_idx].float()
    torch.testing.assert_close(restored, dequant, rtol=0, atol=0)
    dtype = torch.float16
    generator = torch.Generator().manual_seed(262)
    x = torch.randn(2, qweight.shape[0], generator=generator, dtype=dtype)
    x_npu = x.npu()
    qweight_npu = qweight.contiguous().npu()
    scale_npu = scale.contiguous().npu()
    offset_npu = offset.contiguous().npu()
    # Align dequantized weight to the activation dtype before upcasting to FP32 per contract.
    dequant_aligned = dequant.to(x.dtype)
    reference = x.float() @ dequant_aligned.float()
    actual = torch_npu.npu_weight_quant_batchmatmul(
        x_npu,
        qweight_npu,
        scale_npu,
        antiquant_offset=offset_npu,
        antiquant_group_size=group,
    ).cpu()
    torch.npu.synchronize()
    err = (actual.float() - reference.float()).abs()
    dequant_device = dequant_aligned.npu()

    def timed(fn):
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        return (time.perf_counter() - start) * 1000

    for _ in range(5):
        timed(lambda: x_npu @ dequant_device)
        timed(
            lambda: torch_npu.npu_weight_quant_batchmatmul(
                x_npu,
                qweight_npu,
                scale_npu,
                antiquant_offset=offset_npu,
                antiquant_group_size=group,
            )
        )
    explicit_times = [timed(lambda: x_npu @ dequant_device) for _ in range(20)]
    fused_times = [
        timed(
            lambda: torch_npu.npu_weight_quant_batchmatmul(
                x_npu,
                qweight_npu,
                scale_npu,
                antiquant_offset=offset_npu,
                antiquant_group_size=group,
            )
        )
        for _ in range(20)
    ]
    result = {
        "model": str(root),
        "layer": key,
        "shape": list(qweight.shape),
        "max_abs_error": err.max().item(),
        "mean_abs_error": err.mean().item(),
        "reference_norm": reference.float().norm().item(),
        "output_norm": actual.float().norm().item(),
        "cached_float_median_ms": statistics.median(explicit_times),
        "fused_median_ms": statistics.median(fused_times),
        "finite": bool(torch.isfinite(actual).all()),
    }
    print(json.dumps(result, allow_nan=False))
    torch.testing.assert_close(actual, reference.to(dtype), rtol=0.03, atol=0.03)


if __name__ == "__main__":
    main()

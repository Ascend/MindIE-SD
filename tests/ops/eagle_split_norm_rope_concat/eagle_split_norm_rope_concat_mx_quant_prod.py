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

"""Ascend 950 MX accuracy, fixed-input stability and single-call profiling."""

import argparse

import torch

from tests.ops.eagle_split_norm_rope_concat.eagle_split_norm_rope_concat_accuracy_common import (
    call_dut,
    init_device,
    log_inputs,
    make_inputs,
)


ATTRS = dict(norm_type=3, rope_type=1, rotary_dim=128, eps=1e-6, output_bnsd=False, norm_out_fp32=True)
HEADS = (32, 4, 4)
SEQ = 2304
INPUT_NAMES = ("qkv", "norm_query_weight", "norm_key_weight", "rope_cos", "rope_sin")


def check_contract(outputs, fp4, device):
    dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
    shapes = [(SEQ, heads, 64 if fp4 else 128) for heads in HEADS]
    shapes.extend([(SEQ, HEADS[0], 2, 2), (SEQ, HEADS[1], 2, 2), (SEQ // 64, HEADS[2], 128, 2)])
    if len(outputs) != 6:
        raise AssertionError(f"Expected six outputs, got {len(outputs)}")
    for i, (x, shape) in enumerate(zip(outputs, shapes)):
        if x.shape != shape or x.dtype != (dtype if i < 3 else torch.uint8):
            raise AssertionError(f"Unexpected output {i}: {x.shape}, {x.dtype}, expected {shape}")
        if x.device != device or not x.is_contiguous():
            raise AssertionError(f"Unexpected output {i} device or stride: {x.device}, {x.stride()}")


def check_bytes(actual, reference, name):
    if actual.shape != reference.shape or not torch.equal(actual.view(torch.uint8), reference.view(torch.uint8)):
        raise AssertionError(f"{name} differs from reference: {actual.shape} vs {reference.shape}")


def check_inputs(inputs, snapshots, stage):
    for name, actual, reference in zip(INPUT_NAMES, inputs, snapshots):
        check_bytes(actual, reference, f"{stage} input {name}")


def check_accuracy(inputs, outputs, fp4):
    import torch_npu

    dtype = torch_npu.float4_e2m1fn_x2 if fp4 else torch.float8_e4m3fn
    plain = call_dut(inputs, **ATTRS)
    for i, axis in enumerate((-1, -1, 0)):
        data, scale = torch_npu.npu_dynamic_mx_quant(plain[i], axis=axis, dst_type=dtype, scale_alg=0)
        check_bytes(outputs[i], data, "QKV"[i])
        check_bytes(outputs[i + 3], scale, "QKV"[i] + "_scale")
        print(f"branch={'QKV'[i]} axis={axis} data and scale match exactly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--mx-format", choices=("mxfp4", "mxfp8"), required=True)
    parser.add_argument("--mode", choices=("all", "accuracy", "stress", "profile"), default="all")
    parser.add_argument("--stress-runs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=230440)
    args = parser.parse_args()
    if args.stress_runs < 1 or not 0 <= args.seed < 2**32:
        parser.error("Expected positive stress runs and a uint32 seed")
    device = init_device(args.device_id)
    fp4 = args.mx_format == "mxfp4"
    distribution = "normal" if args.mode == "profile" or not fp4 else "uniform"
    host = make_inputs(
        (SEQ, sum(HEADS), 128), HEADS, 128, torch.bfloat16, "cpu", distribution, seed=args.seed, compact=True
    )
    inputs = tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in host)
    log_inputs(inputs, **ATTRS)
    print(f"mode={args.mode} dst_type={args.mx_format} Q/K/V quantization=True/True/True", flush=True)

    def fused():
        return torch.ops.mindiesd.eagle_split_norm_rope_concat_mx_quant(
            *inputs, **ATTRS, is_q_quant=True, is_k_quant=True, is_v_quant=True, dst_type=args.mx_format
        )

    stress = args.mode in ("stress", "all")
    if stress:
        snapshots = [x.clone() for x in inputs[: len(INPUT_NAMES)]]
    torch.npu.synchronize()
    baseline = fused()
    torch.npu.synchronize()
    if stress:
        check_inputs(inputs, snapshots, "after baseline")
    check_contract(baseline, fp4, inputs[0].device)
    if args.mode == "profile":
        return
    if args.mode in ("accuracy", "all"):
        check_accuracy(inputs, baseline, fp4)
    if stress:
        frozen = [x.clone() for x in baseline]
        for run in range(args.stress_runs):
            outputs = fused()
            check_contract(outputs, fp4, inputs[0].device)
            for i, (actual, reference) in enumerate(zip(outputs, frozen)):
                check_bytes(actual, reference, f"repeat {run + 1} output {i}")
        check_inputs(inputs, snapshots, "after stress")
    if args.mode in ("accuracy", "all"):
        print(f"PASS accuracy {args.mx_format} distribution={distribution}")
    if stress:
        print(f"PASS stress {args.mx_format} distribution={distribution} repeats={args.stress_runs} inputs_unchanged")


if __name__ == "__main__":
    main()

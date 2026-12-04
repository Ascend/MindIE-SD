#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import argparse
from statistics import median
from time import perf_counter

import torch

from eagle_indexed_gate_norm_modulate_accuracy_common import (
    DTYPES,
    PROD_SHAPES,
    call_dut,
    compare,
    golden,
    init_device,
    make_inputs,
)


def packed_workload(host_inputs, device, cross_layer, precision):
    from mindiesd import indexed_gate_rms_norm_scale_shift, indexed_gate_rms_norm_scale_shift_packed

    residual, gate, branch, weight, shift, scale, indices = host_inputs
    k, d = gate.shape
    current = torch.zeros((k, 6 * d), dtype=gate.dtype)
    source = torch.zeros_like(current) if cross_layer else current
    gate_slot, shift_slot, scale_slot = (5, 0, 1) if cross_layer else (2, 3, 4)
    for table, slot, data in ((source, gate_slot, gate), (current, shift_slot, shift), (current, scale_slot, scale)):
        table[:, slot * d : (slot + 1) * d].copy_(data)
    current = current.to(device)
    source = source.to(device) if cross_layer else current
    residual, branch, weight, indices = (t.to(device) for t in (residual, branch, weight, indices))

    def sliced_args():
        return (
            residual,
            source[:, gate_slot * d : (gate_slot + 1) * d],
            branch,
            weight,
            current[:, shift_slot * d : (shift_slot + 1) * d],
            current[:, scale_slot * d : (scale_slot + 1) * d],
            indices,
        )

    def sliced():
        return indexed_gate_rms_norm_scale_shift(*sliced_args(), **precision)

    def sliced_contiguous():
        _, gate_view, _, _, shift_view, scale_view, _ = sliced_args()
        return indexed_gate_rms_norm_scale_shift(
            residual,
            gate_view.contiguous(),
            branch,
            weight,
            shift_view.contiguous(),
            scale_view.contiguous(),
            indices,
            **precision,
        )

    def packed():
        return indexed_gate_rms_norm_scale_shift_packed(
            residual,
            current,
            branch,
            weight,
            indices,
            previous_adaln=source if cross_layer else None,
            **precision,
        )

    return sliced_args, sliced_contiguous, sliced, packed


def compare_layouts(workload, args, precision):
    sliced_args, sliced_contiguous, sliced, packed = workload
    paths = (("sliced_contiguous", sliced_contiguous), ("sliced_view", sliced), ("packed", packed))
    expected = golden(sliced_args(), torch.bfloat16, **precision)
    actual = packed()
    compare(actual, expected, large=True)
    del expected
    for name, run in paths[:2]:
        for left, right in zip(actual, run()):
            assert torch.equal(left.view(torch.int16), right.view(torch.int16)), f"packed and {name} outputs differ"
    if args.triton_reference:
        from vllm_omni.diffusion.layers.indexed_modulation import indexed_gate_rms_norm_scale_shift as triton_gate

        reference = triton_gate(*sliced_args(), eps=1e-6)
        differences = []
        for name, candidate, ref in zip(("residual", "modulated"), actual, reference):
            count = (candidate.view(torch.int16) != ref.view(torch.int16)).sum().item()
            print(f"Triton {name}: different_bits_elements={count}/{candidate.numel()}", flush=True)
            differences.append(count)
        assert not any(differences), "See per-output Triton bit comparisons above"
    del actual
    samples = {name: [] for name, _ in paths}
    for _, run in paths:
        for _ in range(args.warmup):
            run()
    torch.npu.synchronize()
    for trial in range(args.repeats):
        first = trial % len(paths)
        for name, run in paths[first:] + paths[:first]:
            start = perf_counter()
            for _ in range(args.iterations):
                run()
            torch.npu.synchronize()
            samples[name].append((perf_counter() - start) * 1e6 / args.iterations)
    for name, times in samples.items():
        print(f"{name} end_to_end_us: samples={times}, median={median(times):.3f}")


def main():
    parser = argparse.ArgumentParser(description="One fused EagleIndexedGateNormModulate invocation for msprof op")
    parser.add_argument("--device-id", type=int, required=True)
    parser.add_argument("--hidden-size", type=int, choices=(2048, 5376, 6656, 7168), default=2048)
    parser.add_argument("--rows", type=int, choices=PROD_SHAPES, default=13640)
    parser.add_argument("--input-dtype", choices=("bf16",), default="bf16")
    parser.add_argument("--output-dtype", choices=("bf16",), default="bf16")
    parser.add_argument("--layout", choices=("separate", "same", "cross"), default="separate")
    parser.add_argument(
        "--norm-in-fp32",
        action="store_true",
        help="Keep residual + gate[indices] * branch in FP32 before RMSNorm.",
    )
    parser.add_argument(
        "--norm-out-fp32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep weighted RMSNorm in FP32 before modulation (default). Disable to round it to BF16.",
    )
    parser.add_argument("--compare-layouts", action="store_true", help="Compare sliced and packed calls on one NPU")
    parser.add_argument("--triton-reference", action="store_true", help="Also check both outputs against vLLM-Omni")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--msprof-mode", action="store_true", help="One target invocation; warm-up is owned by msprof op"
    )
    args = parser.parse_args()
    if args.device_id < 0:
        parser.error("--device-id must be nonnegative")
    if args.compare_layouts and (args.layout == "separate" or args.msprof_mode):
        parser.error("--compare-layouts requires --layout same or cross, outside msprof op")
    if args.triton_reference and (not args.compare_layouts or args.norm_in_fp32 or not args.norm_out_fp32):
        parser.error("--triton-reference requires --compare-layouts with norm_in_fp32=False and norm_out_fp32=True")
    if args.warmup < 0 or min(args.iterations, args.repeats) <= 0:
        parser.error("warmup must be nonnegative and repeats/iterations positive")
    device = init_device(args.device_id)
    # Host preparation keeps random-generation kernels outside the profiling target.
    host_inputs = make_inputs(
        args.rows, args.hidden_size, DTYPES[args.input_dtype], "cpu", "normal", indexed_rows=PROD_SHAPES[args.rows]
    )
    precision = {"norm_in_fp32": args.norm_in_fp32, "norm_out_fp32": args.norm_out_fp32}
    print(f"layout={args.layout} precision={precision}")
    if args.layout == "separate":
        inputs = tuple(x.to(device) for x in host_inputs)
        torch.npu.synchronize()
        outputs = call_dut(inputs, DTYPES[args.output_dtype], **precision)
    else:
        workload = packed_workload(host_inputs, device, args.layout == "cross", precision)
        if args.compare_layouts:
            compare_layouts(workload, args, precision)
            return
        torch.npu.synchronize()
        outputs = workload[-1]()
    torch.npu.synchronize()
    assert len(outputs) == 2
    for out in outputs:
        assert out.shape == host_inputs[0].shape and out.dtype == DTYPES[args.output_dtype] and out.is_contiguous()


if __name__ == "__main__":
    main()

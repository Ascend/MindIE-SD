#!/usr/bin/env python
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single forward of rms_norm_indexed_scale_shift for ``msprof op`` collection."""

import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

# The shared fixtures live beside the public-layer tests. Keep the installed mindiesd on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layers" / "index_modulation"))
from index_modulation_test_config import (
    add_scene_arguments,
    print_scene_configuration,
    scene_label,
    validate_scene_arguments,
)


def measure_public_strided(inputs, eps, iterations):
    import mindiesd
    import torch

    from index_modulation_accuracy_common import check_output_contract

    x, *other = inputs
    public = mindiesd.rms_norm_indexed_scale_shift
    # Check the view against an equivalent dense call before measuring steady state.
    reference = public(x.contiguous(), *other, eps)
    result = public(x, *other, eps)
    check_output_contract(result, inputs)
    assert torch.equal(reference.view(torch.int16), result.view(torch.int16)), "row-strided X changed the result"
    del reference, result
    torch.npu.synchronize()

    start_bytes = torch.npu.memory_allocated(x.device)
    torch.npu.reset_peak_memory_stats(x.device)
    durations = []
    for _ in range(iterations):
        start = perf_counter_ns()
        result = public(x, *other, eps)
        torch.npu.synchronize()
        durations.append((perf_counter_ns() - start) / 1000)
        del result
    peak = torch.npu.max_memory_allocated(x.device)
    print(f"public_strided iterations={iterations} median_us={median(durations):.3f} min_us={min(durations):.3f}")
    print(f"allocated_before_bytes={start_bytes} peak_allocated_bytes={peak} peak_increment_bytes={peak - start_bytes}")


def main():
    parser = argparse.ArgumentParser()
    add_scene_arguments(parser)
    parser.add_argument("--backend", choices=("native", "triton"), default="native")
    parser.add_argument("--distribution", choices=("normal", "uniform"), default="normal")
    parser.add_argument("--index-pattern", choices=("random", "repeated"), default="random")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--msprof-mode", action="store_true")
    modes.add_argument("--public-strided", action="store_true", help="Measure public API latency and allocated memory")
    parser.add_argument("--iterations", type=int, default=20, help="Synchronized public API calls for --public-strided")
    args = parser.parse_args()
    validate_scene_arguments(parser, args)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.public_strided and args.backend != "native":
        parser.error("--public-strided measures the public API on Ascend 950")
    if print_scene_configuration(args):
        return
    if args.suite == "production":
        parser.error("Use the msprof shell driver for --suite production; each profiler process runs one scene")
    import torch

    from index_modulation_accuracy_common import (
        PROD_DTYPE,
        check_output_contract,
        init_device,
        log_inputs,
        make_inputs,
    )

    device = init_device(args.device_id, require_950=args.backend == "native")

    inputs = make_inputs(
        args.rows,
        args.hidden_size,
        args.num_groups,
        PROD_DTYPE,
        "cpu",
        args.distribution,
        seed=args.seed,
    )
    x, weight, shift, scale, indices = inputs
    if args.index_pattern == "repeated":
        # ABAB gives each ping-pong slot a stable group after its first load.
        indices = torch.arange(args.rows, dtype=indices.dtype) % min(2, args.num_groups)
    if args.public_strided:
        storage = torch.full((args.rows, args.hidden_size + 7), float("nan"), dtype=x.dtype, device=device)
        x_device = storage[:, 3 : 3 + args.hidden_size]
        x_device.copy_(x)
    else:
        x_device = x.to(device)
    inputs = (x_device, *(value.to(device) for value in (weight, shift, scale, indices)))
    print(
        f"scene={scene_label(args)} target={'public' if args.public_strided else args.backend} "
        f"distribution={args.distribution} indices={args.index_pattern}"
    )
    log_inputs(*inputs, eps=args.eps)
    torch.npu.synchronize()
    if args.public_strided:
        measure_public_strided(inputs, args.eps, args.iterations)
        return
    if args.backend == "native":
        import mindiesd

        # The public name spans both revisions. msprof filters for the exact AscendC kernel.
        target = (
            mindiesd.rms_norm_indexed_scale_shift
            if args.msprof_mode
            else torch.ops.mindiesd.eagle_rms_norm_indexed_scale_shift
        )
    else:
        from mindiesd.layers.index_modulation import _triton_rms_norm_indexed_scale_shift as target
    print("Launching target", flush=True)
    output = target(*inputs, eps=args.eps)  # One target call; msprof owns warmup/replay.
    print("Target returned", flush=True)
    torch.npu.synchronize()
    check_output_contract(output, inputs)
    print("forward complete")


if __name__ == "__main__":
    main()

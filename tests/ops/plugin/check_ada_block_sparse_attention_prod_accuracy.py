# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Validate full production-shape AdaBSA outputs against blockwise CPU FP32 attention."""

import argparse
import math

import torch

from adabsa_v2_cases import reference_attention
from profile_adabsa_v2 import CASES, bind_device, make_calls, make_case, report


def check_case(case, dtype, device, repeats):
    qkv, keep, bitmap, indices, counts = make_case(case, dtype, seed=10)
    expected = reference_attention(*qkv, keep)
    denominator = expected.abs().clamp_min(1)
    calls = make_calls(("bitmap", "index"), device, qkv, bitmap, indices, counts)
    for path, call in calls.items():
        worst_max = worst_mean = 0.0
        for iteration in range(1, repeats + 1):
            actual = call().cpu()
            if actual.shape != expected.shape or actual.dtype != qkv[0].dtype:
                raise ValueError(f"{case}/{dtype}/{path}: unexpected shape or dtype {actual.shape}, {actual.dtype}")
            errors = (actual.float() - expected).abs() / denominator
            maximum, mean = errors.max().item(), errors.mean().item()
            if not math.isfinite(maximum) or maximum > 2**-6 or mean > 2**-7:
                raise ValueError(f"{case}/{dtype}/{path}, iteration {iteration}: max={maximum}, mean={mean}")
            worst_max = max(worst_max, maximum)
            worst_mean = max(worst_mean, mean)
        report(
            case=case,
            dtype=dtype,
            path=path,
            shape=list(expected.shape),
            checked_elements=expected.numel(),
            iterations=repeats,
            max_scaled_error=worst_max,
            mean_scaled_error=worst_mean,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", type=int, required=True, help="Allocated process-visible NPU ordinal.")
    parser.add_argument("--mode", choices=["accuracy", "stress"], default="accuracy")
    parser.add_argument(
        "--stress-runs", type=int, default=1000, help="Validated calls per case and encoding in stress mode."
    )
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--dtype", choices=["all", "fp16", "mixed"], default="all")
    args = parser.parse_args()
    if args.device_id < 0 or args.stress_runs < 1:
        parser.error("device-id must be nonnegative and stress-runs must be positive")
    device = bind_device(args)
    with torch.inference_mode():
        for dtype in ("fp16", "mixed") if args.dtype == "all" else (args.dtype,):
            for case in CASES if args.case == "all" else (args.case,):
                check_case(case, dtype, device, args.stress_runs if args.mode == "stress" else 1)


if __name__ == "__main__":
    main()

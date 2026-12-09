# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Time complete fused and composed decode operations on the same Ascend device.

Use --profile-once --operator NAME --path fused under msprof op to launch a single
target operation. Fused kernel names follow _<operation>_kernel in glm_ar_decode.py.
"""

import argparse
import json
import os
from statistics import median

import torch
import torch_npu
from glm_ar_cases import CASES, make_case, to_device

from mindiesd.layers import glm_ar_decode


def run_case(name, args):
    host, kwargs = make_case(name, args.shape, getattr(torch, args.dtype), seed=args.seed)
    ops = {"fused": getattr(glm_ar_decode, name), "composed": CASES[name]}
    paths = list(ops) if args.path == "both" else [args.path]
    # Allocate independent cache storage when comparing the in-place scatter.
    inputs = {path: to_device(host) for path in paths}
    torch.npu.synchronize()
    if args.profile_once:
        ops[paths[0]](*inputs[paths[0]], **kwargs)
        torch.npu.synchronize()
        return
    for _ in range(args.warmup):
        for path in paths:
            ops[path](*inputs[path], **kwargs)
    torch.npu.synchronize()
    events = {
        path: [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(args.repeats)]
        for path in paths
    }
    for i in range(args.repeats):
        # Alternate launch order. Exclude setup and explicit synchronization from the interval.
        for path in paths if i % 2 == 0 else reversed(paths):
            start, end = events[path][i]
            start.record()
            ops[path](*inputs[path], **kwargs)
            end.record()
    torch.npu.synchronize()
    row = {
        "operator": name,
        "geometry": args.shape,
        "dtype": args.dtype,
        "shapes": [list(t.shape) for t in host],
        "kwargs": kwargs,
        "device": torch.npu.get_device_name(),
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
    }
    for path in paths:
        samples = [start.elapsed_time(end) * 1000 for start, end in events[path]]
        row[path] = {"median_us": median(samples), "samples_us": samples}
    if len(paths) == 2:
        row["composed_over_fused"] = row["composed"]["median_us"] / row["fused"]["median_us"]
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=tuple(CASES))
    parser.add_argument("--path", choices=("both", "composed", "fused"), default="both")
    parser.add_argument("--shape", choices=("model", "tail"), default="model")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--device-id", type=int, default=int(os.getenv("MINDIE_TEST_DEVICE_ID", "0")))
    parser.add_argument("--profile-once", action="store_true")
    args = parser.parse_args()
    if args.profile_once and (not args.operator or args.path == "both"):
        parser.error("--profile-once requires one --operator and one --path")
    if args.warmup < 1 or args.repeats < 1:
        parser.error("--warmup and --repeats must be positive")
    torch.npu.set_device(args.device_id)
    with torch.inference_mode():
        for name in [args.operator] if args.operator else CASES:
            run_case(name, args)


if __name__ == "__main__":
    main()

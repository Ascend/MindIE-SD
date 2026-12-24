# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Profile one V2 kernel launch with CPU-prepared inputs under msprof op or the simulator."""

import importlib.util
import os
from pathlib import Path
import sys

if not __package__:
    # A profiler may invoke this file by absolute path from another directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.ops.eagle_split_norm_rope_concat_v2.batch import bind_device
from tests.ops.eagle_split_norm_rope_concat_v2.cases import (
    PERF,
    custom_profile_case,
    interleaved_shape,
    parse,
    selected,
    triton_source,
)


def triton_operator(source):
    spec = importlib.util.spec_from_file_location("mindiesd.layers.indexed_split_qkv_norm_rope", triton_source(source))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.indexed_split_qkv_norm_rope


def workload(case, device, source):
    selected_device = bind_device(device)
    import mindiesd
    import torch
    from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import call, describe, make_inputs, metadata, move

    triton = triton_operator(source) if source else None
    print("Generating CPU inputs", case.label(), flush=True)
    cpu = make_inputs(case, triton=bool(triton))
    print("Copying inputs to selected device", selected_device, flush=True)
    inputs = move(cpu, f"npu:{selected_device['runtime_ordinal']}")
    torch.npu.synchronize()
    describe(inputs, case, triton=bool(triton))
    print("Ready to call", "Triton" if triton else "EagleSplitNormRopeConcatV2", flush=True)
    result = triton(*inputs, validate_indices=False) if triton else call(inputs, case)
    print("Target returned", flush=True)
    torch.npu.synchronize()
    print("Target synchronized", flush=True)
    metadata(result, case, inputs[0])


def main():
    args = parse("profile")
    if args.path == "triton" and not args.triton_file:
        raise ValueError("--path triton requires --triton-file")
    if args.triton_file and args.path != "triton":
        raise ValueError("Use --path triton for a single Triton launch")
    if args.triton_file:
        triton_source(args.triton_file)
    indexed_shape = any(c.index_groups and list(c.shape) == args.qkv_shape for c in PERF)
    custom = args.suite == "v2" or (args.suite is None and not indexed_shape)
    specific = args.weight_groups or args.triton_file or args.k_cache_mode is not None
    if custom and not specific and args.qkv_shape and (args.heads or interleaved_shape(args)):
        cases = [custom_profile_case(args)]
    else:
        cases = list(selected(args, True).values())
    if args.dry_run:
        for case in cases:
            print(
                "Triton" if args.triton_file else "V2",
                "msprof op: one forward",
                case.label(),
                f"eps={case.eps} {','.join(case.output_names)}={case.outputs}",
            )
        return
    if len(cases) != 1:
        raise ValueError(
            "Select one preset or supply --qkv-shape with --heads for packed inputs or alone for interleaved inputs"
        )
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("Unset ASCEND_RT_VISIBLE_DEVICES and select a physical card with --device-id")
    workload(cases[0], args.device_id, args.triton_file)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(str(exc))

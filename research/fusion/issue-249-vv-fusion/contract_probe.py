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

"""Cancellation/FMA diagnostic; records differences without approving a model."""

import argparse
import json
from pathlib import Path

import torch


def inputs() -> tuple:
    rows = []
    for scale in (2.0**-20, 1.0, 2.0**20):
        for perturbation in (2.0**-23, 2.0**-22, 2.0**-12):
            rows.append((1.0, -(1.0 + perturbation) * scale, (1.0 + perturbation) / scale))
            rows.append((-1.0, (1.0 + perturbation) * scale, (1.0 + perturbation) / scale))
    values = torch.tensor(rows, dtype=torch.float32)
    return tuple(values[:, index].reshape(-1, 1, 1).contiguous() for index in range(3))


def evaluate(values: tuple, device: str) -> dict:
    residual, branch, gate = (value.to(device) for value in values)
    baseline = residual + branch * gate
    fused = torch.addcmul(residual, branch, gate)
    outputs = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        original = baseline.to(dtype).cpu()
        candidate = fused.to(dtype).cpu()
        outputs[str(dtype)] = {
            "bitwise": torch.equal(original, candidate),
            "changed_elements": int((original != candidate).sum().item()),
            "max_abs_error": float((original.float() - candidate.float()).abs().max().item()),
            "baseline": original.float().flatten().tolist(),
            "fused": candidate.float().flatten().tolist(),
        }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    import torch_npu

    values = inputs()
    cpu = evaluate(values, "cpu")
    if cpu["torch.float32"]["changed_elements"] == 0:
        raise AssertionError("CPU FMA negative control did not detect the designed cancellation")
    report = {
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "inputs": [value.flatten().tolist() for value in values],
        "fp64_golden": (values[0].double() + values[1].double() * values[2].double()).flatten().tolist(),
        "cpu_fma_negative_control": cpu,
        "npu": evaluate(values, "npu"),
        "scope": f"{values[0].numel()} cancellation cases; FP32 compute and optional output casts; "
        "not a universal proof",
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(
        {
            dtype: {key: row[key] for key in ("bitwise", "changed_elements", "max_abs_error")}
            for dtype, row in report["npu"].items()
        }
    )


if __name__ == "__main__":
    main()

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

"""Issue 256 probe: can the CANN quantized-matmul family fuse a kernel the layer does not?

On the dynamic path (`is_dynamic=True`) `W8A8QuantLinear.quant_matmul` issues two
kernels per forward - `npu_dynamic_quant` to quantize the activation, then
`npu_quant_matmul` - and the caller adds the residual as a third. CANN 9.1
exposes `aclnnQuantMatmulDequant` (Python: `torch_npu.npu_quant_matmul_dequant`),
which takes a *floating* activation and performs the per-token quantization
internally:

    npu_quant_matmul_dequant(x, quantized_weight, weight_scale, *,
                             bias=None, x_scale=None, x_offset=None,
                             smooth_scale=None, quant_mode="pertoken") -> Tensor

If that interface is numerically equivalent on this boundary it removes one
kernel from the chain. This probe maps the layer parameters onto it, compares
the numerics against the two-kernel path, and times both arms.

It is informational: when the interface is unavailable or rejects these
operands, the candidate arm is reported rather than failed, and the timings are
printed rather than asserted.

Run:
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    pytest -q -s research/quantization/issue-256-mlp-down/test_mlp_down_projection_fusion_probe.py
"""

import os
import statistics
import time

import pytest
import torch


class Weights(dict):
    def get_tensor(self, key):
        return self[key]


def _make_layer(dtype):
    from mindiesd.quantization.layer import W8A8QuantLinear

    generator = torch.Generator().manual_seed(256)
    weights = Weights(
        {
            "down.weight": torch.randint(-8, 9, (128, 256), generator=generator, dtype=torch.int8),
            "down.weight_scale": torch.linspace(0.002, 0.02, 128),
            "down.bias": torch.randn(128, generator=generator).to(dtype),
        }
    )
    return W8A8QuantLinear(
        256, 128, weights=weights, prefix="down", dtype=dtype, is_dynamic=True
    ).to("npu")


def _median_us(fn, warmups=10, samples=20):
    for _ in range(warmups):
        fn()
    torch.npu.synchronize()
    timings = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        fn()
        torch.npu.synchronize()
        timings.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(timings)


def _is_parameter_rejection(exc):
    """Return True only for recognized CANN/ACL operand or parameter rejections."""
    msg = str(exc).lower()
    if isinstance(exc, MemoryError) or "out of memory" in msg:
        return False
    rejection_markers = (
        "161001",
        "ez1001",
        "invalid param",
        "parameter invalid",
        "param invalid",
        "invalid argument",
        "not support",
        "unsupported",
    )
    return isinstance(exc, (ValueError, TypeError)) or any(marker in msg for marker in rejection_markers)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_down_projection_fusion_probe(dtype):
    if os.environ.get("MINDIE_TEST_MODE") == "CPU":
        pytest.skip("NPU execution disabled")
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")

    generator = torch.Generator().manual_seed(256)
    layer = _make_layer(dtype)
    x = torch.randn((2, 17, 256), generator=generator, dtype=dtype).to("npu")
    residual = torch.randn((2, 17, 128), generator=generator, dtype=dtype).to("npu")

    def arm_current():
        """What the layer does today: dynamic quant + quant matmul, then add."""
        return layer(x) + residual

    def arm_candidate(transpose):
        """One fused call that quantizes the activation internally, then add."""
        weight = layer.weight.T if transpose else layer.weight
        return torch_npu.npu_quant_matmul_dequant(
            x, weight, layer.weight_scale, bias=layer.bias
        ) + residual

    result = {"dtype": str(dtype)}
    actual_current = arm_current()
    torch.npu.synchronize()
    assert torch.isfinite(actual_current).all()
    result["current_median_us"] = _median_us(arm_current)

    if getattr(torch_npu, "npu_quant_matmul_dequant", None) is None:
        result["candidate"] = "unavailable in this torch_npu build"
    else:
        candidate_out = None
        candidate_transpose = None
        unexpected_errors = []
        for transpose in (True, False):
            layout_tag = "transposed" if transpose else "plain"
            try:
                trial_out = arm_candidate(transpose)
                torch.npu.synchronize()
            except Exception as exc:  # noqa: BLE001 - distinguish parameter rejection from runtime errors
                key = "candidate_error_%s" % layout_tag
                result[key] = str(exc)[:200]
                if not _is_parameter_rejection(exc):
                    unexpected_errors.append((layout_tag, exc))
            else:
                candidate_out = trial_out
                candidate_transpose = transpose
                result["candidate_weight_layout"] = "weight.T" if transpose else "weight"
                result["candidate_transpose"] = transpose
                break
        if candidate_out is None:
            if unexpected_errors:
                result["candidate"] = "inconclusive due to unexpected runtime error"
                result["unexpected_error_layouts"] = [tag for tag, _ in unexpected_errors]
                print(result)
                raise unexpected_errors[0][1]
            result["candidate"] = "interface present but rejected these operands"
        else:
            assert torch.isfinite(candidate_out).all(), "candidate produced non-finite output"
            diff = (candidate_out - actual_current).abs()
            result["max_abs_diff"] = diff.max().item()
            result["rmse"] = diff.pow(2).mean().sqrt().item()
            result["candidate_median_us"] = _median_us(lambda: arm_candidate(candidate_transpose))

    print(result)
    assert result["current_median_us"] > 0

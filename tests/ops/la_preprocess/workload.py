# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""BSND inputs, a single native launch and an independent BNSD reference."""

from dataclasses import dataclass

DEFAULT_SEED = 20260921


@dataclass(frozen=True)
class Case:
    batch: int
    q: int
    k: int
    v: int
    heads: int
    dim: int
    align: int
    dtype: str
    qk_dtype: str
    distribution: str
    seed: int = DEFAULT_SEED

    @property
    def key(self):
        if self.qk_dtype == "bf16":
            return 4 + int(self.dim == 256)
        return 2 * int(self.dim == 256) + int(self.dtype == "fp16")

    @property
    def shapes(self):
        return [(self.batch, length, self.heads, self.dim) for length in (self.q, self.k, self.v)]

    @property
    def name(self):
        return (
            f"BSND:B{self.batch}:S{self.q}/{self.k}/{self.v}:N{self.heads}:D{self.dim}:align{self.align}:"
            f"{self.dtype}->{self.qk_dtype}/{self.qk_dtype}/fp16:{self.distribution}:seed{self.seed}:key{self.key}"
        )


def make_inputs(case):
    import torch

    from tests.ops.laser_attention.laser_attention_accuracy_common import generate_opbase_tensor

    dtype = torch.float16 if case.dtype == "fp16" else torch.bfloat16
    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    print(f"prepare {case.name}", flush=True)
    return tuple(
        generate_opbase_tensor(shape, dtype, generator, case.distribution, name)
        for name, shape in zip("QKV", case.shapes)
    )


def log_inputs(case, inputs):
    print(f"torch.ops.mindiesd.la_preprocess {case.name} output_layout=BNSD", flush=True)
    for name, x in zip("QKV", inputs):
        print(
            f"{name} shape={tuple(x.shape)} dtype={x.dtype} device={x.device} "
            f"stride={x.stride()} contiguous={x.is_contiguous()}",
            flush=True,
        )


def run_operator(case, inputs):
    import torch

    # Use the original four-argument schema for the default output path, including pre-PR builds.
    if case.qk_dtype == "bf16":
        return torch.ops.mindiesd.la_preprocess(*inputs, case.align, torch.bfloat16, torch.bfloat16)
    return torch.ops.mindiesd.la_preprocess(*inputs, case.align)


def reference(case, inputs):
    """Use the actual CPU inputs for small cases and the resident NPU tensors for large cases."""
    import torch

    outputs = []
    for name, x in zip("QKV", inputs):
        y = x.transpose(1, 2)
        if case.dtype == "bf16" and (case.qk_dtype == "fp16" or name == "V"):
            y = y.float().half()
        outputs.append(torch.nn.functional.pad(y, (0, 0, 0, -x.shape[1] % case.align)).contiguous())
    return outputs


def check_outputs(case, outputs, device):
    import torch

    if len(outputs) != 3:
        raise AssertionError(f"expected 3 outputs, got {len(outputs)}")
    for name, out, (batch, length, heads, dim) in zip("QKV", outputs, case.shapes):
        padded = (length + case.align - 1) // case.align * case.align
        dtype = torch.bfloat16 if name != "V" and case.qk_dtype == "bf16" else torch.float16
        if (out.shape, out.dtype, out.device) != (
            (batch, heads, padded, dim),
            dtype,
            device,
        ) or not out.is_contiguous():
            raise AssertionError(f"{case.name} {name}: unexpected {out.shape} {out.dtype} {out.device} {out.stride()}")


def check_accuracy(case, inputs, outputs, *, small, device, results=None):
    """Exact transpose, cast and positive-zero padding. Compare every bit, including signed zero."""
    import torch

    from tests.ops.laser_attention.laser_attention_accuracy_common import (
        check_mixed_tolerance,
        collect_gate_failures,
        cosine_metrics,
    )

    check_outputs(case, outputs, device)
    results = {} if results is None else results
    failures = []
    for name, x, actual, expected in zip("QKV", inputs, outputs, reference(case, inputs)):
        actual, expected = actual.cpu(), expected.cpu()
        length = x.shape[1]
        bits = actual.view(torch.int16)
        diff = bits[:, :, :length] != expected.view(torch.int16)[:, :, :length]
        metrics = {
            "shape": list(actual.shape),
            "dtype": str(actual.dtype),
            "mismatches": int(diff.sum()),
            "nonzero_padding": int(torch.count_nonzero(bits[:, :, length:])),
        }
        results[name] = metrics
        if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
            failures.append(f"{name}: non-finite values")
            continue
        if metrics["mismatches"] or metrics["nonzero_padding"]:
            failures.append(f"{name} bit comparison failed: {metrics}")
        if x.dtype != actual.dtype:
            # Only the BF16 -> FP32 -> FP16 conversion rounds. Pure data movement has no tolerance.
            scores = cosine_metrics(expected, actual)
            gate = check_mixed_tolerance(actual, expected, actual.dtype)
            metrics.update(scores, mixed=gate, mixed_gate="hard" if small else "soft")
            failures.extend(collect_gate_failures(scores, gate, require_mixed=small))
        print(f"{case.name} {name} {metrics}", flush=True)
    if failures:
        raise AssertionError("; ".join(failures))
    return results

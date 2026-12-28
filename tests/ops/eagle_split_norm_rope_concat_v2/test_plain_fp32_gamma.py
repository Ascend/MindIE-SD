# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Packed QKV with FP32 Q/K gamma on Ascend 950."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from tests.ops.eagle_split_norm_rope_concat_v2.accuracy_common import (
    bits,
    exact,
    make_inputs,
    metadata,
    reference,
)
from tests.ops.eagle_split_norm_rope_concat_v2.cases import OP
from tests.ops.eagle_split_norm_rope_concat_v2.checks import BASE, contract_cases, verify


PLAIN_GQA = replace(
    BASE,
    batch=0,
    heads=(64, 8, 8),
    dtype="bf16",
    sections=(96,),
    fp32=True,
    fp32_phase=True,
    fp32_gamma=True,
    eps=1e-6,
)


@pytest.mark.parametrize(
    "case",
    [replace(PLAIN_GQA, distribution="directed", fp32_gamma=fp32) for fp32 in (False, True)],
    ids=["bf16-gamma", "fp32-gamma"],
)
def test_plain_fp32_gamma_rounding(case, device, record_property):
    # Equal RoPE partners cancel exactly if the gamma is rounded to BF16 before multiplication.
    qkv = torch.ones(case.shape, dtype=torch.bfloat16)
    qkv[..., -case.heads[2] :, ::2] = -0.0
    qw, kw = torch.ones((2, case.dim), dtype=torch.float32).unbind()
    qw[0] += 2**-10
    kw[48] += 2**-9
    table = torch.ones(case.cache, dtype=torch.float32)
    dtype = torch.float32 if case.fp32_gamma else qkv.dtype
    host = (qkv, qw.to(dtype), kw.to(dtype), table, table, list(case.heads))
    actual = verify(case, host, device, record_property)
    exact(actual, reference(host, case), "plain GQA gamma precision")
    q, k, _ = actual
    assert torch.all(q[..., 0] == (2**-10 if case.fp32_gamma else 0))
    assert torch.all(k[..., 0] == (-(2**-9) if case.fp32_gamma else 0))


@pytest.mark.parametrize("sections, channel", [((96,), 16), ((32, 48, 48), 40)])
@pytest.mark.parametrize("fused", [False, True])
def test_plain_fp32_gamma_tail(sections, channel, fused, device, record_property):
    case = replace(PLAIN_GQA, heads=(5, 3, 3), sections=sections, rope_fused=fused, distribution="directed")
    x = torch.ones(case.shape, dtype=torch.bfloat16)
    qw, kw = torch.ones((2, case.dim), dtype=torch.float32).unbind()
    qw[64] += 2**-10
    kw[64] += 2**-9
    phase = torch.ones(case.cache, dtype=torch.float32)
    phase[..., 0] = 0.70703125
    q, k, _ = verify(case, (x, qw, kw, phase, phase, list(case.heads)), device, record_property)
    for out, delta in ((q, 2**-10), (k, 2**-9)):
        # Channel 64 rotates into its partner. At channel 0 only FMA leaves a residual.
        assert torch.all(out[..., channel] == -delta)
        assert torch.all(bits(out)[..., 0] == (0x32B0 if fused else 0))


@pytest.mark.parametrize(
    "case",
    [
        replace(PLAIN_GQA, seq=257),
        replace(PLAIN_GQA, seq=7, heads=(5, 3, 3)),  # Q: one group plus a tail. K: tail only.
        replace(PLAIN_GQA, seq=141, rope_fused=True),
        replace(PLAIN_GQA, seq=143, sections=(32, 48, 48), compact=False),
        replace(
            PLAIN_GQA,
            seq=5,
            batch=2,
            rank=3,
            sections=(32, 48, 48),
            compact=False,
            bnsd=True,
            rope_fused=True,
        ),
    ],
    ids=lambda c: c.label(),
)
def test_plain_fp32_gamma_values(case, device, record_property):
    verify(case, make_inputs(case), device, record_property)


@pytest.mark.parametrize("backend", ["native", "fake", "meta"])
def test_plain_fp32_gamma_contract(backend, device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode() if backend == "fake" else nullcontext():
        target = "meta" if backend == "meta" else device
        case = PLAIN_GQA
        x = torch.ones(case.shape, dtype=torch.bfloat16, device=target)
        gamma = x.new_ones((case.dim,), dtype=torch.float32)
        phase = gamma.new_ones(case.cache)
        args = {
            "qkv": x,
            "norm_query_weight": gamma,
            "norm_key_weight": gamma,
            "rope_cos": phase,
            "rope_sin": phase,
            "head_counts": list(case.heads),
            "norm_type": case.norm,
            "rope_type": case.mode,
            "rotary_dim": list(case.sections),
            "output_bnsd": False,
            "norm_out_fp32": True,
        }
        op = getattr(torch.ops.mindiesd, OP)
        result = op(**args)
        assert len(result) == 4 and result[3] is None
        metadata(result[:3], case, x)
        # Unweighted RMSNorm accepts the same inputs with low-precision weights.
        rms = {**args, "norm_type": 2}
        low = gamma.bfloat16()
        op(**{**rms, "norm_query_weight": low, "norm_key_weight": low})
        with pytest.raises(RuntimeError, match="FP32 norm weights"):
            op(**rms)
        message = "FP32 weighted RMSNorm" if backend == "native" else "norm_out_fp32"
        with pytest.raises(RuntimeError, match=message):
            op(**{**args, "norm_out_fp32": False})
        invalid = (
            {"norm_query_weight": low},
            {"norm_key_weight": low},
            {"norm_bf16_gain": True},
            {"rope_cos": phase.bfloat16(), "rope_sin": phase.bfloat16()},
            {"qkv": x.half(), "rope_cos": phase.half(), "rope_sin": phase.half()},
            {"qkv": x.new_ones((case.seq, 5, 3, case.dim)), "head_counts": None},
            {
                "qkv": x.new_ones((case.seq, sum(case.heads), 64)),
                "norm_query_weight": gamma[:64],
                "norm_key_weight": gamma[:64],
                "rotary_dim": [48],
                "rope_cos": phase[:, :24].contiguous(),
                "rope_sin": phase[:, :24].contiguous(),
            },
        )
        for changes in contract_cases(backend, invalid):
            with pytest.raises(RuntimeError):
                op(**{**args, **changes})

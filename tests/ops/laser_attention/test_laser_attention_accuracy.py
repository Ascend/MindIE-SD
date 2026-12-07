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

"""Small-shape Laser Attention accuracy vs CPU kernel-stage golden."""

from __future__ import annotations

import math

import pytest
import torch

from tests.ops.laser_attention.laser_attention_accuracy_common import (
    ACCURACY_DISTRIBUTIONS,
    COMPUTE_DTYPE,
    MAX_TOKEN,
    PROD_DTYPE,
    SEED,
    SMALL_ALIGNED_KV_SEQ,
    SMALL_ALIGNED_Q_SEQ,
    SMALL_BATCH,
    SUPPORTED_HEAD_DIMS,
    SMALL_NUM_HEADS,
    SMALL_MASKED_KV_SEQ,
    SMALL_MASKED_Q_SEQ,
    SMALL_MASKED_PRE_TOKENS,
    build_laser_attention_inputs,
    call_laser_attention,
    check_mixed_tolerance,
    collect_gate_failures,
    cosine_metrics,
    cpu_laser_attention_golden,
    kernel_output_dtype,
    print_operator_inputs,
    print_accuracy_report,
    softmax_scale,
)

SMALL_CASES = (
    {
        "name": "aligned_q256_kv512_fp16",
        "q_seq": SMALL_ALIGNED_Q_SEQ,
        "kv_seq": SMALL_ALIGNED_KV_SEQ,
        "dtype": COMPUTE_DTYPE,
        "pre_tokens": MAX_TOKEN,
    },
    {
        "name": "masked_q512_kv768_fp16",
        "q_seq": SMALL_MASKED_Q_SEQ,
        "kv_seq": SMALL_MASKED_KV_SEQ,
        "dtype": COMPUTE_DTYPE,
        "pre_tokens": SMALL_MASKED_PRE_TOKENS,
    },
    {
        "name": "aligned_q256_kv512_native_bf16",
        "q_seq": SMALL_ALIGNED_Q_SEQ,
        "kv_seq": SMALL_ALIGNED_KV_SEQ,
        "dtype": PROD_DTYPE,
        "pre_tokens": MAX_TOKEN,
    },
    {
        "name": "masked_q512_kv768_native_bf16",
        "q_seq": SMALL_MASKED_Q_SEQ,
        "kv_seq": SMALL_MASKED_KV_SEQ,
        "dtype": PROD_DTYPE,
        "pre_tokens": SMALL_MASKED_PRE_TOKENS,
    },
)


@pytest.fixture(name="npu_device")
def laser_npu_device():
    from tests.ops.device_support import init_test_device, require_support

    device = init_test_device()
    require_support("laser_attention")
    return device


@pytest.mark.parametrize("case", SMALL_CASES, ids=[case["name"] for case in SMALL_CASES])
@pytest.mark.parametrize("distribution", ACCURACY_DISTRIBUTIONS)
@pytest.mark.parametrize("head_dim", SUPPORTED_HEAD_DIMS, ids=lambda dim: f"d{dim}")
def test_laser_attention_small_vs_cpu_golden(case, distribution, head_dim, npu_device):
    import torch_npu

    device = npu_device
    dtype = case["dtype"]
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    scale = softmax_scale(head_dim)
    print(f"scenario={case['name']} distribution={distribution} seed={SEED}")
    query, key, value = build_laser_attention_inputs(
        SMALL_BATCH,
        SMALL_NUM_HEADS,
        case["q_seq"],
        case["kv_seq"],
        head_dim,
        dtype,
        generator,
        distribution=distribution,
        log_distribution=True,
    )
    cpu_out = cpu_laser_attention_golden(query, key, value, scale, pre_tokens=case["pre_tokens"])
    query_npu = query.to(device)
    key_npu = key.to(device)
    value_npu = value.to(device)
    print_operator_inputs(query_npu, key_npu, value_npu, scale, case["pre_tokens"])
    with torch.inference_mode():
        dut_out = call_laser_attention(query_npu, key_npu, value_npu, scale, case["pre_tokens"])
    gate_dtype = dtype
    golden_name = "cpu_laser_attention_golden (same BNSD inputs, FP16 kernel stages, FP32 PV/normalize)"
    dut_name = f"torch.ops.mindiesd.la ({case['name']}, {distribution}, BNSD)"
    torch_npu.npu.synchronize()

    assert dut_out.shape == cpu_out.shape
    assert dut_out.dtype == kernel_output_dtype(dtype)
    assert cpu_out.dtype == kernel_output_dtype(dtype)
    assert torch.isfinite(dut_out.float()).all()

    metrics = cosine_metrics(cpu_out, dut_out)
    gate = check_mixed_tolerance(dut_out, cpu_out, dtype=gate_dtype)
    print_accuracy_report(
        golden_name=golden_name,
        dut_name=dut_name,
        metrics=metrics,
        gate=gate,
    )
    failures = collect_gate_failures(metrics, gate)
    assert not failures, "; ".join(failures)


@pytest.mark.parametrize("dtype", (COMPUTE_DTYPE, PROD_DTYPE), ids=("fp16", "native_bf16"))
def test_d256_rescales_both_output_halves_across_kv_sections(dtype, npu_device):
    query = torch.zeros((1, 1, 256, 256), dtype=dtype)
    key = torch.zeros((1, 1, 4352, 256), dtype=dtype)
    value = torch.zeros(key.shape, dtype=torch.float16)
    # Opposite logits for the two query tiles. Each QK half contributes one
    # to the magnitude of the scaled logit in the final 256-token section.
    query[:, :, :128, (0, 128)] = 1
    query[:, :, 128:, (0, 128)] = -1
    key[:, :, 4096:, (0, 128)] = 16
    value[:, :, :4096, :128] = 1
    value[:, :, 4096:, 128:] = 1

    scale = softmax_scale(256)
    with torch.inference_mode():
        output = call_laser_attention(query.to(npu_device), key.to(npu_device), value.to(npu_device), scale).cpu()
    for row, logit in ((0, 2.0), (128, -2.0)):
        weights = torch.tensor([4096.0, 256.0 * math.exp(logit)])
        weights /= weights.sum()
        for col, expected in zip((0, 128), weights):
            tile = output[:, :, row : row + 128, col : col + 128].float()
            torch.testing.assert_close(tile, expected.expand_as(tile), rtol=0.005, atol=0.0001)

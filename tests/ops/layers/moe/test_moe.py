#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu

from mindiesd import fused_moe
from mindiesd.layers.moe import moe, moe_mlp
from mindiesd.layers.moe.moe_context import set_moe_comm_context
from mindiesd.layers.moe.moe_dataclass import (
    MoEPrepareOutput,
    MoETokenDispatchOutput,
)
from mindiesd.layers.moe.token_dispatcher import DynamicDispatcher, StaticDispatcher
from tests.ops.layers.moe.common import (
    a2_a3_test,
    a5_test,
    make_mxfp8_ones,
    make_w8a8_dynamic_quant_config,
    make_w8a8_mxfp8_quant_config,
    npu_test,
)


def mock_dispatch_result(num_tokens=3, hidden_size=4):
    return MoETokenDispatchOutput(
        hidden_states=torch.randn(num_tokens, hidden_size),
        dynamic_scale=None,
        group_list=torch.tensor([2, 1]),
        group_list_type=1,
        combine_metadata=object(),
    )


def torch_moe_reference(
    hidden_states,
    w13_weight,
    w2_weight,
    topk_weights,
    topk_ids,
    w13_bias=None,
    w2_bias=None,
):
    num_tokens, hidden_size = hidden_states.shape
    top_k = topk_ids.shape[-1]
    expanded_hidden = hidden_states.view(num_tokens, 1, hidden_size).repeat(1, top_k, 1).reshape(-1, hidden_size)
    expert_out = torch.zeros(num_tokens * top_k, w2_weight.shape[-1], dtype=hidden_states.dtype)
    flat_topk_ids = topk_ids.reshape(-1)

    for expert_id in range(w13_weight.shape[0]):
        mask = flat_topk_ids == expert_id
        if not mask.any():
            continue
        gate_up = expanded_hidden[mask] @ w13_weight[expert_id]
        if w13_bias is not None:
            gate_up = gate_up + w13_bias[expert_id]
        gate, up = gate_up.chunk(2, dim=-1)
        expert_tokens = F.silu(gate) * up
        expert_out[mask] = expert_tokens @ w2_weight[expert_id]
        if w2_bias is not None:
            expert_out[mask] = expert_out[mask] + w2_bias[expert_id]

    weighted = expert_out.view(num_tokens, top_k, -1) * topk_weights.view(num_tokens, top_k, 1)
    return weighted.sum(dim=1)


def torch_select_experts(router_logits, top_k, renormalize, routed_scaling_factor=1.0):
    router_logits = router_logits.float()
    topk_result = router_logits.softmax(dim=-1).topk(top_k, dim=-1)
    topk_weights = topk_result.values
    topk_ids = topk_result.indices.to(torch.int32)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights, topk_ids


def make_mock_topk(hidden_states, top_k):
    num_tokens = hidden_states.shape[0]
    return (
        torch.ones(num_tokens, top_k),
        torch.zeros(num_tokens, top_k, dtype=torch.int32),
    )


def run_static_moe(**kwargs):
    dispatch_result = kwargs.pop(
        "dispatch_result",
        mock_dispatch_result(kwargs["hidden_states"].shape[0], kwargs["hidden_states"].shape[-1]),
    )
    combine_output = kwargs.pop("combine_output", torch.randn_like(kwargs["hidden_states"]))
    dispatched_hidden_states = dispatch_result.hidden_states
    mlp_output = kwargs.pop("mlp_output", torch.randn_like(dispatched_hidden_states))
    topk_weights, topk_ids = make_mock_topk(kwargs["hidden_states"], kwargs["top_k"])
    with (
        patch.object(StaticDispatcher, "dispatch", return_value=dispatch_result) as mock_dispatch,
        patch.object(StaticDispatcher, "combine", return_value=combine_output),
        patch("mindiesd.layers.moe.moe.unified_apply_mlp", return_value=mlp_output),
        patch("mindiesd.layers.moe.moe.select_experts", return_value=(topk_weights, topk_ids)),
    ):
        output = moe(**kwargs)
    return output, mock_dispatch


def run_dynamic_moe(**kwargs):
    dispatch_result = kwargs.pop(
        "dispatch_result",
        mock_dispatch_result(kwargs["hidden_states"].shape[0], kwargs["hidden_states"].shape[-1]),
    )
    prepare_output = MoEPrepareOutput(
        hidden_states=kwargs["hidden_states"],
        router_logits=kwargs["router_logits"],
        original_shape=kwargs["hidden_states"].shape,
        mlp_output_dtype=kwargs["hidden_states"].dtype,
    )
    topk_weights, topk_ids = make_mock_topk(kwargs["hidden_states"], kwargs["top_k"])
    with (
        patch.object(DynamicDispatcher, "prepare", return_value=prepare_output) as mock_prepare,
        patch.object(DynamicDispatcher, "dispatch", return_value=dispatch_result) as mock_dispatch,
        patch.object(DynamicDispatcher, "combine", return_value=torch.randn_like(kwargs["hidden_states"])),
        patch("mindiesd.layers.moe.moe.unified_apply_mlp", return_value=torch.empty(0)),
        patch.object(DynamicDispatcher, "finalize", return_value=torch.randn_like(kwargs["hidden_states"])),
        patch("mindiesd.layers.moe.moe.select_experts", return_value=(topk_weights, topk_ids)),
    ):
        output = moe(**kwargs)
    return output, mock_prepare, mock_dispatch


class TestMoeFunction(unittest.TestCase):
    def setUp(self):
        DynamicDispatcher._split_cpu_buffers.clear()
        DynamicDispatcher._split_copy_events.clear()
        set_moe_comm_context()

    @npu_test
    def test_gelu_top_two_matches_weighted_experts(self):
        torch.manual_seed(587)
        x = torch.randn(3, 128, dtype=torch.bfloat16) / 8
        logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]])
        w1 = torch.randn(3, 128, 256, dtype=x.dtype) / 16
        w2 = torch.randn(3, 256, 128, dtype=x.dtype) / 16
        scores, ids = logits.topk(2)
        probs = scores.softmax(-1)
        for activation, approximate in (("gelu", "none"), ("gelu_tanh", "tanh")):
            expected = torch.stack(
                [
                    sum(
                        p * (F.gelu(row.float() @ w1[i].float(), approximate=approximate) @ w2[i].float())
                        for p, i in zip(weights, experts)
                    )
                    for row, weights, experts in zip(x, probs, ids)
                ]
            )
            actual = fused_moe(
                x.npu(),
                logits.npu(),
                3,
                2,
                w1.npu(),
                w2.npu(),
                activation=activation,
                dispatcher_type="static",
                renormalize=True,
                reduce_routed_out=False,
            )
            torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-3, rtol=1e-2)

    @npu_test
    def test_static_moe_matches_torch_reference(self):
        torch.manual_seed(2026)
        cases = (
            dict(top_k=1, renormalize=False, routed_scaling_factor=1.0, with_bias=False, dtype=torch.bfloat16),
            dict(top_k=2, renormalize=True, routed_scaling_factor=0.5, with_bias=True, dtype=torch.bfloat16),
            dict(top_k=1, renormalize=False, routed_scaling_factor=1.0, with_bias=False, dtype=torch.float16),
            dict(top_k=2, renormalize=True, routed_scaling_factor=0.5, with_bias=True, dtype=torch.float16),
        )
        for case in cases:
            with self.subTest(**case):
                device = torch.device("npu")
                dtype = case["dtype"]
                num_tokens = 5
                hidden_size = 4
                intermediate_size = 6
                num_experts = 3
                hidden_states = torch.randn(num_tokens, hidden_size) / 10
                router_logits = torch.randn(num_tokens, num_experts) / 10
                w13_weight = torch.randn(num_experts, hidden_size, 2 * intermediate_size) / 10
                w2_weight = torch.randn(num_experts, intermediate_size, hidden_size) / 10
                w13_bias = torch.randn(num_experts, 2 * intermediate_size) / 10 if case["with_bias"] else None
                w2_bias = torch.randn(num_experts, hidden_size) / 10 if case["with_bias"] else None
                topk_weights, topk_ids = torch_select_experts(
                    router_logits.to(dtype=dtype),
                    case["top_k"],
                    renormalize=case["renormalize"],
                    routed_scaling_factor=case["routed_scaling_factor"],
                )
                expected = torch_moe_reference(
                    hidden_states=hidden_states,
                    w13_weight=w13_weight,
                    w2_weight=w2_weight,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    w13_bias=w13_bias,
                    w2_bias=w2_bias,
                )
                actual = moe(
                    hidden_states=hidden_states.to(device=device, dtype=dtype),
                    router_logits=router_logits.to(device=device, dtype=dtype),
                    num_experts=num_experts,
                    top_k=case["top_k"],
                    w13_weight=w13_weight.to(device=device, dtype=dtype),
                    w2_weight=w2_weight.to(device=device, dtype=dtype),
                    w13_bias=w13_bias.to(device=device, dtype=dtype) if w13_bias is not None else None,
                    w2_bias=w2_bias.to(device=device, dtype=dtype) if w2_bias is not None else None,
                    dispatcher_type="static",
                    inputs_sharded=False,
                    renormalize=case["renormalize"],
                    routed_scaling_factor=case["routed_scaling_factor"],
                    reduce_routed_out=False,
                )

                torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=1e-3, rtol=1e-3)


@a2_a3_test
class TestMoeW8A8Dynamic(unittest.TestCase):
    def setUp(self):
        set_moe_comm_context()

    def test_w8a8_dynamic_gelu_preserves_projection_width(self):
        x = torch.full((4, 256), 1 / 256, device="npu", dtype=torch.bfloat16)
        logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 2, device=x.device)
        for activation, approximate in (("gelu", "none"), ("gelu_tanh", "tanh")):
            output = moe(
                x,
                logits,
                2,
                1,
                torch.ones(2, 256, 128, device=x.device, dtype=torch.int8),
                torch.ones(2, 128, 256, device=x.device, dtype=torch.int8),
                activation=activation,
                quant_config=make_w8a8_dynamic_quant_config(),
                w13_weight_scale=torch.ones(2, 128, device=x.device, dtype=torch.float32),
                w2_weight_scale=torch.ones(2, 256, device=x.device, dtype=x.dtype),
                renormalize=True,
                dispatcher_type="static",
                reduce_routed_out=False,
            )
            expected = torch.ones_like(x.cpu()).float() * F.gelu(torch.tensor(1.0), approximate=approximate) * 128
            torch.testing.assert_close(output.cpu().float(), expected, atol=0, rtol=0.02)

    def test_w8a8_dynamic_moe_produces_correct_output_shape_and_dtype(self):
        torch.manual_seed(2026)
        device = torch.device("npu")
        num_tokens = 4
        hidden_size = 256
        intermediate_size = 256
        num_experts = 2
        dtype = torch.bfloat16

        hidden_states = (torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) / 10).contiguous()
        router_logits = torch.randn(num_tokens, num_experts, device=device, dtype=dtype) / 10

        # Int8 weights in NZ format
        w13_weight = torch_npu.npu_format_cast(
            torch.randint(-8, 8, (num_experts, hidden_size, 2 * intermediate_size), dtype=torch.int8, device=device),
            29,
        )
        w2_weight = torch_npu.npu_format_cast(
            torch.randint(-8, 8, (num_experts, intermediate_size, hidden_size), dtype=torch.int8, device=device),
            29,
        )
        w13_weight_scale = torch.rand(
            num_experts,
            2 * intermediate_size,
            device=device,
            dtype=torch.float32,
        )
        w2_weight_scale = torch.rand(num_experts, hidden_size, device=device, dtype=dtype)

        output = moe(
            hidden_states=hidden_states,
            router_logits=router_logits,
            num_experts=num_experts,
            top_k=2,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_config=make_w8a8_dynamic_quant_config(),
            w13_weight_scale=w13_weight_scale,
            w2_weight_scale=w2_weight_scale,
            dispatcher_type="static",
            inputs_sharded=False,
            reduce_routed_out=False,
        )

        self.assertEqual(tuple(output.shape), (num_tokens, hidden_size))
        self.assertEqual(output.dtype, dtype)


@a5_test
class TestMoeW8A8Mxfp8(unittest.TestCase):
    def setUp(self):
        set_moe_comm_context()

    def test_mxfp8_gelu_tanh_nz_matches_separate_ops(self):
        torch.manual_seed(587)
        device = torch.device("npu")
        x = torch.randn(32, 256, device=device, dtype=torch.bfloat16) / 8
        logits = torch.randn(32, 4, device=device)

        def quantize_weight():
            matrix = torch.randn(4, 256, 256, device=device, dtype=x.dtype) / 16
            q, scale = torch_npu.npu_dynamic_mx_quant(matrix, dst_type=torch.float8_e4m3fn)
            return q.transpose(1, 2).contiguous(), scale.reshape(4, 256, -1, 2).transpose(1, 2).contiguous()

        w1, s1 = quantize_weight()
        w2, s2 = quantize_weight()

        def run(weight):
            return fused_moe(
                x,
                logits,
                4,
                2,
                weight,
                w2,
                activation="gelu_tanh",
                quant_config=make_w8a8_mxfp8_quant_config(),
                w13_weight_scale=s1,
                w2_weight_scale=s2,
                renormalize=True,
                dispatcher_type="static",
                reduce_routed_out=False,
            )

        expected = run(w1)
        nz = torch_npu.npu_format_cast(w1, 29)
        with patch.object(moe_mlp, "grouped_matmul_activation_quant", None):
            torch.testing.assert_close(run(nz), expected)
        op = moe_mlp.grouped_matmul_activation_quant
        if op is None:
            self.skipTest("CANN lacks grouped_matmul_activation_quant")
        with patch.object(moe_mlp, "grouped_matmul_activation_quant", wraps=op) as fused:
            actual = run(nz)
            fused.assert_called_once()
        cosine = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
        self.assertGreater(cosine.item(), 0.999)

    def test_mxfp8_gelu_preserves_projection_width(self):
        device = torch.device("npu")
        w1, s1 = make_mxfp8_ones(2, 128, 64, device=device)
        w2, s2 = make_mxfp8_ones(2, 64, 128, device=device)
        x = torch.full((4, 128), 1 / 128, device=device, dtype=torch.bfloat16)
        for activation, approximate in (("gelu", "none"), ("gelu_tanh", "tanh")):
            output = moe(
                x,
                torch.tensor([[1.0, 0.0], [0.0, 1.0]] * 2, device=device),
                2,
                1,
                w1,
                w2,
                activation=activation,
                quant_config=make_w8a8_mxfp8_quant_config(),
                w13_weight_scale=s1,
                w2_weight_scale=s2,
                renormalize=True,
                dispatcher_type="static",
                reduce_routed_out=False,
            )
            # GMM1 yields ones. The second projection sums 64 independently quantized GELU values.
            expected = torch.ones_like(x.cpu()).float() * F.gelu(torch.tensor(1.0), approximate=approximate) * 64
            torch.testing.assert_close(output.cpu().float(), expected, atol=0, rtol=0.06)

    def test_w8a8_mxfp8_moe_produces_correct_output_shape_and_dtype(self):
        device = torch.device("npu")
        num_tokens = 4
        hidden_size = 128
        intermediate_size = 64
        num_experts = 2
        dtype = torch.bfloat16

        hidden_states = (torch.randn(num_tokens, hidden_size, device=device, dtype=dtype) / 10).contiguous()
        router_logits = torch.randn(num_tokens, num_experts, device=device, dtype=dtype) / 10
        w13_weight, w13_weight_scale = make_mxfp8_ones(
            num_experts,
            hidden_size,
            2 * intermediate_size,
            device=device,
        )
        w2_weight, w2_weight_scale = make_mxfp8_ones(
            num_experts,
            intermediate_size,
            hidden_size,
            device=device,
        )

        output = moe(
            hidden_states=hidden_states,
            router_logits=router_logits,
            num_experts=num_experts,
            top_k=1,
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_config=make_w8a8_mxfp8_quant_config(),
            w13_weight_scale=w13_weight_scale,
            w2_weight_scale=w2_weight_scale,
            dispatcher_type="static",
            inputs_sharded=False,
            reduce_routed_out=False,
        )

        self.assertEqual(tuple(output.shape), (num_tokens, hidden_size))
        self.assertEqual(output.dtype, dtype)

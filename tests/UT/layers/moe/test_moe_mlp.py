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
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
import torch_npu

from mindiesd.layers.moe import moe_mlp
from mindiesd.layers.moe.moe_context import set_moe_context
from mindiesd.layers.moe.moe_dataclass import (
    MoEMlpComputeInput,
    MoEWeights,
)
from mindiesd.layers.moe.moe_mlp import (
    unified_apply_mlp,
    unquant_apply_mlp,
    w8a8_dynamic_apply_mlp,
    w8a8_mxfp8_apply_mlp,
)
from mindiesd.quantization.mode import QuantAlgorithm

from .common import cpu_test


def _int8_input(activation: str = "swiglu") -> MoEMlpComputeInput:
    width = 16 if activation == "swiglu" else 8
    return MoEMlpComputeInput(
        hidden_states=torch.zeros(3, 4, dtype=torch.int8),
        group_list=torch.tensor([2, 1]),
        group_list_type=1,
        weights=MoEWeights(
            w13_weight=torch.zeros(2, 4, width, dtype=torch.int8),
            w2_weight=torch.zeros(2, 8, 4, dtype=torch.int8),
            w13_weight_scale=torch.ones(2, width),
            w2_weight_scale=torch.ones(2, 4),
        ),
        mlp_output_dtype=torch.bfloat16,
        dynamic_scale=torch.ones(3),
        activation=activation,
    )


def _mxfp8_input(activation: str = "swiglu") -> MoEMlpComputeInput:
    width = 128 if activation == "swiglu" else 64
    dtype = torch.float8_e4m3fn
    return MoEMlpComputeInput(
        hidden_states=torch.zeros(3, 128, dtype=dtype),
        group_list=torch.tensor([2, 1]),
        group_list_type=1,
        weights=MoEWeights(
            w13_weight=torch.zeros(2, 128, width, dtype=dtype),
            w2_weight=torch.zeros(2, 64, 128, dtype=dtype),
            w13_weight_scale=torch.ones(2, 2, width, 2, dtype=torch.uint8),
            w2_weight_scale=torch.ones(2, 1, 128, 2, dtype=torch.uint8),
        ),
        mlp_output_dtype=torch.bfloat16,
        dynamic_scale=torch.ones(3, 4, dtype=torch.uint8),
        activation=activation,
    )


@cpu_test
class TestMoEMlpHelpers(unittest.TestCase):
    def test_tanh_uses_approximate_gelu_without_splitting(self):
        up = torch.tensor([[-3.0, -1.0, 1.0, 3.0]])
        inputs = MoEMlpComputeInput(
            hidden_states=torch.ones(1, 2),
            group_list=torch.tensor([1]),
            group_list_type=1,
            weights=MoEWeights(w13_weight=torch.ones(1, 2, 4), w2_weight=torch.ones(1, 4, 2)),
            mlp_output_dtype=torch.float32,
            activation="gelu_tanh",
        )
        with patch("torch_npu.npu_grouped_matmul", side_effect=[[up], [torch.ones(1, 2)]]) as gmm:
            unquant_apply_mlp(inputs)
        actual = gmm.call_args.kwargs["x"][0]
        torch.testing.assert_close(actual, F.gelu(up, approximate="tanh"), atol=0, rtol=0)

    def test_gelu_quant_weight_constraints(self):
        with patch("torch_npu.get_npu_format", return_value=29):
            for shape, supported in (
                ((2, 96, 64), True),
                ((1025, 96, 64), False),
                ((2, 95, 64), False),
                ((2, 96, 32), False),
            ):
                with self.subTest(shape=shape):
                    weight = torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta")
                    self.assertEqual(moe_mlp._supports_gelu_quant_weight(weight), supported)

    def test_mxfp8_gelu_tanh_nz_dispatch(self):
        projected = torch.zeros(3, 64, dtype=torch.float8_e4m3fn)
        scales = torch.ones(3, 1, 2, dtype=torch.uint8)
        inputs = _mxfp8_input("gelu_tanh")
        fused = Mock(return_value=(projected, scales))
        with (
            patch.object(moe_mlp, "grouped_matmul_activation_quant", fused),
            patch("torch_npu.get_npu_format", return_value=29),
            patch("torch_npu.npu_grouped_matmul", return_value=[torch.randn(3, 128)]) as gmm,
        ):
            w8a8_mxfp8_apply_mlp(inputs)
        fused.assert_called_once()
        kwargs = fused.call_args.kwargs
        self.assertIs(kwargs["x"], inputs.hidden_states)
        self.assertIs(kwargs["weight"][0], inputs.weights.w13_weight)
        self.assertIs(kwargs["weight_scale"][0], inputs.weights.w13_weight_scale)
        self.assertIs(kwargs["group_list"], inputs.group_list)
        self.assertEqual(kwargs["group_list_type"], 1)
        self.assertEqual(kwargs["activation_type"], "gelu_tanh")
        self.assertEqual(kwargs["quant_mode"], "mx")
        self.assertEqual(kwargs["x_scale"].shape, (3, 2, 2))
        self.assertEqual(kwargs["weight_scale_dtype"], torch_npu.float8_e8m0fnu)
        self.assertEqual(kwargs["x_scale_dtype"], torch_npu.float8_e8m0fnu)
        gmm.assert_called_once()
        self.assertIs(gmm.call_args.kwargs["x"][0], projected)

    def test_mxfp8_gelu_fallback_preserves_weight(self):
        for activation, fmt, op in (("gelu", 29, Mock()), ("gelu_tanh", 2, Mock()), ("gelu_tanh", 29, None)):
            inputs = _mxfp8_input(activation)
            up = torch.randn(3, 64)
            quantized = (torch.zeros_like(up, dtype=torch.float8_e4m3fn), torch.ones(3, 1, 2, dtype=torch.uint8))
            with (
                self.subTest(activation=activation, fmt=fmt, available=op is not None),
                patch.object(moe_mlp, "grouped_matmul_activation_quant", op),
                patch("torch_npu.get_npu_format", return_value=fmt),
                patch("torch_npu.npu_dynamic_mx_quant", return_value=quantized) as quant,
                patch("torch_npu.npu_grouped_matmul", side_effect=[[up], [torch.randn(3, 128)]]) as gmm,
            ):
                w8a8_mxfp8_apply_mlp(inputs)
                if op is not None:
                    op.assert_not_called()
                self.assertIs(gmm.call_args_list[0].kwargs["weight"][0], inputs.weights.w13_weight)
                self.assertIs(gmm.call_args.kwargs["x"][0], quantized[0])
                approx = "tanh" if activation == "gelu_tanh" else "none"
                torch.testing.assert_close(quant.call_args.args[0], F.gelu(up, approximate=approx))

    def test_dynamic_gelu_requantizes_the_full_up_projection(self):
        up = torch.randn(3, 8)
        quantized = torch.zeros_like(up, dtype=torch.int8)
        scales = torch.ones(3)
        output = torch.randn(3, 4)
        for activation, approximate in (("gelu", "none"), ("gelu_tanh", "tanh")):
            inputs = _int8_input(activation)
            with (
                self.subTest(activation=activation),
                patch("torch_npu.get_npu_format", return_value=29),
                patch("torch_npu.npu_grouped_matmul", side_effect=[[up], [output]]) as gmm,
                patch("torch_npu.npu_dynamic_quant", return_value=(quantized, scales)) as quant,
            ):
                self.assertIs(w8a8_dynamic_apply_mlp(inputs), output)
                torch.testing.assert_close(quant.call_args.args[0], F.gelu(up, approximate=approximate))
                self.assertIs(gmm.call_args.kwargs["x"][0], quantized)
                self.assertIs(gmm.call_args.kwargs["per_token_scale"][0], scales)

    def test_w8a8_dynamic_without_static_metadata_returns_unfinalized_output(self):
        expected = torch.randn(3, 4)
        mlp_input = _int8_input()
        with (
            patch("torch_npu.get_npu_format", return_value=29),
            patch(
                "torch_npu.npu_grouped_matmul_swiglu_quant",
                return_value=(torch.randint(-8, 8, (3, 8), dtype=torch.int8), torch.ones(3, 1), None),
            ),
            patch("torch_npu.npu_grouped_matmul", return_value=[expected]) as grouped_matmul,
            patch("torch_npu.npu_grouped_matmul_finalize_routing") as finalize_routing,
        ):
            actual = w8a8_dynamic_apply_mlp(mlp_input)

        self.assertIs(actual, expected)
        grouped_matmul.assert_called_once()
        finalize_routing.assert_not_called()

    def test_unquant_apply_mlp_selects_bias_dtype_by_input_dtype(self):
        cases = (
            dict(input_dtype=torch.bfloat16, bias_dtype=torch.float32),
            dict(input_dtype=torch.float16, bias_dtype=torch.float16),
        )
        for case in cases:
            with self.subTest(**case):
                input_dtype = case["input_dtype"]
                bias_dtype = case["bias_dtype"]
                mlp_input = MoEMlpComputeInput(
                    hidden_states=torch.randn(3, 4, dtype=input_dtype),
                    group_list=torch.tensor([2, 3]),
                    group_list_type=1,
                    weights=MoEWeights(
                        w13_weight=torch.randn(2, 4, 16, dtype=input_dtype),
                        w2_weight=torch.randn(2, 8, 4, dtype=input_dtype),
                        w13_bias=torch.randn(2, 16, dtype=input_dtype),
                        w2_bias=torch.randn(2, 4, dtype=input_dtype),
                    ),
                    mlp_output_dtype=input_dtype,
                )

                grouped_matmul_outputs = ([torch.randn(3, 16)], [torch.randn(3, 4)])
                with (
                    patch("torch_npu.npu_grouped_matmul", side_effect=grouped_matmul_outputs) as grouped_matmul,
                    patch(
                        "torch_npu.npu_swiglu",
                        return_value=torch.randn(3, 8),
                    ),
                ):
                    unquant_apply_mlp(mlp_input)

                first_bias = grouped_matmul.call_args_list[0].kwargs["bias"][0]
                second_bias = grouped_matmul.call_args_list[1].kwargs["bias"][0]
                self.assertEqual(first_bias.dtype, bias_dtype)
                self.assertEqual(second_bias.dtype, bias_dtype)

    def test_w8a8_mxfp8_apply_mlp_uses_dispatch_quant_output(self):
        mlp_input = _mxfp8_input()
        swiglu_out = torch.empty(3, 64, dtype=torch.float8_e4m3fn)
        swiglu_out_scale = torch.empty(3, 1, 2, dtype=torch.uint8)
        expected = torch.randn(3, 128)
        with (
            patch.object(torch_npu, "float8_e8m0fnu", torch.uint8, create=True),
            patch("torch_npu.npu_dynamic_mx_quant", create=True) as dynamic_mx_quant,
            patch(
                "torch_npu.npu_grouped_matmul_swiglu_quant_v2",
                return_value=(swiglu_out, swiglu_out_scale),
            ) as swiglu_quant,
            patch("torch_npu.npu_grouped_matmul", return_value=[expected]) as grouped_matmul,
        ):
            actual = w8a8_mxfp8_apply_mlp(mlp_input)

        self.assertIs(actual, expected)
        dynamic_mx_quant.assert_not_called()
        swiglu_quant.assert_called_once()
        self.assertIs(swiglu_quant.call_args.kwargs["x"], mlp_input.hidden_states)
        self.assertEqual(swiglu_quant.call_args.kwargs["x_scale"].shape, (3, 2, 2))
        self.assertEqual(swiglu_quant.call_args.kwargs["quant_mode"], 2)
        self.assertEqual(swiglu_quant.call_args.kwargs["quant_dtype"], torch.float8_e4m3fn)
        self.assertIsNone(swiglu_quant.call_args.kwargs["x_dtype"])
        self.assertIsNone(swiglu_quant.call_args.kwargs["weight_dtype"])
        grouped_matmul.assert_called_once()
        self.assertEqual(grouped_matmul.call_args.kwargs["output_dtype"], torch.bfloat16)
        self.assertIsNone(grouped_matmul.call_args.kwargs["x_dtype"])
        self.assertIsNone(grouped_matmul.call_args.kwargs["weight_dtype"])
        self.assertIs(grouped_matmul.call_args.kwargs["per_token_scale"][0], swiglu_out_scale)

    def test_unified_apply_mlp_dispatches_w8a8_mxfp8(self):
        mlp_input = _mxfp8_input()
        expected = torch.randn(3, 128)
        set_moe_context(quant_algo=QuantAlgorithm.W8A8_MXFP8)
        with patch("mindiesd.layers.moe.moe_mlp.w8a8_mxfp8_apply_mlp", return_value=expected) as apply_mlp:
            actual = unified_apply_mlp(mlp_input)

        self.assertIs(actual, expected)
        apply_mlp.assert_called_once_with(mlp_input, None)


if __name__ == "__main__":
    unittest.main()

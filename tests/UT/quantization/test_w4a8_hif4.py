#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU tests for the W4A8 HiFloat4 checkpoint, native operator calls and module conversions."""

from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

import torch
import torch_npu

from mindiesd.quantization.config import QuantConfig
from mindiesd.quantization.layer import W4A8HIF4MXFP8QuantLinear
from mindiesd.quantization.mode import QuantAlgorithm, QuantMode
from mindiesd.quantization.quantize import smooth_quantize, smooth_quantize_w8a8
from mindiesd.quantization.utils import OnlineFARotWeights
from mindiesd.utils import ParametersInvalid


class TestW4A8HIF4QuantLinear(unittest.TestCase):
    in_features = 128
    out_features = 128

    @staticmethod
    def make_weights(scale_groups=2):
        # Keep low bits set so a floating-point cast would change the packed scale.
        words = torch.full((128, scale_groups), 0x3F800001, dtype=torch.int32)
        return OnlineFARotWeights(
            {
                "0.weight": torch.full((128, 64), 0x44, dtype=torch.uint8),
                "0.weight_scale": words.view(torch.float32),
            }
        )

    def test_quant_config_and_mode(self):
        cfg = QuantConfig(quant_algo="W4A8_HIFP4_MXFP8")
        self.assertEqual(cfg.quant_algo, QuantAlgorithm.W4A8_HIFP4_MXFP8)
        mode = QuantMode.from_quant_algo(cfg.quant_algo)
        self.assertTrue(mode.contains_activation_and_weight_quant())
        self.assertTrue(mode.contains_per_channel_scale())

    def test_dispatch_layout_and_bias_fallback(self):
        original = torch.nn.Linear(self.in_features, self.out_features, dtype=torch.bfloat16)
        expected_bias = torch.arange(self.out_features, dtype=torch.bfloat16)
        original.bias.detach().copy_(expected_bias)
        layer, changed = smooth_quantize_w8a8(
            "0", original, QuantConfig(quant_algo="W4A8_HIFP4_MXFP8"), self.make_weights()
        )
        self.assertTrue(changed)
        self.assertFalse(hasattr(original, "weight"))
        self.assertFalse(hasattr(original, "bias"))
        self.assertIsInstance(layer, W4A8HIF4MXFP8QuantLinear)
        self.assertEqual(layer.input_feature, self.in_features)
        self.assertEqual(layer.output_feature, self.out_features)
        self.assertEqual(layer.weight.shape, (128, 64))
        self.assertEqual(layer.weight_scale.shape, (128, 2))
        self.assertIn("bias", dict(layer.named_buffers()))
        layer.half()
        self.assertEqual(layer.bias.dtype, torch.float16)
        torch.testing.assert_close(layer.bias, expected_bias.half(), rtol=0, atol=0)
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        expected_words = torch.full((128, 2), 0x3F800001, dtype=torch.int32)
        self.assertTrue(torch.equal(layer.weight_scale.view(torch.int32), expected_words))

    def test_public_smooth_quantize_dispatch(self):
        original = torch.nn.Linear(self.in_features, self.out_features, dtype=torch.bfloat16)
        layer, changed = smooth_quantize("0", original, QuantConfig(quant_algo="W4A8_HIFP4_MXFP8"), self.make_weights())
        self.assertTrue(changed)
        self.assertIsInstance(layer, W4A8HIF4MXFP8QuantLinear)
        self.assertEqual(layer.weight_scale.shape, (128, 2))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)

    def test_conversion_rejects_invalid_checkpoint_scale(self):
        original = torch.nn.Linear(128, 128, dtype=torch.bfloat16)
        cfg = QuantConfig(quant_algo="W4A8_HIFP4_MXFP8")
        with self.assertRaisesRegex(ValueError, "weight_scale"):
            smooth_quantize_w8a8("0", original, cfg, self.make_weights(scale_groups=3))

    def test_invalid_weight_layout(self):
        weight = torch.zeros(64, 64, dtype=torch.uint8)
        scale = torch.ones(64, 2)
        for invalid_weight, invalid_scale, message in (
            (weight.flatten(), scale, "uint8"),
            (weight.float(), scale, "uint8"),
            (weight[:0], scale[:0], "nonempty"),
            (weight[:, :63], scale, "divisible by 64"),
            (weight, scale.half(), "packed float32"),
            (weight, scale.to("meta"), "same device"),
        ):
            with self.subTest(shape=invalid_weight.shape, error=message):
                weights = OnlineFARotWeights({"0.weight": invalid_weight, "0.weight_scale": invalid_scale})
                with self.assertRaisesRegex(ValueError, message):
                    W4A8HIF4MXFP8QuantLinear(128, 64, bias=False, weights=weights, prefix="0")

    def test_rejects_unsupported_dtype_device_and_cpu_forward(self):
        kwargs = dict(bias=False, weights=self.make_weights(), prefix="0")
        with self.assertRaisesRegex(ParametersInvalid, "output dtype"):
            W4A8HIF4MXFP8QuantLinear(128, 128, dtype=torch.float32, **kwargs)
        layer = W4A8HIF4MXFP8QuantLinear(128, 128, **kwargs)
        with self.assertRaisesRegex(ParametersInvalid, "output dtype"):
            layer.float()
        with self.assertRaisesRegex(ParametersInvalid, "CPU storage and NPU execution"):
            layer.to("meta")
        with self.assertRaisesRegex(ParametersInvalid, "to NPU before forward"):
            layer(torch.ones(2, 128))

    def test_preprocess_checkpoint_layout_and_optional_bias(self):
        weights = self.make_weights()
        weight, scale = weights.get_tensor("0.weight"), weights.get_tensor("0.weight_scale")
        for bias in (None, torch.arange(128, dtype=torch.bfloat16)):
            with self.subTest(has_bias=bias is not None):
                layer = W4A8HIF4MXFP8QuantLinear(
                    128, 128, bias=bias is not None, bias_fallback=bias, weights=weights, prefix="0"
                )
                out_bias = None if bias is None else bias.unsqueeze(0).half()
                outputs = (weight.T.clone(), scale.T.unsqueeze(-1).clone(), None, out_bias)
                with patch.object(torch_npu, "npu_weight_quant_preprocess", return_value=outputs) as preprocess:
                    layer._prepare_on_device(weight, scale, torch.device("cpu"), torch.float16)

                (op_weight, op_scale), options = preprocess.call_args
                torch.testing.assert_close(op_weight, weight.T, check_stride=True)
                torch.testing.assert_close(
                    op_scale.view(torch.int32),
                    scale.view(torch.int32).T.unsqueeze(-1),
                    rtol=0,
                    atol=0,
                    check_stride=True,
                )
                op_bias = options["bias"]
                if bias is None:
                    self.assertIsNone(op_bias)
                else:
                    torch.testing.assert_close(op_bias, bias.unsqueeze(0).half())
                    self.assertTrue(op_bias.is_contiguous())
                    self.assertEqual(layer.bias.shape, (128,))
                preprocess.assert_called_once_with(
                    op_weight,
                    op_scale,
                    x_dtype=torch.float8_e4m3fn,
                    weight_dtype=torch_npu.hifloat4_x2,
                    weight_scale_dtype=torch_npu.hifloat4_scale,
                    bias=op_bias,
                    x_scale_dtype=torch_npu.float8_e8m0fnu,
                    k_group_size=-1,
                )
                self.assertIs(layer.weight, outputs[0])
                self.assertIs(layer.weight_scale, outputs[1])
                self.assertIs(layer._matmul_bias, outputs[3])
                layer.cpu()
                torch.testing.assert_close(layer.weight, weight)
                self.assertTrue(torch.equal(layer.weight_scale.view(torch.int32), scale.view(torch.int32)))
                self.assertIsNone(layer._matmul_bias)

    def test_forward_prepares_raw_buffers_once_and_passes_them_to_matmul(self):
        layer = W4A8HIF4MXFP8QuantLinear(
            128,
            128,
            weights=self.make_weights(),
            prefix="0",
            bias_fallback=torch.ones(128),
            mul_scale=torch.full((128,), 0.5),
        )
        raw_weight, raw_scale = layer.weight, layer.weight_scale
        op_weight, op_scale = raw_weight.T.contiguous(), raw_scale.T.unsqueeze(-1).contiguous()
        op_bias = layer.bias.to(layer.dtype).unsqueeze(0)
        original_prepare = layer._prepare_on_device

        def prepare_on_cpu(weight, scale, device, dtype):
            # FSDP can hand forward raw buffers already on the target device.
            self.assertEqual(device.type, "npu")
            original_prepare(weight, scale, torch.device("cpu"), dtype)

        x = torch.arange(2 * 3 * 128, dtype=torch.float32).reshape(2, 3, 128)
        q = torch.empty(6, 128, dtype=torch.float8_e4m3fn)
        activation_scale = torch.empty(6, 2, 2, dtype=torch.uint8)
        result = torch.arange(6 * 128, dtype=torch.bfloat16).reshape(6, 128)
        with (
            patch.object(torch.Tensor, "device", new_callable=PropertyMock, return_value=SimpleNamespace(type="npu")),
            patch.object(layer, "_prepare_on_device", side_effect=prepare_on_cpu),
            patch.object(
                torch_npu, "npu_weight_quant_preprocess", return_value=(op_weight, op_scale, None, op_bias)
            ) as preprocess,
            patch.object(torch_npu, "npu_dynamic_mx_quant", return_value=(q, activation_scale)) as quantize,
            patch.object(torch_npu, "npu_quant_matmul", return_value=result) as matmul,
        ):
            output = layer(x)
            layer(x)
        preprocess.assert_called_once()
        self.assertEqual(quantize.call_count, 2)
        quant_input = quantize.call_args.args[0]
        quantize.assert_called_with(quant_input, dst_type=torch.float8_e4m3fn)
        torch.testing.assert_close(quant_input, x.bfloat16().reshape(6, 128) * 0.5)
        self.assertEqual(matmul.call_count, 2)
        matmul.assert_called_with(
            q,
            op_weight,
            op_scale,
            offset=None,
            bias=op_bias,
            pertoken_scale=activation_scale,
            x2_dtype=torch_npu.hifloat4_x2,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            scale_dtype=torch_npu.hifloat4_scale,
            output_dtype=torch.bfloat16,
            y_scale=None,
        )
        torch.testing.assert_close(output, result.reshape(2, 3, 128))

    def test_interrupted_conversion_restores_buffers_and_can_be_retried(self):
        layer = W4A8HIF4MXFP8QuantLinear(
            128,
            128,
            weights=self.make_weights(),
            prefix="0",
            bias_fallback=torch.ones(128, dtype=torch.bfloat16),
            mul_scale=torch.ones(128),
        )
        original = dict(layer.named_buffers())

        def fail_after_bias(tensor):
            if tensor is original["mul_scale"]:
                raise RuntimeError("interrupted buffer conversion")
            return tensor.half()

        with self.assertRaisesRegex(RuntimeError, "interrupted buffer conversion"):
            layer._apply(fail_after_bias)
        for name, tensor in original.items():
            self.assertIs(getattr(layer, name), tensor)
        self.assertEqual(layer.dtype, torch.bfloat16)
        layer.half()
        self.assertEqual(layer.bias.dtype, torch.float16)
        self.assertEqual(layer.mul_scale.dtype, torch.float16)

    def test_keyboard_interrupt_conversion_restores_buffers_and_can_be_retried(self):
        layer = W4A8HIF4MXFP8QuantLinear(
            128,
            128,
            weights=self.make_weights(),
            prefix="0",
            bias_fallback=torch.ones(128, dtype=torch.bfloat16),
            mul_scale=torch.ones(128),
        )
        original = dict(layer.named_buffers())

        def interrupt_after_bias(tensor):
            if tensor is original["mul_scale"]:
                raise KeyboardInterrupt
            return tensor.half()

        with self.assertRaises(KeyboardInterrupt):
            layer._apply(interrupt_after_bias)
        for name, tensor in original.items():
            self.assertIs(getattr(layer, name), tensor)
        self.assertEqual(layer.dtype, torch.bfloat16)
        layer.half()
        self.assertEqual(layer.bias.dtype, torch.float16)
        self.assertEqual(layer.mul_scale.dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()

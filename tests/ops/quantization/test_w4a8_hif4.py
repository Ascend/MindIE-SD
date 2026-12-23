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

"""Ascend960 operator and FSDP tests for MXFP8 activations and HiFloat4 weights."""

import os
import unittest

import torch
import torch_npu
from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision

from mindiesd.quantization.config import QuantConfig
from mindiesd.quantization.layer import W4A8HIF4MXFP8QuantLinear
from mindiesd.quantization.quantize import smooth_quantize_w8a8
from mindiesd.quantization.utils import OnlineFARotWeights
from mindiesd.utils.get_platform import NPUDevice, get_npu_device


class TestW4A8HIF4QuantLinear(unittest.TestCase):
    in_features = 128
    out_features = 128

    @classmethod
    def setUpClass(cls):
        if "LOCAL_RANK" in os.environ:
            torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        a6_device = getattr(NPUDevice, "A6", None)
        if a6_device is None or get_npu_device() != a6_device:
            raise unittest.SkipTest("MXFP8 x HiFloat4 requires Ascend960.")

    @staticmethod
    def make_weights(bias=None):
        # Packed HiFloat4: [N, K/2]; packed scale words: [N, K/64].
        # Each row decodes to 64 ones followed by 64 twos.
        # The scale word is a uint32 bitfield: Ea (E6M2 group scale) is in the
        # low byte, so 0xC0/0xC4 encode scales 1.0/2.0. msmodelslim exports
        # checkpoint scale words in this same byte order, so they are passed
        # through unchanged without any conversion.
        # Match safetensors.safe_open(): checkpoint tensors start on CPU.
        weight = torch.full((128, 64), 0x44, dtype=torch.uint8)
        scale = torch.tensor([[0x000000C0, 0x000000C4]] * 128, dtype=torch.int64)
        tensors = {"0.weight": weight, "0.weight_scale": scale.to(torch.int32).view(torch.float32)}
        if bias is not None:
            tensors["0.bias"] = bias
        return OnlineFARotWeights(tensors)

    def test_preprocessed_layout_and_fused_bias(self):
        original = torch.nn.Linear(self.in_features, self.out_features, dtype=torch.bfloat16)
        expected_bias = torch.arange(self.out_features, dtype=torch.bfloat16)
        original.bias.detach().copy_(expected_bias)
        layer, _ = smooth_quantize_w8a8("0", original, QuantConfig(quant_algo="W4A8_HIFP4_MXFP8"), self.make_weights())
        layer.npu()
        # Runtime weight layout is owned by preprocess, not the checkpoint interface.
        self.assertEqual(layer.weight.dtype, torch.uint8)
        # Ascend960 routes this A8 x HiF4 matmul to WeightNz only with an NZ weight.
        self.assertEqual(torch_npu.get_npu_format(layer.weight), 29)  # FRACTAL_NZ
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(layer.bias.shape, (self.out_features,))
        self.assertEqual(layer.bias.dtype, torch.bfloat16)
        self.assertEqual(layer.bias.device, layer.weight.device)
        # With a zero input the fused result isolates the fallback bias.
        output = layer(torch.zeros((2, self.in_features), dtype=torch.bfloat16).npu())
        expected = expected_bias.expand(2, -1)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    def test_forward_shapes(self):
        bias_values = torch.arange(self.out_features, dtype=torch.bfloat16) - 96
        for bias in (False, True):
            layer = W4A8HIF4MXFP8QuantLinear(
                self.in_features,
                self.out_features,
                bias=bias,
                weights=self.make_weights(),
                prefix="0",
                dtype=torch.bfloat16,
                bias_fallback=bias_values,
                mul_scale=torch.full((self.in_features,), 0.5, dtype=torch.bfloat16),
            ).npu()
            for call, shape in (
                (layer, (128,)),
                (layer, (4, 128)),
                (layer, (2, 3, 128)),
                (layer.quant_matmul, (2, 3, 128)),
            ):
                with self.subTest(bias=bias, shape=shape, direct=call is not layer):
                    x = torch.ones(shape, dtype=torch.bfloat16).npu()
                    x[..., 0] = 0.5
                    output = call(x)
                    self.assertEqual(output.shape, (*shape[:-1], self.out_features))
                    self.assertEqual(output.dtype, torch.bfloat16)
                    self.assertEqual(output.device, x.device)
                    # The first channel with bias is -0.25; adding bias after BF16
                    # output rounding would give zero instead.
                    expected = torch.full(output.shape, 95.75, dtype=torch.float32)
                    if bias:
                        expected += bias_values
                    torch.testing.assert_close(output.cpu(), expected.bfloat16(), rtol=0, atol=0)

    def test_cpu_offload_and_reload(self):
        bias = torch.arange(self.out_features, dtype=torch.bfloat16)
        weights = self.make_weights(bias.unsqueeze(0))
        layer = W4A8HIF4MXFP8QuantLinear(
            128,
            128,
            weights=weights,
            prefix="0",
            dtype=torch.bfloat16,
            bias_fallback=torch.zeros_like(bias),
        )
        model = torch.nn.Sequential(layer)
        # Exercise parent Module._apply, as Wan does when switching experts.
        for dtype in (torch.bfloat16, torch.float16):
            model.npu()
            if dtype == torch.float16:
                model.to(dtype=dtype)
            x = torch.ones(2, 128, dtype=dtype).npu()
            expected = torch.full((2, 128), 192, dtype=dtype) + bias.to(dtype)
            for _ in range(2):
                output = model(x)
                self.assertEqual(output.dtype, dtype)
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            model.to("cpu")
            self.assertEqual(layer.weight.device.type, "cpu")
            self.assertEqual(layer.weight_scale.device.type, "cpu")
            self.assertEqual(layer.weight_scale.dtype, torch.float32)
            torch.testing.assert_close(layer.weight, weights.get_tensor("0.weight"))
            torch.testing.assert_close(
                layer.weight_scale.view(torch.int32),
                weights.get_tensor("0.weight_scale").view(torch.int32),
            )

    def test_dtype_change_without_bias_reuses_preprocessed_weights(self):
        layer = W4A8HIF4MXFP8QuantLinear(128, 128, bias=False, weights=self.make_weights(), prefix="0").npu()
        weight, scale = layer.weight, layer.weight_scale
        layer.half()
        self.assertEqual(layer.weight.data_ptr(), weight.data_ptr())
        self.assertEqual(layer.weight_scale.data_ptr(), scale.data_ptr())
        x = torch.ones((2, 128), dtype=torch.float16).npu()
        output = layer(x)
        torch.npu.synchronize()
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(output.shape, x.shape)

    def test_dit_fsdp(self):
        if os.environ.get("WORLD_SIZE") != "2" or "LOCAL_RANK" not in os.environ:
            self.skipTest("Run with torchrun on two Ascend960 devices.")
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("npu", local_rank)
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group("hccl")
            self.addCleanup(torch.distributed.destroy_process_group)
        for move_before_forward in (True, False):
            with self.subTest(move_before_forward=move_before_forward):
                self.check_dit_fsdp(device, move_before_forward)

    def check_dit_fsdp(self, device, move_before_forward):
        weights = self.make_weights()
        expected_weight = weights.get_tensor("0.weight").clone()
        expected_scale_words = weights.get_tensor("0.weight_scale").view(torch.int32).clone()
        # FSDP broadcasts rank 0's checkpoint before each rank preprocesses it.
        if torch.distributed.get_rank() != 0:
            weights.get_tensor("0.weight").zero_()
            scale = weights.get_tensor("0.weight_scale")
            scale.copy_(scale.flip(-1))
        layer = W4A8HIF4MXFP8QuantLinear(
            128,
            128,
            weights=weights,
            prefix="0",
            bias_fallback=torch.ones(128, dtype=torch.bfloat16),
            mul_scale=torch.ones(128, dtype=torch.bfloat16),
        )
        model = FullyShardedDataParallel(
            torch.nn.Sequential(layer, torch.nn.LayerNorm(128)),
            device_id=device,
            sync_module_states=True,
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, buffer_dtype=torch.float32),
        )
        # Wan calls .to() after wrapping, when FSDP has already moved the raw buffers.
        if move_before_forward:
            model.to(device)
            self.assertEqual(torch_npu.get_npu_format(layer.weight), 29)
        else:
            self.assertEqual(layer.weight.device, device)
            self.assertEqual(layer.weight_scale.ndim, 2)
        with torch.no_grad():
            x = torch.ones((2, 128), device=device, dtype=torch.bfloat16)
            y = model(x)
            torch.npu.synchronize()
            self.assertEqual(y.shape, x.shape)
        self.assertEqual(torch_npu.get_npu_format(layer.weight), 29)
        self.assertEqual(layer.weight_scale.shape, (2, 128, 1))
        layer.cpu()
        self.assertEqual(layer.weight.device.type, "cpu")
        torch.testing.assert_close(layer.weight, expected_weight, rtol=0, atol=0)
        torch.testing.assert_close(layer.weight_scale.view(torch.int32), expected_scale_words, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

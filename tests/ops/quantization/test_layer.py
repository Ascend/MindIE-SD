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
# pylint: disable=no-member,redefined-outer-name,too-many-lines
import contextlib
import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn
import torch_npu

from mindiesd.quantization.layer import (
    W8A8QuantLinear,
    WeightQuantLinear,
    W8A8TimeStepQuantLinear,
    W8A8MXFP8QuantLinear,
    FP8RotateQuantFA,
    W8A8OnlineQuantLinear,
    W8A8MXFP8OnlineQuantLinear,
    W4A4MXFP4FourOverSixQuantLinear,
    W4A4MXFP4OnlineQuantLinear,
    W4A4MXFP4DualOnlineQuantLinear,
    W4A4HIF4QuantLinear,
    MXFP4QuantFA,
    MXFP4FourOverSixQuantFA,
    HIF4QuantFA,
)
from mindiesd.quantization import layer as quant_layer_module
from mindiesd.quantization.config import QuantConfig, TimestepPolicyConfig
from mindiesd.quantization.mode import FP8FAMode, QuantAlgorithm
from mindiesd.utils import ParametersInvalid
from mindiesd.quantization.utils import TimestepManager, ensure_hif4_fa_available
from mindiesd.utils.get_platform import is_a5_device


class MockSafeTensorHandler:
    def __init__(self, data):
        self.data = data

    def get_tensor(self, key):
        return self.data.get(key, None)

    def keys(self):
        return self.data.keys()


def create_mock_handler(mock_data):
    return MockSafeTensorHandler(mock_data)


def mock_npu_quant_matmul(*args, **kwargs):
    x1 = args[0] if len(args) >= 1 else None
    x2 = args[1] if len(args) >= 2 else None
    output_dtype = kwargs.get('output_dtype', torch.float16)

    batch_dims = x1.shape[:-1]
    out_features = x2.shape[-1] if x2 is not None else 0
    output_shape = batch_dims + (out_features,)

    output = torch.randn(*output_shape, dtype=output_dtype).to(x1.device)

    bias = kwargs.get('bias')
    if bias is not None:
        output += bias.to(output.dtype).to(output.device)
    return output


def mock_npu_dynamic_quant(x, *args, **kwargs):
    scale = torch.ones(x.shape[:-1].numel(), dtype=torch.float32, device=x.device)
    return torch.zeros_like(x, dtype=torch.int8), scale


def mock_npu_dynamic_mx_quant(x, *args, **kwargs):
    scale = torch.ones(x.shape[0], 2, dtype=torch.float32, device=x.device)
    return x, scale


def mock_npu_dynamic_dual_level_mx_quant(x, *args, **kwargs):
    fp4 = torch.zeros_like(x, dtype=torch.int8)
    l0_scale = torch.ones(x.shape[0], 1, dtype=torch.float32, device=x.device)
    l1_scale = torch.ones(x.shape[0], 2, dtype=torch.float32, device=x.device)
    return fp4, l0_scale, l1_scale


def mock_npu_dual_level_quant_matmul(*args, **kwargs):
    x1 = args[0]
    x2 = args[1]
    output_dtype = kwargs.get('output_dtype', torch.float16)
    bias = kwargs.get('bias')
    out_features = bias.shape[0] if bias is not None else x2.shape[-1]
    output_shape = x1.shape[:-1] + (out_features,)
    output = torch.randn(*output_shape, dtype=output_dtype).to(x1.device)
    if bias is not None:
        output += bias.to(output.dtype).to(output.device)
    return output


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestQuantLinearFloat16(unittest.TestCase):
    def _patch_torch_npu_attr(self, name, value):
        patcher = patch.object(torch_npu, name, value, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        dtype_mocks = {'float8_e4m3fn': torch.float16, 'float8_e8m0fnu': torch.float16}
        dtype_mocks['float4_e2m1fn_x2'] = torch.int8
        for dtype_name, dtype_val in dtype_mocks.items():
            if not hasattr(torch_npu, dtype_name):
                self._patch_torch_npu_attr(dtype_name, dtype_val)

        def mock_dynamic_mx_quant(x, dst_type=None):
            scale = torch.ones(1, dtype=torch.float16).to(x.device)
            return x, scale

        def mock_npu_dtype_cast(tensor, dtype):
            return tensor

        def mock_npu_format_cast(tensor, *args, **kwargs):
            return tensor

        self._patch_torch_npu_attr('npu_dtype_cast', mock_npu_dtype_cast)
        self._patch_torch_npu_attr('npu_format_cast', mock_npu_format_cast)

        if not hasattr(torch_npu, 'npu_dynamic_mx_quant'):
            self._patch_torch_npu_attr('npu_dynamic_mx_quant', mock_dynamic_mx_quant)

        if not hasattr(torch_npu, 'npu_dynamic_dual_level_mx_quant'):
            self._patch_torch_npu_attr('npu_dynamic_dual_level_mx_quant', mock_npu_dynamic_dual_level_mx_quant)

        if not hasattr(torch_npu, 'npu_dual_level_quant_matmul'):
            self._patch_torch_npu_attr('npu_dual_level_quant_matmul', mock_npu_dual_level_quant_matmul)

    def test_flatten_linear(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.int8),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features, out_features, bias=True, weights=create_mock_handler(weights), prefix="0", dtype=torch.float16
        ).npu()
        self.assertEqual(linear.input_offset.dtype, torch.int8)

        x = torch.randn(32, 8, 4, in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=False,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.quant_matmul(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_timestep_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(100, out_features, dtype=torch.int32),
            "0.weight_scale": torch.ones(1, out_features, dtype=torch.float16),
            "0.deq_scale": torch.ones(100, out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(100, 1, dtype=torch.float16),
            "0.input_offset": torch.ones(100, 1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        TimestepManager.set_timestep_idx_max(10)
        TimestepManager.set_timestep_idx(10)
        linear = W8A8TimeStepQuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=False,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
            t_idx=5,
        ).npu()
        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_timestep_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(100, out_features, dtype=torch.int32),
            "0.weight_scale": torch.ones(1, out_features, dtype=torch.float16),
            "0.deq_scale": torch.ones(100, out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(100, 1, dtype=torch.float16),
            "0.input_offset": torch.ones(100, 1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        TimestepManager.set_timestep_idx_max(10)
        TimestepManager.set_timestep_idx(1)
        linear = W8A8TimeStepQuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=False,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
            t_idx=5,
        ).npu()
        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static_with_anti(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W8A8QuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=False,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
            mul_scale=mul_scale,
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static_with_fuse(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=False,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
            fuse_algo=QuantAlgorithm.W8A8,
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.int8).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=True,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic_with_anti(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W8A8QuantLinear(
            in_features,
            out_features,
            bias=True,
            is_dynamic=True,
            weights=create_mock_handler(weights),
            prefix="0",
            dtype=torch.float16,
            mul_scale=mul_scale,
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestQuantLinearBFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()

    def test_flatten_linear(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.float),
            "0.input_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.input_offset": torch.ones(1, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features, out_features, bias=True, weights=create_mock_handler(weights), prefix="0"
        ).npu()
        self.assertEqual(linear.input_offset.dtype, torch.bfloat16)

        x = torch.randn(32, 8, 4, in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.float),
            "0.input_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.input_offset": torch.ones(1, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features, out_features, bias=True, is_dynamic=False, weights=create_mock_handler(weights), prefix="0"
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.bfloat16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        linear = W8A8QuantLinear(
            in_features, out_features, bias=True, is_dynamic=True, weights=create_mock_handler(weights), prefix="0"
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.bfloat16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestWeightQuantLinearBFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.in_features = 128
        self.out_features = 64
        self.weights = {
            "0.weight_scale": torch.ones(self.out_features, dtype=torch.bfloat16),
            "0.weight_offset": torch.ones(self.out_features, dtype=torch.bfloat16),
            "0.weight": torch.ones(self.out_features, self.in_features, dtype=torch.int8),
            "0.bias": torch.ones(self.out_features, dtype=torch.float32),
        }

    def test_forward_2d(self):
        # Test forward pass with 2D input
        linear = WeightQuantLinear(
            self.in_features, self.out_features, bias=True, weights=create_mock_handler(self.weights), prefix="0"
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_3d(self):
        # Test forward pass with 3D input (testing _flatten_linear)
        linear = WeightQuantLinear(
            self.in_features, self.out_features, bias=True, weights=create_mock_handler(self.weights), prefix="0"
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_4d(self):
        # Test forward pass with 4D input (testing _flatten_linear with higher dimensions)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestWeightQuantLinearFloat(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.in_features = 128
        self.out_features = 64
        self.weights = {
            "0.weight_scale": torch.ones(self.out_features, dtype=torch.float16),
            "0.weight_offset": torch.ones(self.out_features, dtype=torch.float16),
            "0.weight": torch.ones(self.out_features, self.in_features, dtype=torch.int8),
            "0.bias": torch.ones(self.out_features, dtype=torch.float16),
        }

    def test_forward_2d(self):
        # Test forward pass with 2D input
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_3d(self):
        # Test forward pass with 3D input (testing _flatten_linear)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_4d(self):
        # Test forward pass with 4D input (testing _flatten_linear with higher dimensions)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)


def mock_quant_four_over_six_a5(x, *args, **kwargs):
    """按真实算子语义返回：y uint8 打包 fp4（尾维减半），mxscale uint8（尾维 [dim/64, 2]）。"""
    y = torch.zeros(*x.shape[:-1], x.shape[-1] // 2, dtype=torch.uint8)
    scale_shape = list(x.shape)
    scale_shape[-1] = ((x.shape[-1] + 31) // 32 + 1) // 2
    scale_shape.append(2)
    mxscale = torch.zeros(*scale_shape, dtype=torch.uint8)
    return y, mxscale


def mock_npu_dynamic_mx_quant_packed(x, *args, axis=-1, **kwargs):
    """按 npu_dynamic_mx_quant(fp4) 语义返回：y 尾维减半，scale axis 维 [dim/64, 2] 并 append 2。"""
    y = torch.zeros(*x.shape[:-1], x.shape[-1] // 2, dtype=torch.uint8)
    scale_shape = list(x.shape)
    dim = axis if axis >= 0 else axis + x.dim()
    scale_shape[dim] = ((x.shape[dim] + 31) // 32 + 1) // 2
    scale_shape.append(2)
    scale = torch.zeros(*scale_shape, dtype=torch.uint8)
    return y, scale


def mock_quant_flash_attn_metadata(**kwargs):
    return object()


def mock_quant_flash_attn(q, k, v, *args, **kwargs):
    """按 quant_flash_attn 输出语义返回：out 形状随 layout_out，seq 维取 seqused_q 的 pad 长度。"""
    layout_out = kwargs.get("layout_out", "BNSD")
    seqused_q = kwargs.get("seqused_q")
    out_s = int(seqused_q.max()) if seqused_q is not None else q.shape[2]
    d = q.shape[-1] * 2  # q 为 uint8 打包（每字节 2 个 fp4）
    if layout_out == "BSND":
        output = torch.zeros(q.shape[0], out_s, q.shape[2], d)
    else:
        output = torch.zeros(q.shape[0], q.shape[1], out_s, d)
    return output, torch.zeros(0)


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestHIF4QuantFAOperator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if getattr(torch_npu, "hifloat4_x2", None) is None:
            raise unittest.SkipTest("HiF4 operator test requires torch_npu.hifloat4_x2.")
        try:
            ensure_hif4_fa_available("HiF4 operator test")
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))

    def test_matches_float_attention_reference(self):
        torch.manual_seed(0)
        batch, heads, seq_len, head_dim = 1, 2, 192, 128
        dtype = torch.bfloat16
        q = torch.randn(batch, heads, seq_len, head_dim, dtype=dtype).npu()
        k = torch.randn(batch, heads, seq_len, head_dim, dtype=dtype).npu()
        v = torch.randn(batch, heads, seq_len, head_dim, dtype=dtype).npu()
        scale = head_dim**-0.5
        module = HIF4QuantFA(prefix="attn", weights=create_mock_handler({}))
        output = module(q, k, v, softmax_scale=scale)
        self.assertEqual(tuple(output.shape), tuple(q.shape))
        self.assertEqual(output.dtype, dtype)
        self.assertEqual(output.device, q.device)
        output_cpu = output.float().cpu()
        self.assertTrue(torch.isfinite(output_cpu).all().item())
        q_ref = q.float().cpu()
        k_ref = k.float().cpu()
        v_ref = v.float().cpu()
        scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) * scale
        reference = torch.matmul(torch.softmax(scores, dim=-1), v_ref)
        cosine = torch.nn.functional.cosine_similarity(output_cpu.flatten(), reference.flatten(), dim=0).item()
        self.assertGreaterEqual(cosine, 0.98)


class TestW4A4HIF4QuantLinear(unittest.TestCase):
    r"""Pure mock unit tests for W4A4HIF4QuantLinear (no CPU skip; runs in ALL/CPU/NPU modes).

    HiF4-specific dtype tags and both operators are stubbed: dynamic_hi_f4_quant (cann_ops_nn) returns per contract
    (..., K/2) uint8 and (..., K/64, 1) float32; npu_quant_matmul reuses the file-level
    mock_npu_quant_matmul (derives out_features from x2's last dim, naturally matching transposed-view weights).
    """

    in_features = 128
    out_features = 8

    def setUp(self):
        self.weight = torch.ones(self.out_features, self.in_features // 2, dtype=torch.uint8)
        self.weight_scale = torch.ones(self.out_features, self.in_features // 64, dtype=torch.float32)
        self.bias = torch.ones(self.out_features, dtype=torch.float32)

    @staticmethod
    def _mock_dynamic_hi_f4_quant(x, axis=-1):
        # Operator contract: y has halved last dim uint8 (hifloat4_x2 packed); scale is (..., K/64, 1) float32 with trailing dim 1.
        k = x.shape[-1]
        quantized = torch.zeros(*x.shape[:-1], k // 2, dtype=torch.uint8)
        scale = torch.zeros(*x.shape[:-1], k // 64, 1, dtype=torch.float32)
        return quantized, scale

    def _make_handler(self, weight=None, weight_scale=None, bias=None):
        data = {
            "0.weight": self.weight if weight is None else weight,
            "0.weight_scale": self.weight_scale if weight_scale is None else weight_scale,
        }
        if bias is not False:
            data["0.bias"] = self.bias if bias is None else bias
        return create_mock_handler(data)

    def _make_layer(self, in_features=None, out_features=None, handler=None, bias=True, **kwargs):
        return W4A4HIF4QuantLinear(
            in_features if in_features is not None else self.in_features,
            out_features if out_features is not None else self.out_features,
            bias=bias,
            weights=handler if handler is not None else self._make_handler(),
            prefix="0",
            **kwargs,
        )

    def _enter_hif4_mocks(self, stack):
        r"""Stub all HiF4 operator dependencies (quant op resolved through the resolver); return (mock_hi_quant, mock_matmul)."""
        stack.enter_context(patch.object(torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True))
        stack.enter_context(patch.object(torch_npu, 'hifloat4_scale', 'HIF4_SCALE_DTYPE', create=True))
        mock_hi_quant = MagicMock(side_effect=self._mock_dynamic_hi_f4_quant)
        stack.enter_context(patch('mindiesd.quantization.utils.get_dynamic_hi_f4_quant', return_value=mock_hi_quant))
        stack.enter_context(patch('mindiesd.quantization.layer.get_dynamic_hi_f4_quant', return_value=mock_hi_quant))
        mock_matmul = stack.enter_context(patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul))
        return mock_hi_quant, mock_matmul

    def test_init_registers_raw_ckpt_layout(self):
        with contextlib.ExitStack() as stack:
            self._enter_hif4_mocks(stack)
            layer = self._make_layer()
        self.assertTrue(layer.is_dynamic)
        # Constructor keeps the original contiguous checkpoint layout without pad/reshape/dtype cast/NZ cast.
        self.assertEqual(tuple(layer.weight.shape), (self.out_features, self.in_features // 2))
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertEqual(tuple(layer.weight_scale.shape), (self.out_features, self.in_features // 64))
        self.assertEqual(layer.weight_scale.dtype, torch.float32)
        self.assertEqual(tuple(layer.bias.shape), (self.out_features,))

    def test_init_bias_fallback_when_ckpt_has_no_bias(self):
        # HIFP4 checkpoints do not export bias: fall back to the original float layer bias (registered as a buffer), added outside the operator.
        handler = self._make_handler(bias=False)
        fallback_bias = torch.ones(self.out_features, dtype=torch.bfloat16)
        with contextlib.ExitStack() as stack:
            _, mock_matmul = self._enter_hif4_mocks(stack)
            mock_matmul.side_effect = lambda *a, **k: torch.zeros(
                a[0].shape[:-1] + (a[1].shape[-1],), dtype=k['output_dtype']
            )
            layer = self._make_layer(handler=handler, bias_fallback=fallback_bias)
            output = layer(torch.randn(2, self.in_features, dtype=torch.bfloat16))
        self.assertTrue(torch.equal(layer.bias, fallback_bias))
        self.assertIn('bias', dict(layer.named_buffers()))
        self.assertIsNone(mock_matmul.call_args[1]['bias'])
        self.assertTrue(torch.equal(output, torch.ones(2, self.out_features, dtype=torch.bfloat16)))

    def test_init_prefers_ckpt_bias_over_fallback(self):
        # When .bias exists in the checkpoint, prefer the checkpoint tensor and ignore bias_fallback.
        fallback_bias = torch.randn(self.out_features, dtype=torch.bfloat16)
        with contextlib.ExitStack() as stack:
            self._enter_hif4_mocks(stack)
            layer = self._make_layer(bias_fallback=fallback_bias)
        self.assertTrue(torch.equal(layer.bias, self.bias))
        self.assertFalse(torch.equal(layer.bias, fallback_bias))

    def test_init_raises_when_hif4_symbols_missing(self):
        # Missing HiF4 symbols in older CANN/torch_npu must fail at graph-rewrite time, not in forward.
        with patch.object(torch_npu, 'hifloat4_scale', None, create=True):
            with self.assertRaises(RuntimeError) as ctx:
                self._make_layer()
        self.assertIn('hifloat4_scale', str(ctx.exception))

    def test_init_in_features_not_divisible_by_64_raises(self):
        with contextlib.ExitStack() as stack:
            self._enter_hif4_mocks(stack)
            # K=96 is divisible by 2 and its scale column count is ceil(96/64)=2; block=64 must still reject it strictly.
            handler = create_mock_handler(
                {
                    "0.weight": torch.ones(8, 48, dtype=torch.uint8),
                    "0.weight_scale": torch.ones(8, 2, dtype=torch.float32),
                    "0.bias": torch.ones(8, dtype=torch.float32),
                }
            )
            with self.assertRaises(ParametersInvalid):
                self._make_layer(in_features=96, out_features=8, handler=handler)

    def test_init_weight_or_scale_layout_mismatch_raises(self):
        cases = [
            ("weight_shape", {"weight": torch.ones(8, 32, dtype=torch.uint8)}),
            # dtype validation distinguishes a mismatched MXFP4 checkpoint (both have the same packed weight shape).
            ("weight_dtype", {"weight": torch.ones(8, 64, dtype=torch.float32)}),
            ("scale_shape", {"weight_scale": torch.ones(8, 1, dtype=torch.float32)}),
            ("scale_dtype", {"weight_scale": torch.ones(8, 2, dtype=torch.uint8)}),
        ]
        with contextlib.ExitStack() as stack:
            self._enter_hif4_mocks(stack)
            for name, overrides in cases:
                with self.subTest(case=name):
                    with self.assertRaises(ParametersInvalid):
                        self._make_layer(handler=self._make_handler(**overrides))

    def test_use_nz_ignored_with_warn_once(self):
        with contextlib.ExitStack() as stack:
            self._enter_hif4_mocks(stack)
            stack.enter_context(patch.object(quant_layer_module, '_HIF4_NZ_WARNING_SHOWN', False))
            mock_logger = stack.enter_context(patch('mindiesd.quantization.layer.logger'))
            layer1 = self._make_layer(use_nz=True)
            layer2 = self._make_layer(use_nz=True)
        mock_logger.warning.assert_called_once_with("W4A4_HIFP4 requires ND layout, NZ format ignored.")
        # NZ is ignored: weight keeps the original checkpoint ND layout without format cast.
        self.assertTrue(layer1.weight.is_contiguous())
        self.assertTrue(layer2.weight.is_contiguous())

    def test_forward_2d(self):
        with contextlib.ExitStack() as stack:
            mock_hi_quant, mock_matmul = self._enter_hif4_mocks(stack)
            layer = self._make_layer()
            x = torch.randn(4, self.in_features, dtype=torch.float32)
            output = layer(x)
        self.assertEqual(tuple(output.shape), (4, self.out_features))
        # Input is aligned to layer.dtype before entering the dynamic quantization op.
        quant_input = mock_hi_quant.call_args[0][0]
        self.assertEqual(quant_input.dtype, torch.bfloat16)
        self.assertEqual(mock_hi_quant.call_args[1], {'axis': -1})
        # pertoken_scale is passed through unchanged as the operator's (M, K/64, 1) float32 output.
        pertoken_scale = mock_matmul.call_args[1]['pertoken_scale']
        self.assertEqual(tuple(pertoken_scale.shape), (4, self.in_features // 64, 1))
        self.assertEqual(pertoken_scale.dtype, torch.float32)

    def test_forward_3d_flatten(self):
        with contextlib.ExitStack() as stack:
            mock_hi_quant, mock_matmul = self._enter_hif4_mocks(stack)
            layer = self._make_layer()
            x = torch.randn(2, 3, self.in_features, dtype=torch.bfloat16)
            output = layer(x)
        self.assertEqual(tuple(output.shape), (2, 3, self.out_features))
        # 3D input is flattened to (M, K) before the operator chain.
        self.assertEqual(tuple(mock_hi_quant.call_args[0][0].shape), (6, self.in_features))
        self.assertEqual(tuple(mock_matmul.call_args[0][0].shape), (6, self.in_features // 2))

    def test_forward_quant_matmul_contract(self):
        with contextlib.ExitStack() as stack:
            _, mock_matmul = self._enter_hif4_mocks(stack)
            layer = self._make_layer()
            layer(torch.randn(4, self.in_features, dtype=torch.bfloat16))
        args, kwargs = mock_matmul.call_args
        quantized_x, x2, weight_scale = args
        self.assertEqual(quantized_x.dtype, torch.uint8)
        self.assertEqual(tuple(quantized_x.shape), (4, self.in_features // 2))
        # x2 must be a (N, K/2) -> (K/2, N) transpose view: strides prove it is a view, not a copy.
        self.assertEqual(tuple(x2.shape), (self.in_features // 2, self.out_features))
        self.assertEqual(x2.stride(), (1, self.in_features // 2))
        self.assertFalse(x2.is_contiguous())
        # weight_scale must be a (N, K/64) -> (K/64, N, 1) 3D transpose view (required by host stride validation; do not make contiguous).
        self.assertEqual(tuple(weight_scale.shape), (self.in_features // 64, self.out_features, 1))
        self.assertEqual(weight_scale.stride(), (1, self.in_features // 64, 1))
        self.assertFalse(weight_scale.is_contiguous())
        # Dtype tags and block=64 contract.
        self.assertEqual(kwargs['group_sizes'], [1, 1, 64])
        self.assertEqual(kwargs['scale_dtype'], 'HIF4_SCALE_DTYPE')
        self.assertEqual(kwargs['pertoken_scale_dtype'], 'HIF4_SCALE_DTYPE')
        self.assertEqual(kwargs['x1_dtype'], 'HIF4_X2_DTYPE')
        self.assertEqual(kwargs['x2_dtype'], 'HIF4_X2_DTYPE')
        self.assertEqual(kwargs['output_dtype'], torch.bfloat16)
        # HiF4 path operator does not accept bias (bias is added outside the operator).
        self.assertIsNone(kwargs['bias'])

    def test_forward_adds_bias_after_matmul(self):
        # HiF4 path operator does not accept bias: add it outside the operator (low-precision checkpoint bias also works).
        handler = self._make_handler(bias=torch.ones(self.out_features, dtype=torch.float16))
        with contextlib.ExitStack() as stack:
            _, mock_matmul = self._enter_hif4_mocks(stack)
            mock_matmul.side_effect = lambda *a, **k: torch.zeros(
                a[0].shape[:-1] + (a[1].shape[-1],), dtype=k['output_dtype']
            )
            layer = self._make_layer(handler=handler)
            output = layer(torch.randn(2, self.in_features, dtype=torch.bfloat16))
        self.assertIsNone(mock_matmul.call_args[1]['bias'])
        self.assertTrue(torch.equal(output, torch.ones(2, self.out_features, dtype=torch.bfloat16)))

    def test_forward_without_bias(self):
        with contextlib.ExitStack() as stack:
            _, mock_matmul = self._enter_hif4_mocks(stack)
            layer = self._make_layer(bias=False)
            output = layer(torch.randn(2, self.in_features, dtype=torch.bfloat16))
        self.assertIsNone(layer.bias)
        self.assertIsNone(mock_matmul.call_args[1]['bias'])
        self.assertEqual(tuple(output.shape), (2, self.out_features))

    def test_forward_applies_mul_scale_before_quant(self):
        mul_scale = torch.full((self.in_features,), 0.5, dtype=torch.bfloat16)
        with contextlib.ExitStack() as stack:
            mock_hi_quant, _ = self._enter_hif4_mocks(stack)
            layer = self._make_layer(mul_scale=mul_scale)
            x = torch.randn(2, self.in_features, dtype=torch.bfloat16)
            layer(x)
        # mul_scale must be applied to activations before dynamic quantization.
        quant_input = mock_hi_quant.call_args[0][0]
        self.assertTrue(torch.equal(quant_input, x * mul_scale))

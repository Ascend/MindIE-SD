#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# pylint: disable=abstract-method,duplicate-code
import os
import importlib
import unittest
from unittest import mock
import json
import torch
import torch_npu
from torch import nn
from mindiesd.quantization.config import QuantConfig, LayerQuantConfig, OnlineQuantConfig
from mindiesd.quantization.layer import (
    W8A8QuantBaseLinear,
    WeightQuantLinear,
    FP8RotateQuantFA,
    MXFP8RotateQuantFA,
    MXFP4FourOverSixQuantFA,
    HIF4QuantFA,
    W8A8MXFP8QuantLinear,
    W4A4QuantLinear,
    W4A4MXFP4FourOverSixQuantLinear,
    W4A4MXFP4QuantLinear,
    W4A4HIF4QuantLinear,
)
from mindiesd.quantization.mode import FP8FAMode, QuantAlgorithm
from mindiesd.quantization.quantize import smooth_quantize_w8a8, smooth_quantize, quantize
from mindiesd.quantization.quantize import weight_quantize, w8a16_quantize, add_fa_quant
from mindiesd.quantization.quantize import get_cfg_and_weights
from mindiesd.quantization.quantize import _online_quantize_impl
from mindiesd.utils import ParametersInvalid, ConfigError
from mindiesd.utils.get_platform import NPUDevice, get_npu_device

quantize_module = importlib.import_module("mindiesd.quantization.quantize")


class CustomLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)


class MockSafeTensorHandler:
    def __init__(self, data):
        self.data = data

    def get_tensor(self, key):
        return self.data.get(key, None)

    def keys(self):
        return self.data.keys()


def create_mock_handler(mock_data):
    return MockSafeTensorHandler(mock_data)


class FakeOnlineQuantLinear(nn.Module):
    init_records = []

    def __init__(self, original_linear, dtype=torch.bfloat16, quant_config=None):
        super().__init__()
        self.input_feature = original_linear.in_features
        self.output_feature = original_linear.out_features
        self.dtype = dtype
        self.quant_config = quant_config
        self.register_buffer(
            "weight", torch.empty(original_linear.out_features, original_linear.in_features), persistent=False
        )
        FakeOnlineQuantLinear.init_records.append(
            {
                "dtype": dtype,
                "quant_config": quant_config,
                "in_features": original_linear.in_features,
                "out_features": original_linear.out_features,
            }
        )

    def forward(self, x):
        return torch.empty(*x.shape[:-1], self.output_feature, dtype=self.dtype)


class FakeAttention(nn.Module):
    head_dim = 8


class FakeAttentionWithoutHeadDim(nn.Module):
    pass


class TestSmoothQuantize(unittest.TestCase):
    def setUp(self):
        in_features = 10
        out_features = 10
        self.weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        self.weights2 = {
            "0.linear.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.linear.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.linear.input_scale": torch.ones(1, dtype=torch.float16),
            "0.linear.input_offset": torch.ones(1, dtype=torch.float16),
            "0.linear.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.linear.bias": torch.ones(out_features, dtype=torch.float32),
            "0.div.mul_scale": torch.ones(out_features, dtype=torch.float32),
        }
        self.weights3 = {
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.weight_scale": torch.ones(out_features, out_features, dtype=torch.float32),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        self.weights4 = {
            "0.linear.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.linear.weight_scale": torch.ones(out_features, out_features, dtype=torch.float32),
            "0.linear.bias": torch.ones(out_features, dtype=torch.float32),
            "0.div.mul_scale": torch.ones(out_features, dtype=torch.float32),
        }
        in_features_w4a4 = 8
        out_features_w4a4 = 8
        self.weights5 = {
            "0.linear.weight": torch.ones(out_features_w4a4, in_features_w4a4, dtype=torch.int8),
            "0.linear.weight_scale": torch.ones(out_features_w4a4, out_features_w4a4, dtype=torch.float32),
            "0.linear.bias": torch.ones(out_features_w4a4, dtype=torch.float32),
            "0.div.mul_scale": torch.ones(out_features_w4a4, dtype=torch.float32),
        }
        self.weights6 = {
            "0.weight": torch.ones(out_features_w4a4, in_features_w4a4, dtype=torch.float8_e4m3fn),
            "0.weight_scale": torch.ones(out_features_w4a4, out_features_w4a4, dtype=torch.uint8),
            "0.bias": torch.ones(out_features_w4a4, dtype=torch.float32),
        }
        # HiF4: K=128 (divisible by 64), weight is K-packed (N, K/2) uint8, scale is (N, K/64) float32.
        in_features_hif4 = 128
        out_features_hif4 = 8
        self.weights7 = {
            "0.weight": torch.ones(out_features_hif4, in_features_hif4 // 2, dtype=torch.uint8),
            "0.weight_scale": torch.ones(out_features_hif4, in_features_hif4 // 64, dtype=torch.float32),
            "0.bias": torch.ones(out_features_hif4, dtype=torch.float32),
        }

    def test_smooth_quantize_w8a8_with_linear(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig()
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights))
        self.assertIsInstance(quant_layer, W8A8QuantBaseLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w4a4_with_linear(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_DYNAMIC)
        packed = torch.zeros(8, 1, dtype=torch.int32)
        with (
            mock.patch.object(torch.Tensor, 'npu', lambda tensor: tensor, create=True),
            mock.patch('torch_npu.npu_convert_weight_to_int4pack', return_value=packed, create=True) as pack,
        ):
            quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights5))
        self.assertEqual(pack.call_args.args[0].device.type, 'cpu')
        self.assertEqual(pack.call_args.args[0].dtype, torch.int32)
        self.assertIsInstance(quant_layer, W4A4QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w8a8_with_anti_linear(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig()
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights2))
        self.assertIsInstance(quant_layer, W8A8QuantBaseLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w8a8_with_fuse_linear(self):
        layer = nn.Linear(10, 10)
        layer.fuse_algo = QuantAlgorithm.W8A8
        cfg = QuantConfig()
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights))
        self.assertIsInstance(quant_layer, W8A8QuantBaseLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w8a8_with_unsupported_layer(self):
        layer = nn.ReLU()
        cfg = QuantConfig()
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights))
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)

    def test_smooth_quantize_w8a8_mxfp8_with_linear(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A8_MXFP8)
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights3))
        self.assertIsInstance(quant_layer, W8A8MXFP8QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w8a8_mxfp8_with_anti_linear(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A8_MXFP8)
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights4))
        self.assertIsInstance(quant_layer, W8A8MXFP8QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w4a4_mxfp4_with_linear(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_MXFP4_DYNAMIC)
        with (
            mock.patch.object(torch.Tensor, 'npu', lambda tensor: tensor, create=True),
            mock.patch(
                'torch_npu.npu_dtype_cast', return_value=torch.zeros(8, 4, dtype=torch.uint8), create=True
            ) as cast,
        ):
            quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights6))
        self.assertEqual(cast.call_args.args[0].device.type, 'cpu')
        self.assertIsInstance(quant_layer, W4A4MXFP4QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_w4a4_mxfp4_fouroversix_with_linear(self):
        # uint8 权重走 _prepare_mxfp4_weight 的已打包通路，无需 NPU 算子
        weights = {
            "0.weight": torch.ones(64, 64, dtype=torch.uint8),
            "0.weight_scale": torch.ones(64, 2, dtype=torch.uint8),
            "0.bias": torch.ones(64, dtype=torch.float32),
        }
        layer = nn.Linear(64, 64)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_MXFP4_FOUROVERSIX_DYNAMIC)
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(weights))
        self.assertIsInstance(quant_layer, W4A4MXFP4FourOverSixQuantLinear)
        self.assertTrue(is_modified)
        self.assertTrue(quant_layer.is_dynamic)

    def test_smooth_quantize_w4a4_mxfp4_fouroversix_rejects_unaligned_features(self):
        weights = {
            "0.weight": torch.ones(48, 48, dtype=torch.uint8),
            "0.weight_scale": torch.ones(48, 2, dtype=torch.uint8),
            "0.bias": torch.ones(48, dtype=torch.float32),
        }
        layer = nn.Linear(48, 48)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_MXFP4_FOUROVERSIX_DYNAMIC)
        with self.assertRaises(ParametersInvalid):
            smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(weights))

    @mock.patch('mindiesd.quantization.utils.get_dynamic_hi_f4_quant')
    @mock.patch.object(torch_npu, 'hifloat4_scale', 'HIF4_SCALE_DTYPE', create=True)
    @mock.patch.object(torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True)
    def test_smooth_quantize_w4a4_hif4_with_linear(self, _mock_quant):
        # HiF4 construction uses no NPU compute ops and needs no A5 device gate; stub only the HiF4 symbols to remove the CANN version dependency.
        layer = nn.Linear(128, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_HIFP4)
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights7))
        self.assertIsInstance(quant_layer, W4A4HIF4QuantLinear)
        self.assertTrue(is_modified)
        # Weight keeps the original contiguous checkpoint layout ((N, K/2) uint8, (N, K/64) float32, no pad/reshape).
        self.assertEqual(tuple(quant_layer.weight.shape), (8, 64))
        self.assertEqual(quant_layer.weight.dtype, torch.uint8)
        self.assertEqual(tuple(quant_layer.weight_scale.shape), (8, 2))
        self.assertEqual(quant_layer.weight_scale.dtype, torch.float32)

    @mock.patch('mindiesd.quantization.utils.get_dynamic_hi_f4_quant')
    @mock.patch.object(torch_npu, 'hifloat4_scale', 'HIF4_SCALE_DTYPE', create=True)
    @mock.patch.object(torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True)
    def test_smooth_quantize_w4a4_hif4_bias_fallback(self, _mock_quant):
        # HIFP4 checkpoints do not export bias: dispatch injects the original float layer bias, and the quant layer registers it as fallback.
        weights_no_bias = {k: v for k, v in self.weights7.items() if k != "0.bias"}
        layer = nn.Linear(128, 8)
        original_bias = layer.bias.data.clone()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_HIFP4)
        quant_layer, is_modified = smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(weights_no_bias))
        self.assertIsInstance(quant_layer, W4A4HIF4QuantLinear)
        self.assertTrue(is_modified)
        # Fallback bias is registered as a buffer and equals the original float layer bias (checkpoint bias still takes precedence).
        self.assertTrue(torch.equal(quant_layer.bias, original_bias))
        self.assertIn("bias", dict(quant_layer.named_buffers()))

    @mock.patch('mindiesd.quantization.utils.get_dynamic_hi_f4_quant')
    @mock.patch.object(torch_npu, 'hifloat4_scale', 'HIF4_SCALE_DTYPE', create=True)
    @mock.patch.object(torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True)
    def test_smooth_quantize_w4a4_hif4_layout_failure_preserves_layer(self, _mock_quant):
        invalid_weights = {
            "0.weight": torch.ones(8, 48, dtype=torch.uint8),
            "0.weight_scale": torch.ones(8, 1, dtype=torch.float32),
            "0.bias": torch.ones(8, dtype=torch.float32),
        }
        layer = nn.Linear(96, 8)
        original_weight, original_bias = layer.weight, layer.bias
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_HIFP4)
        with self.assertRaises(ParametersInvalid):
            smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(invalid_weights))
        self.assertIs(layer.weight, original_weight)
        self.assertIs(layer.bias, original_bias)

    @mock.patch.object(torch_npu, 'hifloat4_scale', None, create=True)
    @mock.patch.object(torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True)
    def test_smooth_quantize_w4a4_hif4_runtime_failure_preserves_layer(self):
        layer = nn.Linear(128, 8)
        original_weight, original_bias = layer.weight, layer.bias
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A4_HIFP4)
        with self.assertRaisesRegex(RuntimeError, "hifloat4_scale"):
            smooth_quantize_w8a8("0", layer, cfg, create_mock_handler(self.weights7))
        self.assertIs(layer.weight, original_weight)
        self.assertIs(layer.bias, original_bias)

    def test_smooth_quantize_with_supported_algo(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A8)
        quant_layer, is_modified = smooth_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertIsInstance(quant_layer, W8A8QuantBaseLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_with_unsupported_algo(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.NO_QUANT)
        quant_layer, is_modified = smooth_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)


class TestQuantize(unittest.TestCase):
    def setUp(self):
        cache = mock.patch.object(torch.npu, 'empty_cache', return_value=None)
        cache.start()
        self.addCleanup(cache.stop)
        in_features = 10
        out_features = 10
        self.weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.weight_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }
        self.weights2 = {
            "0.weight_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
        }

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_non_quant_config(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig()
        mock_func.return_value = (cfg, create_mock_handler(self.weights))
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertEqual(quantized_model, model)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_empty_model(self, mock_func):
        model = nn.Sequential()
        cfg = LayerQuantConfig()
        mock_func.return_value = (cfg, create_mock_handler(self.weights))
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertEqual(quantized_model, model)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_excluded_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(
            quantized_layers={"1": QuantConfig(quant_algo=QuantAlgorithm.W8A8, exclude_layers=tuple(["0"]))}
        )
        mock_func.return_value = (cfg, create_mock_handler(self.weights))
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertEqual(quantized_model, model)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_w8a8_dynamic_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A8)})
        mock_func.return_value = cfg, create_mock_handler(self.weights)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertIsInstance(quantized_model[0], W8A8QuantBaseLinear)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_w8a8_timestep_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A8_DYNAMIC)})
        mock_func.return_value = cfg, create_mock_handler(self.weights)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertIsInstance(quantized_model[0], W8A8QuantBaseLinear)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_w8a8_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A8_TIMESTEP)})
        mock_func.return_value = cfg, create_mock_handler(self.weights)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg, t_idx=5)
        self.assertIsInstance(quantized_model[0], W8A8QuantBaseLinear)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_custom_w8a8_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A8)})
        mock_func.return_value = cfg, create_mock_handler(self.weights)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg, map={CustomLinear: W8A8QuantBaseLinear})
        self.assertIsInstance(quantized_model[0], W8A8QuantBaseLinear)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_w8a8_fuse_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        model[0].fuse_algo = QuantAlgorithm.W8A8
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A8)})
        mock_func.return_value = cfg, create_mock_handler(self.weights)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertIsInstance(quantized_model[0], W8A8QuantBaseLinear)

    @mock.patch.object(quantize_module, "get_cfg_and_weights")  # 装饰器指定被mock的函数
    def test_quantize_with_w8a16_layer(self, mock_func):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgorithm.W8A16)})
        mock_func.return_value = cfg, create_mock_handler(self.weights2)
        quantized_model = quantize.__wrapped__(model, "path", custom_cfg=cfg)
        self.assertIsInstance(quantized_model[0], WeightQuantLinear)

    @mock.patch("mindiesd.utils.file_utils.safe_open")
    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    def test_quantize_decorator_invalid_config(self, mock_check_safety, mock_safe_open):
        # Mock file with invalid config
        mock_file = mock.MagicMock()
        mock_file.read.return_value = json.dumps({"layer1": "W8A8"})
        mock_safe_open.return_value.__enter__.return_value = mock_file

        # Test invalid config case
        model = nn.Sequential(nn.Linear(10, 10))
        with self.assertRaises(ParametersInvalid):
            quantize(model, "path/to/quant_des.json")

    @mock.patch("mindiesd.utils.file_utils.safe_open")
    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    def test_quantize_decorator_file_error(self, mock_check_safety, mock_safe_open):
        # Mock file operation error
        mock_safe_open.side_effect = FileNotFoundError()

        # Test file error case
        model = nn.Sequential(nn.Linear(10, 10))
        with self.assertRaises(FileNotFoundError):
            quantize(model, "path/to/quant_des.json")

    @mock.patch.object(torch.npu, "empty_cache")
    def test_quantize_with_online_config(self, mock_empty_cache):
        model = nn.Sequential(nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 4))
        config = OnlineQuantConfig(quant_type=QuantAlgorithm.W8A8_MXFP8)
        FakeOnlineQuantLinear.init_records = []

        with mock.patch.dict(
            quantize_module._ONLINE_QUANT_LAYER_MAP,
            {QuantAlgorithm.W8A8_MXFP8: FakeOnlineQuantLinear},
        ):
            quantized_model = quantize.__wrapped__(model, online_config=config, dtype=torch.float16)

        self.assertIs(quantized_model, model)
        self.assertIsInstance(model[0], FakeOnlineQuantLinear)
        self.assertIsInstance(model[1], nn.ReLU)
        self.assertIsInstance(model[2], FakeOnlineQuantLinear)
        self.assertEqual(
            [record["dtype"] for record in FakeOnlineQuantLinear.init_records], [torch.float16, torch.float16]
        )
        mock_empty_cache.assert_called_once()

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_with_fallback_layers_pattern(self, mock_empty_cache):
        model = nn.ModuleDict(
            {
                "main": nn.Linear(8, 8),
                "skip": nn.Linear(8, 8),
                "fallback": nn.Linear(8, 8),
            }
        )
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W4A4_MXFP4_DYNAMIC,
            fallback_layers={"sk*": QuantAlgorithm.W16A16, "fallback": QuantAlgorithm.W8A8},
        )
        FakeOnlineQuantLinear.init_records = []

        with mock.patch.dict(
            quantize_module._ONLINE_QUANT_LAYER_MAP,
            {
                QuantAlgorithm.W4A4_MXFP4_DYNAMIC: FakeOnlineQuantLinear,
                QuantAlgorithm.W8A8: FakeOnlineQuantLinear,
            },
        ):
            quantized_model = _online_quantize_impl(model, config, dtype=torch.bfloat16)

        self.assertIs(quantized_model, model)
        self.assertIsInstance(model["main"], FakeOnlineQuantLinear)
        self.assertIsInstance(model["skip"], nn.Linear)
        self.assertIsInstance(model["fallback"], FakeOnlineQuantLinear)
        self.assertIsInstance(FakeOnlineQuantLinear.init_records[0]["quant_config"], QuantConfig)
        self.assertIsNone(FakeOnlineQuantLinear.init_records[1]["quant_config"])
        mock_empty_cache.assert_called_once()

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_with_mm_and_fa(self, mock_empty_cache):
        model = nn.ModuleDict({"attn": FakeAttention(), "linear": nn.Linear(8, 8)})
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W8A8_DYNAMIC,
            fa_layers=("Fake{Attention,Block}",),
            fa_quant_type=QuantAlgorithm.FP8_DYNAMIC,
        )
        FakeOnlineQuantLinear.init_records = []

        with mock.patch.dict(
            quantize_module._ONLINE_QUANT_LAYER_MAP,
            {QuantAlgorithm.W8A8_DYNAMIC: FakeOnlineQuantLinear},
        ):
            quantized_model = _online_quantize_impl(model, config, dtype=torch.bfloat16)

        self.assertIs(quantized_model, model)
        self.assertIsInstance(model["linear"], FakeOnlineQuantLinear)
        self.assertTrue(hasattr(model["attn"], "fa_quant"))
        self.assertTrue(torch.equal(model["attn"].fa_quant.q_rot, model["attn"].fa_quant.k_rot))
        mock_empty_cache.assert_called_once()

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_with_fouroversix_mm_and_fa(self, mock_empty_cache):
        model = nn.ModuleDict({"attn": FakeAttention(), "linear": nn.Linear(32, 32)})
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W4A4_MXFP4_FOUROVERSIX_DYNAMIC,
            fa_layers=("FakeAttention",),
            fa_quant_type=QuantAlgorithm.MXFP4_FOUROVERSIX_DYNAMIC,
        )
        FakeOnlineQuantLinear.init_records = []

        with mock.patch.dict(
            quantize_module._ONLINE_QUANT_LAYER_MAP,
            {QuantAlgorithm.W4A4_MXFP4_FOUROVERSIX_DYNAMIC: FakeOnlineQuantLinear},
        ):
            quantized_model = _online_quantize_impl(model, config, dtype=torch.bfloat16)

        self.assertIs(quantized_model, model)
        self.assertIsInstance(model["linear"], FakeOnlineQuantLinear)
        # fouroversix 属于 W4A4 系算法，在线路径需透传 quant_config
        self.assertIsInstance(FakeOnlineQuantLinear.init_records[0]["quant_config"], QuantConfig)
        self.assertIsInstance(model["attn"].fa_quant, MXFP4FourOverSixQuantFA)
        mock_empty_cache.assert_called_once()

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_fa_layers_no_match(self, mock_empty_cache):
        model = nn.ModuleDict({"attn": FakeAttention(), "linear": nn.Linear(8, 8)})
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W8A8_DYNAMIC,
            fa_layers=("OtherAttention",),
            fa_quant_type=QuantAlgorithm.FP8_DYNAMIC,
        )
        FakeOnlineQuantLinear.init_records = []

        with mock.patch.dict(
            quantize_module._ONLINE_QUANT_LAYER_MAP,
            {QuantAlgorithm.W8A8_DYNAMIC: FakeOnlineQuantLinear},
        ):
            quantized_model = _online_quantize_impl(model, config, dtype=torch.bfloat16)

        self.assertIs(quantized_model, model)
        self.assertIsInstance(model["linear"], FakeOnlineQuantLinear)
        self.assertFalse(hasattr(model["attn"], "fa_quant"))
        mock_empty_cache.assert_called_once()

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_fa_rejects_missing_head_dim(self, _mock_empty_cache):
        model = nn.ModuleDict({"attn": FakeAttentionWithoutHeadDim()})
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W8A8_DYNAMIC,
            fa_layers=("attn",),
            fa_quant_type=QuantAlgorithm.FP8_DYNAMIC,
        )

        with self.assertRaises(ParametersInvalid):
            _online_quantize_impl(model, config)

    def test_quantize_rejects_mixed_offline_and_online_config(self):
        model = nn.Sequential(nn.Linear(10, 10))
        config = OnlineQuantConfig(quant_type=QuantAlgorithm.W8A8_DYNAMIC)

        with self.assertRaises(ParametersInvalid):
            quantize(model, "path/to/quant_des.json", online_config=config)

    def test_quantize_rejects_missing_quant_source(self):
        model = nn.Sequential(nn.Linear(10, 10))

        with self.assertRaises(ConfigError):
            quantize(model)

    def test_quantize_rejects_invalid_dtype(self):
        model = nn.Sequential(nn.Linear(10, 10))
        config = OnlineQuantConfig(quant_type=QuantAlgorithm.W8A8_DYNAMIC)

        with self.assertRaises(ParametersInvalid):
            quantize(model, online_config=config, dtype=torch.float32)

    def test_quantize_rejects_invalid_online_config_type(self):
        model = nn.Sequential(nn.Linear(10, 10))

        with self.assertRaises(ParametersInvalid):
            quantize(model, online_config={})

    def test_quantize_rejects_invalid_quant_des_path(self):
        model = nn.Sequential(nn.Linear(10, 10))

        with self.assertRaises(ConfigError):
            quantize(model, "")

    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    @mock.patch("mindiesd.utils.file_utils.standardize_path", side_effect=lambda path: path)
    def test_quantize_rejects_invalid_timestep_config(self, _mock_standardize, _mock_check_safety):
        model = nn.Sequential(nn.Linear(10, 10))

        with self.assertRaises(ParametersInvalid):
            quantize(model, "path/to/quant_des.json", timestep_config="invalid")

    @mock.patch.object(torch.npu, "empty_cache")
    def test_online_quantize_rejects_unsupported_mutated_fallback(self, _mock_empty_cache):
        model = nn.Sequential(nn.Linear(10, 10))
        config = OnlineQuantConfig(
            quant_type=QuantAlgorithm.W8A8_DYNAMIC,
            fallback_layers={"0": QuantAlgorithm.W8A8},
        )
        config.fallback_layers["0"] = QuantAlgorithm.NO_QUANT

        with self.assertRaises(ParametersInvalid):
            _online_quantize_impl(model, config)


class TestWeightQuantize(unittest.TestCase):
    def setUp(self):
        in_features = 8
        out_features = 8
        self.weights = {
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32),
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight_offset": torch.ones(out_features, dtype=torch.float16),
        }

    def test_weight_quantize_with_w8a16(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A16)
        quant_layer, is_modified = weight_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertIsInstance(quant_layer, WeightQuantLinear)
        self.assertTrue(is_modified)

    def test_weight_quantize_with_w4a16(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W4A16)
        with (
            mock.patch.object(torch.Tensor, 'npu', lambda tensor: tensor, create=True),
            mock.patch(
                'torch_npu.npu_convert_weight_to_int4pack',
                return_value=torch.zeros(8, 1, dtype=torch.int32),
                create=True,
            ) as pack,
        ):
            quant_layer, is_modified = weight_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertEqual(pack.call_args.args[0].device.type, 'cpu')
        self.assertIsInstance(quant_layer, WeightQuantLinear)
        self.assertTrue(is_modified)

    def test_weight_quantize_with_unsupported_algo(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.NO_QUANT)
        quant_layer, is_modified = weight_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)

    def test_w8a16_quantize_with_linear(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A16)
        quant_layer, is_modified = w8a16_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertIsInstance(quant_layer, WeightQuantLinear)
        self.assertTrue(is_modified)

    def test_w8a16_quantize_with_unsupported_layer(self):
        layer = nn.ReLU()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A16)
        quant_layer, is_modified = w8a16_quantize("0", layer, cfg, create_mock_handler(self.weights))
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)

    def test_w8a16_quantize_with_custom_map(self):
        layer = nn.Linear(8, 8)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.W8A16)
        custom_map = {nn.Linear: WeightQuantLinear}
        quant_layer, is_modified = w8a16_quantize("0", layer, cfg, create_mock_handler(self.weights), map=custom_map)
        self.assertIsInstance(quant_layer, WeightQuantLinear)
        self.assertTrue(is_modified)


class TestAddFAQuant(unittest.TestCase):
    def setUp(self):
        self.weights = {
            "test_layer.q_rot": torch.randn(128, 128, dtype=torch.float16),
            "test_layer.k_rot": torch.randn(128, 128, dtype=torch.float16),
        }

    def test_add_fa_quant_with_valid_layer(self):
        # 创建一个具有必要属性的模拟层
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.FP8_DYNAMIC)
        add_fa_quant(layer, cfg, "test_layer", create_mock_handler(self.weights))
        self.assertTrue(hasattr(layer, 'fa_quant'))
        self.assertIsInstance(layer.fa_quant, FP8RotateQuantFA)
        self.assertEqual(layer.fa_quant.mode, FP8FAMode.HIGH_PRECISION)

    def test_add_fa_quant_without_rotation_weights(self):
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.FP8_DYNAMIC)
        add_fa_quant(layer, cfg, "test_layer", create_mock_handler({}))
        self.assertIsInstance(layer.fa_quant, FP8RotateQuantFA)
        self.assertIsNone(layer.fa_quant.q_rot)
        self.assertIsNone(layer.fa_quant.k_rot)

    def test_add_fa_quant_passes_c8v16_tiling512_mode(self):
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.FP8_DYNAMIC, fp8_fa_mode=FP8FAMode.C8V16_TILING512)
        add_fa_quant(
            layer,
            cfg,
            "test_layer",
            create_mock_handler(self.weights),
            quant_config=cfg,
        )
        self.assertEqual(layer.fa_quant.mode, FP8FAMode.C8V16_TILING512)

    def test_add_fa_quant_with_invalid_layer(self):
        # 创建一个没有必要属性的层
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgorithm.NO_QUANT)
        add_fa_quant(layer, cfg, "test_layer", self.weights)
        self.assertFalse(hasattr(layer, 'fa_quant'))

    def test_add_fa_quant_with_mxfp8_layer(self):
        # 创建一个具有必要属性的模拟层
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.MXFP8_DYNAMIC)
        add_fa_quant(layer, cfg, "test_layer", create_mock_handler(self.weights))
        self.assertTrue(hasattr(layer, 'fa_quant'))
        self.assertIsInstance(layer.fa_quant, MXFP8RotateQuantFA)

    def test_add_fa_quant_with_fouroversix_mxfp4_layer(self):
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.MXFP4_FOUROVERSIX_DYNAMIC)
        add_fa_quant(layer, cfg, "test_layer", create_mock_handler(self.weights))
        self.assertTrue(hasattr(layer, 'fa_quant'))
        self.assertIsInstance(layer.fa_quant, MXFP4FourOverSixQuantFA)

    @mock.patch('mindiesd.quantization.layer.ensure_hif4_fa_available')
    def test_add_fa_quant_with_hif4_layer(self, _mock_ensure_available):
        # Only verify dispatch selection: HiF4 runtime (cann_ops_nn / torch_npu symbols) is outside CPU UT scope.
        class MockLayer(nn.Module):
            pass

        layer = MockLayer()
        cfg = QuantConfig(quant_algo=QuantAlgorithm.HIFP4_DYNAMIC)
        add_fa_quant(layer, cfg, "test_layer", create_mock_handler(self.weights))
        self.assertTrue(hasattr(layer, 'fa_quant'))
        self.assertIsInstance(layer.fa_quant, HIF4QuantFA)


class TestGetCfgAndWeights(unittest.TestCase):
    def setUp(self):
        self.quant_des_path = "path/to/quant_des.json"
        self.quant_weight_path = "path/to/quant_model_weight_w8a8.safetensors"
        self.quant_des_dict = {"model_quant_type": "W8A8", "layer1": "W8A8", "layer2": "FLOAT"}
        self.quant_weights = {"weight": torch.ones(1)}

    @mock.patch("mindiesd.utils.file_utils.safe_open")
    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    @mock.patch("safetensors.safe_open")
    def test_get_cfg_and_weights_normal(self, mock_safe_open0, mock_check_safety, mock_safe_open1):
        # Mock file operations
        mock_file = mock.MagicMock()
        mock_file.read.return_value = json.dumps(self.quant_des_dict)
        mock_safe_open1.return_value.__enter__.return_value = mock_file
        mock_safe_open0.return_value.__enter__.return_value = create_mock_handler(self.quant_weights)

        # Test normal case
        cfg, weights = get_cfg_and_weights(self.quant_des_path)

        # Verify results
        self.assertEqual(cfg.quant_algo, QuantAlgorithm.W8A8)
        self.assertEqual(cfg.exclude_layers, tuple(["layer2"]))

        # Verify calls
        mock_safe_open1.assert_called_once()
        mock_check_safety.assert_called()
        mock_safe_open0.assert_called_once()

    @mock.patch("mindiesd.utils.file_utils.safe_open")
    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    @mock.patch("safetensors.safe_open")
    def test_get_cfg_and_weights_w4a4_hifp4(self, mock_st_open, mock_check_safety, mock_des_open):
        # Use the modelslim enum spelling W4A4_HIFP4 directly without alias mapping; the weight filename uses the same spelling.
        mock_file = mock.MagicMock()
        mock_file.read.return_value = json.dumps(
            {
                "model_quant_type": "W4A4_HIFP4",
                "layer1": "W4A4_HIFP4",
                "layer2": "FLOAT",
                # FA quant_type marker matches the descriptor enum and directly creates HIF4QuantFA.
                "layer3": "HIFP4_DYNAMIC",
            }
        )
        mock_des_open.return_value.__enter__.return_value = mock_file

        cfg, _ = get_cfg_and_weights("path/to/quant_model_description_w4a4_hifp4.json")

        self.assertEqual(cfg.quant_algo, QuantAlgorithm.W4A4_HIFP4)
        self.assertEqual(cfg.exclude_layers, tuple(["layer2"]))
        self.assertEqual(cfg.quantized_layers["layer1"].quant_algo, QuantAlgorithm.W4A4_HIFP4)
        self.assertNotIn("layer2", cfg.quantized_layers)
        self.assertEqual(cfg.quantized_layers["layer3"].quant_algo, QuantAlgorithm.HIFP4_DYNAMIC)
        self.assertNotIn("layer3", cfg.exclude_layers)

        # Weight filename uses the original descriptor string (quant_model_weight_w4a4_hifp4.safetensors).
        weight_path = mock_st_open.call_args[0][0]
        self.assertEqual(os.path.basename(weight_path), "quant_model_weight_w4a4_hifp4.safetensors")
        mock_check_safety.assert_called()

    @mock.patch("mindiesd.utils.file_utils.safe_open")
    @mock.patch("mindiesd.utils.file_utils.check_file_safety")
    @mock.patch("safetensors.safe_open")
    def test_get_cfg_and_weights_rejects_legacy_hif4_spelling(self, mock_st_open, mock_check_safety, mock_des_open):
        # Legacy spelling W4A4_HIF4 is neither aliased nor silently ignored: descriptor validation raises ParametersInvalid.
        mock_file = mock.MagicMock()
        mock_file.read.return_value = json.dumps({"model_quant_type": "W4A4_HIFP4", "layer1": "W4A4_HIF4"})
        mock_des_open.return_value.__enter__.return_value = mock_file

        with self.assertRaisesRegex(ParametersInvalid, "layer1.*QuantAlgorithm"):
            get_cfg_and_weights("path/to/quant_model_description_w4a4_hifp4.json")
        mock_st_open.assert_not_called()


if __name__ == '__main__':
    unittest.main()

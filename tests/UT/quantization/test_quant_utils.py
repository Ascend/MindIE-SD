#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
import contextlib
from contextvars import ContextVar
import sys
import types
from unittest import mock
import unittest
from unittest.mock import MagicMock, patch
import torch
from torch import nn
from mindiesd.utils import ParametersInvalid, ConfigError
from mindiesd.quantization.utils import (
    extract_constructor_args,
    replace_rank_suffix,
    get_quant_weight,
    TimestepManager,
    build_online_fa_rot_weights,
    create_online_hadamard_rot,
    get_mxfp4_quant_kwargs,
    match_fa_layer,
    match_layer_config,
    match_layer_pattern,
    match_layer_patterns,
)
from mindiesd.quantization import utils as quant_utils
from mindiesd.quantization.config import QuantConfig


class MockSafeTensorHandler:
    def __init__(self, data):
        self.data = data

    def get_tensor(self, key):
        return self.data.get(key, None)

    def keys(self):
        return self.data.keys()


def create_mock_handler(mock_data):
    return MockSafeTensorHandler(mock_data)


class TestGetInitParams(unittest.TestCase):
    def test_extract_constructor_args(self):
        # Create a sample class with an __init__ method
        class SampleClass:
            def __init__(self, a, b, c=1):
                self.a = a
                self.b = b
                self.c = c

        # Create an instance of the sample class
        obj = SampleClass(1, 2, 3)

        # Test that extract_constructor_args returns the correct parameters
        expected_params = {'a': 1, 'b': 2, 'c': 3}
        self.assertEqual(extract_constructor_args(obj), expected_params)

        # Test that extract_constructor_args with a class argument returns the correct parameters
        expected_params_with_class = {'a': 1, 'b': 2, 'c': 3}
        self.assertEqual(extract_constructor_args(obj, SampleClass), expected_params_with_class)


class TestReplaceRankSuffix(unittest.TestCase):
    def test_no_rank_suffix(self):
        # Test file without rank suffix
        file_path = "/path/to/config.json"
        file_name = "config.json"
        new_path, new_file_name, rank = replace_rank_suffix(file_path)

        # Should not change the path and return -1 for rank
        self.assertEqual(new_path, file_path)
        self.assertEqual(new_file_name, file_name)
        self.assertEqual(rank, -1)

    def test_with_underscore_not_rank(self):
        # Test file with underscore but not a rank suffix
        file_path = "/path/to/config_name.json"
        file_name = "config_name.json"
        new_path, new_file_name, rank = replace_rank_suffix(file_path)

        # Should not change the path and return -1 for rank
        self.assertEqual(new_path, file_path)
        self.assertEqual(new_file_name, file_name)
        self.assertEqual(rank, -1)

    @patch('torch.distributed.is_initialized')
    @patch('torch.distributed.get_rank')
    def test_with_rank_suffix_dist_initialized(self, mock_get_rank, mock_is_initialized):
        # Mock distributed environment
        mock_is_initialized.return_value = True
        mock_get_rank.return_value = 3

        # Test file with rank suffix
        file_path = "/path/to/config_0.json"
        expected_path = "/path/to/config_3.json"
        file_name = "config_3.json"

        new_path, new_file_name, rank = replace_rank_suffix(file_path)

        # Should change the rank suffix and return the current rank
        self.assertEqual(new_path, expected_path)
        self.assertEqual(new_file_name, file_name)
        self.assertEqual(rank, 3)

        # Verify mocks were called
        mock_is_initialized.assert_called_once()
        mock_get_rank.assert_called_once()

    @patch('torch.distributed.is_initialized')
    def test_with_rank_suffix_dist_not_initialized(self, mock_is_initialized):
        # Mock distributed environment not initialized
        mock_is_initialized.return_value = False

        # Test file with rank suffix
        file_path = "/path/to/config_0.json"

        # Should raise ConfigError
        with self.assertRaises(ConfigError):
            replace_rank_suffix(file_path)

        # Verify mock was called
        mock_is_initialized.assert_called_once()

    @patch('torch.distributed.is_initialized')
    @patch('torch.distributed.get_rank')
    def test_complex_path_with_rank_suffix(self, mock_get_rank, mock_is_initialized):
        # Mock distributed environment
        mock_is_initialized.return_value = True
        mock_get_rank.return_value = 2

        # Test complex file path with rank suffix
        file_path = "/complex/path/with_underscores/config_file_1.json"
        expected_path = "/complex/path/with_underscores/config_file_2.json"
        file_name = "config_file_2.json"

        new_path, new_file_name, rank = replace_rank_suffix(file_path)

        # Should change the rank suffix and return the current rank
        self.assertEqual(new_path, expected_path)
        self.assertEqual(new_file_name, file_name)
        self.assertEqual(rank, 2)


class TestGetQuantWeight(unittest.TestCase):
    """测试get_quant_weight函数所有分支"""

    def test_normal_case(self):
        """测试正常获取量化权重"""
        # 准备模拟数据
        mock_tensor = MagicMock()
        weights = {'valid_key': mock_tensor}

        # 执行测试
        result = get_quant_weight(create_mock_handler(weights), 'valid_key')

        # 验证调用和返回
        self.assertEqual(result, mock_tensor)

    def test_key_not_exist(self):
        """测试键不存在的情况"""
        invalid_weights = {'other_key': 'value'}

        with self.assertRaises(ParametersInvalid) as cm:
            get_quant_weight(create_mock_handler(invalid_weights), 'missing_key')

        # 验证错误信息
        self.assertIn("Critical parameter missing: missing_key.", str(cm.exception))


class TestTimestepManager(unittest.TestCase):
    def test_set_and_get(self):
        """测试正常设置和获取时间步索引"""
        TimestepManager.set_timestep_idx_max(3)
        TimestepManager.set_timestep_idx(3)
        self.assertEqual(TimestepManager.get_timestep_idx(), 3)

    def test_multiple_sets(self):
        """测试多次设置不同的值，确保最后的值正确"""
        TimestepManager.set_timestep_idx_max(20)
        TimestepManager.set_timestep_idx(10)
        TimestepManager.set_timestep_idx(20)
        self.assertEqual(TimestepManager.get_timestep_idx(), 20)
        self.assertEqual(TimestepManager.get_timestep_idx_max(), 20)

    def test_set_timestep_idx_exceeds_max(self):
        """测试多次设置不同的值，确保最后的值正确"""
        TimestepManager.set_timestep_idx_max(5)
        with self.assertRaises(ParametersInvalid):
            TimestepManager.set_timestep_idx(10)


class TestLayerPatternMatcher(unittest.TestCase):
    def test_match_exact_wildcard_and_brace_patterns(self):
        self.assertTrue(match_layer_pattern("blocks.0.attn.proj", "blocks.0.attn.proj"))
        self.assertTrue(match_layer_pattern("blocks.0.attn.proj", "blocks.*.attn.*"))
        self.assertTrue(match_layer_pattern("blocks.2.attn.proj", "blocks.{1,2}.attn.proj"))
        self.assertFalse(match_layer_pattern("blocks.3.attn.proj", "blocks.{1,2}.attn.proj"))

    def test_match_layer_config_prefers_exact_match(self):
        cfg = {"blocks.*.proj": "wildcard", "blocks.0.proj": "exact"}
        self.assertEqual(match_layer_config("blocks.0.proj", cfg), "exact")
        self.assertEqual(match_layer_config("blocks.1.proj", cfg), "wildcard")
        self.assertIsNone(match_layer_config("blocks.1.fc", cfg))

    def test_match_layer_patterns(self):
        self.assertTrue(match_layer_patterns("blocks.1.attn", ("blocks.{0,1}.attn",)))
        self.assertFalse(match_layer_patterns("blocks.2.attn", ("blocks.{0,1}.attn",)))

    def test_match_fa_layer_matches_name_and_class(self):
        class FakeAttention(nn.Module):
            pass

        layer = FakeAttention()
        self.assertTrue(match_fa_layer("blocks.0.self_attn", layer, ("blocks.*.self_attn",)))
        self.assertTrue(match_fa_layer("blocks.0.self_attn", layer, ("Fake{Attention,Block}",)))
        self.assertFalse(match_fa_layer("blocks.0.self_attn", layer, ("OtherAttention",)))


class TestOnlineFARotUtils(unittest.TestCase):
    def test_create_online_hadamard_rot_is_reproducible(self):
        rot1 = create_online_hadamard_rot(8, dtype=torch.float32, seed=1234)
        rot2 = create_online_hadamard_rot(8, dtype=torch.float32, seed=1234)
        self.assertTrue(torch.equal(rot1, rot2))
        self.assertEqual(rot1.shape, (8, 8))

    def test_build_online_fa_rot_weights_generates_matching_qk_rot(self):
        class FakeAttention(nn.Module):
            head_dim = 8

        weights = build_online_fa_rot_weights("blocks.0.attn", FakeAttention(), dtype=torch.float32)
        q_rot = weights.get_tensor("blocks.0.attn.q_rot")
        k_rot = weights.get_tensor("blocks.0.attn.k_rot")
        self.assertTrue(torch.equal(q_rot, k_rot))
        self.assertEqual(q_rot.dtype, torch.float32)
        self.assertEqual(q_rot.shape, (8, 8))


class TestMXFP4QuantKwargs(unittest.TestCase):
    def test_get_mxfp4_quant_kwargs_uses_offline_style_config(self):
        cfg = QuantConfig(mxfp4_scale_alg=2, mxfp4_dst_type_max=7.25)
        self.assertEqual(get_mxfp4_quant_kwargs(cfg), {"scale_alg": 2, "dst_type_max": 7.25})

    def test_get_mxfp4_quant_kwargs_empty_without_scale_alg(self):
        cfg = QuantConfig(mxfp4_dst_type_max=7.25)
        self.assertEqual(get_mxfp4_quant_kwargs(cfg), {})


class TestGetQuantFlashAttnOps(unittest.TestCase):
    @staticmethod
    def _namespace(name):
        return types.SimpleNamespace(quant_flash_attn_metadata=f'{name}-metadata', quant_flash_attn=f'{name}-main')

    @staticmethod
    def _ops():
        return types.SimpleNamespace(
            cann_ops_transformer=TestGetQuantFlashAttnOps._namespace('cann'),
            npu_ops_transformer=TestGetQuantFlashAttnOps._namespace('npu'),
        )

    def test_prefers_cann_ops_transformer(self):
        modules = {'cann_ops_transformer': types.ModuleType('cann_ops_transformer')}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(quant_utils.torch, 'ops', self._ops()):
            self.assertEqual(quant_utils.get_quant_flash_attn_ops(), ('cann-metadata', 'cann-main'))

    def test_falls_back_to_npu_ops_transformer(self):
        # Setting sys.modules entries to None makes import raise ImportError, simulating a missing new package.
        modules = {'cann_ops_transformer': None, 'npu_ops_transformer': types.ModuleType('npu_ops_transformer')}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(quant_utils.torch, 'ops', self._ops()):
            self.assertEqual(quant_utils.get_quant_flash_attn_ops(), ('npu-metadata', 'npu-main'))

    def test_raises_when_both_packages_missing(self):
        with mock.patch.dict(sys.modules, {'cann_ops_transformer': None, 'npu_ops_transformer': None}):
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.get_quant_flash_attn_ops()
        self.assertIsInstance(ctx.exception.__cause__, ImportError)
        self.assertIn('cann_ops_transformer', str(ctx.exception))

    def test_raises_when_operator_attributes_missing(self):
        modules = {
            'cann_ops_transformer': types.ModuleType('cann_ops_transformer'),
            'npu_ops_transformer': types.ModuleType('npu_ops_transformer'),
        }
        ops = types.SimpleNamespace(
            cann_ops_transformer=types.SimpleNamespace(),
            npu_ops_transformer=types.SimpleNamespace(),
        )
        with mock.patch.dict(sys.modules, modules), mock.patch.object(quant_utils.torch, 'ops', ops):
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.get_quant_flash_attn_ops()
        self.assertIsInstance(ctx.exception.__cause__, AttributeError)
        self.assertIn('quant_flash_attn_metadata', str(ctx.exception))


class TestGetDynamicHiF4Quant(unittest.TestCase):
    def test_raises_when_package_missing(self):
        with mock.patch.dict(sys.modules, {'cann_ops_nn': None, 'cann_ops_nn.ops': None}):
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.get_dynamic_hi_f4_quant()
        self.assertIsInstance(ctx.exception.__cause__, ImportError)
        self.assertIn('cann_ops_nn', str(ctx.exception))

    def test_raises_when_operator_attribute_missing(self):
        package = types.ModuleType('cann_ops_nn')
        package.__path__ = []
        modules = {'cann_ops_nn': package, 'cann_ops_nn.ops': types.ModuleType('cann_ops_nn.ops')}
        ops = types.SimpleNamespace(cann_ops_nn=types.SimpleNamespace())
        with mock.patch.dict(sys.modules, modules), mock.patch.object(quant_utils.torch, 'ops', ops):
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.get_dynamic_hi_f4_quant()
        self.assertIsInstance(ctx.exception.__cause__, AttributeError)
        self.assertIn('dynamic_hi_f4_quant', str(ctx.exception))


class TestEnsureHif4LinearAvailable(unittest.TestCase):
    @staticmethod
    def _patch_runtime_symbols(stack):
        for symbol in ('hifloat4_x2', 'hifloat4_scale', 'npu_quant_matmul'):
            stack.enter_context(mock.patch.object(quant_utils.torch_npu, symbol, symbol, create=True))

    def test_passes_when_runtime_ready(self):
        with contextlib.ExitStack() as stack:
            self._patch_runtime_symbols(stack)
            dynamic_quant = stack.enter_context(mock.patch.object(quant_utils, 'get_dynamic_hi_f4_quant'))
            quant_utils.ensure_hif4_linear_available('W4A4 HIF4')
        dynamic_quant.assert_called_once_with()

    def test_raises_when_symbol_missing(self):
        with contextlib.ExitStack() as stack:
            self._patch_runtime_symbols(stack)
            stack.enter_context(mock.patch.object(quant_utils.torch_npu, 'hifloat4_scale', None, create=True))
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_linear_available('W4A4 HIF4')
        self.assertIn('hifloat4_scale', str(ctx.exception))

    def test_raises_when_dynamic_package_missing(self):
        with contextlib.ExitStack() as stack:
            self._patch_runtime_symbols(stack)
            stack.enter_context(mock.patch.dict(sys.modules, {'cann_ops_nn': None, 'cann_ops_nn.ops': None}))
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_linear_available('W4A4 HIF4')
        self.assertIsInstance(ctx.exception.__cause__, ImportError)
        self.assertIn('cann_ops_nn', str(ctx.exception))


class TestEnsureHif4FaAvailable(unittest.TestCase):
    r"""HIF4 FA runtime checks: report errors at graph-rewrite time when the dtype tag or QFA ops are missing."""

    @staticmethod
    def _patch_runtime_ready(stack):
        stack.enter_context(mock.patch.object(quant_utils.torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True))
        dynamic_quant = stack.enter_context(mock.patch.object(quant_utils, 'get_dynamic_hi_f4_quant'))
        qfa_ops = stack.enter_context(
            mock.patch.object(quant_utils, 'get_quant_flash_attn_ops', return_value=('meta', 'main'))
        )
        return dynamic_quant, qfa_ops

    def test_passes_when_runtime_ready(self):
        with contextlib.ExitStack() as stack:
            dynamic_quant, qfa_ops = self._patch_runtime_ready(stack)
            quant_utils.ensure_hif4_fa_available('HIF4 FA')
        dynamic_quant.assert_called_once_with()
        qfa_ops.assert_called_once_with()

    def test_raises_when_hif4_dtype_missing(self):
        with contextlib.ExitStack() as stack:
            dynamic_quant, _ = self._patch_runtime_ready(stack)
            stack.enter_context(mock.patch.object(quant_utils.torch_npu, 'hifloat4_x2', None, create=True))
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_fa_available('HIF4 FA')
        self.assertIn('hifloat4_x2', str(ctx.exception))
        dynamic_quant.assert_not_called()

    def test_raises_when_qfa_package_import_fails(self):
        with contextlib.ExitStack() as stack:
            self._patch_runtime_ready(stack)
            stack.enter_context(
                mock.patch.object(quant_utils, 'get_quant_flash_attn_ops', side_effect=ImportError('no cann'))
            )
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_fa_available('HIF4 FA')
        self.assertIn('cann_ops_transformer', str(ctx.exception))

    def test_raises_when_qfa_attribute_missing(self):
        with contextlib.ExitStack() as stack:
            self._patch_runtime_ready(stack)
            stack.enter_context(
                mock.patch.object(
                    quant_utils, 'get_quant_flash_attn_ops', side_effect=AttributeError('no quant_flash_attn')
                )
            )
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_fa_available('HIF4 FA')
        self.assertIn('quant_mode=10', str(ctx.exception))

    def test_raises_when_dynamic_package_missing(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(quant_utils.torch_npu, 'hifloat4_x2', 'HIF4_X2_DTYPE', create=True))
            stack.enter_context(mock.patch.dict(sys.modules, {'cann_ops_nn': None, 'cann_ops_nn.ops': None}))
            with self.assertRaises(RuntimeError) as ctx:
                quant_utils.ensure_hif4_fa_available('HIF4 FA')
        self.assertIn('cann_ops_nn', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()

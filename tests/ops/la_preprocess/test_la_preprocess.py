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

# pylint: disable=duplicate-code

import os
import unittest

import pytest
import torch

from tests.ops.device_support import init_test_device, native_test
from tests.ops.la_preprocess.cases import DEFAULT_SEED, PATHS
from tests.ops.la_preprocess.workload import Case, check_accuracy, log_inputs, make_inputs, run_operator

if os.getenv("MINDIE_TEST_MODE") == "CPU":
    pytest.skip("Requires a real NPU", allow_module_level=True)

DEVICE = init_test_device()

from mindiesd.compilation import MindieSDBackend
from mindiesd.layers.flash_attn.ascend_laser_preprocess import la_preprocess
from mindiesd.utils.exception import ParametersInvalid


def small_cases():
    for dim in (128, 256):
        for dtype, qk_dtype in PATHS:
            # Padding-only cores read the zero buffer before any input copy.
            case = Case(1, 1, 1, 1, 2, dim, 256, dtype, qk_dtype, "normal")
            yield pytest.param(case, id=case.name)

            # At this head count a single token fits in the available UB.
            heads = (188160 - dim * 2) // (dim * (6 if dtype == "bf16" else 2))
            for lengths, align, n, distribution in (
                ((1, 1, 1), 1, 3, "normal"),
                ((9, 5, 4), 4, 3, "uniform"),
                ((513, 257, 255), 256, 3, "normal"),
                ((1, 2, 1), 2, heads, "uniform"),
            ):
                case = Case(2, *lengths, n, dim, align, dtype, qk_dtype, distribution)
                yield pytest.param(case, id=case.name)


@pytest.mark.parametrize("case", list(small_cases()))
@native_test("la_preprocess")
def test_preprocess_accuracy(case, record_property):
    inputs = make_inputs(case)
    resident = tuple(x.to(DEVICE) for x in inputs)
    log_inputs(case, resident)
    actual = run_operator(case, resident)
    results = {}
    record_property("metrics", results)
    check_accuracy(case, inputs, actual, small=True, device=DEVICE, results=results)


@native_test("la_preprocess")
class TestLaPreprocessMindieSd(unittest.TestCase):
    def setUp(self):
        self.device = DEVICE
        torch.npu.manual_seed(DEFAULT_SEED)

        self.batch = 1
        self.head_num = 2
        self.qseqlen = 4096
        self.kvseqlen = 128
        self.head_dim = 128
        self.dtype = torch.bfloat16
        self.align_len = 256

        self.query_shape = (self.batch, self.qseqlen, self.head_num, self.head_dim)
        self.key_value_shape = (self.batch, self.kvseqlen, self.head_num, self.head_dim)
        self.query = torch.randn(self.query_shape, device=self.device, dtype=self.dtype)
        self.key = torch.randn(self.key_value_shape, device=self.device, dtype=self.dtype)
        self.value = torch.randn(self.key_value_shape, device=self.device, dtype=self.dtype)

    def _get_padded_length(self, seq_len, align_len):
        """计算对齐后的序列长度"""
        return (seq_len + align_len - 1) // align_len * align_len

    def test_la_preprocess_output_shape(self):
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        padded_qseqlen = self._get_padded_length(self.qseqlen, self.align_len)
        padded_kvseqlen = self._get_padded_length(self.kvseqlen, self.align_len)

        expected_query_shape = (self.batch, self.head_num, padded_qseqlen, self.head_dim)
        expected_kv_shape = (self.batch, self.head_num, padded_kvseqlen, self.head_dim)

        self.assertEqual(out_query.shape, expected_query_shape)
        self.assertEqual(out_key.shape, expected_kv_shape)
        self.assertEqual(out_value.shape, expected_kv_shape)

    def test_head_dim_against_reference(self):
        align_len = 256
        generator = torch.Generator().manual_seed(42)
        for head_dim in (128, 256):
            for dtype, qk_dtype in ((torch.bfloat16, None), (torch.float16, None), (torch.bfloat16, torch.bfloat16)):
                with self.subTest(head_dim=head_dim, dtype=dtype, qk_dtype=qk_dtype):
                    lengths = (513, 257, 255 if qk_dtype == torch.bfloat16 else 256)
                    inputs = [torch.randn(2, length, 3, head_dim, generator=generator).to(dtype) for length in lengths]
                    if qk_dtype == torch.bfloat16:
                        for tensor in inputs[:2]:
                            tensor[0, 0, 0, :2] = torch.tensor([131072.0, -131072.0])
                            # Negative zero, a subnormal and a NaN with a nonzero payload.
                            tensor.view(torch.int16)[0, 0, 0, 2:5] = torch.tensor([-32768, 1, 0x7FC1])
                    query, key, value = (tensor.to(self.device) for tensor in inputs)
                    outputs = torch.ops.mindiesd.la_preprocess(
                        query, key, value, align_len, q_dtype=qk_dtype, k_dtype=qk_dtype
                    )
                    expected_dtypes = (qk_dtype or torch.float16, qk_dtype or torch.float16, torch.float16)
                    for source, actual, out_dtype in zip(inputs, outputs, expected_dtypes):
                        length = source.size(1)
                        padded_length = self._get_padded_length(length, align_len)
                        expected = torch.zeros(2, 3, padded_length, head_dim, dtype=out_dtype)
                        expected[:, :, :length] = source.transpose(1, 2)
                        self.assertEqual(actual.dtype, expected.dtype)
                        self.assertTrue(torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16)))

    def test_invalid_dtypes_raise(self):
        bf16, fp16 = torch.bfloat16, torch.float16
        x = self.key
        y = x.half()
        for args in (
            (x, x, x, 256, bf16),
            (x, x, x, 256, None, bf16),
            (x, x, x, 256, bf16, bf16, bf16),
            (x, x, x, 256, torch.float32, torch.float32),
            (y, y, y, 256, bf16, bf16),
            (x, y, x, 256, fp16, fp16, fp16),
        ):
            with self.assertRaises(RuntimeError):
                torch.ops.mindiesd.la_preprocess(*args)

    def test_unsupported_head_dim_raises(self):
        tensor = torch.zeros(1, 1, 2, 192, dtype=self.dtype, device=self.device)
        with self.assertRaises(RuntimeError):
            torch.ops.mindiesd.la_preprocess(tensor, tensor, tensor, self.align_len)

    def test_meta_rejects_unsupported_head_dim(self):
        tensor = torch.empty(1, 1, 2, 192, dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(ValueError, "head_dim must be 128 or 256"):
            torch.ops.mindiesd.la_preprocess(tensor, tensor, tensor, 256)

    def test_token_exceeding_ub_raises(self):
        tensor = torch.zeros(1, 1, 1024, 256, dtype=torch.bfloat16, device=self.device)
        for qk_dtype in (None, torch.bfloat16):
            with self.assertRaises(RuntimeError):
                torch.ops.mindiesd.la_preprocess(tensor, tensor, tensor, 1, qk_dtype, qk_dtype)

    def test_single_token_ub_boundary(self):
        # With 188160 usable bytes, D=256 needs 512 bytes for padding and 1536 (BF16) or 512 (FP16) per head.
        for dtype, qk_dtype, max_heads in (
            (torch.bfloat16, None, 122),
            (torch.bfloat16, torch.bfloat16, 122),
            (torch.float16, None, 366),
        ):
            with self.subTest(dtype=dtype, qk_dtype=qk_dtype):
                x = torch.ones(1, 1, max_heads, 256, dtype=dtype, device=self.device)
                outputs = torch.ops.mindiesd.la_preprocess(x, x, x, 1, q_dtype=qk_dtype, k_dtype=qk_dtype)
                for output in outputs:
                    self.assertEqual(output.shape, (1, max_heads, 1, 256))
                    self.assertTrue(torch.equal(output.cpu(), torch.ones_like(output, device="cpu")))

                large = torch.ones(1, 1, max_heads + 1, 256, dtype=dtype, device=self.device)
                with self.assertRaises(RuntimeError):
                    torch.ops.mindiesd.la_preprocess(large, large, large, 1, q_dtype=qk_dtype, k_dtype=qk_dtype)

    def test_la_preprocess_consistency(self):
        out_query1, out_key1, out_value1 = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        out_query2, out_key2, out_value2 = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        self.assertTrue(torch.allclose(out_query1, out_query2))
        self.assertTrue(torch.allclose(out_key1, out_key2))
        self.assertTrue(torch.allclose(out_value1, out_value2))

    def test_la_preprocess_with_different_align_len(self):
        align_len_512 = 512
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, align_len_512
        )

        padded_qseqlen = self._get_padded_length(self.qseqlen, align_len_512)
        expected_shape = (self.batch, self.head_num, padded_qseqlen, self.head_dim)
        self.assertEqual(out_query.shape, expected_shape)

    def test_la_preprocess_with_float16(self):
        query_fp16 = self.query.to(torch.float16)
        key_fp16 = self.key.to(torch.float16)
        value_fp16 = self.value.to(torch.float16)

        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            query_fp16, key_fp16, value_fp16, self.align_len
        )

        self.assertEqual(out_query.dtype, torch.float16)
        self.assertEqual(out_key.dtype, torch.float16)
        self.assertEqual(out_value.dtype, torch.float16)

    def test_la_preprocess_integration_with_la_operator(self):
        processed_query, processed_key, processed_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        scale_value = self.head_dim**-0.5
        _, attention_out = torch.ops.mindiesd.la(
            processed_query,
            processed_key,
            processed_value,
            None,
            None,
            None,
            scale_value,
            self.head_num,
            "BNSD",
            1.0,
            2147483647,
            1,
            True,
        )

        expected_shape = (self.batch, self.head_num, self.qseqlen, self.head_dim)
        self.assertEqual(attention_out.shape, expected_shape)

    def test_mixed_output_with_la(self):
        q, k, v = torch.ops.mindiesd.la_preprocess(
            torch.zeros_like(self.query),
            torch.zeros_like(self.key),
            torch.ones_like(self.value),
            q_dtype=torch.bfloat16,
            k_dtype=torch.bfloat16,
        )
        _, output = torch.ops.mindiesd.la(q, k, v, head_num=self.head_num, pre_tokens=k.size(2) - self.kvseqlen)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(output, torch.ones_like(output)))

    def test_dtype_conversion(self):
        """测试数据类型转换 - 算子会将bfloat16转换为float16"""
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        # 算子会将bfloat16转换为float16
        self.assertEqual(out_query.dtype, torch.float16)
        self.assertEqual(out_key.dtype, torch.float16)
        self.assertEqual(out_value.dtype, torch.float16)

    def test_bsnd_to_bnsd_conversion(self):
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        # 验证格式转换: BSND -> BNSD
        self.assertEqual(out_query.shape[0], self.batch)  # Batch
        self.assertEqual(out_query.shape[1], self.head_num)  # Head num
        self.assertEqual(out_query.shape[3], self.head_dim)  # Head dim

    def test_memory_layout(self):
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        self.assertTrue(out_query.is_contiguous())
        self.assertTrue(out_key.is_contiguous())
        self.assertTrue(out_value.is_contiguous())

    def test_device_placement(self):
        out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(
            self.query, self.key, self.value, self.align_len
        )

        self.assertEqual(out_query.device.type, "npu")
        self.assertEqual(out_key.device.type, "npu")
        self.assertEqual(out_value.device.type, "npu")

    def test_with_different_batch_sizes(self):
        batch_sizes = [1, 2, 4]
        for batch in batch_sizes:
            with self.subTest(batch_size=batch):
                query = torch.randn(
                    (batch, self.qseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                key = torch.randn(
                    (batch, self.kvseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                value = torch.randn(
                    (batch, self.kvseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )

                out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(query, key, value, self.align_len)

                padded_qseqlen = self._get_padded_length(self.qseqlen, self.align_len)
                padded_kvseqlen = self._get_padded_length(self.kvseqlen, self.align_len)

                expected_query_shape = (batch, self.head_num, padded_qseqlen, self.head_dim)
                expected_kv_shape = (batch, self.head_num, padded_kvseqlen, self.head_dim)

                self.assertEqual(out_query.shape, expected_query_shape)
                self.assertEqual(out_key.shape, expected_kv_shape)
                self.assertEqual(out_value.shape, expected_kv_shape)

    def test_with_different_head_nums(self):
        head_nums = [4, 8, 16]
        for head_num in head_nums:
            with self.subTest(head_num=head_num):
                query = torch.randn(
                    (self.batch, self.qseqlen, head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                key = torch.randn(
                    (self.batch, self.kvseqlen, head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                value = torch.randn(
                    (self.batch, self.kvseqlen, head_num, self.head_dim), device=self.device, dtype=self.dtype
                )

                out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(query, key, value, self.align_len)

                padded_qseqlen = self._get_padded_length(self.qseqlen, self.align_len)
                padded_kvseqlen = self._get_padded_length(self.kvseqlen, self.align_len)

                expected_query_shape = (self.batch, head_num, padded_qseqlen, self.head_dim)
                expected_kv_shape = (self.batch, head_num, padded_kvseqlen, self.head_dim)

                self.assertEqual(out_query.shape, expected_query_shape)
                self.assertEqual(out_key.shape, expected_kv_shape)
                self.assertEqual(out_value.shape, expected_kv_shape)

    def test_with_different_seq_lens(self):
        seq_lens = [(512, 256), (1024, 512), (2048, 1024)]
        for qseqlen, kvseqlen in seq_lens:
            with self.subTest(qseqlen=qseqlen, kvseqlen=kvseqlen):
                query = torch.randn(
                    (self.batch, qseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                key = torch.randn(
                    (self.batch, kvseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )
                value = torch.randn(
                    (self.batch, kvseqlen, self.head_num, self.head_dim), device=self.device, dtype=self.dtype
                )

                out_query, out_key, out_value = torch.ops.mindiesd.la_preprocess(query, key, value, self.align_len)

                padded_qseqlen = self._get_padded_length(qseqlen, self.align_len)
                padded_kvseqlen = self._get_padded_length(kvseqlen, self.align_len)

                expected_query_shape = (self.batch, self.head_num, padded_qseqlen, self.head_dim)
                expected_kv_shape = (self.batch, self.head_num, padded_kvseqlen, self.head_dim)

                self.assertEqual(out_query.shape, expected_query_shape)
                self.assertEqual(out_key.shape, expected_kv_shape)
                self.assertEqual(out_value.shape, expected_kv_shape)

    def test_cpp_op_mismatched_key_head_num_raises(self):
        """C++ op 入口：key 的 head_num 与 query 不一致时应抛出 RuntimeError。"""
        key_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num + 2, self.head_dim), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(RuntimeError) as ctx:
            torch.ops.mindiesd.la_preprocess(self.query, key_bad, self.value, self.align_len)
        self.assertIn("head_num", str(ctx.exception))

    def test_cpp_op_mismatched_value_head_dim_raises(self):
        """C++ op 入口：value 的 head_dim 与 query 不一致时应抛出 RuntimeError。"""
        value_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num, self.head_dim + 64), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(RuntimeError) as ctx:
            torch.ops.mindiesd.la_preprocess(self.query, self.key, value_bad, self.align_len)
        self.assertIn("head_dim", str(ctx.exception))

    def test_python_entry_key_head_num_mismatch(self):
        """Python 入口：key 的 head_num 不一致时应抛出 ParametersInvalid。"""
        key_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num + 2, self.head_dim), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(ParametersInvalid) as ctx:
            la_preprocess(self.query, key_bad, self.value, self.align_len)
        self.assertIn("key head dimensions mismatch", str(ctx.exception).lower())

    def test_python_entry_key_head_dim_mismatch(self):
        """Python 入口：key 的 head_dim 不一致时应抛出 ParametersInvalid。"""
        key_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num, self.head_dim + 64), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(ParametersInvalid) as ctx:
            la_preprocess(self.query, key_bad, self.value, self.align_len)
        self.assertIn("key head dimensions mismatch", str(ctx.exception).lower())

    def test_python_entry_value_head_num_mismatch(self):
        """Python 入口：value 的 head_num 不一致时应抛出 ParametersInvalid。"""
        value_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num + 2, self.head_dim), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(ParametersInvalid) as ctx:
            la_preprocess(self.query, self.key, value_bad, self.align_len)
        self.assertIn("value head dimensions mismatch", str(ctx.exception).lower())

    def test_python_entry_value_head_dim_mismatch(self):
        """Python 入口：value 的 head_dim 不一致时应抛出 ParametersInvalid。"""
        value_bad = torch.randn(
            (self.batch, self.kvseqlen, self.head_num, self.head_dim + 64), device=self.device, dtype=self.dtype
        )
        with self.assertRaises(ParametersInvalid) as ctx:
            la_preprocess(self.query, self.key, value_bad, self.align_len)
        self.assertIn("value head dimensions mismatch", str(ctx.exception).lower())

    def test_laser_attention_preprocess_fake_shape(self):
        class LaserAttentionPreprocessModel(torch.nn.Module):
            def forward(self, query, key, value, align_len):
                return torch.ops.mindiesd.la_preprocess(query, key, value, align_len)

        batch_size = 2
        seq_len = 64
        head_num = 8
        head_dim = 128
        align_len = 32

        query = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float16, device=self.device)
        key = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float16, device=self.device)
        value = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float16, device=self.device)

        model = LaserAttentionPreprocessModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())

        output_original = model(query, key, value, align_len)
        output_compiled = compiled_model(query, key, value, align_len)

        self.assertEqual(len(output_original), len(output_compiled))
        for orig, comp in zip(output_original, output_compiled):
            self.assertEqual(orig.shape, comp.shape)

    def test_laser_attention_preprocess_extended_outputs(self):
        class LaserAttentionPreprocessModel(torch.nn.Module):
            def forward(self, query, key, value, qk_dtype):
                return torch.ops.mindiesd.la_preprocess(query, key, value, 256, q_dtype=qk_dtype, k_dtype=qk_dtype)

        model = LaserAttentionPreprocessModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        for head_dim in (128, 256):
            for dtype, qk_dtype in ((torch.bfloat16, None), (torch.float16, None), (torch.bfloat16, torch.bfloat16)):
                with self.subTest(head_dim=head_dim, dtype=dtype, qk_dtype=qk_dtype):
                    inputs = [torch.randn(2, s, 3, head_dim, dtype=dtype, device=self.device) for s in (513, 257, 256)]
                    original = model(*inputs, qk_dtype)
                    compiled = compiled_model(*inputs, qk_dtype)
                    meta_inputs = [torch.empty_like(t, device="meta") for t in inputs]
                    fake = model(*meta_inputs, qk_dtype)
                    self.assertEqual(len(compiled), len(original))
                    self.assertEqual(len(fake), len(original))
                    for orig, comp, meta in zip(original, compiled, fake):
                        self.assertEqual((meta.shape, meta.dtype), (orig.shape, orig.dtype))
                        self.assertEqual((comp.shape, comp.dtype), (orig.shape, orig.dtype))

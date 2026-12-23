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

"""Public HiF4 attention contract tests using mocked CANN/QFA operators."""

import contextlib
import math
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch_npu

from mindiesd import hif4_attention


def _mock_hi_f4_quant(x, axis=-1):
    shape = x.shape
    quantized = torch.zeros(*shape[:-1], shape[-1] // 2, dtype=torch.uint8)
    if axis == -1:
        scale_shape = (*shape[:-1], (shape[-1] + 63) // 64, 1)
    else:
        scale_shape = (*shape[:-2], (shape[-2] + 63) // 64, shape[-1], 1)
    scale = torch.arange(math.prod(scale_shape), dtype=torch.float32).reshape(scale_shape)
    return quantized, scale


def _mock_qfa(*args, **kwargs):
    q, v = args[0], args[2]
    return (torch.zeros(q.shape[0], q.shape[1], q.shape[2], v.shape[-1] * 2, dtype=torch.bfloat16), None)


class TestHif4Attention(unittest.TestCase):
    def setUp(self):
        self.q = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
        self.k = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
        self.v = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)

    def _enter_mocks(self, stack):
        stack.enter_context(patch.object(torch_npu, "hifloat4_x2", "HIF4_X2_DTYPE", create=True))
        mock_quant = MagicMock(side_effect=_mock_hi_f4_quant)
        stack.enter_context(patch("mindiesd.quantization.utils.get_dynamic_hi_f4_quant", return_value=mock_quant))
        mock_metadata = MagicMock(return_value=torch.zeros(2, 4096, dtype=torch.int32))
        mock_qfa = MagicMock(side_effect=_mock_qfa)
        stack.enter_context(
            patch("mindiesd.quantization.utils.get_quant_flash_attn_ops", return_value=(mock_metadata, mock_qfa))
        )
        return mock_quant, mock_metadata, mock_qfa

    def test_bnsd_contract_and_output_cast(self):
        with contextlib.ExitStack() as stack:
            mock_quant, mock_metadata, mock_qfa = self._enter_mocks(stack)
            output = hif4_attention(self.q, self.k, self.v, softmax_scale=0.5)
        self.assertEqual(tuple(output.shape), (1, 2, 64, 128))
        self.assertEqual(output.dtype, torch.bfloat16)
        args, kwargs = mock_qfa.call_args
        q_u8, k_u8, v_u8, ds_q, ds_k, ds_v, quant_mode = args
        self.assertEqual(tuple(q_u8.shape), (1, 2, 64, 64))
        self.assertEqual(tuple(k_u8.shape), (1, 2, 64, 64))
        self.assertEqual(tuple(v_u8.shape), (1, 2, 64, 64))
        # Aligned V does not need padding, so the quantization op receives the original tensor.
        self.assertIs(mock_quant.call_args_list[2].args[0], self.v)
        self.assertEqual(tuple(ds_q.shape), (1, 2, 64, 2))
        self.assertEqual(tuple(ds_k.shape), (1, 2, 64, 2))
        self.assertEqual(tuple(ds_v.shape), (1, 2, 128, 1))
        self.assertEqual(quant_mode, 10)
        self.assertIs(kwargs["metadata"], mock_metadata.return_value)
        self.assertEqual(kwargs["mask_mode"], 0)
        self.assertEqual(kwargs["max_seqlen_q"], 64)
        self.assertEqual(kwargs["max_seqlen_kv"], 64)
        self.assertEqual(kwargs["layout_q"], "BNSD")
        self.assertEqual(kwargs["layout_q_descale"], "BNSD")
        self.assertEqual(kwargs["layout_kv"], "BNSD")
        self.assertEqual(kwargs["layout_out"], "BNSD")
        self.assertAlmostEqual(kwargs["softmax_scale"], 0.5)

    def test_rejects_bsnd_layout(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            hif4_attention(self.q, self.k, self.v, layout="BSND")

    def test_input_validation_precedes_runtime_gate(self):
        with patch("mindiesd.quantization.utils.ensure_hif4_fa_available") as mock_gate:
            for head_dim in (64, 96, 192, 256):
                with self.subTest(head_dim=head_dim):
                    q = torch.randn(1, 2, 64, head_dim, dtype=torch.bfloat16)
                    k = torch.randn(1, 2, 64, head_dim, dtype=torch.bfloat16)
                    v = torch.randn(1, 2, 64, head_dim, dtype=torch.bfloat16)
                    with self.assertRaisesRegex(ValueError, "head_dim"):
                        hif4_attention(q, k, v)
        mock_gate.assert_not_called()

    def test_unaligned_v_sequence_is_padded_and_cropped(self):
        q = torch.randn(1, 2, 64, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 2, 200, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 2, 200, 128, dtype=torch.bfloat16)
        with contextlib.ExitStack() as stack:
            mock_quant, _, mock_qfa = self._enter_mocks(stack)
            output = hif4_attention(q, k, v)
        self.assertEqual(tuple(mock_quant.call_args_list[2].args[0].shape), (1, 2, 256, 128))
        self.assertEqual(tuple(mock_qfa.call_args.args[2].shape), (1, 2, 200, 64))
        self.assertEqual(tuple(output.shape), (1, 2, 64, 128))

    def test_rejects_missing_hif4_runtime(self):
        with patch.object(torch_npu, "hifloat4_x2", None, create=True):
            with self.assertRaises(RuntimeError):
                hif4_attention(self.q, self.k, self.v)


if __name__ == "__main__":
    unittest.main()

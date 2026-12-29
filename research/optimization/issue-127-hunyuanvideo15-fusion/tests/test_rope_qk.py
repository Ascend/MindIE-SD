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
# pylint: disable=no-name-in-module
import os
import unittest
import torch

from mindiesd.layers.rope import (can_use_qk_paired_operator,
                                  rotary_position_embedding,
                                  rotary_position_embedding_qk)
from mindiesd.utils import ParametersInvalid
from utils.utils.precision_compare import data_compare


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestRopeQk(unittest.TestCase):
    device = "npu"

    @staticmethod
    def _make_cos_sin(seqlen=64, head_dim=128, batch=1, dtype=torch.float16):
        """Build a rotated_half cos/sin table in the [B, S, 1, D] layout used by the BSND operators."""
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1).view(1, seqlen, 1, head_dim).expand(batch, -1, -1, -1)
        cos = emb.cos().contiguous().to(dtype).to(TestRopeQk.device)
        sin = emb.sin().contiguous().to(dtype).to(TestRopeQk.device)
        return cos, sin

    @staticmethod
    def _make_inputs(batch=1, seqlen=64, heads=8, head_dim=128, dtype=torch.float16):
        q = torch.randn([batch, seqlen, heads, head_dim], dtype=torch.float32).to(dtype).to(TestRopeQk.device)
        k = torch.randn([batch, seqlen, heads, head_dim], dtype=torch.float32).to(dtype).to(TestRopeQk.device)
        cos, sin = TestRopeQk._make_cos_sin(seqlen, head_dim, batch, dtype)
        return q, k, cos, sin

    def _compare(self, actual, expected, msg):
        result, _, max_err = data_compare(actual.cpu(), expected.cpu())
        self.assertEqual(result, "success", msg=f"{msg} Max error is: {max_err}")

    @staticmethod
    def _unfused_reference(x, cos, sin):
        """Float32 rotated_half reference: x * cos + rotate_half(x) * sin."""
        x32 = x.to(torch.float32)
        x_real, x_imag = x32.reshape(*x32.shape[:-1], 2, -1).unbind(-2)
        x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        return x32 * cos.to(torch.float32) + x_rotated * sin.to(torch.float32)

    def test_qk_matches_single_calls(self):
        for dtype in (torch.float16, torch.float32):
            for head_dim in (64, 128):
                with self.subTest(dtype=dtype, head_dim=head_dim):
                    q, k, cos, sin = self._make_inputs(head_dim=head_dim, dtype=dtype)

                    q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, True)
                    k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, True)
                    q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

                    self.assertEqual(q_out.dtype, q.dtype)
                    self.assertEqual(k_out.dtype, k.dtype)
                    self._compare(q_out, q_ref, f"q mismatch for {dtype}, head_dim={head_dim}.")
                    self._compare(k_out, k_ref, f"k mismatch for {dtype}, head_dim={head_dim}.")

    def test_qk_matches_float32_reference_in_bfloat16(self):
        # npu_apply_rotary_pos_emb and npu_rotary_mul do not round bfloat16 identically: they
        # disagree on about 0.2% of the elements, which is enough to trip the default 99.9%
        # pass rate of data_compare even though both stay within one ULP of the exact result.
        # The bfloat16 output is therefore checked against a float32 reference. bfloat16 has a
        # relative resolution of 2 ** -8, so the threshold is set to two ULP.
        for head_dim in (64, 128):
            with self.subTest(head_dim=head_dim):
                q, k, cos, sin = self._make_inputs(head_dim=head_dim, dtype=torch.bfloat16)
                q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

                self.assertEqual(q_out.dtype, torch.bfloat16)
                self.assertEqual(k_out.dtype, torch.bfloat16)
                for name, out in (("q", q_out), ("k", k_out)):
                    ref = self._unfused_reference(q if name == "q" else k, cos, sin)
                    result, _, max_err = data_compare(out.cpu(), ref.cpu(), diff_thd=2 ** -7)
                    self.assertEqual(result, "success",
                                     msg=f"bfloat16 {name} mismatch for head_dim={head_dim}. "
                                         f"Max error is: {max_err}")

    def test_inputs_are_not_modified_by_default(self):
        q, k, cos, sin = self._make_inputs()
        q_clone, k_clone = q.clone(), k.clone()

        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

        self.assertTrue(torch.equal(q, q_clone), msg="q was modified although inplace is False.")
        self.assertTrue(torch.equal(k, k_clone), msg="k was modified although inplace is False.")
        self.assertIsNot(q_out, q)
        self.assertIsNot(k_out, k)

    def test_inplace_rotates_inputs_and_returns_same_result(self):
        q, k, cos, sin = self._make_inputs()
        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, True)

        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True, inplace=True)

        self.assertIs(q_out, q)
        self.assertIs(k_out, k)
        self._compare(q_out, q_ref, "in-place q mismatch.")
        self._compare(k_out, k_ref, "in-place k mismatch.")

    def test_fused_result_matches_unfused_result(self):
        q, k, cos, sin = self._make_inputs()
        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, False)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, False)

        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)
        self._compare(q_out, q_ref, "fused q mismatch.")
        self._compare(k_out, k_ref, "fused k mismatch.")

    def test_falls_back_for_interleaved_mode(self):
        q, k, cos, sin = self._make_inputs()
        self.assertFalse(can_use_qk_paired_operator(q, k, cos, sin, "rotated_interleaved", False))

        q_ref = rotary_position_embedding(q, cos, sin, "rotated_interleaved", False, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_interleaved", False, True)
        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_interleaved", False, True)

        self._compare(q_out, q_ref, "interleaved q mismatch.")
        self._compare(k_out, k_ref, "interleaved k mismatch.")

    def test_falls_back_for_head_first_layout(self):
        q, k, cos, sin = self._make_inputs()
        self.assertFalse(can_use_qk_paired_operator(q, k, cos, sin, "rotated_half", True))

        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", True, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", True, True)
        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", True, True)

        self._compare(q_out, q_ref, "head_first q mismatch.")
        self._compare(k_out, k_ref, "head_first k mismatch.")

    def test_falls_back_for_unsupported_head_dim(self):
        q, k, cos, sin = self._make_inputs(head_dim=88)
        self.assertFalse(can_use_qk_paired_operator(q, k, cos, sin, "rotated_half", False))

        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, True)
        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

        self._compare(q_out, q_ref, "head_dim=88 q mismatch.")
        self._compare(k_out, k_ref, "head_dim=88 k mismatch.")

    def test_broadcast_cos_sin_from_shared_batch(self):
        q, k = self._make_inputs(batch=2)[:2]
        cos, sin = self._make_cos_sin(batch=1)
        self.assertTrue(can_use_qk_paired_operator(q, k, cos, sin, "rotated_half", False))

        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, True)
        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

        self._compare(q_out, q_ref, "broadcast q mismatch.")
        self._compare(k_out, k_ref, "broadcast k mismatch.")

    def test_2d_cos_sin(self):
        q, k, cos, sin = self._make_inputs()
        cos, sin = cos[0, :, 0, :], sin[0, :, 0, :]
        self.assertFalse(can_use_qk_paired_operator(q, k, cos, sin, "rotated_half", False))

        q_ref = rotary_position_embedding(q, cos, sin, "rotated_half", False, True)
        k_ref = rotary_position_embedding(k, cos, sin, "rotated_half", False, True)
        q_out, k_out = rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True)

        self._compare(q_out, q_ref, "2d cos/sin q mismatch.")
        self._compare(k_out, k_ref, "2d cos/sin k mismatch.")

    def test_q_type(self):
        q, k, cos, sin = self._make_inputs()
        with self.assertRaises(ParametersInvalid):
            rotary_position_embedding_qk([1, 64, 8, 128], k, cos, sin, "rotated_half", False, True)

    def test_k_type(self):
        q, k, cos, sin = self._make_inputs()
        with self.assertRaises(ParametersInvalid):
            rotary_position_embedding_qk(q, [1, 64, 8, 128], cos, sin, "rotated_half", False, True)

    def test_qk_shape_mismatch(self):
        q, k, cos, sin = self._make_inputs()
        with self.assertRaises(ParametersInvalid):
            rotary_position_embedding_qk(q, k[:, :, :, :64], cos, sin, "rotated_half", False, True)

    def test_qk_dtype_mismatch(self):
        q, k, cos, sin = self._make_inputs()
        with self.assertRaises(ParametersInvalid):
            rotary_position_embedding_qk(q, k.to(torch.float32), cos, sin, "rotated_half", False, True)

    def test_inplace_type(self):
        q, k, cos, sin = self._make_inputs()
        with self.assertRaises(ParametersInvalid):
            rotary_position_embedding_qk(q, k, cos, sin, "rotated_half", False, True, inplace=1)


if __name__ == "__main__":
    unittest.main()

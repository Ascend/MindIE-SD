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

# pylint: disable=no-name-in-module
import unittest
from importlib import import_module
from unittest.mock import patch
import os

import torch
from device import DEVICE_ID
from mindiesd.layers.flash_attn.common import AttentionParam
from mindiesd.layers.flash_attn.attention_forward import attention_forward, get_manual_attention_op_type
from mindiesd.utils.exception import ParametersInvalid
from tests.ops.device_support import init_test_device, native_test, require_support
from utils.utils.precision_compare import data_compare


_ATTENTION_FORWARD_MODULE = import_module("mindiesd.layers.flash_attn.attention_forward")


@unittest.skipIf(
    os.environ.get("MINDIE_TEST_MODE", "ALL") == "CPU", "Skip NPU-dependent tests when MINDIE_TEST_MODE is CPU."
)
class TestAttentionFunc(unittest.TestCase):
    def test_d256_masked_and_unmasked_self_attention(self):
        device = init_test_device()
        require_support("laser_attention")
        q = torch.zeros((1, 1, 4096, 256), dtype=torch.float16, device=device)
        v = torch.zeros_like(q)
        v[:, :, :2048, :] = 1
        mask = torch.zeros((4096, 4096), dtype=torch.bool, device=device)
        mask[:, :2048] = True
        for mode in ("manual", "runtime"):
            for selected_mask, expected in ((None, 0.5), (mask, 1.0), (None, 0.5)):
                with self.subTest(mode=mode, masked=selected_mask is not None):
                    output = attention_forward(
                        q,
                        q,
                        v,
                        attn_mask=selected_mask,
                        head_first=True,
                        opt_mode=mode,
                        op_type="ascend_laser_attention",
                        use_env_override=False,
                    )
                    torch.testing.assert_close(output, torch.full_like(q, expected), atol=1e-3, rtol=1e-3)

    def test_attn_forward_no_fused_bsnd(self):
        attention_shape = [2, 32, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out = attention_forward(query, key, value, fused=False, head_first=False)
        self.assertIsNotNone(out)

    def test_attn_forward_runtime_bsnd(self):
        attention_shape = [2, 32, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(query, key, value, opt_mode="runtime", head_first=False)
        self.assertIsNotNone(out_fused)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=False)
        self.assertEqual(out_non_fused.shape, out_fused.shape)
        result, _, max_error = data_compare(out_fused.cpu(), out_non_fused.cpu())
        self.assertEqual(result, "success", msg=f"Data compare failed. Max error is: {max_error}")

    def test_attn_forward_static_bsnd(self):
        attention_shape = [2, 32, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(query, key, value, head_first=False, opt_mode="static")
        self.assertIsNotNone(out_fused)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=False)
        self.assertEqual(out_non_fused.shape, out_fused.shape)
        result, _, max_error = data_compare(out_fused.cpu(), out_non_fused.cpu())
        self.assertEqual(result, "success", msg=f"Data compare failed. Max error is: {max_error}")

    def test_attn_forward_manual_bsnd_pfa(self):
        attention_shape = [2, 32, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused_bnsd = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="prompt_flash_attn", layout="BNSD"
        )
        out_fused_bsnd = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="prompt_flash_attn", layout="BSND"
        )
        out_fused_bsh = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="prompt_flash_attn", layout="BSH"
        )
        self.assertIsNotNone(out_fused_bnsd)
        self.assertIsNotNone(out_fused_bsnd)
        self.assertIsNotNone(out_fused_bsh)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=False)
        self.assertEqual(out_non_fused.shape, out_fused_bsnd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bnsd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bsh.shape)
        result_bsnd, _, max_error_bsnd = data_compare(out_fused_bsnd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsnd, "success", msg=f"Data compare failed. Max error is: {max_error_bsnd}")
        result_bnsd, _, max_error_bnsd = data_compare(out_fused_bnsd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bnsd, "success", msg=f"Data compare failed. Max error is: {max_error_bnsd}")
        result_bsh, _, max_error_bsh = data_compare(out_fused_bsh.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsh, "success", msg=f"Data compare failed. Max error is: {max_error_bsh}")

    def test_attn_forward_manual_bsnd_fas(self):
        attention_shape = [2, 32, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused_bnsd = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="fused_attn_score", layout="BNSD"
        )
        out_fused_bsnd = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="fused_attn_score", layout="BSND"
        )
        out_fused_bsh = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="fused_attn_score", layout="BSH"
        )
        self.assertIsNotNone(out_fused_bnsd)
        self.assertIsNotNone(out_fused_bsnd)
        self.assertIsNotNone(out_fused_bsh)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=False)
        self.assertEqual(out_non_fused.shape, out_fused_bsnd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bnsd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bsh.shape)
        result_bsnd, _, max_error_bsnd = data_compare(out_fused_bsnd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsnd, "success", msg=f"Data compare failed. Max error is: {max_error_bsnd}")
        result_bnsd, _, max_error_bnsd = data_compare(out_fused_bnsd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bnsd, "success", msg=f"Data compare failed. Max error is: {max_error_bnsd}")
        result_bsh, _, max_error_bsh = data_compare(out_fused_bsh.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsh, "success", msg=f"Data compare failed. Max error is: {max_error_bsh}")

    @native_test("laser_attention")
    def test_attn_forward_manual_la_bsnd(self):
        attention_shape = [2, 5120, 16, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(
            query, key, value, head_first=False, opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD"
        )
        self.assertIsNotNone(out_fused)

    def test_attn_forward_no_fused_bnsd(self):
        attention_shape = [2, 16, 32, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out = attention_forward(query, key, value, fused=False, head_first=True)
        self.assertIsNotNone(out)

    def test_attn_forward_runtime_bnsd(self):
        attention_shape = [2, 16, 32, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(query, key, value, head_first=True, opt_mode="runtime")
        self.assertIsNotNone(out_fused)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=True)
        self.assertEqual(out_non_fused.shape, out_fused.shape)
        result, _, max_error = data_compare(out_fused.cpu(), out_non_fused.cpu())
        self.assertEqual(result, "success", msg=f"Data compare failed. Max error is: {max_error}")

    def test_attn_forward_static_bnsd(self):
        attention_shape = [2, 16, 32, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(query, key, value, head_first=True, opt_mode="static")
        self.assertIsNotNone(out_fused)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=True)
        self.assertEqual(out_non_fused.shape, out_fused.shape)
        result, _, max_error = data_compare(out_fused.cpu(), out_non_fused.cpu())
        self.assertEqual(result, "success", msg=f"Data compare failed. Max error is: {max_error}")

    def test_attn_forward_manual_bnsd_pfa(self):
        attention_shape = [2, 16, 32, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused_bnsd = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="prompt_flash_attn", layout="BNSD"
        )
        out_fused_bsnd = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="prompt_flash_attn", layout="BSND"
        )
        out_fused_bsh = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="prompt_flash_attn", layout="BSH"
        )
        self.assertIsNotNone(out_fused_bnsd)
        self.assertIsNotNone(out_fused_bsnd)
        self.assertIsNotNone(out_fused_bsh)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=True)
        self.assertEqual(out_non_fused.shape, out_fused_bsnd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bnsd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bsh.shape)
        result_bsnd, _, max_error_bsnd = data_compare(out_fused_bsnd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsnd, "success", msg=f"Data compare failed. Max error is: {max_error_bsnd}")
        result_bnsd, _, max_error_bnsd = data_compare(out_fused_bnsd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bnsd, "success", msg=f"Data compare failed. Max error is: {max_error_bnsd}")
        result_bsh, _, max_error_bsh = data_compare(out_fused_bsh.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsh, "success", msg=f"Data compare failed. Max error is: {max_error_bsh}")

    def test_attn_forward_manual_bnsd_fas(self):
        attention_shape = [2, 16, 32, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused_bnsd = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="fused_attn_score", layout="BNSD"
        )
        out_fused_bsnd = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="fused_attn_score", layout="BSND"
        )
        out_fused_bsh = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="fused_attn_score", layout="BSH"
        )
        self.assertIsNotNone(out_fused_bnsd)
        self.assertIsNotNone(out_fused_bsnd)
        self.assertIsNotNone(out_fused_bsh)

        out_non_fused = attention_forward(query, key, value, fused=False, head_first=True)
        self.assertEqual(out_non_fused.shape, out_fused_bsnd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bnsd.shape)
        self.assertEqual(out_non_fused.shape, out_fused_bsh.shape)
        result_bsnd, _, max_error_bsnd = data_compare(out_fused_bsnd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsnd, "success", msg=f"Data compare failed. Max error is: {max_error_bsnd}")
        result_bnsd, _, max_error_bnsd = data_compare(out_fused_bnsd.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bnsd, "success", msg=f"Data compare failed. Max error is: {max_error_bnsd}")
        result_bsh, _, max_error_bsh = data_compare(out_fused_bsh.cpu(), out_non_fused.cpu())
        self.assertEqual(result_bsh, "success", msg=f"Data compare failed. Max error is: {max_error_bsh}")

    @native_test("laser_attention")
    def test_attn_forward_manual_la_bnsd(self):
        attention_shape = [2, 16, 5120, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD"
        )
        self.assertIsNotNone(out_fused)

    def test_attn_forward_manual_env(self):
        attention_shape = [2, 16, 5120, 64]
        device = "npu"
        query = torch.randn(attention_shape, dtype=torch.float16).to(device)
        key = torch.randn(attention_shape, dtype=torch.float16).to(device)
        value = torch.randn(attention_shape, dtype=torch.float16).to(device)
        out_fused_pfa = attention_forward(
            query, key, value, head_first=True, opt_mode="manual", op_type="prompt_flash_attn", layout="BNSD"
        )
        os.environ["MINDIE_SD_FA_TYPE"] = "prompt_flash_attn"
        out_fused_env = attention_forward(query, key, value, head_first=True, opt_mode="manual", layout="BNSD")
        result, _, max_error = data_compare(out_fused_env.cpu(), out_fused_pfa.cpu())
        self.assertEqual(result, "success", msg=f"Data compare failed. Max error is: {max_error}")

        os.environ["MINDIE_SD_FA_TYPE"] = "test"
        with self.assertRaises(ParametersInvalid):
            out_fused_env = attention_forward(query, key, value, head_first=True, opt_mode="manual", layout="BNSD")
        os.environ.pop("MINDIE_SD_FA_TYPE", None)

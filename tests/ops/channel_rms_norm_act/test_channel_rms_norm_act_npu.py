# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from unittest.mock import patch

import torch

from mindiesd import channel_rms_norm_act, is_channel_rms_norm_act_supported


class TestChannelRMSNormActNPU(unittest.TestCase):
    @torch.no_grad()
    def test_fused(self):
        for channels in (64, 128, 256, 512):
            for act in (None, "silu", "relu"):
                for tail in (False, True):
                    with self.subTest(channels=channels, activation=act, tail=tail):
                        shape = (2, channels, 3, 7, 13) if tail else (1, channels, 2, 8, 16)
                        x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
                        if tail:
                            x = x.transpose(-2, -1)
                        eps = 1e-6 if act is None else 1e-8
                        self.assertTrue(is_channel_rms_norm_act_supported(x, eps, act))
                        y = channel_rms_norm_act(x, eps, act, fused=True)
                        torch.testing.assert_close(
                            y, channel_rms_norm_act(x, eps, act, fused=False), atol=0.01, rtol=0.01
                        )

    def test_compile_and_grad_fallback(self):
        x = torch.randn(1, 64, 1, 2, 3, device="npu", dtype=torch.bfloat16, requires_grad=True)
        self.assertFalse(is_channel_rms_norm_act_supported(x))
        x = x.detach()
        with torch.no_grad(), patch("torch.compiler.is_compiling", return_value=True):
            self.assertFalse(is_channel_rms_norm_act_supported(x))
            torch.testing.assert_close(channel_rms_norm_act(x), channel_rms_norm_act(x, fused=False))

    @torch.no_grad()
    def test_auto_and_unsupported_shape(self):
        x = torch.zeros(1, 64, 1, 1, 1, device="npu", dtype=torch.bfloat16)
        from mindiesd.layers import _channel_rms_norm_triton as kernel

        with patch.object(kernel, "launch_channel_rms", wraps=kernel.launch_channel_rms) as launch:
            torch.testing.assert_close(channel_rms_norm_act(x), x)
            launch.assert_called_once()
        with patch.object(kernel, "launch_channel_rms", side_effect=RuntimeError("kernel failed")):
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                channel_rms_norm_act(x)
        self.assertFalse(is_channel_rms_norm_act_supported(x.float()))
        self.assertFalse(is_channel_rms_norm_act_supported(x[:, :32]))
        with self.assertRaises(RuntimeError):
            channel_rms_norm_act(x[:, :32], fused=True)

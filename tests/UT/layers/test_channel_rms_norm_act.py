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

import torch
from torch.nn import functional

from mindiesd import channel_rms_norm_act, is_channel_rms_norm_act_supported


def _reference(x, eps, activation):
    x32 = x.float()
    rms = torch.sqrt(x32.square().mean(dim=1, keepdim=True) + eps)
    y = (x32 / rms).to(x.dtype)
    if activation == "silu":
        return functional.silu(y)
    if activation == "relu":
        return functional.relu(y)
    return y


class TestChannelRMSNormAct(unittest.TestCase):
    def test_channel_axis_and_rounding(self):
        x = torch.tensor([[[[[3, 2]]], [[[4, -1]]]]], dtype=torch.bfloat16)
        for act in (None, "silu", "relu"):
            with self.subTest(activation=act):
                y = channel_rms_norm_act(x, 1e-6, act, fused=False)
                torch.testing.assert_close(y, _reference(x, 1e-6, act), rtol=0, atol=0)

    def test_dispatch_and_autograd(self):
        x = torch.randn(1, 64, 2, 3, 5, requires_grad=True)
        self.assertFalse(is_channel_rms_norm_act_supported(x))
        with self.assertRaises(RuntimeError):
            channel_rms_norm_act(x, fused=True)
        y = channel_rms_norm_act(x)
        torch.testing.assert_close(y, _reference(x, 1e-8, None))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_invalid_arguments(self):
        x = torch.ones(1, 64, 1, 1, 1)
        for invalid in (x[0], x[:, :0], x.int()):
            with self.assertRaises((ValueError, TypeError)):
                channel_rms_norm_act(invalid)
        for eps in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                channel_rms_norm_act(x, eps)
        with self.assertRaises(ValueError):
            channel_rms_norm_act(x, activation="gelu")
        with self.assertRaises(TypeError):
            channel_rms_norm_act(x, fused=1)

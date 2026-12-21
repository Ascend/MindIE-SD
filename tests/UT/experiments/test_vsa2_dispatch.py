# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU dispatch regressions without importing the NPU package initializer."""

import importlib.util
from pathlib import Path
import unittest
import torch
from torch.nn import functional

PATH = Path(__file__).resolve().parents[3] / 'mindiesd/layers/flash_attn/vsa2/dispatch.py'
SPEC = importlib.util.spec_from_file_location('vsa2_dispatch', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class DispatchTests(unittest.TestCase):
    def test_invalid_inputs_fail_before_dense_fallback(self):
        x = torch.ones(1, 2, 3, 4)
        for q, k, v, reason in (
            (x[0], x, x, 'four dimensions'),
            (x, x.half(), x, 'identical device and dtype'),
            (x.int(), x.int(), x.int(), 'floating-point'),
            (x, x, x[:, :1], 'incompatible'),
            (x[:, :, :0], x, x, 'sequence'),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                MODULE.dispatch(q, k, v, model='wan', step_index=0)

    def test_disabled_and_unsupported_match_dense(self):
        q = torch.randn(2, 3, 7, 8).transpose(-1, -2)
        for enabled in (False, True):
            for layout in ('BNSD', 'BSND'):
                inp = q if layout == 'BNSD' else q.transpose(1, 2)
                out = MODULE.dispatch(inp, inp, inp, model='qwen', enabled=enabled, input_layout=layout, step_index=0)
                ref = functional.scaled_dot_product_attention(q, q, q)
                if layout == 'BSND':
                    ref = ref.transpose(1, 2)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_mask_scale_and_cross_attention_survive_fallback(self):
        q = torch.randn(1, 2, 3, 8)
        k = torch.randn(1, 2, 5, 8)
        mask = torch.ones(3, 5, dtype=torch.bool)
        mask[:, -1] = False
        out = MODULE.dispatch(q, k, k, model='qwen', attn_mask=mask, scale=0.2, step_index=0)
        torch.testing.assert_close(out, functional.scaled_dot_product_attention(q, k, k, attn_mask=mask, scale=0.2))

    def test_wan_schedule_and_bad_parameters(self):
        x = torch.randn(1, 2, 3, 8)
        for params in ({'step_index': None}, {'step_index': True}, {'step_index': 50}, {'step_index': -1}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                MODULE.dispatch(x, x, x, model='wan', **params)
            with self.subTest(model='qwen', params=params), self.assertRaises(ValueError):
                MODULE.dispatch(x, x, x, model='qwen', **params)
        for params in ({'enabled': 'false'}, {'text_length': True}, {'input_layout': 'BSH'}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                MODULE.dispatch(x, x, x, model='qwen', **params)
        out = MODULE.dispatch(x, x, x, model='wan', step_index=19, num_inference_steps=20)
        torch.testing.assert_close(out, functional.scaled_dot_product_attention(x, x, x))
        out = MODULE.dispatch(x, x, x, model='qwen', step_index=19, num_inference_steps=20)
        torch.testing.assert_close(out, functional.scaled_dot_product_attention(x, x, x))
        out = MODULE.dispatch(x, x, x, model='qwen', enabled=False)
        torch.testing.assert_close(out, functional.scaled_dot_product_attention(x, x, x))


if __name__ == '__main__':
    unittest.main()

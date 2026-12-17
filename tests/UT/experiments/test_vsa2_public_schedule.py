# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ensure public schedules use the compensated policies measured in generation."""

import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3] / 'mindiesd/layers/flash_attn/vsa2'
PARENT = '_vsa2_public_schedule_tests'
parent = types.ModuleType(PARENT)
parent.__path__ = [str(ROOT.parent)]
sys.modules[PARENT] = parent
PACKAGE = PARENT + '.vsa2'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WAN = load('wan')
QWEN = load('qwen')


class PublicScheduleTests(unittest.TestCase):
    def test_wan_fixed_budget_without_dense_warmup(self):
        with patch.object(WAN, 'chain', return_value='out') as chain:
            for step in range(50):
                self.assertEqual(WAN.scheduled_chain(None, None, None, step_index=step), 'out')
                chain.assert_called_with(None, None, None, return_mask=False)

    def test_qwen_fixed_budget_and_explicit_reset(self):
        with patch.object(QWEN, 'chain', return_value='out') as chain:
            for step in list(range(50)) + [0]:
                result = QWEN.scheduled_chain(None, None, None, text_length=37, step_index=step, return_mask=True)
                self.assertEqual(result, 'out')
                chain.assert_called_with(None, None, None, text_length=37, return_mask=True)

    def test_wan_invalid_schedule_never_invokes_kernel(self):
        with patch.object(WAN, 'chain') as chain:
            for step in (None, True, -1, 50, 1.5):
                with self.subTest(step=step), self.assertRaises(ValueError):
                    WAN.scheduled_chain(None, None, None, step_index=step)
            for count in (True, 20, 49, 51, 50.0):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    WAN.scheduled_chain(None, None, None, step_index=0, num_inference_steps=count)
            chain.assert_not_called()

    def test_qwen_invalid_schedule_never_invokes_kernel(self):
        with patch.object(QWEN, 'chain') as chain:
            for step in (None, True, -1, 50, 1.5):
                with self.subTest(step=step), self.assertRaises(ValueError):
                    QWEN.scheduled_chain(None, None, None, text_length=37, step_index=step)
            for count in (True, 20, 49, 51, 50.0):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    QWEN.scheduled_chain(None, None, None, text_length=37, step_index=0, num_inference_steps=count)
            chain.assert_not_called()


if __name__ == '__main__':
    unittest.main()

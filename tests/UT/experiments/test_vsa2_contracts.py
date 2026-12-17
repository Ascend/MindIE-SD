# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CPU checks for the production routing geometry and explicit Wan schedule.

Run through tests/scripts/run_suites.py --cpu_only tests/UT/experiments/.
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

# Load the real package sources under an isolated name: CPU tests must not execute
# mindiesd's NPU-dependent top-level initializer. No implementation is copied.
ROOT = Path(__file__).resolve().parents[3] / 'mindiesd/layers/flash_attn/vsa2'
PARENT = '_vsa2_contract_tests'
parent = types.ModuleType(PARENT)
parent.__path__ = [str(ROOT.parent)]
sys.modules[PARENT] = parent
PACKAGE = PARENT + '.vsa2'
SPEC = importlib.util.spec_from_file_location(PACKAGE, ROOT / '__init__.py', submodule_search_locations=[str(ROOT)])
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[PACKAGE] = MODULE
SPEC.loader.exec_module(MODULE)
qwen_attention = importlib.import_module(PACKAGE + '.qwen')
wan_attention = importlib.import_module(PACKAGE + '.wan')
paged = importlib.import_module(PACKAGE + '.paged')


class PageContractTests(unittest.TestCase):
    def test_qwen_budget_counts_all_dense_text_edges(self):
        for text in range(1, 200):
            keep = qwen_attention.image_budget(text)
            n = 2304 + text
            if keep > 0:
                edges = text * n + 2304 * (text + keep * 16)
                self.assertLessEqual(20 * edges, n * n)
                self.assertGreater(20 * (edges + 2304 * 16), n * n)
                self.assertLessEqual(1 - edges / (n * n), 0.99)
            else:
                self.assertGreater(20 * (text * n + 2304 * (text + 16)), n * n)
        self.assertEqual(qwen_attention.image_budget(0), 0)

    def test_qwen_spatial_pages_and_dense_text(self):
        for batch, heads in ((1, 1), (2, 3)):
            for text in (1, 15, 16, 17, 31, 32, 37, 48, 51):
                keep = qwen_attention.image_budget(text)
                if keep < 1:
                    continue
                meta = paged.qwen_metadata('cpu', batch, heads, text, keep)
                orderq, orderk, restore, _, _, _, _, lengths, qlengths = meta
                source = torch.arange(2304 + text)
                self.assertTrue(torch.equal(source[orderq][restore], source))
                expected_image = [
                    r * 48 + c
                    for br in range(0, 48, 4)
                    for bc in range(0, 48, 4)
                    for r in range(br, br + 4)
                    for c in range(bc, bc + 4)
                ]
                self.assertEqual(orderk[:2304].tolist(), [x + text for x in expected_image])
                selected = torch.arange(144 - keep, 144).expand(batch, heads, 72, keep)
                table = paged.qwen_page_table(selected, meta)
                key_pages = len(orderk) // 16
                query_pages = len(orderq) // 32
                for bh in range(batch * heads):
                    for row in (0, 71, query_pages - 1):
                        i = bh * query_pages + row
                        keys = []
                        for page in table[i].tolist():
                            self.assertEqual(page // key_pages, bh)
                            keys.extend(orderk[(page % key_pages) * 16 : (page % key_pages + 1) * 16].tolist())
                        keys = keys[: lengths[i]]
                        if row < 72:
                            expected = orderk[(144 - keep) * 16 : 2304].tolist() + list(range(text))
                        else:
                            expected = expected_image.copy()
                            expected = [x + text for x in expected] + list(range(text))
                        self.assertEqual(keys, expected)
                        self.assertEqual(qlengths[i], 32 if row < 72 else min(32, text - (row - 72) * 32))

    def test_wan_tail_pages_exclude_padding_and_other_heads(self):
        n = 10120
        q = torch.arange(2 * n).reshape(1, 2, n, 1).float()
        selected = torch.tensor([79, 0]).expand(1, 2, 80, 2)
        qi, pk, pv, table, lengths = paged.prepare_paged(q, q, q, selected, 128, 128)
        self.assertEqual(qi.shape, (160, 128, 1))
        self.assertEqual(lengths, [136] * 160)
        for row in (0, 79, 80, 159):
            packed = pk[table[row].long()].flatten()[: lengths[row]]
            offset = (row // 80) * n
            expected = torch.cat((torch.arange(offset, offset + 128), torch.arange(offset + 10112, offset + n))).float()
            torch.testing.assert_close(packed, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(pk, pv))
        selected = torch.tensor([3, 0]).expand(1, 2, 80, 2)
        self.assertEqual(paged.prepare_paged(q, q, q, selected, 128, 128)[-1], [256] * 160)


if __name__ == '__main__':
    unittest.main()

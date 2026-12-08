# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

import unittest

import torch

from tests.ops.plugin.adabsa_v2_cases import BLOCK, encode_sparse_tables, reference_attention


class TestAdaBsaV2Reference(unittest.TestCase):
    def test_sorted_prefixes_cross_an_inner_tile(self):
        keep = torch.zeros(1, 2, 2, 35, dtype=torch.bool)
        keep[0, 0, 0, 2:35:2] = True
        keep[0, 0, 1, 34] = True
        keep[0, 1, 0, [1, 29]] = True
        bitmap, indices, counts = encode_sparse_tables(keep)
        self.assertEqual(counts.tolist(), [[[17, 1], [2, 0]]])
        self.assertEqual(bitmap.dtype, torch.int8)
        self.assertEqual(indices.dtype, torch.int32)
        self.assertEqual(counts.dtype, torch.int32)
        self.assertEqual(bitmap.shape[-1], 64)
        self.assertEqual(indices.shape[-1], 32)
        self.assertTrue(torch.equal(bitmap[..., :35].bool(), keep))
        self.assertFalse(bitmap[..., 35:].any())
        for row, ids, count in zip(keep.reshape(-1, 35), indices.reshape(-1, 32), counts.flatten()):
            self.assertEqual(ids[:count].tolist(), row.nonzero().flatten().tolist())

    def test_causal_reference_uses_token_positions_and_keeps_empty_rows_zero(self):
        q = torch.zeros(1, 1, BLOCK + 2, 1)
        v = torch.arange(BLOCK + 2).float().reshape_as(q)
        keep = torch.tensor([[[[False, True], [True, True]]]])
        out = reference_attention(q, q, v, keep, causal=True)
        self.assertFalse(out[:, :, :BLOCK].any())
        torch.testing.assert_close(out.flatten()[BLOCK:], torch.tensor([64.0, 64.5]))

    def test_rectangular_reference_matches_dense_attention(self):
        generator = torch.Generator().manual_seed(73)
        q = torch.randn(1, 2, BLOCK + 1, 8, generator=generator)
        k = torch.randn(1, 2, 2 * BLOCK + 1, 8, generator=generator)
        v = torch.randn(k.shape, generator=generator)
        keep = torch.tensor(
            [
                [
                    [[True, False, True], [False, True, False]],
                    [[False, False, True], [True, True, False]],
                ]
            ]
        )
        visible = keep.repeat_interleave(BLOCK, 2).repeat_interleave(BLOCK, 3)
        visible = visible[:, :, : q.size(2), : k.size(2)]
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        torch.testing.assert_close(reference_attention(q, k, v, keep), expected)

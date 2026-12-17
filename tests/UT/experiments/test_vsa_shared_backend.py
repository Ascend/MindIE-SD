# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression checks for shared VSA/VSA2 execution and model policies."""

import importlib
from unittest.mock import patch
import torch


def test_shared_scores_and_selection_preserve_precision_and_order():
    from mindiesd.layers.flash_attn import vsa_backend as backend

    q = torch.randn(2, 3, 5, 8, generator=torch.Generator().manual_seed(448))
    k = torch.randn(2, 3, 7, 8, generator=torch.Generator().manual_seed(449))
    for scale in (None, 0.25):
        expected = q @ k.transpose(-1, -2)
        if scale is not None:
            expected = expected * scale
        scores = backend.tile_scores(q, k, scale)
        torch.testing.assert_close(scores, expected, atol=0, rtol=0)
        for ordered in (False, True):
            selected = backend.select_tiles(scores, 2, sorted_indices=ordered)
            assert torch.equal(selected, expected.topk(2, dim=-1, sorted=ordered).indices)


def test_shared_paged_execution_passes_valid_lengths_and_propagates_errors():
    from mindiesd.layers.flash_attn import vsa_backend as backend

    query = torch.randn(4, 32, 8)
    key = torch.randn(12, 16, 8)
    table = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32)
    with patch('torch_npu.npu_fused_infer_attention_score', return_value=(query, None), create=True) as kernel:
        result = backend.paged_tile_attention(query, key, key, table, 16, [17] * 4, 0.25, query_lengths=[32, 32, 32, 3])
        assert result is query
        assert kernel.call_args.kwargs['actual_seq_lengths_kv'] == [17] * 4
        assert kernel.call_args.kwargs['actual_seq_lengths'] == [32, 32, 32, 3]
        assert kernel.call_args.kwargs['block_table'] is table
        backend.paged_tile_attention(query, key, key, table, 16, [17] * 4, 0.25)
        assert 'actual_seq_lengths' not in kernel.call_args.kwargs
    with patch('torch_npu.npu_fused_infer_attention_score', side_effect=RuntimeError('kernel failure'), create=True):
        import pytest

        with pytest.raises(RuntimeError, match='kernel failure'):
            backend.paged_tile_attention(query, key, key, table, 16, [17] * 4, 0.25)


def test_existing_vsa_and_vsa2_use_shared_backend():
    from mindiesd.layers.flash_attn import vsa_backend as backend

    tile = importlib.import_module('mindiesd.layers.flash_attn.vsa_tile_attention')
    from mindiesd.layers.flash_attn.vsa2 import paged, policies

    assert tile._unquantized_tile_attention is backend.unquantized_tile_attention
    assert tile._correct_padding is backend.correct_padding
    assert paged.fine_paged is backend.fine_paged
    assert policies.WAN.query_block == policies.WAN.key_block == 128
    assert policies.WAN.sparsity == 0.97 and policies.WAN.fine_weight == 0.5
    assert policies.QWEN.query_block == 32 and policies.QWEN.key_block == 16
    assert policies.QWEN.retained_pair_divisor == 20 and policies.QWEN.mean_weight == 0.05

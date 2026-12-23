# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""CPU checks for RainFusion summaries, global selection and the EQBSA boundary."""

import sys
import unittest
from dataclasses import replace
from functools import partial
from importlib import import_module
from math import ceil, prod
from types import SimpleNamespace
from unittest.mock import patch, sentinel

import torch

from tests.UT.parallel.cpu_support import native_rf_functions

pkg = import_module("._support" if __package__ else "_support", __package__).pkg
layers = import_module(f"{pkg.__name__}._layers")


def make_consumer(cfg):
    mapping = pkg.geometry.build_pool_mapping(cfg)
    fmt = pkg.config.QUANTIZATION_FORMATS[cfg.precision]
    plan = pkg.geometry.derive_plan(cfg, quant_block_size=fmt.token_group_size, pool_mapping=mapping)
    backend = partial(layers.eqbsa, fmt=fmt)
    return pkg.consumer.RainFusionConsumer.for_attention(
        plan, pool_capacity=max(map(len, mapping.cell_ids)), device="cpu", attention_backend=backend
    )


class TestRainFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = native_rf_functions()

    def test_reconstruct_block_split_across_three_ranks(self):
        # Four 48-row shards. Block 0 spans ranks 0, 1 and 2. Rank 2 also contributes to block 1.
        cfg = pkg.config.ParallelConfig(4, 0, 1, 48, 4, 128, 1, ((0, (3, 8, 8)),), 192, "mix", "rf_v3", 128)
        q = torch.arange(192, dtype=torch.bfloat16).view(1, 192, 1, 1).expand(1, 192, 4, 128)
        k = 2 - q
        fields = []
        for rank in range(4):
            consumer = make_consumer(replace(cfg, ulysses_rank=rank))
            rows = slice(rank * 48, (rank + 1) * 48)
            sums = consumer.compute_local_pool_sums(q[:, rows], k[:, rows])
            # Reproduce one head's received [source rank, packet slot, channel] fields.
            fields.append([torch.nn.functional.pad(s[:, 0], (0, 0, 0, 2 - len(s))) for s in sums])
        received = (torch.stack(parts) for parts in zip(*fields))
        means = make_consumer(cfg).reconstruct_pool_means(*received)
        for summary, source in zip(means, (q, k)):
            expected = torch.stack([block.float().mean(0) for block in source[0, :, 0].split(128)])
            self.assertEqual(summary.counts, (128, 64))
            torch.testing.assert_close(summary.values, expected.bfloat16(), atol=0, rtol=0)

    def test_padding_does_not_enter_tail_mean(self):
        cfg = pkg.config.ParallelConfig(1, 0, 1, 160, 1, 128, 1, ((0, (1, 10, 13)),), 130, "mix", "rf_v3", 128)
        consumer = make_consumer(cfg)
        q = torch.ones(1, 160, 1, 128, dtype=torch.bfloat16)
        q[:, 128:130] = 3
        q[:, 130:] = 1000
        sums = consumer.compute_local_pool_sums(q, -q)
        self.assertEqual(sums[0][:, 0, 0].tolist(), [128, 6])
        query, key = consumer.reconstruct_pool_means(*(s[:, 0].unsqueeze(0) for s in sums))
        self.assertEqual(query.counts, (128, 2))
        self.assertEqual(query.values[:, 0].tolist(), [1, 3])
        self.assertEqual(key.values[:, 0].tolist(), [-1, -3])

    def test_score_threshold_preserves_ties_and_protection_when_probabilities_underflow(self):
        # Top two scores set the cutoff at 4. BF16 softmax would round all but the first probability to zero.
        q = SimpleNamespace(values=torch.ones(1, 1, dtype=torch.bfloat16))
        k = SimpleNamespace(values=torch.tensor([[200], [4], [4], [3], [-1]], dtype=torch.bfloat16))
        protected = torch.tensor([[[[False, False, False, False, True]]]])

        mask = pkg.consumer._rf_mask(q, k, protected, sparsity=0.6, scale=1.0)

        torch.testing.assert_close(mask, torch.tensor([[[[1, 1, 1, 0, 1]]]], dtype=torch.int8))

    def test_protection_matches_reordered_video_and_dense_rows(self):
        # Original offsets are not RF positions. Include a nonzero H3 prefix and a mixed inter-clip block.
        for spans in (((1232, (107, 24, 42)),), ((128, (3, 8, 8)), (384, (2, 8, 8)))):
            with self.subTest(spans=spans):
                clips = [(start, shape, prod(shape)) for start, shape in spans]
                valid = clips[-1][0] + clips[-1][2]
                _, _, dense, first = self.reference["_multi_span_permutation"](clips, valid, 128, "BSND", "cpu")
                cells = ceil(valid / 128)
                expected = torch.zeros(cells, cells, dtype=torch.bool)
                protected = sorted(dense | first)
                expected[protected, :] = True
                expected[:, protected] = True
                local = ceil(cells / 2) * 32
                cfg = pkg.config.ParallelConfig(4, 0, 2, local, 4, 128, 1, spans, valid, "mix", "rf_v3", 128)
                masks = [pkg.consumer._protected_blocks(replace(cfg, cp_rank=r), "cpu") for r in range(2)]
                torch.testing.assert_close(torch.cat(masks, dim=2)[0, 0], expected)

    def test_global_topk_before_slicing_the_query_window(self):
        # Both highest scoring keys for the second CP segment are in the first segment.
        cfg = pkg.config.ParallelConfig(1, 0, 2, 512, 1, 128, 1, ((0, (8, 8, 16)),), 1024, "mix", "rf_v3", 128, 1)
        consumer = make_consumer(cfg)
        q = torch.zeros(8, 128, dtype=torch.bfloat16)
        q[:, 0] = torch.tensor([-1] * 4 + [1] * 4)
        k = torch.zeros_like(q)
        k[:, 0] = torch.tensor([0, 1, 7, 6, 5, 4, 3, 2])
        rows = tuple(pkg.topology.get_cp_window(cfg, r) for r in range(2))
        query = pkg.consumer.BlockPoolSummary(q[4:], tuple(range(4, 8)), (128,) * 4, rows[1:], "mean")
        keys = pkg.consumer.BlockPoolSummary(k, tuple(range(8)), (128,) * 8, rows, "mean")
        actual = consumer.build_mask(query, keys, sparsity=0.75, scale=0.5)
        expected = self.reference["get_multi_span_blockwise_mask"](
            torch.stack((q, k)).unsqueeze(2), 0.75, 0.5, set(), {0}, "BSND", return_binary=True, pool_parts=2
        )
        torch.testing.assert_close(actual, expected[:, :, 4:, :])
        self.assertEqual(actual[0, 0, 0].nonzero().flatten().tolist(), [0, 2, 3])

    def test_eqbsa_mxfp8_preserves_native_inputs(self):
        cfg = pkg.config.ParallelConfig(1, 0, 1, 128, 1, 128, 1, ((0, (1, 8, 16)),), 128, "mxfp8", "rf_v3", 128)
        payload = torch.ones(1, 1, 128, 128).to(torch.float8_e4m3fn)
        operand = pkg.cp_strategy.AttentionTensor(payload, torch.ones(1, 1, 128, 2, 2, dtype=torch.uint8))
        with patch.object(torch.ops.mindiesd, "eagle_quant_block_sparse_attention", create=True) as op:
            make_consumer(cfg).attention(operand, (operand, operand), sentinel.mask, scale=0.125, inner_precise=4)
        args = op.call_args.kwargs
        for name in ("query", "key", "value"):
            self.assertIs(args[name], payload)
            self.assertIs(args[name + "_scale"], operand.scale)
            self.assertNotIn(name + "_dtype", args)
        self.assertEqual(args["softmax_lse_flag"], 1)

    def test_eqbsa_mix_forwards_inputs_and_requests_lse(self):
        cfg = pkg.config.ParallelConfig(1, 0, 1, 256, 1, 128, 1, ((0, (2, 8, 16)),), 256, "mix", "rf_v3", 128)
        consumer = make_consumer(cfg)
        tensor = pkg.cp_strategy.AttentionTensor
        q = tensor(torch.ones(1, 1, 128, 128, dtype=torch.int8), torch.ones(2))
        k = tensor(torch.zeros(1, 1, 256, 128, dtype=torch.int8), torch.ones(4))
        v = tensor(torch.ones_like(k.payload).to(torch.float8_e4m3fn), torch.ones(128))
        mask = torch.tensor([[[[1, 0]]]], dtype=torch.int8)
        npu = SimpleNamespace(float8_e4m3fn=sentinel.fp8)
        with (
            patch.dict(sys.modules, torch_npu=npu),
            patch.object(torch.ops.mindiesd, "eagle_quant_block_sparse_attention", create=True) as op,
        ):
            op.return_value = (sentinel.output, sentinel.lse)
            result = consumer.attention(q, (k, v), mask, scale=0.125, inner_precise=4)
        self.assertIs(result, op.return_value)
        op.assert_called_once()
        args = op.call_args.kwargs
        for name, operand in (("query", q), ("key", k), ("value", v)):
            torch.testing.assert_close(args[name], operand.payload.view(torch.int8))
            self.assertIs(args[name + "_scale"], operand.scale)
            self.assertIs(args[name + "_dtype"], sentinel.fp8 if name == "value" else torch.int8)
        self.assertIs(args["block_sparse_mask"], mask)
        self.assertEqual(args["block_shape"], [128, 128])
        self.assertEqual((args["q_input_layout"], args["kv_input_layout"]), ("BNSD", "BNSD"))
        self.assertEqual((args["actual_seq_lengths"], args["actual_seq_lengths_kv"]), ([128], [256]))
        self.assertEqual((args["scale_value"], args["inner_precise"]), (0.125, 4))
        self.assertEqual(args["output_dtype"], torch.bfloat16)
        self.assertEqual(args["softmax_lse_flag"], 1)

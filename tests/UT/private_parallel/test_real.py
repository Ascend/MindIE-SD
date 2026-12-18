# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Exercise pure USP on one CPU rank or with torchrun on four or eight Gloo ranks."""

import os
import unittest
from importlib import import_module
from unittest.mock import patch, sentinel

import torch
import torch.distributed as dist

pkg = import_module("._support" if __package__ else "_support", __package__).pkg


def eqbsa_reference(q, kv, mask, *, scale, inner_precise):
    k, v = kv

    def decode(op):
        return op.payload.float() * op.scale.flatten().repeat_interleave(64)[: op.payload.size(2), None]

    scores = decode(q) @ decode(k).transpose(-1, -2) * scale
    selected = mask.repeat_interleave(128, -2).repeat_interleave(128, -1)
    scores.masked_fill_(~selected[..., : scores.size(-2), : scores.size(-1)].bool(), -torch.inf)
    v = v.payload.float() * v.scale
    return (scores.softmax(-1).nan_to_num() @ v).bfloat16(), scores.logsumexp(-1, keepdim=True)


class TestMixAdmission(unittest.TestCase):
    def check_rejection(self, message, **options):
        state = pkg.ParallelState(group=sentinel.ulysses, **options)
        x = torch.zeros(1, 64, 1, 128, dtype=torch.bfloat16)
        spans = [{"start": 0, "latent_shape": [1, 8, 8]}]
        with (
            patch.object(dist, "get_world_size", side_effect=lambda group: 2 if group is sentinel.cp else 1),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "all_reduce") as reduce,
            patch.object(dist, "all_to_all_single") as exchange,
        ):
            with self.assertRaisesRegex(NotImplementedError, message):
                pkg.distributed_sparse_attention(x, x, x, spans, state=state, used_len=64, pre_rearranged=True)
            reduce.assert_not_called()
            exchange.assert_not_called()
        self.assertEqual(state.stats()["cached_chains"], 0)

    def test_mix_requires_quantized_communication(self):
        self.check_rejection("No strategy", bsa_backend="eagle", quantized_comm=False)

    def test_mix_requires_eagle_backend(self):
        self.check_rejection("No strategy", quantized_comm=True)

    def test_mix_does_not_use_pure_usp_for_multiple_cp_ranks(self):
        self.check_rejection("CP requires", bsa_backend="eagle", quantized_comm=True, cp_group=sentinel.cp)


class TestAttention(unittest.TestCase):
    @unittest.skipUnless(int(os.environ.get("WORLD_SIZE", 1)) in (1, 4, 8), "requires one, four or eight workers")
    def test_real_collectives(self):
        if int(os.environ.get("WORLD_SIZE", 1)) == 1:
            store = dist.TCPStore("127.0.0.1", 0, 1, True, use_libuv=False)
            dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        else:
            dist.init_process_group("gloo")
        self.addCleanup(dist.destroy_process_group)
        size, rank = dist.get_world_size(), dist.get_rank()

        rng = torch.Generator().manual_seed(2026)
        q, k, v = (torch.randn(1, 704, 8, 128, generator=rng).bfloat16() for _ in range(3))
        # Pure USP has a 64-aligned physical length and a one-row final RF block.
        # Nonzero padding must not enter quantization, pooling or the attention.
        used = 641
        rows = 704 // size
        for x in (q, k, v):
            x[:, used:] = 100
        spans = [{"start": 1, "latent_shape": [10, 8, 8]}]
        local = [x[:, rank * rows : (rank + 1) * rows] for x in (q, k, v)]
        state = pkg.ParallelState(group=dist.group.WORLD, bsa_backend="eagle", quantized_comm=True)
        with patch.object(pkg.pipeline._layers, "eqbsa", side_effect=eqbsa_reference) as op:

            def call():
                return pkg.distributed_sparse_attention(
                    *local,
                    spans,
                    state=state,
                    precision="mix",
                    sparsity=0.8,
                    used_len=used,
                    pre_rearranged=True,
                    return_stats=True,
                )

            out, stats = call()
            again, cached = call()
        rounds = 8 // size
        for hits, report in enumerate((stats, cached)):
            self.assertEqual(report["engine"], "NoCPStrategy")
            self.assertEqual(report["mask"], "rf_v3")
            self.assertEqual(report["state"], {"cached_chains": 1, "cache_hits": hits})
            self.assertEqual(report["tally"], dict(max_reductions=1, forward_a2a=3 * rounds, reverse_a2a=rounds))
        self.assertEqual(op.call_count, 2 * rounds)
        for index, invocation in enumerate(op.call_args_list):
            head = rank * rounds + index % rounds
            self.check_backend_inputs(invocation.args, q, k, v, used, head)
        self.assertEqual(out.shape, local[0].shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, again))
        self.check_reference(q, k, v, used, rows, rank, out)

    def check_backend_inputs(self, args, q, k, v, used, head):
        # Recompute steps from the full valid head, including blocks split across ranks.
        query, (key, value), _ = args
        for tensor, source in ((query, q), (key, k)):
            self.assertEqual(tensor.payload.shape, (1, 1, used, 128))
            self.assertEqual(tensor.payload.dtype, torch.int8)
            blocks = source[0, :used, head].float().split(64)
            steps = torch.stack([block.abs().amax() for block in blocks]) * (1 / 127)
            torch.testing.assert_close(tensor.scale, steps.view(1, 1, -1))
        self.assertEqual(value.payload.shape, (1, 1, used, 128))
        self.assertEqual(value.payload.dtype, torch.float8_e4m3fn)
        steps = v[0, :used, head].float().abs().amax(0) / 448
        torch.testing.assert_close(value.scale, steps.view(1, 1, -1))

    def check_reference(self, q, k, v, used, rows, rank, out):
        # Independent reference on unsharded inputs, protecting the first frame and dense tail.
        def blocks(x, n):
            return x[0, :used].float().split(n)

        def quant(x):
            return torch.cat([self.quant_block(b) for b in blocks(x, 64)]).transpose(0, 1)

        qp, kp = (torch.stack([b.mean(0) for b in blocks(t, 128)]).bfloat16().transpose(0, 1) for t in (q, k))
        prob = ((qp @ kp.transpose(-1, -2)) * (128**-0.5)).softmax(-1)
        mask = prob >= prob.topk(2, dim=-1).values[..., -1:]
        mask[:, [0, -1], :] = True
        mask[:, :, [0, -1]] = True
        scores = quant(q) @ quant(k).transpose(-1, -2) * (128**-0.5)
        scores.masked_fill_(~mask.repeat_interleave(128, 1).repeat_interleave(128, 2)[:, :used, :used], -torch.inf)
        vt = v[0, :used].float()
        divisor = vt.abs().amax(0) / 448
        decoded = (vt / divisor).clamp(-448, 448).to(torch.float8_e4m3fn).float() * divisor
        ref = (scores.softmax(-1) @ decoded.transpose(0, 1)).transpose(0, 1)
        expected = ref[rank * rows : (rank + 1) * rows]
        valid = len(expected)
        self.assertTrue(out[:, valid:].eq(0).all())
        torch.testing.assert_close(out[0, :valid].float(), expected, atol=0.006, rtol=0.01)

    @staticmethod
    def quant_block(block):
        step = block.abs().amax((0, 2))[:, None] * (1 / 127)
        return (block / step).round() * step


if __name__ == "__main__":
    unittest.main()

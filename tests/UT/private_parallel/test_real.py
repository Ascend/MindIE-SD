# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Exercise pure USP on one CPU rank and both USP and Ring with four or eight Gloo ranks."""

import functools
import math
import os
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import torch
import torch.distributed as dist

support = import_module("._support" if __package__ else "_support", __package__)
pkg, eqbsa_reference = support.pkg, support.eqbsa_reference


class TestQuantizedAdmission(unittest.TestCase):
    def check_rejection(self, message, error=NotImplementedError, **options):
        state = pkg.ParallelState(group=sentinel.ulysses, **options)
        x = torch.zeros(1, 64, 1, 128, dtype=torch.bfloat16)
        spans = [{"start": 0, "latent_shape": [1, 8, 8]}]
        with (
            patch.object(dist, "get_world_size", side_effect=lambda group: 2 if group is sentinel.cp else 1),
            patch.object(dist, "get_rank", return_value=0),
            patch.object(dist, "all_reduce") as reduce,
            patch.object(dist, "all_to_all_single") as exchange,
        ):
            options = dict(state=state, used_len=64, pre_rearranged=True)
            for precision in ("mix", "mxfp8"):
                with self.subTest(precision=precision), self.assertRaisesRegex(error, message):
                    pkg.distributed_sparse_attention(x, x, x, spans, precision=precision, **options)
            reduce.assert_not_called()
            exchange.assert_not_called()
        self.assertEqual(state.stats()["cached_chains"], 0)

    def test_quantization_requires_quantized_communication(self):
        self.check_rejection("quantized_comm", bsa_backend="eagle", quantized_comm=False)

    def test_quantization_requires_eagle_backend(self):
        self.check_rejection("bsa_backend", quantized_comm=True)

    def test_unregistered_gather_cannot_fall_back_to_usp(self):
        self.check_rejection("KV AllGather", bsa_backend="eagle", quantized_comm=True, cp_group=sentinel.cp)

    def test_ring_degree_must_match_cp_group(self):
        self.check_rejection("positive integer", ValueError, ring_degree=0)
        self.check_rejection("CP group size", ValueError, ring_degree=2)
        self.check_rejection("CP group size", ValueError, ring_degree=3, cp_group=sentinel.cp)

    def test_invalid_ring_layout(self):
        # Rank 0 of U2R2 should see U=[0,1], CP=[0,2] and two nonempty CP windows.
        for rows, used, world, u, cp, reason in (
            (65, 250, 4, [0, 1], [0, 2], "128-row"),
            (64, 128, 4, [0, 1], [0, 2], "nonempty"),
            (64, 250, 8, [0, 1], [0, 2], "WORLD"),
            (64, 250, 4, [0, 2], [0, 1], "phase-major"),
            (64, 250, 4, [0, 1], [0, 1], "orthogonal"),
        ):
            cfg = SimpleNamespace(
                ulysses_size=2, ulysses_rank=0, cp_size=2, cp_rank=0, local_seq_len=rows, valid_seq_len=used
            )
            with (
                self.subTest(reason=reason),
                patch.object(dist, "get_world_size", return_value=world),
                patch.object(dist, "get_process_group_ranks", side_effect={sentinel.ulysses: u, sentinel.cp: cp}.get),
                self.assertRaisesRegex(ValueError, reason),
            ):
                pkg.topology.validate_ring_topology(cfg, sentinel.ulysses, sentinel.cp)


class TestRingMetadata(unittest.TestCase):
    def test_ring_partial_owner_on_one_cpu(self):
        # Owner 1 has one valid row. Owner 0 has a full block and arrives only after wait().
        cfg = pkg.config.ParallelConfig(1, 0, 2, 128, 1, 128, 1, (), 129, "mix", "rf_v3", 128, cp_rank=1)
        plan = pkg.geometry.derive_plan(cfg, quant_block_size=64, pool_mapping=pkg.geometry.build_pool_mapping(cfg))
        quantizer = pkg.distributed_quant.MixQuantizer(plan)
        transport = Mock()
        ring = pkg.cp_strategy.RingStrategy(plan, quantizer, SimpleNamespace(cp_group=sentinel.cp), transport)
        remote_meta = pkg.packet.pack_key_metadata(torch.ones(1, 1), torch.ones(2), 1)
        transport.all_gather_metadata.side_effect = lambda packet, group: torch.stack((remote_meta, packet))

        def rotate(packet, incoming, group):
            self.assertIs(group, sentinel.cp)
            remote = torch.stack(
                (torch.ones_like(packet[0]), torch.ones(128, 1).to(torch.float8_e4m3fn).view(torch.uint8))
            )
            return [Mock(wait=lambda: incoming.copy_(remote))]

        transport.rotate_kv.side_effect = rotate
        tensor = pkg.distributed_quant.AttentionTensor
        q = tensor(torch.ones(128, 1, dtype=torch.int8), torch.ones(3))
        k = tensor(torch.full_like(q.payload, 2), torch.tensor([1.0, 1.0, 2.0]))
        v = tensor(torch.full((128, 1), 4.0).to(torch.float8_e4m3fn), torch.ones(1))
        summary = pkg.consumer.BlockPoolSummary(torch.tensor([[4.0]]), (1,), (1,), (ring.windows[1],), "mean")
        q_summary = pkg.consumer.BlockPoolSummary(torch.ones(1, 1), (1,), (1,), (ring.windows[1],), "mean")
        head = pkg.cp_strategy.HeadInputs(q, k, v, q_summary, summary)
        ctx = ring.prepare_head_context(head, transport)
        self.assertEqual(ctx.full_k_summary.counts, (128, 1))
        torch.testing.assert_close(ctx.full_k_summary.values, torch.tensor([[1.0], [4.0]]))

        # The local logit is 4, each of the 128 remote logits is 1.
        weights = torch.tensor([1.0] * 128 + [4.0]).softmax(0)
        expected = weights[:-1].sum() + 4 * weights[-1]
        consumer = SimpleNamespace(attention=functools.partial(eqbsa_reference, fmt=quantizer.fmt))
        for remote_visible, result in ((True, expected), (False, torch.tensor(4.0))):
            mask = torch.tensor([[remote_visible, True]])
            output = torch.full((1, 128, 1), torch.nan)
            ring.compute_head(ctx, mask, consumer, output, scale=1.0, inner_precise=0)
            torch.testing.assert_close(output[0, 0, 0], result)
            self.assertTrue(output[0, 1:].eq(0).all())

    def test_mix_partial_last_window(self):
        # Each owner has room for two RF cells and four 64-row scales.
        means = torch.arange(3 * 128).reshape(3, 128).bfloat16()
        scales = torch.arange(1, 6, dtype=torch.float32)
        packets = []
        for owner, start, stop in ((0, 0, 256), (1, 256, 257)):
            window = pkg.topology.RowShard(owner, start, stop, start + 256)
            steps = pkg.distributed_quant.MixQuantizer.select_key_scales_for_exchange(scales, window)
            packet = pkg.packet.pack_key_metadata(means[2 * owner : 2 * owner + 2], steps, 2)
            self.assertEqual(packet.numel(), (2 * 128 + 4) * 4)
            packets.append(packet)
        self.assertTrue(packets[1][128 * 4 : 256 * 4].eq(0).all())
        pool, by_owner = pkg.packet.unpack_key_metadata(torch.stack(packets), means, scales[:4], 2, 3)
        torch.testing.assert_close(pool, means)
        torch.testing.assert_close(by_owner, torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 0.0, 0.0, 0.0]]))


@unittest.skipUnless(int(os.environ.get("WORLD_SIZE", 1)) in (1, 4, 8), "requires one, four or eight workers")
class TestAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if int(os.environ.get("WORLD_SIZE", 1)) == 1:
            store = dist.TCPStore("127.0.0.1", 0, 1, True, use_libuv=False)
            dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        else:
            dist.init_process_group("gloo")
        cls.addClassCleanup(dist.destroy_process_group)

    def test_real_collectives(self):
        size, rank = dist.get_world_size(), dist.get_rank()

        rng = torch.Generator().manual_seed(2026)
        q, k, v = (torch.randn(1, 704, 8, 128, generator=rng).bfloat16() for _ in range(3))
        # Pure USP has a 64-aligned physical length and a one-row final RF block.
        # Nonzero padding must not enter quantization, pooling or the attention.
        used = 641
        rows = 704 // size
        for x in (q, k, v):
            x[:, used:] = 100
        # Force a shared V group at the first shard boundary to use the next rank's peak.
        if size > 1:
            v[:, rows - rows % 32 : rows, :, 0] = 1
            v[:, rows, :, 0] = 256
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
            self.check_mix_backend_inputs(invocation.args, q, k, v, used, head)
        self.assertEqual(out.shape, local[0].shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, again))
        mask = self.check_mix_reference(q, k, v, used, rows, rank, out)
        self.check_mxfp8(state, (q, k, v), local, spans, used, mask)

    def check_mix_backend_inputs(self, args, q, k, v, used, head):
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

    def test_merge_partial_weights(self):
        merge_partial = pkg.cp_strategy.merge_partial

        # Equal logits within each segment. Segment lengths 1, 3, 4 determine their weights.
        partial = torch.ones(1, 1, 1, 128, dtype=torch.bfloat16)
        norm = torch.zeros(1, 1, 1, 1)
        out, lse = merge_partial(partial, norm, 5 * partial, norm + math.log(3))
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out, 4 * partial.float())
        out, lse = merge_partial(out, lse, 8 * partial, norm + math.log(4))
        torch.testing.assert_close(out, 6 * partial.float())
        torch.testing.assert_close(lse, norm + math.log(8))

    def test_empty_merge(self):
        merge_partial = pkg.cp_strategy.merge_partial

        value = torch.ones(1, 1, 2, 128)
        empty = torch.full_like(value, torch.nan)
        norm = torch.tensor([[[[0.0], [-torch.inf]]]])
        result, lse = merge_partial(value, norm, empty, torch.full_like(norm, -torch.inf))
        self.assertTrue(torch.equal(lse, norm))
        self.assertTrue(result[0, 0, 0].eq(1).all())
        self.assertTrue(result[0, 0, 1].eq(0).all())
        other, other_lse = merge_partial(empty, torch.full_like(norm, -torch.inf), value, norm)
        torch.testing.assert_close(other, result)
        torch.testing.assert_close(other_lse, lse)

    def test_large_lse_gap(self):
        lse = torch.tensor([10000.0, -10000.0]).view(1, 1, 2, 1)
        out, norm = pkg.cp_strategy.merge_partial(torch.ones_like(lse), lse, torch.zeros_like(lse), -lse)
        torch.testing.assert_close(out, (lse > 0).float())
        torch.testing.assert_close(norm, lse.abs())

    @unittest.skipUnless(int(os.environ.get("WORLD_SIZE", 1)) in (4, 8), "requires four or eight workers")
    def test_ring(self):
        size, rank = dist.get_world_size(), dist.get_rank()
        u = size // 2
        phase, u_rank = divmod(rank, u)
        # All ranks create the same groups in the same order before selecting their own.
        u_groups = [dist.new_group(list(range(p * u, (p + 1) * u))) for p in range(2)]
        cp_groups = [dist.new_group([i, i + u]) for i in range(u)]
        ug, cp = u_groups[phase], cp_groups[u_rank]
        state = pkg.ParallelState(group=ug, cp_group=cp, ring_degree=2, bsa_backend="eagle", quantized_comm=True)
        rows = 384 // u
        used = 721
        rng = torch.Generator().manual_seed(2026)
        q, k, v = (torch.randn(1, 768, 8, 128, generator=rng).bfloat16() for _ in range(3))
        # Distinct peaks identify each CP segment after decoding.
        markers = (8, -16)
        for x in (q, k, v):
            x[:, 0, :, 0], x[:, 384, :, 0] = markers
            x[:, used:] = 100
        spans = [{"start": 1, "latent_shape": [10, 8, 9]}]
        local = [x[:, rank * rows : (rank + 1) * rows] for x in (q, k, v)]
        options = dict(state=state, precision="mix", sparsity=0.8, used_len=used, pre_rearranged=True)
        with patch.object(pkg.pipeline._layers, "eqbsa", side_effect=eqbsa_reference) as op:
            out, stats = pkg.distributed_sparse_attention(*local, spans, **options, return_stats=True)
            again = pkg.distributed_sparse_attention(*local, spans, **options)
        rounds = 8 // u
        self.assertEqual(stats["engine"], "RingStrategy")
        self.assertEqual(
            stats["tally"],
            dict(
                max_reductions=1, forward_a2a=3 * rounds, reverse_a2a=rounds, metadata_gathers=rounds, ring_hops=rounds
            ),
        )
        self.assertEqual(op.call_count, 2 * rounds * 2)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.shape, local[0].shape)
        self.assertTrue(torch.equal(out, again))
        mask = self.check_mix_reference(q, k, v, used, rows, rank, out)
        # Check the first pass. Each head visits local KV first, then remote KV with Q fixed.
        for index, invocation in enumerate(op.call_args_list[: 2 * rounds]):
            head = u_rank * rounds + index // 2
            owner = (phase + index) % 2
            query, (key, value), part_mask = invocation.args
            for tensor, source in ((query, phase), (key, owner), (value, owner)):
                marker = tensor.payload[0, 0, 0, 0].float() * tensor.scale[0, 0, 0]
                self.assertAlmostEqual(marker.item(), markers[source], places=5)
            expected = mask[head, phase * 3 : phase * 3 + 3, owner * 3 : owner * 3 + 3]
            torch.testing.assert_close(part_mask, expected[None, None].to(torch.int8))

        self.check_mxfp8(state, (q, k, v), local, spans, used, mask)

    def check_mxfp8(self, state, inputs, local, spans, used, mask):
        # Both formats must select blocks from the original BF16 Q/K.
        rows = local[0].size(1)
        with support.cpu_mxfp8() as rotation, patch.object(pkg._layers, "eqbsa", side_effect=eqbsa_reference) as op:
            options = dict(state=state, precision="mxfp8", used_len=used, pre_rearranged=True)
            out = pkg.distributed_sparse_attention(*local, spans, **options)
        self.assertEqual(state.stats()["cached_chains"], 2)
        if state.ring_degree == 1 and dist.get_world_size() > 1:
            value = op.call_args_list[0].args[1][1]
            self.assertEqual(value.scale[0, 0, rows // 64, 0, rows // 32 % 2].item(), 127)
            self.assertEqual(value.payload[0, 0, rows - 1, 0].float().item(), 1)
        self.assertEqual(op.call_count, inputs[0].size(2) // dist.get_world_size(state.group) * state.ring_degree)
        torch.testing.assert_close(rotation.float() @ rotation.float().T, torch.eye(128), atol=3e-4, rtol=0)

        # Independent unsharded rounding across entire 32-element groups, including split V groups.
        def round_mx(tensor, axis):
            x = tensor[0, :used].transpose(0, 1)
            data = (x @ rotation if axis == -1 else x).movedim(axis, -1).float()
            blocks = torch.nn.functional.pad(data, (0, -data.size(-1) % 32)).unflatten(-1, (-1, 32))
            step = (blocks.abs().amax(-1, keepdim=True).log2().floor() - 8).clamp_min(-127).exp2()
            rounded = (blocks / step).clamp(-448, 448).to(torch.float8_e4m3fn).float() * step
            return rounded.flatten(-2)[..., : data.size(-1)].movedim(-1, axis)

        q, k, v = inputs
        scores = round_mx(q, -1) @ round_mx(k, -1).transpose(-1, -2) * (128**-0.5)
        self.check_output(scores, round_mx(v, 1), mask, out, rows, dist.get_rank())

    def check_mix_reference(self, q, k, v, used, rows, rank, out):
        # Independent reference on unsharded inputs, protecting the first frame and dense tail.
        def blocks(x, n):
            return x[0, :used].float().split(n)

        def quant(x):
            return torch.cat([self.quantize_mix_block(b) for b in blocks(x, 64)]).transpose(0, 1)

        qp, kp = (torch.stack([b.mean(0) for b in blocks(t, 128)]).bfloat16().transpose(0, 1) for t in (q, k))
        block_scores = (qp @ kp.transpose(-1, -2)) * (128**-0.5)
        mask = block_scores >= block_scores.topk(2, dim=-1).values[..., -1:]
        mask[:, [0, -1], :] = True
        mask[:, :, [0, -1]] = True
        scores = quant(q) @ quant(k).transpose(-1, -2) * (128**-0.5)
        vt = v[0, :used].float()
        divisor = vt.abs().amax(0) / 448
        decoded = (vt / divisor).clamp(-448, 448).to(torch.float8_e4m3fn).float() * divisor
        self.check_output(scores, decoded.transpose(0, 1), mask, out, rows, rank)
        return mask

    def check_output(self, scores, decoded, mask, out, rows, rank):
        used = scores.size(-1)
        scores.masked_fill_(~mask.repeat_interleave(128, 1).repeat_interleave(128, 2)[:, :used, :used], -torch.inf)
        ref = (scores.softmax(-1) @ decoded).transpose(0, 1)
        expected = ref[rank * rows : (rank + 1) * rows]
        valid = len(expected)
        self.assertTrue(out[:, valid:].eq(0).all())
        torch.testing.assert_close(out[0, :valid].float(), expected, atol=0.006, rtol=0.01)

    @staticmethod
    def quantize_mix_block(block):
        step = block.abs().amax((0, 2))[:, None] * (1 / 127)
        return (block / step).round() * step


if __name__ == "__main__":
    unittest.main()

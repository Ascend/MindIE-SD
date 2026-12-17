# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Exercise the public entry and assembly without opening a process group."""

import unittest
from importlib import import_module
from unittest.mock import patch, sentinel

import torch
import torch.distributed as dist

support = import_module("._support" if __package__ else "_support", __package__)
pkg, make_inputs = support.pkg, support.make_inputs


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.world, self.rank, self.device = 1, 0, torch.device("cpu")
        self.state = pkg.ParallelState(group=sentinel.group)
        self.kw = {
            "spans": [{"start": 0, "latent_shape": [1, 1, 3]}],
            "used_len": 3,
            "pre_rearranged": True,
            "state": self.state,
        }
        for name, value in (("get_world_size", 1), ("get_rank", 0)):
            stub = patch.object(dist, name, return_value=value)
            stub.start()
            self.addCleanup(stub.stop)

        def loopback(target, source, *, group):
            self.assertIs(group, sentinel.group)
            target.copy_(source)

        channel = patch.object(dist, "all_to_all_single", side_effect=loopback)
        self.exchange = channel.start()
        self.addCleanup(channel.stop)

    def test_entry_builds_placeholder_chain_once(self):
        inputs = make_inputs(0, 1)
        entry = pkg.distributed_sparse_attention
        with patch.object(import_module(entry.__module__), "build_chain", wraps=pkg.pipeline.build_chain) as build:
            for _ in range(2):
                _, stats = entry(*inputs, **self.kw, precision="placeholder", return_stats=True)
            build.assert_called_once()
        self.assertEqual(stats["engine"], "PlaceholderStrategy")
        self.assertEqual(stats["state"], {"cached_chains": 1, "cache_hits": 1})
        self.assertEqual(self.exchange.call_count, 2 * 56 * 4)

    def test_reject_unregistered_components_before_a2a(self):
        args = make_inputs(0, 0)
        for precision in ("mix", "mxfp8"):
            with self.assertRaises(NotImplementedError):
                pkg.distributed_sparse_attention(*args, **self.kw, precision=precision)
        with self.assertRaisesRegex(ValueError, "quantized_comm"):
            pkg.distributed_sparse_attention(*args, **self.kw, precision="placeholder_mix")
        self.state.quantized_comm = True
        with self.assertRaises(ValueError):
            pkg.distributed_sparse_attention(*args, **self.kw, precision="placeholder")
        self.exchange.assert_not_called()
        self.assertEqual(self.state.stats()["cached_chains"], 0)

    def test_admission_before_collectives(self):
        args = tuple(t.to(self.device) for t in make_inputs(self.rank, 0))
        with (
            patch.object(dist, "all_reduce") as reduce,
            patch.object(dist, "all_to_all_single") as exchange,
        ):
            with self.assertRaises(NotImplementedError):
                pkg.distributed_sparse_attention(*args, **self.kw)
            for invalid in ({"pre_rearranged": False}, {"rank": self.world}):
                with self.assertRaises(ValueError):
                    pkg.distributed_sparse_attention(*args, **(self.kw | invalid))
            reduce.assert_not_called()
            exchange.assert_not_called()
        self.assertEqual(self.state.stats()["cached_chains"], 0)

    def test_cached_admission_and_static_key(self):
        args = tuple(t[:, :, : self.world].to(self.device) for t in make_inputs(self.rank, 0))
        kw = dict(self.kw, precision="placeholder")
        pkg.distributed_sparse_attention(*args, **kw)
        with patch.object(dist, "all_to_all_single") as exchange:
            for changes in (
                {"pre_rearranged": False},
                {"block_size_kv": 64},
                {"inner_precise": 3},
                {"chunking": 2},
                {"head_groups": 2},
                {"spans": []},
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    pkg.distributed_sparse_attention(*args, **(kw | changes))
            with self.assertRaisesRegex(ValueError, "BF16"):
                pkg.distributed_sparse_attention(*(t.float() for t in args), **kw)
            exchange.assert_not_called()
        pkg.distributed_sparse_attention(*args, **kw, sparsity=0.3, scale=0.5)
        self.assertEqual(self.state.stats(), {"cached_chains": 1, "cache_hits": 1})

    def test_invalid_used_len_before_a2a(self):
        inputs = make_inputs(0, 0)
        for length in (None, -1, 0, inputs[0].shape[1] + 1):
            with self.subTest(used_len=length), self.assertRaisesRegex(ValueError, "used_len"):
                pkg.distributed_sparse_attention(*inputs, **(self.kw | {"used_len": length}), precision="placeholder")
        self.exchange.assert_not_called()
        self.assertEqual(self.state.stats()["cached_chains"], 0)

    def test_invalid_rf_spans_do_not_cache_a_chain(self):
        inputs = make_inputs(0, 0)
        # Valid sequence is [0, 3). Each case violates a different layout rule.
        for intervals, reason in (
            ([(0, 2), (1, 3)], "overlapping"),
            ([(1, 4)], "exceeds"),
            ([(0, 2)], "must end"),
        ):
            spans = [{"start": start, "latent_shape": [1, 1, end - start]} for start, end in intervals]
            with self.subTest(intervals=intervals), self.assertRaisesRegex(ValueError, reason):
                pkg.distributed_sparse_attention(*inputs, **(self.kw | {"spans": spans}), precision="placeholder")
        self.exchange.assert_not_called()
        self.assertEqual(self.state.stats()["cached_chains"], 0)

    def test_heads_must_divide_evenly_across_ulysses_ranks(self):
        inputs = tuple(t[:, :, :55] for t in make_inputs(0, 0))
        with patch.object(dist, "get_world_size", return_value=4), self.assertRaisesRegex(ValueError, "H/U"):
            pkg.distributed_sparse_attention(*inputs, **self.kw, precision="placeholder")
        self.exchange.assert_not_called()
        self.assertEqual(self.state.stats()["cached_chains"], 0)

    def test_cached_chain_cannot_migrate_to_another_group_or_device(self):
        inputs = tuple(t[:, :, :1] for t in make_inputs(0, 0))
        kw = self.kw | {"precision": "placeholder"}
        pkg.distributed_sparse_attention(*inputs, **kw)
        self.exchange.reset_mock()
        for field in ("group", "cp_group"):
            with self.subTest(field=field), patch.object(self.state, field, sentinel.other_group):
                with self.assertRaisesRegex(ValueError, "different group or device"):
                    pkg.distributed_sparse_attention(*inputs, **kw)
        with self.assertRaisesRegex(ValueError, "different group or device"):
            pkg.distributed_sparse_attention(*(t.to("meta") for t in inputs), **kw)
        self.exchange.assert_not_called()
        self.assertEqual(self.state.stats(), {"cached_chains": 1, "cache_hits": 0})

    def test_chain_cache_evicts_by_insertion_order(self):
        inputs = make_inputs(0, 0)

        def run(heads):
            pkg.distributed_sparse_attention(*(t[:, :, :heads] for t in inputs), **self.kw, precision="placeholder")
            return self.state.stats()

        for heads in range(1, 5):
            self.assertEqual(run(heads), {"cached_chains": heads, "cache_hits": 0})
        # Reusing 1 must not refresh its position. Adding 5 evicts 1, not 2.
        self.assertEqual(run(1), {"cached_chains": 4, "cache_hits": 1})
        self.assertEqual(run(5), {"cached_chains": 4, "cache_hits": 1})
        self.assertEqual(run(2), {"cached_chains": 4, "cache_hits": 2})
        self.assertEqual(run(1), {"cached_chains": 4, "cache_hits": 2})

    def test_mixed_entry_rejects_cp_before_communication(self):
        state = pkg.ParallelState(group=sentinel.group, cp_group=sentinel.cp, quantized_comm=True)
        with patch.object(dist, "get_world_size", side_effect=lambda group: 2 if group is sentinel.cp else 1):
            with self.assertRaisesRegex(NotImplementedError, "CP"):
                pkg.distributed_sparse_attention(
                    *make_inputs(0, 0), **(self.kw | {"state": state}), precision="placeholder_mix"
                )
        self.exchange.assert_not_called()

    def test_mixed_entry_excludes_padding_from_pool(self):
        self.state.quantized_comm = True
        q = torch.ones(1, 132, 1, 128, dtype=torch.bfloat16)
        q[:, :128] = 1.75
        q[:, 128:130] = 3
        q[:, 130:] = 99
        kwargs = self.kw | {"used_len": 130, "spans": [{"start": 0, "latent_shape": [1, 1, 130]}]}
        prepare = pkg.cp_strategy.PlaceholderStrategy.prepare_head_context
        with patch.object(
            pkg.cp_strategy.PlaceholderStrategy,
            "prepare_head_context",
            autospec=True,
            side_effect=prepare,
        ) as observe:
            out = pkg.distributed_sparse_attention(q, q, q, **kwargs, precision="placeholder_mix")
        head = observe.call_args.args[1]
        self.assertEqual(head.k_summary.counts, (128, 2))
        self.assertEqual(head.k_summary.values[:, 0].tolist(), [1.75, 3.0])
        # The pool uses original values, but O uses rounded Q/K and the FP8 V.
        self.assertEqual(out[0, 0, 0, 0].item(), 7.75)

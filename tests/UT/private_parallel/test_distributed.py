# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Run real A2A on one or four Gloo ranks, or with PIPELINE_TEST_BACKEND=hccl."""

import json
from contextlib import nullcontext
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

if __package__:
    from tests.UT.private_parallel._support import eqbsa_reference, make_inputs, pkg
else:
    from _support import eqbsa_reference, make_inputs, pkg


class TestHeadPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            backend = os.environ.get("PIPELINE_TEST_BACKEND", "gloo")
            if backend == "hccl":
                import torch_npu  # noqa: F401

                import mindiesd  # noqa: F401 - register native EQBSA

                cls.device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
                torch.npu.set_device(cls.device)
            dist.init_process_group(backend)
        else:
            store = dist.TCPStore("127.0.0.1", 0, 1, True, use_libuv=False)
            dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        cls.addClassCleanup(dist.destroy_process_group)

    def setUp(self):
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.state = pkg.ParallelState(group=dist.group.WORLD, bsa_backend="eagle", quantized_comm=True)
        self.rows = 3 if self.device.type == "cpu" else 128
        self.kw = {
            "spans": [{"start": 0, "latent_shape": [self.world, 1, self.rows]}],
            "used_len": self.world * self.rows,
            "pre_rearranged": True,
            "state": self.state,
        }

    def test_transport_max(self):
        transport = pkg.comm.Transport(self.state.group)
        value = torch.tensor([self.rank], device=self.device)
        self.assertEqual(transport.all_reduce_max(value).item(), self.world - 1)
        self.assertEqual(transport.get_communication_counts().max_reductions, 1)

    def test_mix_head_round_trip(self):
        # Only replace the NPU kernel on CPU. Observe the real packets and restored heads.
        backend = patch.object(pkg._layers, "eqbsa", eqbsa_reference)
        n = 56 // self.world
        exchanges, heads, rounds = [], [], []
        exchange = dist.all_to_all_single
        prepare = pkg.cp_strategy.NoCPStrategy.prepare_head_context

        def observe_exchange(output, packet, *, group):
            exchanges.append((tuple(packet.shape), packet.dtype))
            exchange(output, packet, group=group)

        def observe_head(strategy, head, transport):
            heads.append(head)
            return prepare(strategy, head, transport)

        # Each local shard fits in a single RF block.
        qk_packet = ((self.world, self.rows * 128 + 512 + 3 * 128 * 4), torch.uint8)
        v_packet = ((self.world, self.rows, 128), torch.uint8)
        o_packet = ((self.world, self.rows, 128), torch.bfloat16)
        for step in (0, 1):
            heads.clear()
            exchanges.clear()
            sources = [make_inputs(r, step, self.rows) for r in range(self.world)]
            # Q/K have unit scale. Constant V per head gives an exact output oracle.
            for q, k, v in sources:
                q[..., 0], k[..., 0] = 127, -127
                v.copy_((torch.arange(56) + step + 1).view(1, 1, 56, 1))
            args = tuple(t.to(self.device) for t in sources[self.rank])
            with (
                backend if self.device.type == "cpu" else nullcontext(),
                patch.object(dist, "all_to_all_single", observe_exchange),
                patch.object(pkg.cp_strategy.NoCPStrategy, "prepare_head_context", observe_head),
            ):
                out, stats = pkg.distributed_sparse_attention(*args, **self.kw, precision="mix", return_stats=True)
            self.assertEqual(exchanges, [qk_packet, qk_packet, v_packet, o_packet] * n)
            self.assertEqual(stats["tally"], {"max_reductions": 1, "forward_a2a": 3 * n, "reverse_a2a": n})
            self.assertEqual(stats["state"], {"cached_chains": 1, "cache_hits": step})
            self.assertEqual(len(heads), n)
            for i, head in enumerate(heads):
                h = self.rank * n + i
                for j, (operand, summary) in enumerate(((head.q, head.q_summary), (head.k, head.k_summary))):
                    rows = torch.stack([s[j][0, :, h] for s in sources])
                    self.assertTrue(torch.equal(operand.payload.cpu(), rows.to(torch.int8)))
                    torch.testing.assert_close(operand.scale.cpu(), torch.ones((self.kw["used_len"] + 63) // 64))
                    blocks = rows.flatten(0, 1).float().split(128)
                    mean = torch.stack([block.mean(0) for block in blocks]).bfloat16()
                    torch.testing.assert_close(summary.values.cpu(), mean, atol=0, rtol=0)
                self.assertTrue(head.v.payload.cpu().float().eq(448).all())
                torch.testing.assert_close(head.v.scale.cpu(), torch.full((1, 1, 128), (h + step + 1) / 448))
            expected = sources[self.rank][2]
            torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
            rounds.append(
                {
                    "step": step,
                    "heads": len(heads),
                    "order": "Q,K,V,O",
                    "forward": stats["tally"]["forward_a2a"],
                    "reverse": stats["tally"]["reverse_a2a"],
                    "fields_and_output": "exact",
                }
            )
        if directory := os.environ.get("PIPELINE_EVIDENCE"):
            (Path(directory) / f"mix-rank-{self.rank}.json").write_text(json.dumps(rounds), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

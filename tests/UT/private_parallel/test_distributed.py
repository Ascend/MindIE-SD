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
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

if __package__:
    from tests.UT.private_parallel._support import make_inputs, pkg
else:
    from _support import make_inputs, pkg


class TestHeadPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cpu")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            backend = os.environ.get("PIPELINE_TEST_BACKEND", "gloo")
            if backend == "hccl":
                import torch_npu  # noqa: F401

                cls.device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
                torch.npu.set_device(cls.device)
            dist.init_process_group(backend)
        else:
            store = dist.TCPStore("127.0.0.1", 0, 1, True, use_libuv=False)
            dist.init_process_group("gloo", store=store, rank=0, world_size=1)
        cls.addClassCleanup(dist.destroy_process_group)

    def setUp(self):
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.state = pkg.ParallelState(group=dist.group.WORLD)
        self.kw = {
            "spans": [{"start": 0, "latent_shape": [self.world, 1, 3]}],
            "used_len": self.world * 3,
            "pre_rearranged": True,
            "state": self.state,
        }

    def test_placeholder_entry_round_trip(self):
        chunks = 56 // self.world
        exchange = dist.all_to_all_single
        rounds = []
        received = []

        def observe(output, packet, *, group):
            exchange(output, packet, group=group)
            received.append(output.detach().cpu().clone())

        for step in (0, 1):
            received.clear()
            sources = [make_inputs(rank, step) for rank in range(self.world)]
            args = tuple(t.to(self.device) for t in sources[self.rank])

            with patch.object(dist, "all_to_all_single", side_effect=observe):
                out, stats = pkg.distributed_sparse_attention(
                    *args, **self.kw, precision="placeholder", return_stats=True
                )
            q, k, v = sources[self.rank]
            expected = q + 2 * k + v + torch.arange(56, dtype=q.dtype).view(1, 1, 56, 1)
            torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
            self.assertEqual(len(received), 4 * chunks)
            for chunk in range(chunks):
                head = self.rank * chunks + chunk
                # Three forward results contain this head from every source in U-group order.
                for operand in range(3):
                    rows = torch.stack([src[operand][0, :, head] for src in sources])
                    torch.testing.assert_close(received[4 * chunk + operand], rows, atol=0, rtol=0)
                # The fourth exchange returns one original head per computing rank.
                heads = [rank * chunks + chunk for rank in range(self.world)]
                returned = torch.stack([expected[0, :, h] for h in heads])
                torch.testing.assert_close(received[4 * chunk + 3], returned, atol=0, rtol=0)
            self.assertEqual(
                stats["tally"],
                {"max_reductions": 0, "forward_a2a": 3 * chunks, "reverse_a2a": chunks},
            )
            self.assertIsNone(stats["mask"])
            rounds.append({"step": step, "tally": stats["tally"], "checked_heads": 56, "output": "exact"})
        self.assertEqual(self.state.stats(), {"cached_chains": 1, "cache_hits": 1})
        if directory := os.environ.get("PIPELINE_EVIDENCE"):
            evidence = {"rank": self.rank, "world": self.world, "chunks": chunks, "rounds": rounds}
            (Path(directory) / f"rank-{self.rank}.json").write_text(json.dumps(evidence), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Interface and NPU tests for FP8/MXFP8/MXFP4 attention and legacy compatibility."""

import importlib
import os
import sys
import unittest
from datetime import timedelta
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
import torch.distributed as dist
import torch_npu
from mindiesd import quant_attention
from mindiesd.quantization.mode import FP8FAMode
from mindiesd.utils.exception import ParametersInvalid
from mindiesd.utils.get_platform import is_a5_device
from tests.utils.utils.mxfp8_usp_cases import check_mxfp8_exchange

fp8 = importlib.import_module("mindiesd.layers.flash_attn.fused_infer_attention_score")
mxfp4 = importlib.import_module("mindiesd.layers.flash_attn.quant_attention_mxfp4")


def _check_ulysses_with_stats(local, q_rot, k_rot):
    """Record the extra V synchronization separately from the accuracy comparison."""
    reduce = dist.all_reduce
    events = []

    def timed_max(tensor, *, op, group):
        start, end = torch_npu.npu.Event(enable_timing=True), torch_npu.npu.Event(enable_timing=True)
        start.record()
        reduce(tensor, op=op, group=group)
        end.record()
        events.append((start, end, tensor.nbytes))

    with patch.object(dist, "all_reduce", timed_max):
        output, sizes = check_mxfp8_exchange(local, q_rot=q_rot, k_rot=k_rot)
    torch_npu.npu.synchronize()
    print(
        f"rank={dist.get_rank()} shape={tuple(local[0].shape)} baseline_a2a_bytes={sizes[:4]} "
        f"packed_a2a_bytes={sizes[4:]} max_calls={len(events)} "
        f"max_bytes={sum(n for _, _, n in events)} max_ms={sum(a.elapsed_time(b) for a, b, _ in events)}"
    )
    return output


class TestQuantAttentionMxfp8Npu(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch, "npu"), "Requires TorchNPU on an A5 device.")
    def test_real_npu_unequal_lengths_and_gqa(self):
        if not torch.npu.is_available() or not is_a5_device():
            self.skipTest("Requires an available A5 device.")
        # Constant V per batch/head has a known attention result for any Q/K.
        # Distinct values detect batch/head mixing without a quantization-error baseline.
        head_values = torch.tensor([[1.0, -1.0], [0.5, -0.5]], device="npu", dtype=torch.bfloat16)
        for layout, (q_len, kv_len) in product(("BNSD", "BSND"), ((128, 256), (256, 128))):
            with self.subTest(layout=layout, lengths=(q_len, kv_len)):
                q = torch.randn(2, 4, q_len, 64, device="npu", dtype=torch.bfloat16) * 0.1
                k = torch.randn(2, 2, kv_len, 64, device="npu", dtype=torch.bfloat16) * 0.1
                v = head_values.reshape(2, 2, 1, 1).expand(2, 2, kv_len, 64).contiguous()
                expected = head_values.repeat_interleave(2, dim=1).reshape(2, 4, 1, 1).expand_as(q)
                if layout == "BSND":
                    q, k, v = (tensor.transpose(1, 2).contiguous() for tensor in (q, k, v))
                    expected = expected.transpose(1, 2)
                output = quant_attention(q, k, v, precision="mxfp8", layout=layout)
                actual = output.cpu()
                self.assertTrue(torch.isfinite(actual).all().item())
                torch.testing.assert_close(actual, expected.cpu(), rtol=0.02, atol=0.02)

    @unittest.skipUnless(os.environ.get("WORLD_SIZE") in ("2", "4", "8"), "Run with torchrun on 2, 4 or 8 ranks.")
    def test_ulysses_mxfp8_matches_global_attention(self):
        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
        if not is_a5_device():
            self.skipTest("Native MXFP8 Dense FIA is unavailable on this device.")
        dist.init_process_group("hccl", timeout=timedelta(seconds=120))
        try:
            size, rank = dist.get_world_size(), dist.get_rank()
            generator = torch.Generator().manual_seed(42)
            for batch, tokens, dtype in (
                (2, 128, torch.bfloat16),
                (1, 137, torch.float16),
                (1, 160, torch.bfloat16),
                (1, 129, torch.bfloat16),
            ):
                with self.subTest(batch=batch, tokens=tokens, dtype=dtype):
                    # Every rank builds the same global input, then takes its own sequence shard.
                    shape = (batch, tokens * size, 3 * size, 64)
                    q, k, v = (torch.randn(shape, generator=generator).to("npu", dtype) for _ in range(3))
                    q_rot = -torch.eye(64, device="npu", dtype=dtype) if batch == 1 else None
                    k_rot = torch.eye(64, dtype=dtype).roll(1, 1).to("npu") if tokens == 137 else None
                    # Apply each transform explicitly in the reference to catch skipped or repeated rotations.
                    ref_q = -q if q_rot is not None else q
                    ref_k = k.roll(1, -1) if k_rot is not None else k
                    expected = quant_attention(ref_q, ref_k, v, layout="BSND", precision="mxfp8", scale=0.25).chunk(
                        size, dim=1
                    )[rank]
                    local = [x.chunk(size, dim=1)[rank].contiguous() for x in (q, k, v)]
                    actual = _check_ulysses_with_stats(local, q_rot, k_rot).cpu()
                    self.assertTrue(torch.isfinite(actual).all().item())
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(torch.equal(actual.view(torch.uint8), expected.cpu().view(torch.uint8)))
        finally:
            dist.destroy_process_group()

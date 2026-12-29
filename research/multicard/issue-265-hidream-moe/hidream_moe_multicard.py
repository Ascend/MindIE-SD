#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real torch_npu/HCCL MoE component harness for Issue #265.

This exercises the repository MoE API with deterministic synthetic weights.
It does not represent a complete HiDream checkpoint or end-to-end image run.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu

from mindiesd.layers.moe.moe import moe
from mindiesd.utils import ParametersInvalid


def make_inputs(mode, device, rank, world, tokens):
    torch.manual_seed(265)
    hidden = torch.randn(tokens, 128, device=device, dtype=torch.bfloat16) / 10
    logits = torch.randn(tokens, 4, device=device, dtype=torch.bfloat16)
    w13 = torch.randn(4, 128, 256, device=device, dtype=torch.bfloat16) / 10
    w2 = torch.randn(4, 128, 128, device=device, dtype=torch.bfloat16) / 10
    probs, ids = logits.float().softmax(-1).topk(2, dim=-1)
    reference = torch.zeros_like(hidden).float()
    for expert in range(4):
        gate, up = (hidden.float() @ w13[expert].float()).chunk(2, dim=-1)
        value = (torch.nn.functional.silu(gate) * up) @ w2[expert].float()
        weights = (probs * (ids == expert)).sum(-1, keepdim=True)
        reference += value * weights
    if mode == "ep":
        w13 = w13.chunk(world, dim=0)[rank].contiguous()
        w2 = w2.chunk(world, dim=0)[rank].contiguous()
    else:
        gate, up = w13.chunk(2, dim=-1)
        w13 = torch.cat((gate.chunk(world, dim=-1)[rank], up.chunk(world, dim=-1)[rank]), dim=-1)
        w2 = w2.chunk(world, dim=1)[rank].contiguous()
    group = dist.group.WORLD
    kwargs = dict(
        hidden_states=hidden,
        router_logits=logits,
        num_experts=4,
        top_k=2,
        w13_weight=w13,
        w2_weight=w2,
        dispatcher_type="static",
        reduce_routed_out=True,
        return_dispatcher_type=True,
    )
    if mode == "ep":
        kwargs["ep_group"] = group
    else:
        kwargs["tp_group"] = group
    return kwargs, reference


def verify(kwargs, reference, rank, mode, world):
    output, dispatcher = moe(**kwargs)
    repeated, _ = moe(**kwargs)
    repeat_bitwise = torch.equal(output, repeated)
    if mode == "tp" and world > 2:
        torch.testing.assert_close(output.float(), repeated.float(), atol=0.01, rtol=0.02)
    elif not repeat_bitwise:
        raise AssertionError("Same-configuration repeat is not bitwise identical")
    torch.testing.assert_close(output.float(), reference, atol=0.01, rtol=0.02)
    error = (output.float() - reference).abs().max().item()
    print(
        "HIDREAM_MOE_ACCURACY rank=%d max_abs_error=%.8f repeat_bitwise=%s"
        % (rank, error, repeat_bitwise),
        flush=True,
    )
    for invalid in ({"top_k": 0}, {"top_k": 5}, {"dispatcher_type": "invalid"}):
        bad_kwargs = dict(kwargs, **invalid)
        try:
            moe(**bad_kwargs)
        except ParametersInvalid:
            print("HIDREAM_MOE_EXCEPTION rank=%d invalid=%s PASS" % (rank, invalid), flush=True)
        else:
            raise AssertionError("Invalid MoE configuration unexpectedly succeeded")
    return output, dispatcher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tp", "ep"), required=True)
    parser.add_argument("--tokens", type=int, default=16)
    args = parser.parse_args()
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    kwargs, reference = make_inputs(args.mode, device, rank, world, args.tokens)
    output, dispatcher = verify(kwargs, reference, rank, args.mode, world)
    finite = bool(torch.isfinite(output.float()).all().item())
    checksum = float(output.float().sum().item())
    print(
        "HIDREAM_MOE_RESULT mode=%s rank=%d world=%d dispatcher=%s shape=%s finite=%s checksum=%.6f"
        % (args.mode, rank, world, dispatcher, tuple(output.shape), finite, checksum),
        flush=True,
    )
    if not finite:
        raise RuntimeError("MoE output contains non-finite values")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

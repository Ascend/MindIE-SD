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

"""Single-operator latency benchmark for h3_vae_qkv_norm_rope."""

import argparse
import statistics
import time

import torch

HEADS = 32
HEAD_DIM = 64
ROTARY_DIM = 48
QKV_WIDTH = 3 * HEAD_DIM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=1797)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    import torch_npu  # noqa: F401
    import mindiesd  # noqa: F401

    torch.npu.set_device(args.device)
    generator = torch.Generator().manual_seed(20261202)
    qkv = torch.randn((args.batch, args.seq, HEADS, QKV_WIDTH), generator=generator).half().npu()
    cos = torch.rand((1, args.seq, 1, ROTARY_DIM), generator=generator).half().npu()
    sin = torch.rand((1, args.seq, 1, ROTARY_DIM), generator=generator).half().npu()
    op = torch.ops.mindiesd.h3_vae_qkv_norm_rope.default
    for copy_value in (False, True):
        for _ in range(args.warmup):
            op(qkv, cos, sin, 1e-5, copy_value)
        torch.npu.synchronize()
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            op(qkv, cos, sin, 1e-5, copy_value)
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        print(
            f"B={args.batch} S={args.seq} copy_value={int(copy_value)} "
            f"median_ms={statistics.median(samples):.5f} min_ms={min(samples):.5f}"
        )


if __name__ == "__main__":
    main()

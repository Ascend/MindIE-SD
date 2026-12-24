# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Two-rank eager test of joint and cached projections. See README for setup."""

import argparse
import os
from functools import partial

import torch
import torch.distributed as dist
import torch_npu

from mindiesd.layers.mla_prolog_no_absorb_mc2 import (
    is_available,
    mla_prolog_no_absorb_mc2,
    try_mla_prolog_no_absorb_mc2,
)


def reference(hidden, cos, sin, wa, wqa, wqb, wb, gamma_q, gamma_kv, prefix_rows, image_rows):
    """Torch golden for local [prefix, image] Q and global logical BSND K/V."""
    assert hidden.shape[0] == cos.shape[0] == sin.shape[0] == 2
    p = (prefix_rows + 1) // 2
    t = (image_rows + 1) // 2
    assert hidden.shape[1] == p + t

    def norm(x, gamma):
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + 1e-6) * gamma.float()).to(x.dtype)

    def rope(x):
        c, s = cos, sin
        while c.ndim < x.ndim:
            c, s = c.unsqueeze(-2), s.unsqueeze(-2)
        ev, od = x.float().unflatten(-1, (32, 2)).unbind(-1)
        return torch.stack((ev * c - od * s, od * c + ev * s), -1).flatten(-2).to(x.dtype)

    def gather_logical(x):
        prefix = x[:, :p].flatten(0, 1)[:prefix_rows]
        image = x[:, p:].flatten(0, 1)[:image_rows]
        return torch.cat((prefix, image))

    packed = torch.nn.functional.linear(hidden, wa)
    kv = norm(gather_logical(packed[..., :512]), gamma_kv)
    k_rope = gather_logical(rope(packed[..., 512:]))
    q = torch.nn.functional.linear(norm(torch.nn.functional.linear(hidden, wqa), gamma_q), wqb)
    q = q.unflatten(-1, (20, 256))
    q = torch.cat((q[..., :192], rope(q[..., 192:])), -1)
    kv = torch.nn.functional.linear(kv, wb).unflatten(-1, (20, 448))
    key = torch.cat((kv[..., :192], k_rope[:, None].expand(-1, 20, -1)), -1).unsqueeze(0)
    return q, key, kv[..., 192:].contiguous().unsqueeze(0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--small", action="store_true")
    modes.add_argument("--window-boundary", action="store_true", help="Run CP2 half-window regression shapes")
    parser.add_argument("--repeat", type=int, default=1)
    modes.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    windows = {
        # Exercise the half-window boundary and a multi-chunk transfer with a tail.
        "1": ((4, 453), (4, 455), (1024, 8191), (1024, 8192)),
        "9": ((4, 8188), (4, 8190)),
        "19": ((1024, 8135),),
    }
    window = os.getenv("HCCL_BUFFSIZE")
    if args.window_boundary and window not in windows:
        parser.error("--window-boundary requires HCCL_BUFFSIZE=1, 9 or 19")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_num_threads(4)

    dist.init_process_group("hccl")
    group = dist.new_group([0, 1])
    assert is_available()
    singleton = [dist.new_group([i]) for i in range(2)][rank] if args.small else None
    rng = torch.Generator().manual_seed(2243)

    def nd(x):
        return torch_npu.npu_format_cast(x.contiguous(), 2)

    def sample(shape, scale=1):
        return nd((torch.randn(shape, generator=rng) * scale).to(torch.bfloat16).to(f"npu:{rank}"))

    def check(x, y):
        worst = torch.zeros(2)
        for a, b in zip(x.flatten().split(1048576), y.flatten().split(1048576), strict=True):
            a, b = a.float(), b.float()
            torch.testing.assert_close(a, b, atol=0.018, rtol=0.018)
            diff = (a - b).abs()
            worst[0] = max(worst[0], diff.max())
            worst[1] = max(worst[1], (diff / (0.018 + 0.018 * b.abs())).max())
        return worst

    # 27 and 28 tiles straddle the local KV tail merge threshold.
    production = (
        (40, 2048),
        (40, 8192),
        (40, 6144),
        (39, 6120),
        (40, 3454),
        (40, 3584),
        (41, 2049),
        (1024, 8191),  # Largest odd joint row count forces a single wave.
    )
    cases = ((1, 2), (2, 1), (1024, 1)) if args.small else production
    if args.window_boundary:
        cases = windows[window]
    if args.profile:
        cases = production[:1]
    for p, t in cases:
        pc = (p + 1) // 2
        rows = pc + t
        h = sample((2, rows, 2048), 0.5)
        wa = sample((576, 2048), 2048**-0.5)
        wqa = sample((768, 2048), 2048**-0.5)
        wqb = sample((5120, 768), 768**-0.5)
        wb = sample((8960, 512), 512**-0.5)
        g, gq = sample((512,), 0.1) + 1, sample((768,), 0.1) + 1
        a = torch.randn((2, rows, 32), generator=rng).to(h.device)
        c, s = a.cos(), a.sin()
        q, k, v = reference(h, c, s, wa, wqa, wqb, wb, gq, g, p, 2 * t)

        for joint in (True, False):
            offset = 0 if joint else pc
            pk = None if joint else k[0, :p].clone()
            pv = None if joint else v[0, :p].clone()
            inputs = (h[rank, offset:], c[rank, offset:], s[rank, offset:], wa, g, wb, wqa, wqb, gq)
            if args.small and joint and p == 1:
                placeholder = nd(h.new_empty((p, 20, 256)))
                raw = (
                    inputs[0],
                    wa,
                    inputs[1],
                    inputs[2],
                    g,
                    wb,
                    placeholder,
                    placeholder,
                    wqa,
                    wqb,
                    gq,
                )
                name = group._get_backend(h.device).get_hccl_comm_name(rank)
                try:
                    torch.ops.mindiesd.mla_prolog_no_absorb_mc2(*map(nd, raw), name, 1 - rank, True)
                except RuntimeError as exc:
                    if "HCCL group rank mismatch" not in str(exc):
                        raise
                else:
                    raise AssertionError("swapped rank was accepted")
                # Exercise every input before a valid call on the same communicator.
                for index, tensor in enumerate(raw):
                    invalid = list(raw)
                    invalid[index] = tensor.bfloat16() if tensor.dtype == torch.float32 else tensor.float()
                    try:
                        torch.ops.mindiesd.mla_prolog_no_absorb_mc2(*map(nd, invalid), name, rank, True)
                    except RuntimeError as exc:
                        if "must have dtype" not in str(exc):
                            raise
                    else:
                        raise AssertionError(f"invalid dtype accepted for input {index}")
                print(f"PASS {len(raw)} invalid input dtypes rejected on rank={rank}", flush=True)
                single_name = singleton._get_backend(h.device).get_hccl_comm_name(0)
                try:
                    torch.ops.mindiesd.mla_prolog_no_absorb_mc2(*map(nd, raw), single_name, 0, True)
                except RuntimeError as exc:
                    if "Expected HCCL group size 2" not in str(exc):
                        raise
                else:
                    raise AssertionError("single-rank communicator was accepted")
                print(f"PASS swapped rank and singleton rejected on rank={rank}", flush=True)

            run = partial(
                mla_prolog_no_absorb_mc2,
                *inputs,
                group=group,
                prefix_len=p,
                prefix_k=pk,
                prefix_v=pv,
            )
            if args.small:
                actual = try_mla_prolog_no_absorb_mc2(
                    *inputs, group=group, prefix_len=p, local_tokens=t, prefix_k=pk, prefix_v=pv
                )
                assert actual is not None
            else:
                actual = run()
            for _ in range(args.repeat - 1):
                repeated = run()
                for got, first in zip(repeated, actual, strict=True):
                    assert torch.equal(got, first), "fixed-input output changed"
            expected = (q[rank : rank + 1, offset:], k, v)
            metrics = []
            for got, want in zip(actual, expected, strict=True):
                assert got.shape == want.shape and got.dtype == want.dtype
                metrics.append(check(got.cpu(), want.cpu()))
            if not joint:
                assert torch.equal(actual[1][0, :p], pk) and torch.equal(actual[2][0, :p], pv)
            worst = torch.stack(metrics).to(h.device)
            dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=group)
            if rank == 0:
                values = " ".join(
                    f"{label} abs={absolute:.8g} ratio={ratio:.8g}"
                    for label, (absolute, ratio) in zip("QKV", worst.cpu().tolist(), strict=True)
                )
                print(
                    f"PASS P={p} T={t} joint={joint} repeat={args.repeat} "
                    f"prefix_exact={'n/a' if joint else 'yes'} {values}",
                    flush=True,
                )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()

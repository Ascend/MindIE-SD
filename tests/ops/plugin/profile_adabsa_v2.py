# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
"""Measure adaBSA v2 with prepared bitmap or index tables on an allocated A2/A3 NPU."""

import argparse
import json
import math
import os
from functools import partial

import torch

if __package__:
    from .adabsa_v2_cases import BLOCK, encode_sparse_tables
else:
    from adabsa_v2_cases import BLOCK, encode_sparse_tables


CASES = {"legacy": (1, 0.5), "sparse": (8, 0.125), "dense": (8, 0.75)}
SEQ_LEN = 8192
DIM = 128


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-id", required=True, type=int, help="Assigned process-visible logical NPU ordinal.")
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--path", choices=["both", "bitmap", "index"], default="both")
    parser.add_argument(
        "--dtype",
        choices=["fp16", "mixed"],
        default="fp16",
        help="fp16: FP16 Q/K/V. mixed: BF16 Q/K and output, FP16 V.",
    )
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=100, help="Warm-up calls per path in Event mode.")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=20, help="Event samples per path per round.")
    parser.add_argument(
        "--single",
        action="store_true",
        help="Submit one call for msprof op. Run Event mode for accuracy.",
    )
    args = parser.parse_args()
    if args.device_id < 0 or args.warmup < 0 or args.rounds < 1 or args.iterations < 1:
        parser.error("device-id and warmup must be nonnegative; rounds and iterations must be positive")
    if args.single and (args.case == "all" or args.path == "both"):
        parser.error("--single requires one explicit --case and --path")
    return args


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def make_case(case, dtype, seed):
    heads, probability = CASES[case]
    blocks = SEQ_LEN // BLOCK
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand((1, heads, blocks, blocks), generator=generator)
    # Use full 128-token blocks and even, nonempty prefixes for the v2 cube/softmax path.
    counts = (scores > 1 - probability).sum(-1, keepdim=True).clamp_min(2)
    counts -= counts % 2
    active = torch.arange(blocks) < counts
    keep = torch.zeros_like(active).scatter_(-1, scores.argsort(-1, descending=True), active)
    bitmap, indices, counts = encode_sparse_tables(keep)
    q_dtype = torch.bfloat16 if dtype == "mixed" else torch.float16
    shape = (1, heads, SEQ_LEN, DIM)
    qkv = tuple(torch.randn(shape, generator=generator).to(t) for t in (q_dtype, q_dtype, torch.float16))
    return qkv, keep, bitmap, indices, counts


def sampled_reference(qkv, keep, rows):
    query, key, value = qkv
    expected = torch.empty((1, query.size(1), len(rows), DIM))
    for head in range(query.size(1)):
        for dst, row in enumerate(rows):
            selected = keep[0, head, row // BLOCK].repeat_interleave(BLOCK)
            keys = key[0, head, selected].float()
            values = value[0, head, selected].float()
            scores = keys @ query[0, head, row].float() * DIM**-0.5
            expected[0, head, dst] = scores.softmax(0) @ values
    return expected


def check_outputs(case, calls, qkv, keep, rows=None):
    if rows is None:
        rows = [0, SEQ_LEN // 2, SEQ_LEN - 1]
    expected = sampled_reference(qkv, keep, rows)
    first = None
    for name, call in calls.items():
        out = call().cpu()
        if out.shape != qkv[0].shape or out.dtype != qkv[0].dtype:
            raise ValueError(f"{name}: unexpected shape or dtype: {out.shape}, {out.dtype}")
        if not torch.isfinite(out).all() or not torch.count_nonzero(out):
            raise ValueError(f"{name}: non-finite or all-zero output for nonempty attention rows")
        errors = (out[:, :, rows].float() - expected).abs() / expected.abs().clamp_min(1)
        max_error, mean_error = errors.max().item(), errors.mean().item()
        report(
            case=case,
            path=name,
            shape=list(out.shape),
            sampled_query_rows=rows,
            sampled_elements=errors.numel(),
            max_scaled_error=max_error,
            mean_scaled_error=mean_error,
        )
        if max_error > 2**-6 or mean_error > 2**-7:
            raise ValueError(f"{name}: sampled CPU reference mismatch: max={max_error}, mean={mean_error}")
        if first is not None:
            torch.testing.assert_close(out, first, rtol=2**-6, atol=2**-6)
        first = out


def event_samples(call, iterations):
    pairs = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(iterations)]
    for start, end in pairs:
        start.record()
        call()
        end.record()
    torch.npu.synchronize()
    samples = [start.elapsed_time(end) * 1000 for start, end in pairs]
    if any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError(f"Invalid NPU Event duration in microseconds: {samples}")
    return samples


def make_calls(paths, device, qkv, bitmap, indices, counts):
    tensors = tuple(x.to(device) for x in qkv)
    tables = {"bitmap": bitmap, "index": indices}
    device_counts = counts.to(device)
    return {
        name: partial(
            torch.ops.mindiesd.ada_block_sparse_attention,
            *tensors,
            tables[name].to(device),
            device_counts,
            input_layout="BNSD",
            sparse_size=BLOCK,
            num_heads=qkv[0].size(1),
            num_key_value_heads=qkv[1].size(1),
            scale_value=DIM**-0.5,
            causal=False,
        )
        for name in paths
    }


def measure(case, paths, args, device):
    qkv, keep, bitmap, indices, counts = make_case(case, args.dtype, args.seed)
    calls = make_calls(paths, device, qkv, bitmap, indices, counts)
    torch.npu.synchronize()
    report(
        case=case,
        shape=list(qkv[0].shape),
        selected=counts.sum().item(),
        possible=keep.numel(),
        min_count=counts.min().item(),
        max_count=counts.max().item(),
        bitmap_width=bitmap.size(-1),
        index_capacity=indices.size(-1),
    )
    if args.single:
        calls[args.path]()
        torch.npu.synchronize()
        return
    check_outputs(case, calls, qkv, keep)
    for _ in range(args.warmup):
        for call in calls.values():
            call()
    torch.npu.synchronize()
    totals = dict.fromkeys(paths, 0.0)
    for index in range(args.rounds):
        for name in paths if index % 2 == 0 else reversed(paths):
            samples = event_samples(calls[name], args.iterations)
            totals[name] += sum(samples)
            report(case=case, path=name, round=index + 1, event_us=samples)
    n = args.rounds * args.iterations
    report(
        case=case,
        samples_per_path=n,
        event_mean_us={name: total / n for name, total in totals.items()},
    )


def bind_device(args):
    import torch_npu

    from mindiesd.layers.register_ops import _load_mindie_ops_library

    npu, device_id = torch_npu.npu, args.device_id
    if not npu.is_available() or not 0 <= device_id < npu.device_count():
        raise ValueError(f"Allocated logical NPU {device_id} is unavailable")
    npu.set_device(device_id)
    soc = npu.get_soc_version()
    if npu.current_device() != device_id or not (220 <= soc <= 225 or 250 <= soc <= 256):
        raise ValueError(f"Expected allocated 910B/910C, got logical NPU {npu.current_device()}, SoC {soc}")
    _load_mindie_ops_library()
    report(
        **vars(args),
        chip=npu.get_device_name(device_id),
        soc=soc,
        visibility=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        torch_version=torch.__version__,
        torch_npu_version=torch_npu.__version__,
    )
    return torch.device(f"npu:{device_id}")


def main():
    args = parse_args()
    device = bind_device(args)
    paths = ["bitmap", "index"] if args.path == "both" else [args.path]
    with torch.inference_mode():
        for case in CASES if args.case == "all" else [args.case]:
            measure(case, paths, args, device)


if __name__ == "__main__":
    main()

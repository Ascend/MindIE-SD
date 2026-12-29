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

"""Real HCCL validation of reduced random-weight HiDream-style MoE layers.

This is a structural layer test. It does not load a checkpoint or generate an image.
Use --plan-only to inspect the matrix without importing torch or initializing NPU.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

UPSTREAM_REVISION = "5f92bab45f1dfb1e794ee357286a5b837eaf4400"
UPSTREAM_URL = "https://github.com/HiDream-ai/HiDream-I1/tree/" + UPSTREAM_REVISION
PROFILES = (
    {"name": "hidream-source-default-reduced", "experts": 4, "top_k": 2, "hidden": 128},
    {"name": "hidream-like-low-fanout-reduced", "experts": 8, "top_k": 1, "hidden": 256},
)
TOLERANCES = {"bfloat16": {"rtol": 0.03, "atol": 0.002}, "float16": {"rtol": 0.005, "atol": 0.0005}}


def intermediate_width(hidden_dim):
    width = int(2 * hidden_dim / 3)
    return ((width + 255) // 256) * 256


def make_plan():
    profiles = []
    for profile in PROFILES:
        profiles.append(
            {
                **profile,
                "intermediate": intermediate_width(4 * profile["hidden"]),
                "shared_intermediate": intermediate_width(2 * profile["hidden"]),
            }
        )
    return {
        "scope": "reduced random-weight MoE structural layers; no checkpoint or end-to-end image test",
        "upstream_url": UPSTREAM_URL,
        "source_defaults": {
            "hidden": 2560,
            "experts": 4,
            "top_k": 2,
            "intermediate": 6912,
            "shared_intermediate": 3584,
        },
        "profiles": profiles,
        "world_sizes": [2, 4],
        "dtypes": list(TOLERANCES),
        "modes": ["ep-static", "ep-dynamic", "ep-auto", "tp-static"],
        "layouts": ["replicated T=7", "sharded local T=3"],
        "routing": "HiDream softmax raw top-k via custom_routing_function, without renormalization",
        "references": [
            "independent CPU staged BF16/FP16",
            "independent CPU FP32",
            "single NPU full weights",
        ],
        "extra_routes": [
            "native normalized softmax",
            "native grouped sigmoid",
            "skewed zero-split EP",
        ],
        "tolerances": TOLERANCES,
        "seed": 20261010,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--case-limit", type=int, default=0, help="Debug only; 0 runs the full matrix"
    )
    return parser.parse_args()


def load_runtime():
    import torch
    import torch.distributed as dist
    import torch_npu
    from torch.nn import functional

    from mindiesd import fused_moe
    from mindiesd.layers.moe.experts_selector import select_experts
    from mindiesd.layers.moe.moe_context import get_moe_comm_type
    from mindiesd.layers.moe.moe_dataclass import MoERoutingInput
    from mindiesd.utils import ParametersInvalid

    return {
        "torch": torch,
        "dist": dist,
        "functional": functional,
        "torch_npu": torch_npu,
        "fused_moe": fused_moe,
        "select_experts": select_experts,
        "MoERoutingInput": MoERoutingInput,
        "ParametersInvalid": ParametersInvalid,
        "get_moe_comm_type": get_moe_comm_type,
    }


def make_data(runtime, profile, dtype_name, tokens, skew=False):
    torch = runtime["torch"]
    dtype = getattr(torch, dtype_name)
    hidden, experts = profile["hidden"], profile["experts"]
    inter = intermediate_width(4 * hidden)
    shared_inter = intermediate_width(2 * hidden)
    generator = torch.Generator(device="cpu").manual_seed(20261010 + hidden + tokens)

    def random(shape, scale):
        return (torch.randn(shape, generator=generator) * scale).to(dtype)

    x = random((tokens, hidden), 0.5)
    gate = random((hidden, experts), 1 / math.sqrt(hidden))
    logits = (x.float() @ gate.float()).to(dtype)
    if skew:
        logits[:] = torch.arange(experts, dtype=torch.float32).mul(-2).to(dtype)
    return {
        "x": x,
        "logits": logits,
        "w13": random((experts, hidden, 2 * inter), 1 / math.sqrt(hidden)),
        "w2": random((experts, inter, hidden), 1 / math.sqrt(inter)),
        "shared13": random((hidden, 2 * shared_inter), 1 / math.sqrt(hidden)),
        "shared2": random((shared_inter, hidden), 1 / math.sqrt(shared_inter)),
    }


def cpu_routing(runtime, logits, top_k, normalized=False):
    weights, ids = logits.softmax(dim=-1).topk(top_k, dim=-1, sorted=False)
    weights = weights.to(logits.dtype)
    if normalized:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids.to(runtime["torch"].int32)


def cpu_reference(runtime, data, top_k, staged=False):
    torch, functional = runtime["torch"], runtime["functional"]
    dtype = data["x"].dtype if staged else torch.float32
    x = data["x"].to(dtype)
    weights, ids = cpu_routing(runtime, data["logits"].to(dtype), top_k)
    expanded = x[:, None, :].expand(-1, top_k, -1).reshape(-1, x.shape[-1])
    expert_out = torch.zeros_like(expanded)
    for expert in range(data["w13"].shape[0]):
        selected = ids.reshape(-1) == expert
        if not selected.any():
            continue
        gate, up = (expanded[selected] @ data["w13"][expert].to(dtype)).chunk(2, dim=-1)
        expert_out[selected] = (functional.silu(gate) * up) @ data["w2"][expert].to(dtype)
    out = (expert_out.reshape(len(x), top_k, -1) * weights.to(dtype).unsqueeze(-1)).sum(1)
    gate, up = (x @ data["shared13"].to(dtype)).chunk(2, dim=-1)
    shared = (functional.silu(gate) * up) @ data["shared2"].to(dtype)
    return out, out + shared


def make_custom_router(runtime, records):
    torch = runtime["torch"]

    def router(hidden_states, gating_output, topk, renormalize):
        weights, ids = gating_output.softmax(dim=-1).topk(topk, dim=-1, sorted=False)
        records.append(
            {
                "weights": weights.detach().cpu(),
                "ids": ids.detach().cpu().to(torch.int32),
                "logits": gating_output.detach().cpu(),
            }
        )
        return weights, ids

    return router


def weight_shards(runtime, data, mode, rank, world):
    torch = runtime["torch"]
    if mode.startswith("ep"):
        experts = data["w13"].shape[0] // world
        return data["w13"][rank * experts : (rank + 1) * experts], data["w2"][
            rank * experts : (rank + 1) * experts
        ]
    inter = data["w2"].shape[1]
    chunk = inter // world
    start, end = rank * chunk, (rank + 1) * chunk
    local13 = torch.cat(
        (data["w13"][:, :, start:end], data["w13"][:, :, inter + start : inter + end]), dim=-1
    )
    return local13, data["w2"][:, start:end, :]


@contextmanager
def collective_trace(dist):
    records, originals = [], {}
    names = ("all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single")

    def wrapped(name, original):
        def call(*args, **kwargs):
            tensor = args[0]
            entry = {"op": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            if name == "all_to_all_single":
                entry.update(
                    {
                        "output_splits": kwargs.get("output_split_sizes"),
                        "input_splits": kwargs.get("input_split_sizes"),
                    }
                )
            records.append(entry)
            return original(*args, **kwargs)

        return call

    for name in names:
        originals[name] = getattr(dist, name)
        setattr(dist, name, wrapped(name, originals[name]))
    try:
        yield records
    finally:
        for name, original in originals.items():
            setattr(dist, name, original)


def compare(runtime, actual, expected, dtype_name):
    torch = runtime["torch"]
    actual, expected = actual.float().cpu(), expected.float().cpu()
    torch.testing.assert_close(actual, expected, **TOLERANCES[dtype_name])
    difference = actual - expected
    return {
        "max_abs": float(difference.abs().max()),
        "relative_l2": float(difference.norm() / expected.norm().clamp_min(1e-12)),
        **TOLERANCES[dtype_name],
    }


def tensor_hash(runtime, tensor):
    raw = tensor.contiguous().view(dtype=runtime["torch"].uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def verify_router(runtime, records, top_k, dtype_name):
    torch = runtime["torch"]
    counts = []
    for record in records:
        logits = record["logits"].float()
        scores = logits.softmax(dim=-1)
        actual_ids = record["ids"].long()
        actual_weights = record["weights"].float()
        valid_count = record.get("valid_token_count", logits.shape[0])
        valid_rows = torch.arange(valid_count)
        padded_rows = logits.shape[0] - valid_rows.numel()
        for row in range(logits.shape[0]):
            assert actual_ids[row].unique().numel() == top_k
            expected_topk = scores[row].topk(top_k, dim=-1)
            expected_scores = expected_topk.values.sort().values
            row_scores = scores[row].gather(0, actual_ids[row])
            actual_scores_sorted = row_scores.sort().values
            torch.testing.assert_close(actual_scores_sorted, expected_scores, rtol=0.0, atol=1e-6)
            kth = expected_topk.values[-1]
            tie_count = torch.isclose(scores[row], kth, rtol=0.0, atol=1e-6).sum()
            if tie_count == 1:
                expected_ids = expected_topk.indices.sort().values
                actual_sorted = actual_ids[row].sort().values
                assert torch.equal(actual_sorted, expected_ids), (row, actual_sorted, expected_ids)
            expected_weights = row_scores.to(actual_weights.dtype)
            compare(runtime, actual_weights[row], expected_weights, dtype_name)
        counts.append(
            {
                "tokens": int(valid_rows.numel()),
                "padded_rows": int(padded_rows),
                "weight_sum_min": float(actual_weights[valid_rows].sum(1).min())
                if valid_rows.numel()
                else 0.0,
                "weight_sum_max": float(actual_weights[valid_rows].sum(1).max())
                if valid_rows.numel()
                else 0.0,
                "expert_counts": torch.bincount(
                    actual_ids[valid_rows].flatten(), minlength=logits.shape[1]
                ).tolist(),
            }
        )
    return counts


def expected_dispatcher(mode, top_k, world):
    if mode == "ep-auto":
        return "dynamic" if top_k < world else "static"
    return mode.split("-")[1]


def validate_collectives(
    mode,
    sharded,
    trace,
    dispatcher,
    skew=False,
    profile=None,
    rank=0,
    world=1,
    tokens=0,
    routing_records=None,
):
    names = [item["op"] for item in trace]
    if dispatcher == "dynamic":
        all_to_alls = [item for item in trace if item["op"] == "all_to_all_single"]
        assert len(all_to_alls) == 2, names
        for item in all_to_alls:
            assert item["input_splits"] is not None and item["output_splits"] is not None
        if skew:
            dispatch_op, combine_op = all_to_alls
            assert combine_op["input_splits"] == dispatch_op["output_splits"], (
                dispatch_op,
                combine_op,
            )
            assert combine_op["output_splits"] == dispatch_op["input_splits"], (
                dispatch_op,
                combine_op,
            )
            experts_per_rank = profile["experts"] // world
            top_k = profile["top_k"]
            active_ranks = {expert // experts_per_rank for expert in range(top_k)}
            input_splits = list(dispatch_op["input_splits"])
            output_splits = list(dispatch_op["output_splits"])
            assert len(input_splits) == world and len(output_splits) == world, (
                input_splits,
                output_splits,
            )
            if sharded:
                padded_per_rank = [0] * world
            else:
                shard_tokens = (tokens + world - 1) // world
                padded_per_rank = [
                    shard_tokens - max(0, min(shard_tokens, tokens - src * shard_tokens))
                    for src in range(world)
                ]
            if padded_per_rank[rank] == 0:
                for dst in range(world):
                    if dst not in active_ranks:
                        assert input_splits[dst] == 0, (rank, dst, input_splits)
                    else:
                        assert input_splits[dst] > 0, (rank, dst, input_splits)
            else:
                non_active_sent = sum(
                    input_splits[dst] for dst in range(world) if dst not in active_ranks
                )
                assert non_active_sent <= padded_per_rank[rank] * top_k, (
                    rank,
                    padded_per_rank[rank],
                    input_splits,
                )
                if routing_records:
                    ids = routing_records[0]["ids"].long().reshape(-1)
                    expected_send = [
                        int(((ids // experts_per_rank) == dst).sum().item())
                        for dst in range(world)
                    ]
                    assert input_splits == expected_send, (rank, input_splits, expected_send)
            if rank not in active_ranks:
                for src in range(world):
                    if padded_per_rank[src] == 0:
                        assert output_splits[src] == 0, (rank, src, output_splits)
                    else:
                        assert output_splits[src] <= padded_per_rank[src] * top_k, (
                            rank,
                            src,
                            padded_per_rank[src],
                            output_splits,
                        )
            else:
                for src in range(world):
                    assert output_splits[src] > 0, (rank, src, output_splits)
            assert any(split == 0 for split in input_splits + output_splits), (
                rank,
                input_splits,
                output_splits,
            )
    elif sharded:
        assert names.count("all_gather_into_tensor") == 2, names
        assert names.count("reduce_scatter_tensor") == 1, names
    else:
        assert names.count("all_reduce") == 1, names


def dense_baseline(runtime, data, profile, records):
    torch = runtime["torch"]
    device_data = {key: value.npu() for key, value in data.items()}
    out = runtime["fused_moe"](
        device_data["x"],
        device_data["logits"],
        profile["experts"],
        profile["top_k"],
        device_data["w13"],
        device_data["w2"],
        dispatcher_type="static",
        reduce_routed_out=False,
        custom_routing_function=make_custom_router(runtime, records),
    )
    torch.npu.synchronize()
    return out.cpu()


def distributed_forward(runtime, data, profile, mode, sharded, rank, world, records):
    torch, dist = runtime["torch"], runtime["dist"]
    local13, local2 = weight_shards(runtime, data, mode, rank, world)
    tokens = len(data["x"])
    part = (
        slice(rank * (tokens // world), (rank + 1) * (tokens // world)) if sharded else slice(None)
    )
    x, logits = data["x"][part].contiguous().npu(), data["logits"][part].contiguous().npu()
    kwargs = {"ep_group" if mode.startswith("ep") else "tp_group": dist.group.WORLD}
    dispatcher = None if mode == "ep-auto" else mode.split("-")[1]
    begin = time.perf_counter()
    with collective_trace(dist) as trace:
        out, resolved = runtime["fused_moe"](
            x,
            logits,
            profile["experts"],
            profile["top_k"],
            local13.contiguous().npu(),
            local2.contiguous().npu(),
            dispatcher_type=dispatcher,
            inputs_sharded=sharded,
            return_dispatcher_type=True,
            custom_routing_function=make_custom_router(runtime, records),
            **kwargs,
        )
    torch.npu.synchronize()
    if resolved == "dynamic" and not sharded:
        shard_tokens = (tokens + world - 1) // world
        valid_token_count = max(0, min(shard_tokens, tokens - rank * shard_tokens))
        for record in records:
            record["valid_token_count"] = valid_token_count
    elapsed = time.perf_counter() - begin
    gate, up = (x @ data["shared13"].npu()).chunk(2, dim=-1)
    shared = (runtime["functional"].silu(gate) * up) @ data["shared2"].npu()
    return out.cpu(), (out + shared).cpu(), resolved, trace, elapsed, part


def run_case(runtime, profile, dtype_name, mode, sharded, rank, world, skew=False):
    torch = runtime["torch"]
    data = make_data(runtime, profile, dtype_name, 3 * world if sharded else 7, skew)
    reference, combined_reference = cpu_reference(runtime, data, profile["top_k"])
    staged, staged_combined = cpu_reference(runtime, data, profile["top_k"], staged=True)
    baseline_records = []
    baseline = dense_baseline(runtime, data, profile, baseline_records)
    baseline_error = compare(runtime, baseline, reference, dtype_name)
    outputs = []
    routing_runs = []
    for _ in range(2):
        routing_records = []
        outputs.append(
            distributed_forward(runtime, data, profile, mode, sharded, rank, world, routing_records)
        )
        verify_router(runtime, routing_records, profile["top_k"], dtype_name)
        routing_runs.append(routing_records)
    actual, combined, dispatcher, trace, elapsed, part = outputs[0]
    assert dispatcher == expected_dispatcher(mode, profile["top_k"], world)
    repeat_error = compare(runtime, actual, outputs[1][0], dtype_name)
    validate_collectives(
        mode,
        sharded,
        trace,
        dispatcher,
        skew=skew,
        profile=profile,
        rank=rank,
        world=world,
        tokens=len(data["x"]),
        routing_records=routing_runs[0],
    )
    return {
        "status": "PASS",
        "profile": profile["name"],
        "dtype": dtype_name,
        "mode": mode,
        "sharded": sharded,
        "skewed": skew,
        "resolved_dispatcher": dispatcher,
        "shape": list(actual.shape),
        "dtype_out": str(actual.dtype),
        "seconds": elapsed,
        "repeat_bitwise_equal": torch.equal(actual, outputs[1][0]),
        "repeat_error": repeat_error,
        "output_sha256": tensor_hash(runtime, actual),
        "cpu_fp32_error": compare(runtime, actual, reference[part], dtype_name),
        "cpu_staged_error": compare(runtime, actual, staged[part], dtype_name),
        "single_rank_error": compare(runtime, actual, baseline[part], dtype_name),
        "routed_shared_cpu_fp32_error": compare(
            runtime, combined, combined_reference[part], dtype_name
        ),
        "routed_shared_cpu_staged_error": compare(
            runtime, combined, staged_combined[part], dtype_name
        ),
        "baseline_cpu_error": baseline_error,
        "collectives": trace,
        "routing": verify_router(runtime, routing_records, profile["top_k"], dtype_name),
    }


def native_route_reference(runtime, logits, top_k, grouped):
    torch = runtime["torch"]
    scores = logits.float().sigmoid() if grouped else logits.float().softmax(-1)
    if grouped:
        grouped_scores = scores.reshape(len(logits), 2, 4)
        groups = grouped_scores.topk(2, dim=-1).values.sum(-1).topk(1, dim=-1).indices
        mask = torch.zeros((len(logits), 2), dtype=torch.bool).scatter_(1, groups, True)
        scores = scores.masked_fill(~mask.repeat_interleave(4, dim=1), float("-inf"))
    weights, ids = scores.topk(top_k, dim=-1)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return (weights * (0.5 if grouped else 1.0)).to(logits.dtype), ids.to(torch.int32)


def run_native_routes(runtime):
    torch = runtime["torch"]
    results = []
    for dtype_name in TOLERANCES:
        dtype = getattr(torch, dtype_name)
        logits = torch.tensor([[1, 4, 3, 2, 7, 5, 0, 6], [8, 2, 6, 1, 5, 3, 7, 4]], dtype=dtype)
        for grouped in (False, True):
            kwargs = (
                {
                    "norm_type": 1,
                    "group_count": 2,
                    "group_select_mode": 1,
                    "routed_scaling_factor": 0.5,
                }
                if grouped
                else {"renormalize": True}
            )
            request = runtime["MoERoutingInput"](
                hidden_states=torch.zeros(2, 128, dtype=dtype).npu(),
                router_logits=logits.npu(),
                top_k=2,
                **kwargs,
            )
            weights, ids = runtime["select_experts"](request)
            expected_weights, expected_ids = native_route_reference(runtime, logits, 2, grouped)
            order, expected_order = ids.cpu().argsort(-1), expected_ids.argsort(-1)
            assert torch.equal(ids.cpu().gather(1, order), expected_ids.gather(1, expected_order))
            result = compare(
                runtime,
                weights.cpu().gather(1, order),
                expected_weights.gather(1, expected_order),
                dtype_name,
            )
            results.append(
                {"status": "PASS", "dtype": dtype_name, "grouped_sigmoid": grouped, "error": result}
            )
    return results


def run_exceptions(runtime, rank, world):
    dist = runtime["dist"]
    profile = PROFILES[0]
    data = make_data(runtime, profile, "bfloat16", 3 * world)
    w13, w2 = weight_shards(runtime, data, "ep-static", rank, world)
    base = {
        "hidden_states": data["x"].npu(),
        "router_logits": data["logits"].npu(),
        "num_experts": 4,
        "top_k": 2,
        "w13_weight": w13.npu(),
        "w2_weight": w2.npu(),
        "ep_group": dist.group.WORLD,
        "dispatcher_type": "static",
    }
    cases = [
        ("dynamic_without_ep", {"ep_group": None, "dispatcher_type": "dynamic"}),
        ("invalid_topk", {"top_k": 5}),
        (
            "experts_not_divisible",
            {"num_experts": 5, "router_logits": data["logits"][:, :1].repeat(1, 5).npu()},
        ),
        ("invalid_hidden_shape", {"hidden_states": data["x"][:, :-1].npu()}),
        ("invalid_routing_method", {"routing_method": "invalid"}),
        ("invalid_grouping", {"group_count": 3}),
        (
            "invalid_local_dynamic_partition",
            {
                "dispatcher_type": "dynamic",
                "w13_weight": data["w13"][:1].npu(),
                "w2_weight": data["w2"][:1].npu(),
            },
        ),
    ]
    results = []
    for name, changes in cases:
        if name == "invalid_local_dynamic_partition" and world == 4:
            changes = {
                **changes,
                "w13_weight": data["w13"][:2].npu(),
                "w2_weight": data["w2"][:2].npu(),
            }
        dist.barrier()
        with collective_trace(dist) as trace:
            try:
                runtime["fused_moe"](**{**base, **changes})
            except runtime["ParametersInvalid"] as error:
                results.append(
                    {
                        "name": name,
                        "status": "PASS",
                        "exception": type(error).__name__,
                        "message": str(error),
                    }
                )
            else:
                raise AssertionError("Expected ParametersInvalid: " + name)
        assert not trace, trace
    dist.barrier()
    return results


def case_matrix(world):
    cases = []
    for profile in PROFILES:
        for dtype in TOLERANCES:
            for mode in ("ep-static", "ep-dynamic", "ep-auto", "tp-static"):
                for sharded in (False, True):
                    cases.append((profile, dtype, mode, sharded, False))
    for mode in ("ep-static", "ep-dynamic"):
        for sharded in (False, True):
            cases.append((PROFILES[1], "bfloat16", mode, sharded, True))
    return cases


def save_report(args, report, rank):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / ("rank-%d.json" % rank)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"rank": rank, "status": report["status"], "report": str(path)}, ensure_ascii=False
        ),
        flush=True,
    )


def make_report(runtime, rank, world, local_rank):
    torch = runtime["torch"]
    return {
        "status": "RUNNING",
        "rank": rank,
        "world_size": world,
        "local_rank": local_rank,
        "torch": torch.__version__,
        "torch_npu": runtime["torch_npu"].__version__,
        "source_file": runtime["fused_moe"].__code__.co_filename,
        "plan": make_plan(),
        "cases": [],
        "native_routes": [],
        "exceptions": [],
    }


def run_matrix(runtime, args, report, rank, world):
    dist = runtime["dist"]
    matrix = case_matrix(world)
    if args.case_limit:
        matrix = matrix[: args.case_limit]
        report["partial_debug_run"] = True
    summary_keys = (
        "status",
        "profile",
        "dtype",
        "mode",
        "sharded",
        "skewed",
        "resolved_dispatcher",
        "seconds",
    )
    for profile, dtype, mode, sharded, skew in matrix:
        dist.barrier()
        result = run_case(runtime, profile, dtype, mode, sharded, rank, world, skew)
        report["cases"].append(result)
        print(json.dumps({"rank": rank, **{key: result[key] for key in summary_keys}}), flush=True)


def execute(args):
    runtime = load_runtime()
    torch, dist = runtime["torch"], runtime["dist"]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world not in (2, 4):
        raise ValueError("This matrix requires world size 2 or 4")
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    report = make_report(runtime, rank, world, local_rank)
    try:
        report["native_routes"] = run_native_routes(runtime)
        run_matrix(runtime, args, report, rank, world)
        report["exceptions"] = run_exceptions(runtime, rank, world)
        report["status"] = "PASS"
        dist.barrier()
    except Exception as error:
        report.update({"status": "FAIL", "error": type(error).__name__ + ": " + str(error)})
        raise
    finally:
        save_report(args, report, rank)
        dist.destroy_process_group()


def main():
    args = parse_args()
    if args.plan_only:
        print(json.dumps(make_plan(), ensure_ascii=False, indent=2))
        return
    if args.output_dir is None:
        raise ValueError("--output-dir is required for device runs")
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    execute(args)


if __name__ == "__main__":
    main()

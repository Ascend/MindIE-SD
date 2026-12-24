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

"""Linux/Ascend EPLB integration harness. Launch with torchrun; scheduler is external.

A2A/AG/EX select scheduler algorithms. All modes use the same arbitrary-layout
all-to-all forward fixture. This is an EP integration fixture, not a model test.
No scheduler is started by this script. EPLB_AUTH_KEY must be in the environment.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from multicard_support import (
    finalize_and_write_reports,
    require,
    tensors_bitwise_equal,
    timing_summary,
    validate_layout,
    write_json,
)

from mindiesd.eplb.collector import ExpertLoadCollector  # noqa: E402
from mindiesd.eplb.dispatcher import DynamicDispatcher  # noqa: E402
from mindiesd.eplb.task_manager import construct_expert_info_transfer_pool  # noqa: E402


def tensor_hash(tensor):
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def compare(actual, expected, tolerance):
    diff = actual.float() - expected.float()
    finite = bool(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item())
    return {
        "passed": finite and torch.allclose(actual, expected, rtol=tolerance, atol=tolerance),
        "bitwise": tensors_bitwise_equal(actual, expected),
        "max_abs": float(diff.abs().max().item()),
        "relative_l2": float((diff.norm() / expected.float().norm().clamp_min(1e-12)).item()),
        "actual_sha256": tensor_hash(actual),
        "expected_sha256": tensor_hash(expected),
        "rtol": tolerance,
        "atol": tolerance,
    }


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["A2A", "AG", "EX"], default="A2A")
    parser.add_argument("--expert-num", type=int, default=8)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=256)
    parser.add_argument("--tokens-per-rank", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--lb-interval", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scheduler-host", default="127.0.0.1")
    parser.add_argument("--scheduler-port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--seed", type=int, default=270)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sync-diagnostic", action="store_true")
    args = parser.parse_args()
    require(args.repeats >= 3 and args.warmup >= 1, "warmup>=1 and repeats>=3 required")
    require(args.layers >= 1 and args.lb_interval >= 1, "positive layers/interval required")
    require(args.tokens_per_rank >= 128, "at least 128 tokens required to exercise EX threshold")
    require(args.top_k == 2, "this drift fixture requires top_k=2")
    world_size = int(os.environ["WORLD_SIZE"])
    require(
        args.expert_num >= 8 and args.expert_num % world_size == 0,
        "expert divisibility",
    )
    require(
        args.expert_num // world_size >= args.top_k,
        "experts per rank must be at least top_k",
    )
    require(bool(os.environ.get("EPLB_AUTH_KEY", "").strip()), "EPLB_AUTH_KEY must be non-empty")
    return args


def initialize(args):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout))
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    require(
        args.expert_num // args.world_size >= args.top_k,
        "experts per rank must be at least top_k",
    )
    args.device = torch.device("npu", local_rank)
    args.torch_dtype = getattr(torch, args.dtype)
    args.tolerance = 2e-3 if args.dtype == "float16" else 1e-2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch_npu.npu.config.allow_internal_format = False
    return args


class FixtureLayer(nn.Module):  # pylint: disable=abstract-method
    def __init__(self, args, index):
        super().__init__()
        generator = torch.Generator().manual_seed(args.seed + index)
        shape1 = (args.expert_num, args.hidden_size, args.intermediate_size * 2)
        shape2 = (args.expert_num, args.intermediate_size, args.hidden_size)
        self.full_weight1 = (torch.randn(shape1, generator=generator) / args.hidden_size**0.5).to(
            args.torch_dtype
        )
        self.full_weight2 = (
            torch.randn(shape2, generator=generator) / args.intermediate_size**0.5
        ).to(args.torch_dtype)
        self.dispatcher = DynamicDispatcher(
            args.expert_num, self.full_weight1, self.full_weight2, args.rank, args.world_size
        ).to(args.device)
        self.expert_load_collector = ExpertLoadCollector(args.expert_num, args.lb_interval).to(
            args.device
        )
        width = args.expert_num // args.world_size
        self.initial_layout = list(range(args.rank * width, (args.rank + 1) * width))
        self.active_layout = self.initial_layout.copy()
        self.active_weight1 = self.full_weight1[self.initial_layout].to(args.device)
        self.active_weight2 = self.full_weight2[self.initial_layout].to(args.device)
        self.off_weight1 = self.active_weight1.clone()
        self.off_weight2 = self.active_weight2.clone()
        self.profile_snapshots = []
        self.update_applied = 0
        self.dispatch_calls = 0
        original = self.expert_load_collector.get_expert_load

        def read_profile():
            value = original()
            self.profile_snapshots.append(value.clone().tolist())
            return value

        self.expert_load_collector.get_expert_load = read_profile


def global_ready(value, args):
    ready = torch.tensor([int(value)], device=args.device, dtype=torch.int32)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    return ready.item() == 1


def wait_worker(model, args):
    deadline = time.monotonic() + args.timeout
    while True:
        installed = all(layer.expert_load_collector.task_transfer is not None for layer in model)
        if global_ready(installed, args):
            return
        require(time.monotonic() < deadline, "worker did not install profile transfer")
        time.sleep(0.02)


def layouts_for(layer, enabled, args):
    local = layer.active_layout if enabled else layer.initial_layout
    gathered = [None] * args.world_size
    dist.all_gather_object(gathered, local)
    validate_layout(gathered, args.expert_num)
    return gathered


def owner_and_slot(layouts, ids, device):
    expert_num = sum(len(layout) for layout in layouts)
    owner = torch.empty(expert_num, device=device, dtype=torch.int64)
    slot = torch.empty_like(owner)
    for rank, layout in enumerate(layouts):
        index = torch.tensor(layout, device=device, dtype=torch.int64)
        owner[index] = rank
        slot[index] = torch.arange(len(layout), device=device)
    return owner[ids], slot


def exchange_counts(send_counts, args):
    counts = torch.tensor(send_counts, device=args.device, dtype=torch.int64)
    result = torch.empty_like(counts)
    dist.all_to_all_single(result, counts)
    return result.cpu().tolist()


def exchange(tensor, send_counts, recv_counts):
    shape = (sum(recv_counts), *tensor.shape[1:])
    output = torch.empty(shape, device=tensor.device, dtype=tensor.dtype)
    dist.all_to_all_single(
        output, tensor.contiguous(), output_split_sizes=recv_counts, input_split_sizes=send_counts
    )
    return output


def grouped_mlp(hidden, expert_slot, weight1, weight2):
    if hidden.shape[0] == 0:
        return hidden.clone()
    order = torch.argsort(expert_slot, stable=True)
    sorted_hidden = hidden[order].contiguous()
    counts = torch.bincount(expert_slot, minlength=weight1.shape[0])
    groups = counts.cumsum(0).to(torch.int64)
    # pylint: disable=no-member
    up = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden], weight=[weight1], group_list=groups, split_item=2, group_type=0
    )[0]
    activated = torch_npu.npu_swiglu(up)
    output = torch_npu.npu_grouped_matmul(
        x=[activated], weight=[weight2], group_list=groups, split_item=2, group_type=0
    )[0]
    inverse = torch.argsort(order)
    # pylint: enable=no-member
    return output[inverse]


def ep_forward(layer, hidden, ids, scores, enabled, layouts, args):
    if enabled:
        # Count the real dispatcher lookup immediately around the production call.
        layer.dispatch_calls += 1
        owner = layer.dispatcher.get_device_indices(ids.reshape(-1)).to(torch.int64)
        local_map = layer.dispatcher.local_expert_indices_map.to(torch.int64)
    else:
        owner, local_map = owner_and_slot(layouts, ids.reshape(-1), args.device)
    order = torch.argsort(owner, stable=True)
    send_counts = torch.bincount(owner, minlength=args.world_size).cpu().tolist()
    recv_counts = exchange_counts(send_counts, args)
    expanded = hidden.repeat_interleave(args.top_k, dim=0)
    sent_hidden = expanded[order]
    sent_ids = ids.reshape(-1)[order].to(torch.int64)
    incoming_hidden = exchange(sent_hidden, send_counts, recv_counts)
    incoming_ids = exchange(sent_ids, send_counts, recv_counts)
    weights = (
        (layer.active_weight1, layer.active_weight2)
        if enabled
        else (layer.off_weight1, layer.off_weight2)
    )
    result = grouped_mlp(incoming_hidden, local_map[incoming_ids], *weights)
    returned = exchange(result, recv_counts, send_counts)
    restored = returned[torch.argsort(order)].reshape(hidden.shape[0], args.top_k, hidden.shape[-1])
    return (restored * scores.unsqueeze(-1)).sum(dim=1)


def dense_reference(layer, hidden, ids, scores, args):
    # Independent expert-by-expert NPU matmul oracle; never uses EPLB maps.
    result = torch.zeros_like(hidden)
    for expert in range(args.expert_num):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        up = hidden[rows] @ layer.full_weight1[expert].to(args.device)
        left, right = up.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(left) * right
        output = activated @ layer.full_weight2[expert].to(args.device)
        result.index_add_(0, rows, output * scores[rows, slots].unsqueeze(-1))
    return result


def input_fixture(args, phase, model):
    generator = torch.Generator().manual_seed(args.seed + 1000 * phase + args.rank)
    hidden = torch.randn((args.tokens_per_rank, args.hidden_size), generator=generator).to(
        args.torch_dtype
    )
    require(
        global_ready(len(model[0].active_layout) >= args.top_k, args),
        f"every rank active layout must have at least top_k={args.top_k} experts before phase {phase}",
    )
    # Concentrate traffic on top_k current-layout experts; changing phase moves the hot pair.
    if args.rank == 0:
        pair = torch.tensor(
            model[0].active_layout[: args.top_k], device=args.device, dtype=torch.int64
        )
    else:
        pair = torch.empty(args.top_k, device=args.device, dtype=torch.int64)
    dist.broadcast(pair, src=0)
    ids = pair.cpu().repeat(args.tokens_per_rank, 1)
    scores = torch.full((args.tokens_per_rank, args.top_k), 0.5, dtype=args.torch_dtype)
    return hidden.to(args.device), ids.to(args.device), scores.to(args.device)


def collect_once(layer, ids, args):
    # npu_moe_compute_expert_tokens expects sorted global IDs and returns cumulative boundaries.
    sorted_ids = torch.sort(ids.reshape(-1)).values.to(torch.int32)
    expected = torch.bincount(ids.reshape(-1), minlength=args.expert_num).cumsum(0).cpu()
    before = len(layer.profile_snapshots)
    for _ in range(args.lb_interval):
        layer.expert_load_collector.collect_expert_load(sorted_ids)
    expected = (expected * args.lb_interval).tolist()
    return before, expected


def wait_update(layer, args):
    start = time.monotonic()
    while True:
        if layer.dispatcher.check_consistency():
            return (time.monotonic() - start) * 1000
        elapsed = torch.tensor([time.monotonic() - start], device=args.device, dtype=torch.float32)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        require(elapsed.item() < args.timeout, "scheduler update timed out")
        time.sleep(0.02)


def apply_update(layer, previous, args):
    update = layer.dispatcher.update_module_weight_and_map()
    weight1, weight2, local_count, device_map, local_map, layout = update
    identity = all(
        tensors_bitwise_equal(weight1[slot], layer.full_weight1[expert])
        and tensors_bitwise_equal(weight2[slot], layer.full_weight2[expert])
        for slot, expert in enumerate(layout)
    )
    require(identity, "migrated weight does not match global expert identity")
    require(local_count == len(layout), "local count mismatch")
    layer.active_weight1 = torch.stack(list(weight1))
    layer.active_weight2 = torch.stack(list(weight2))
    layer.active_layout = [int(expert) for expert in layout]
    layer.update_applied += 1
    maps = {"device": device_map.cpu().tolist(), "local": local_map.cpu().tolist()}
    return identity, maps


def bench(layer, inputs, enabled, layouts, args):
    hidden, ids, scores = inputs
    for _ in range(args.warmup):
        ep_forward(layer, hidden, ids, scores, enabled, layouts, args)
    torch_npu.npu.synchronize()
    samples = []
    for _ in range(args.repeats):
        dist.barrier()
        torch_npu.npu.synchronize()
        start = time.perf_counter_ns()
        output = ep_forward(layer, hidden, ids, scores, enabled, layouts, args)
        torch_npu.npu.synchronize()
        elapsed = torch.tensor([(time.perf_counter_ns() - start) / 1e6], device=args.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        samples.append(float(elapsed.item()))
    return samples, output


def check_maps(layer, layouts, args):
    owners = validate_layout(layouts, args.expert_num)
    device_map = layer.dispatcher.device_indices_map.cpu().tolist()
    local_map = layer.dispatcher.local_expert_indices_map.cpu().tolist()
    for expert, destination in enumerate(device_map):
        require(destination == owners[expert][0], "device map is inconsistent")
        if destination == args.rank:
            require(local_map[expert] == owners[expert][1], "local slot map is inconsistent")


def forward_metrics(output_on, output_off, reference, samples, args):
    off_before, on_samples, off_after = samples
    return {
        "on_off": compare(output_on, output_off, args.tolerance),
        "on_reference": compare(output_on, reference, args.tolerance),
        "off_reference": compare(output_off, reference, args.tolerance),
        "latency": timing_summary(off_before, on_samples, off_after),
        "raw_ms": {"off_before": off_before, "on": on_samples, "off_after": off_after},
        "forward_transport": "all_to_all_single",
        "scheduler_algorithm": args.mode,
    }


def save_phase(layer_result, outputs, phase, args):
    for key in ("on_off", "on_reference", "off_reference"):
        require(layer_result[key]["passed"], f"{key} forward equivalence failed")
    index = layer_result["layer"]
    output_off, output_on, reference = outputs
    dump = {"off": output_off.cpu(), "on": output_on.cpu(), "reference": reference.cpu()}
    torch.save(dump, args.output_dir / f"rank-{args.rank}-phase-{phase}-layer-{index}.pt")
    write_json(args.output_dir / f"rank-{args.rank}-phase-{phase}-layer-{index}.json", layer_result)


def run_phase(model, inputs, phase, args):
    result = {"phase": phase, "layers": []}
    for index, layer in enumerate(model):
        dispatch_before = layer.dispatch_calls
        old_layout = layer.active_layout.copy()
        old_layouts = layouts_for(layer, True, args)
        off_layouts = layouts_for(layer, False, args)
        off_before, output_off = bench(layer, inputs, False, off_layouts, args)
        require(layer.dispatch_calls == dispatch_before, "OFF path called the dispatcher")
        reference = dense_reference(layer, *inputs, args)
        profile_index, expected_load = collect_once(layer, inputs[1], args)
        wait_ms = wait_update(layer, args)
        if args.sync_diagnostic:
            torch_npu.npu.synchronize()
        identity, maps = apply_update(layer, old_layout, args)
        on_layouts = layouts_for(layer, True, args)
        check_maps(layer, on_layouts, args)
        old_owners = validate_layout(old_layouts, args.expert_num)
        new_owners = validate_layout(on_layouts, args.expert_num)
        moved = sum(
            old_owners[expert][0] != new_owners[expert][0] for expert in range(args.expert_num)
        )
        require(moved > 0, "no expert changed owner after load drift")
        on_samples, output_on = bench(layer, inputs, True, on_layouts, args)
        dispatch_calls = layer.dispatch_calls - dispatch_before
        require(dispatch_calls == args.warmup + args.repeats, "dispatcher call count mismatch")
        off_after, _ = bench(layer, inputs, False, off_layouts, args)
        require(
            layer.dispatch_calls == dispatch_before + dispatch_calls,
            "OFF path called the dispatcher",
        )
        require(len(layer.profile_snapshots) == profile_index + 1, "profile read count mismatch")
        require(
            layer.profile_snapshots[profile_index] == expected_load,
            "collector cumulative load mismatch",
        )
        layer_result = {
            "layer": index,
            "old_local_list": old_layout,
            "new_local_list": layer.active_layout,
            "all_layouts": on_layouts,
            "maps": maps,
            "weight_identity": identity,
            "migration_changed": moved > 0,
            "moved_expert_count": moved,
            "local_layout_changed": old_layout != layer.active_layout,
            "load": expected_load,
            "dispatch_call_count": dispatch_calls,
            "scheduler_wait_ms": wait_ms,
            **forward_metrics(
                output_on, output_off, reference, (off_before, on_samples, off_after), args
            ),
        }
        result["layers"].append(layer_result)
        save_phase(layer_result, (output_off, output_on, reference), phase, args)
    return result


def configuration(args, model):
    model_hashes = []
    for layer in model:
        model_hashes.append(
            {
                "weight1_sha256": tensor_hash(layer.full_weight1),
                "weight2_sha256": tensor_hash(layer.full_weight2),
            }
        )
    model_identity = {
        "name": "eplb-arbitrary-layout-fixture-v1",
        "routing": "pair-drift-top2",
        "layers": model_hashes,
    }
    stable = {
        "dtype": args.dtype,
        "expert_num": args.expert_num,
        "layers": args.layers,
        "top_k": args.top_k,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "tokens_per_rank": args.tokens_per_rank,
        "seed": args.seed,
        "scheduler_algorithm": args.mode,
        "forward_transport": "all_to_all_single",
        "lb_interval": args.lb_interval,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "model_identity": model_identity,
    }
    config_hash = hashlib.sha256(
        json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "rank": args.rank,
        "world_size": args.world_size,
        **stable,
        "model_identity": model_identity,
        "configuration_hash": config_hash,
        "sync_diagnostic": args.sync_diagnostic,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "python": sys.version,
        "platform": sys.platform,
        "fixture_scope": "MoE integration fixture",
    }


def cleanup(worker, instruction_queue):
    if instruction_queue is not None:
        instruction_queue.put("exit")
    if worker is not None:
        worker.join(timeout=10)
        require(not worker.is_alive(), "EPLB worker thread did not exit")
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    args = initialize(get_args())
    model = nn.ModuleList(FixtureLayer(args, index) for index in range(args.layers))
    worker, instruction_queue = None, None
    report = {
        "rank": args.rank,
        "status": "failed",
        "configuration": configuration(args, model),
        "phases": [],
    }
    try:
        worker, instruction_queue = construct_expert_info_transfer_pool(
            module=model,
            rank_in_group=args.rank,
            device=args.device.index,
            ip=args.scheduler_host,
            port=args.scheduler_port,
            auth_key=os.environ["EPLB_AUTH_KEY"],
        )
        require(worker is not None and worker.is_alive(), "worker failed to start")
        wait_worker(model, args)
        with torch.inference_mode():
            for phase in range(2):
                report["phases"].append(
                    run_phase(model, input_fixture(args, phase, model), phase, args)
                )
        report["counters"] = {
            "profile_received": sum(len(layer.profile_snapshots) for layer in model),
            "update_consumed": sum(layer.update_applied for layer in model),
            "dispatch_calls": sum(layer.dispatch_calls for layer in model),
            "off_profile_emitted": 0,
            "off_update_consumed": 0,
        }
        report["status"] = "passed"
        gathered = [None] * args.world_size
        dist.all_gather_object(gathered, report)
        finalize_and_write_reports(
            report,
            gathered,
            args.rank,
            args.world_size,
            args.layers,
            args.output_dir,
        )
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        write_json(args.output_dir / f"rank-{args.rank}.json", report)
        raise
    finally:
        cleanup(worker, instruction_queue)


if __name__ == "__main__":
    main()

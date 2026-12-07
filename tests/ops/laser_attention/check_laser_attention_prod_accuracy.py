# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run large-shape LaserAttention accuracy and fixed-input stability checks."""

import contextlib
import hashlib
import os
from pathlib import Path
import sys
import time

from tests.ops.laser_attention.laser_attention_cases import (
    assign_devices,
    case_key,
    describe,
    make_parser,
    production_cases,
    resolve_options,
)
from tests.ops.laser_attention.laser_attention_test_runtime import (
    Batch,
    Tee,
    choose_device,
    install_signal_handlers,
    read_json,
)


def tensor_digest(tensor):
    import torch

    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data).hexdigest()


def input_digests(tensors):
    return [tensor_digest(tensor) for tensor in tensors]


def check_output(output, query):
    import torch
    from tests.ops.laser_attention.laser_attention_accuracy_common import kernel_output_dtype

    if output.shape != query.shape or output.dtype != kernel_output_dtype(query.dtype):
        raise AssertionError(f"attention_out contract mismatch: {output.shape}/{output.dtype}")
    if output.device != query.device or not output.is_contiguous():
        raise AssertionError("attention_out device/contiguity mismatch")
    if not torch.isfinite(output).all().item():
        raise AssertionError("attention_out contains NaN or Inf")


def prepare(options, case):
    import torch
    from tests.ops.laser_attention.laser_attention_accuracy_common import (
        build_laser_attention_inputs,
        print_operator_inputs,
        softmax_scale,
    )

    dtype = torch.float16 if case["dtype"] == "fp16" else torch.bfloat16
    inputs = build_laser_attention_inputs(
        options["batch_size"],
        options["num_heads"],
        options["query_seq_len"],
        options["kv_seq_len"],
        case["head_dim"],
        dtype,
        torch.Generator().manual_seed(options["seed"]),
        distribution=case["distribution"],
        log_distribution=True,
    )
    hashes = input_digests(inputs)
    inputs = tuple(tensor.to(f"npu:{options['device_id']}") for tensor in inputs)
    print(describe(options, case), flush=True)
    print_operator_inputs(*inputs, softmax_scale(case["head_dim"]))
    return inputs, hashes


def checked_call(batch, unit, inputs, scale):
    from tests.ops.laser_attention.laser_attention_accuracy_common import call_laser_attention, OutputContractError

    try:
        return call_laser_attention(*inputs, scale)
    except OutputContractError as exc:
        batch.commit(unit, "FAIL", dict(error=str(exc)))
        raise


def accuracy_unit(batch, case):
    import torch
    from tests.ops.laser_attention.laser_attention_accuracy_common import (
        npu_laser_attention_golden,
        cosine_metrics,
        check_mixed_tolerance,
        collect_gate_failures,
        print_accuracy_report,
        softmax_scale,
    )

    unit = case_key(case) + ":accuracy"
    if unit in batch.records:
        return
    started = time.monotonic()
    print(f"ACCURACY start {describe(batch.options, case)} stage=prepare", flush=True)
    inputs, hashes = prepare(batch.options, case)
    scale = softmax_scale(case["head_dim"])
    with torch.inference_mode():
        print(f"ACCURACY stage=DUT elapsed={time.monotonic() - started:.1f}s", flush=True)
        actual = checked_call(batch, unit, inputs, scale)
        torch.npu.synchronize()
        print(f"ACCURACY stage=NPU_golden elapsed={time.monotonic() - started:.1f}s", flush=True)
        reference = npu_laser_attention_golden(*inputs, scale)
        torch.npu.synchronize()
        print(f"ACCURACY stage=validation elapsed={time.monotonic() - started:.1f}s", flush=True)
        details = dict(scenario=describe(batch.options, case), input_sha256=hashes)
        try:
            check_output(actual, inputs[0])
            check_output(reference, inputs[0])
            metrics = cosine_metrics(reference, actual)
            gate = check_mixed_tolerance(actual, reference, inputs[0].dtype)
            print_accuracy_report(
                "NPU FP32 matmul/softmax/matmul", "torch.ops.mindiesd.la attention_out", metrics, gate
            )
            print("Large-shape mixed tolerance is SOFT; cosine and norm ratio are HARD.")
            details.update(metrics=metrics, gate=gate)
            failures = collect_gate_failures(metrics, gate, require_mixed=False)
            if input_digests(inputs) != hashes:
                failures.append("DUT modified an input")
            if failures:
                raise AssertionError("; ".join(failures))
        except AssertionError as exc:
            details["error"] = str(exc)
            attempt = batch.attempt_dir(unit)
            path = attempt / "failure.pt"
            torch.save(dict(actual=actual.cpu(), reference=reference.cpu()), path)
            batch.commit(unit, "FAIL", details, [path])
            print(f"ACCURACY FAIL unit={unit} stage=validation error={exc}", flush=True)
            return
        batch.commit(unit, "PASS", details)
        print(f"ACCURACY PASS elapsed={time.monotonic() - started:.1f}s", flush=True)


def stress_case(batch, case):
    import torch
    from tests.ops.laser_attention.laser_attention_accuracy_common import softmax_scale

    key = case_key(case)
    units = [f"{key}:stress:{index:04d}" for index in range(1, batch.options["stress_runs"] + 1)]
    if all(unit in batch.records for unit in units):
        return
    if any(batch.records[u]["status"] == "FAIL" for u in units if u in batch.records):
        return
    completed = sum(unit in batch.records for unit in units)
    started = time.monotonic()
    print(f"STRESS start {describe(batch.options, case)} progress={completed}/{len(units)} stage=prepare", flush=True)
    inputs, hashes = prepare(batch.options, case)
    scale = softmax_scale(case["head_dim"])
    baseline_unit = key + ":baseline"
    print(f"STRESS stage=baseline elapsed={time.monotonic() - started:.1f}s", flush=True)
    if baseline_unit in batch.records:
        saved = batch.records[baseline_unit]["details"]
        path = batch.root / saved["file"]
        if saved["inputs"] != hashes:
            raise ValueError("stress inputs/baseline differ from the committed baseline")
        baseline = torch.load(path, map_location="cpu", weights_only=True)
    else:
        if any(unit in batch.records for unit in units):
            raise ValueError("committed stress units exist but baseline metadata is missing")
        attempt = batch.attempt_dir(key + ":baseline")
        try:
            with torch.inference_mode():
                first = checked_call(batch, baseline_unit, inputs, scale)
                torch.npu.synchronize()
                check_output(first, inputs[0])
                baseline = first.cpu().clone()
                del first
            if input_digests(inputs) != hashes:
                raise AssertionError("DUT modified an input during baseline generation")
        except AssertionError as exc:
            batch.commit(baseline_unit, "FAIL", dict(error=str(exc)))
            raise
        path = attempt / "baseline.pt"
        torch.save(baseline, path)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        batch.commit(baseline_unit, "PASS", dict(file=str(path.relative_to(batch.root)), inputs=hashes), [path])
    if baseline.shape != inputs[0].shape:
        raise ValueError("invalid baseline shape")
    baseline_bits = baseline.contiguous().view(torch.uint8)
    print(
        f"STRESS stage=repeat progress={completed}/{len(units)} elapsed={time.monotonic() - started:.1f}s", flush=True
    )
    timings = dict(dut_sync_s=0.0, validation_s=0.0, commit_s=0.0)
    executed = 0
    last_report = time.monotonic()
    for unit in units:
        if unit in batch.records:
            continue
        with torch.inference_mode():
            stage_start = time.monotonic()
            actual = checked_call(batch, unit, inputs, scale)
            torch.npu.synchronize()
            timings["dut_sync_s"] += time.monotonic() - stage_start
            stage_start = time.monotonic()
            try:
                check_output(actual, inputs[0])
                current = actual.cpu()
                if current.dtype != baseline.dtype or not torch.equal(
                    current.contiguous().view(torch.uint8), baseline_bits
                ):
                    different = (current.contiguous().view(torch.uint8) != baseline_bits).reshape(current.numel(), -1)
                    count = different.any(dim=1).sum().item()
                    delta = (current.double() - baseline.double()).abs()
                    relative = delta / baseline.double().abs().clamp_min(torch.finfo(torch.float64).tiny)
                    raise AssertionError(
                        f"attention_out mismatches={count}/{current.numel()} "
                        f"({count / current.numel():.6%}) max_abs={delta.max().item()} "
                        f"at flat index {delta.argmax().item()}, max_rel={relative.max().item()} "
                        f"at flat index {relative.argmax().item()}"
                    )
                if input_digests(inputs) != hashes:
                    raise AssertionError("DUT modified an input")
            except AssertionError as exc:
                attempt = batch.attempt_dir(unit)
                failure = attempt / "failure.pt"
                torch.save(dict(baseline=baseline, actual=actual.cpu()), failure)
                batch.commit(
                    unit, "FAIL", dict(error=str(exc), inputs_unchanged=input_digests(inputs) == hashes), [failure]
                )
                print(f"STRESS FAIL progress={completed}/{len(units)} unit={unit} error={exc}", flush=True)
                return
            timings["validation_s"] += time.monotonic() - stage_start
            stage_start = time.monotonic()
            batch.commit(unit, "PASS", dict(input_sha256=hashes))
            timings["commit_s"] += time.monotonic() - stage_start
            completed += 1
            executed += 1
            now = time.monotonic()
            if executed == 1 or completed % 10 == 0 or completed == len(units) or now - last_report >= 30:
                phases = " ".join(f"{name}={seconds:.2f}" for name, seconds in timings.items())
                print(
                    f"STRESS PASS progress={completed}/{len(units)} elapsed={now - started:.1f}s "
                    f"session_runs={executed} cumulative_host_wall_time {phases}",
                    flush=True,
                )
                last_report = now
            del actual, current


def run_single_device(batch, cases, options):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(options["device_id"])
    from mindiesd.utils.get_platform import NPUDevice, get_npu_device

    if get_npu_device() == NPUDevice.A5:
        raise RuntimeError("LaserAttention is not supported on A5")
    if options["mode"] in ("all", "accuracy"):
        for case in cases:
            accuracy_unit(batch, case)
            if any(r["status"] == "FAIL" for r in batch.records.values()):
                break
    if options["mode"] in ("all", "stress") and not any(r["status"] == "FAIL" for r in batch.records.values()):
        for case in cases:
            stress_case(batch, case)
            if any(r["status"] == "FAIL" for r in batch.records.values()):
                break


def run(argv=None):
    kind = "accuracy"
    args = make_parser().parse_args(argv)
    saved = read_json(Path(args.resume) / "plan.json") if args.resume else None
    if not saved and args.device_id is None and os.environ.get("DEVICE_ID"):
        args.device_id = int(os.environ["DEVICE_ID"])
    options = resolve_options(args, saved["options"] if saved else None)
    cases = production_cases(options)
    if args.dry_run:
        placement = assign_devices(cases, options["device_id"])
        if saved:
            if options["device_id"] == saved["options"]["device_id"]:
                placement = saved.get("assignments", placement)
            else:
                completed = {read_json(path)["unit"] for path in (Path(args.resume) / "records").glob("*.json")}
                pending = {u.split(":", 1)[0] for u in saved["units"] if u not in completed}
                placement = assign_devices(cases, options["device_id"], pending)
            print("Resume preview only; full record/artifact compatibility is checked before execution.")
        for case in cases:
            card = placement[case_key(case)]
            print(f"device={card if card is not None else 'auto-single'} {describe(options, case)}")
        print(f"configurations={len(cases)} mode={options['mode']} stress_runs={options['stress_runs']}")
        return 0
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        raise ValueError("unset ASCEND_RT_VISIBLE_DEVICES; use --device-id with physical NPU ID")
    if not saved:
        options["device_id"] = choose_device(options["device_id"])
    units = []
    if options["mode"] in ("all", "accuracy"):
        units += [case_key(c) + ":accuracy" for c in cases]
    if options["mode"] in ("all", "stress"):
        units += [case_key(c) + ":baseline" for c in cases]
        units += [f"{case_key(c)}:stress:{i:04d}" for c in cases for i in range(1, options["stress_runs"] + 1)]
    assignments = assign_devices(cases, options["device_id"]) if isinstance(options["device_id"], list) else None
    batch = Batch(kind, options, units, args.output_dir, args.resume, assignments=assignments)
    assignments = batch.plan.get("assignments")
    install_signal_handlers()
    log_name = "accuracy.log"
    reason, status = "finished", 1
    with (batch.root / log_name).open("a", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                print(
                    f"batch={batch.root} logical_device={options['device_id']} mapping={batch.plan['device']}",
                    flush=True,
                )
                print(
                    f"configurations={len(cases)} mode={options['mode']} "
                    f"stress_runs_per_configuration={options['stress_runs']}",
                    flush=True,
                )
                if assignments is not None:
                    for case in cases:
                        pending = any(u.split(":", 1)[0] == case_key(case) and u not in batch.records for u in units)
                        print(
                            f"ASSIGN device={assignments[case_key(case)]} pending={pending} {describe(options, case)}",
                            flush=True,
                        )
                if not batch.complete and not any(r["status"] == "FAIL" for r in batch.records.values()):
                    batch.verify_device()
                    if assignments is not None:
                        from tests.ops.laser_attention.laser_attention_parallel import run_parallel_phase

                        if options["mode"] in ("all", "accuracy"):
                            run_parallel_phase(batch, cases, "accuracy")
                        if options["mode"] in ("all", "stress"):
                            run_parallel_phase(batch, cases, "stress")
                    else:
                        run_single_device(batch, cases, options)
                status = 0 if batch.successful else 1
            except BaseException as exc:
                reason = str(exc) or type(exc).__name__
                code = getattr(exc, "code", None)
                status = code if isinstance(exc, SystemExit) and isinstance(code, int) else 1
                print(f"ERROR: {reason}", file=sys.stderr)
            finally:
                try:
                    batch.summary(reason)
                finally:
                    batch.close()
    return status


if __name__ == "__main__":
    raise SystemExit(run())

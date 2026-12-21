# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production plans are data only. Help and dry runs never load Torch or query a device."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path

from tests.ops.eagle_quant_block_sparse_attention.eqbsa_state import read
from tests.ops.la_preprocess.workload import Case, DEFAULT_SEED

PATHS = (("bf16", "fp16"), ("fp16", "fp16"), ("bf16", "bf16"))
SHAPE = dict(batch=1, heads=24, q=5280, kv=8800, align=256)


def presets(perf, seed=DEFAULT_SEED):
    for dim in (128, 256):
        for dtype, qk in PATHS:
            for distribution in ("normal", "uniform"):
                case = Case(
                    SHAPE["batch"],
                    SHAPE["q"],
                    SHAPE["kv"],
                    SHAPE["kv"],
                    SHAPE["heads"],
                    dim,
                    SHAPE["align"],
                    dtype,
                    qk,
                    distribution,
                    seed,
                )
                if distribution == "normal" or (not perf and case.key in (0, 3, 4, 5)):
                    yield case


def flags(case):
    return (
        f"--head-dim {case.dim} --dtype {case.dtype} --qk-dtype {case.qk_dtype} "
        f"--distribution {case.distribution} --seed {case.seed}"
    )


def case_id(case):
    return f"key{case.key}_{case.distribution}"


class SingleOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"only one {option_string} is allowed")
        setattr(namespace, self.dest, values)


def parser_for(kind):
    perf = kind != "accuracy"
    description = {
        "perf": "LaPreprocess msprof op: 20 independent runs, 20 warm-ups each by default.",
        "accuracy": "LaPreprocess: NPU reference then 1000 fixed-input repeats per scenario by default.",
        "profile": "One registered LaPreprocess call. Select exactly one preset and one device.",
    }[kind]
    options = "\n".join(f"{c.name}\n  {flags(c)}" for c in presets(perf))
    if kind != "profile":
        options += (
            f"\nNew: --device-id 1\nResume: --resume logs/la_preprocess/{kind}_YYYYMMDD_HHMMSS"
            "\nSee final_summary.txt in the batch directory."
        )
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="BSND Q=[1,5280,24,D] K/V=[1,8800,24,D], align=256. All matching presets unless filtered.\n" + options,
        allow_abbrev=False,
    )
    for name, value in SHAPE.items():
        parser.add_argument("--" + name, type=int, choices=[value], help=f"Fixed at {value}")
    parser.add_argument("--head-dim", type=int, choices=(128, 256))
    parser.add_argument("--dtype", choices=("fp16", "bf16"), help="Q, K and V input dtype")
    parser.add_argument("--qk-dtype", choices=("fp16", "bf16"), help="Q/K output dtype, V always fp16")
    parser.add_argument("--distribution", choices=["normal"] if perf else ["normal", "uniform"])
    parser.add_argument("--seed", type=int, help=f"Default {DEFAULT_SEED}")
    parser.add_argument("--dry-run", action="store_true", help="Preview without accessing a device")
    parser.add_argument(
        "--device-id",
        action=SingleOption,
        type=int,
        nargs=1 if perf else "+",
        help="910B physical ID or A3 Chip Logic ID. One idle device by default unless resuming.",
    )
    if kind == "profile":
        return parser
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--output", "--output-dir", type=Path, help="New batch directory under logs/la_preprocess by default"
    )
    group.add_argument("--resume", type=Path, help="Continue an existing batch; only accuracy permits device changes")
    if perf:
        parser.add_argument(
            "--path", choices=["fused"], action=SingleOption, help="Default: all registered operator cases (fused only)"
        )
        parser.add_argument("--runs", "--test-count", type=int, help="Independent rounds (default: 20 on 910B/A3)")
        parser.add_argument(
            "--warm-up", type=int, help="Tool warm-ups per round (MSPROF_WARMUP, 20 for 8800 tokens, may be zero)"
        )
        parser.add_argument("--kernel-name", choices=("LaPreprocess", "la_preprocess"), help="Default LaPreprocess")
    else:
        parser.add_argument("--mode", choices=("all", "accuracy", "stress"), help="Default all")
        parser.add_argument("--stress-runs", type=int, help="Repeats excluding the baseline (1000)")
    return parser


def parse(kind, argv=None):
    parser = parser_for(kind)
    args = parser.parse_args(argv)
    resume = getattr(args, "resume", None)
    saved = {}
    if resume:
        saved = read(resume / "plan.json")
        if saved["kind"] != kind:
            parser.error("wrong batch type for --resume")
    old = saved["plan"]["options"] if saved else {}
    defaults = dict(seed=DEFAULT_SEED, dtype=None, qk_dtype=None, head_dim=None, distribution=None)
    if kind == "accuracy":
        defaults.update(mode="all", stress_runs=1000)
    if kind == "perf":
        defaults.update(runs=20, warm_up=20, kernel_name="LaPreprocess", path="fused")
        if not saved and args.warm_up is None and "MSPROF_WARMUP" in os.environ:
            try:
                defaults["warm_up"] = int(os.environ["MSPROF_WARMUP"])
            except ValueError:
                parser.error("MSPROF_WARMUP must be an integer")
    cfg = {}
    for key, default in defaults.items():
        supplied = getattr(args, key)
        if saved and supplied is not None and supplied != old[key]:
            parser.error(f"resume conflict for {key}: saved={old[key]}")
        cfg[key] = supplied if supplied is not None else old.get(key, default)
    if cfg.get("runs", 1) < 1 or cfg.get("stress_runs", 1) < 1 or cfg.get("warm_up", 0) < 0:
        parser.error("round counts must be positive, warm-up must be nonnegative")
    if not 0 <= cfg["seed"] < 2**63:
        parser.error("seed must be in [0, 2**63)")
    cases = [
        c
        for c in presets(kind != "accuracy", cfg["seed"])
        if cfg["head_dim"] in (None, c.dim)
        and cfg["dtype"] in (None, c.dtype)
        and cfg["qk_dtype"] in (None, c.qk_dtype)
        and cfg["distribution"] in (None, c.distribution)
    ]
    if not cases or (kind == "profile" and len(cases) != 1):
        parser.error("select a matching preset (exactly one for profile); see --help")
    devices = args.device_id
    if devices and (min(devices) < 0 or len(set(devices)) != len(devices)):
        parser.error("device IDs must be distinct and nonnegative")
    if saved:
        history = read(resume / "devices.json")
        previous = history[-1]["devices"]
        if kind == "perf" and devices and devices != previous:
            parser.error("performance resume requires the original device")
        devices = devices or previous
    if kind == "profile" and not devices:
        parser.error("profile requires --device-id")
    if args.dry_run:
        print(f"DRY RUN {kind}: {len(cases)} cases {cfg}, NPU/Chip mapping pending")
        if kind == "perf":
            print(f"910B/A3: {len(cases) * cfg['runs']} captures, 950 unsupported by LaPreprocess")
        if saved:
            from tests.ops.la_preprocess.batch import Records

            records = Records(resume.resolve(), saved["plan"], "preview")
            pending = {unit.split(":")[0] for unit in records.units - records.records.keys()}
            cases = [case for case in cases if case_id(case) in pending]
            print(f"Pending cases: {len(cases)}")
        for index, case in enumerate(cases):
            device = devices[index % len(devices)] if devices else "auto"
            print(f"device={device} {case.name}")
        raise SystemExit(0)
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES"):
        parser.error("unset ASCEND_RT_VISIBLE_DEVICES before running")
    return args, cfg, cases, devices


def plan_for(cfg, cases):
    units = []
    for case in cases:
        key = case_id(case)
        if "runs" in cfg:
            units.extend(f"{key}:run_{i:02d}" for i in range(1, cfg["runs"] + 1))
        else:
            if cfg["mode"] != "stress":
                units.append(f"{key}:accuracy")
            if cfg["mode"] != "accuracy":
                units.append(f"{key}:baseline")
                units.extend(f"{key}:stress:{i}" for i in range(1, cfg["stress_runs"] + 1))
    return dict(
        options=cfg,
        cases=[asdict(c) for c in cases],
        units=units,
        metric="Task Duration(us)" if "runs" in cfg else "bitwise, zero padding, cosine>=0.99, norm=[0.9,1.1]",
    )

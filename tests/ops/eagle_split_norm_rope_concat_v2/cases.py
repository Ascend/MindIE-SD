# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator inputs, independent of the NPU runtime so previews never open a device."""

import argparse
import hashlib
from dataclasses import asdict, dataclass, replace
from itertools import product
import math
import os
from pathlib import Path
import re
import sys

OP = "eagle_split_norm_rope_concat_v2"
V1 = OP.removesuffix("_v2")
PACKAGE = f"tests.ops.{OP}"
ROOT = Path(__file__).resolve().parents[3]
SEED = 6042026
PERF_SEED = 20261017
FUSED_WARMUP = 20
K_CACHE_NAMES = ("none", "raw_k", "normalized_k")


@dataclass(frozen=True)
class Case:
    seq: int
    heads: tuple
    sections: tuple | None
    mode: int
    dtype: str
    compact: bool
    bnsd: bool
    fp32: bool
    distribution: str
    seed: int
    batch: int = 2  # zero denotes SND
    dim: int = 128
    norm: int = 3
    rank: int = 3
    shared: bool = False
    eps: float = 1e-5
    rope_fused: bool = False
    norm_bf16_gain: bool = False
    interleaved: bool = False
    fp32_phase: bool = False
    k_cache_mode: int | None = None  # None selects the three-output V2 API.
    index_groups: int = 0
    token_bits: int = 64
    weight_bits: int = 32
    index_counts: tuple = ()
    fp32_gamma: bool = False

    @property
    def weight_shape(self):
        return (3, self.dim) if self.index_groups == 3 else (self.dim,)

    @property
    def suite(self):
        if self.index_groups:
            return "indexed"
        return "pro" if self.pro_workload else "v2"

    @property
    def r(self):
        return sum(self.sections) if self.sections is not None else self.dim

    @property
    def shape(self):
        if self.interleaved:
            h = self.heads[0]
            return (self.batch, h, self.seq, 3, self.dim) if self.batch else (self.seq, h, 3, self.dim)
        return ((self.batch,) if self.batch else ()) + (self.seq, sum(self.heads), self.dim)

    @property
    def cache(self):
        b = 1 if self.shared else max(self.batch, 1)
        prefix = {2: (self.seq,), 3: (b, self.seq), 4: (b, self.seq, 1)}[self.rank]
        return prefix + (self.r // 2 if self.compact else self.r,)

    @property
    def outputs(self):
        if self.bnsd:
            return [(max(self.batch, 1), h, self.seq, self.dim) for h in self.heads]
        prefix = (self.batch, self.seq) if self.batch else (self.seq,)
        shapes = [(*prefix, h, self.dim) for h in self.heads]
        if self.k_cache_mode is not None:
            shapes.append(shapes[1] if self.k_cache_mode else None)
        return shapes

    @property
    def output_names(self):
        return ("Q", "K", "V") if self.k_cache_mode is None else ("Q", "K", "V", "K_cache")

    @property
    def pro_workload(self):
        return self.k_cache_mode is not None

    @property
    def grouped_half(self):
        return self.mode == 1 and self.sections is not None and len(self.sections) > 1

    @property
    def baseline(self):
        v2_only = self.interleaved or self.grouped_half or self.rope_fused or self.norm_bf16_gain or self.fp32_phase
        return "composed" if v2_only else "v1"

    def attrs(self, legacy=False):
        options = dict(norm_type=self.norm, rope_mode=self.mode, output_bnsd=self.bnsd, norm_out_fp32=self.fp32)
        if self.eps != 1e-5:
            options["epsilon"] = self.eps
        if legacy:
            options["rotary_dim"] = self.r
        else:
            if self.k_cache_mode is not None:
                options["k_cache_mode"] = self.k_cache_mode
            if self.rope_fused:
                options["rope_fused"] = True
            if self.norm_bf16_gain:
                options["norm_bf16_gain"] = True
            if self.sections is not None:
                options["rotary_dim"] = list(self.sections)
        return options

    @property
    def expected_key(self):
        """Expected dispatch from the public contract, independent of the profiler data."""
        if self.index_groups:
            return 20012
        keys = {
            "regular": {"fp16": (21, 11), "bf16": (22, 12)},
            "short": {"fp16": (121, 111), "bf16": (122, 112)},
            "grouped_half": {"fp16": (1021, 1011), "bf16": (1022, 1012)},
        }
        family = "grouped_half" if self.grouped_half else "short" if self.dim == 64 else "regular"
        key = keys[family][self.dtype][int(self.fp32)]
        if self.norm_bf16_gain:
            key = {"regular": 32, "short": 132, "grouped_half": 1032}[family]
        return key + (10000 if self.rope_fused else 0) + (30000 if self.fp32_gamma else 0)

    def selectors(self):
        return {
            "weight_groups": self.index_groups or None,
            "qkv_shape": list(self.shape),
            "heads": None if self.interleaved else list(self.heads),
            "dtype": self.dtype,
            "rope_mode": "half" if self.mode else "interleave",
            "rotary_dim": ",".join(map(str, self.sections)) if self.sections else "none",
            "cache_width": "half" if self.compact else "full",
            "cache_dtype": "fp32" if self.fp32_phase else self.dtype,
            "k_cache_mode": self.k_cache_mode,
            "output_layout": "bnsd" if self.bnsd else ("bsnd" if self.batch else "snd"),
            "norm_out_fp32": int(self.fp32),
            "rope_fused": int(self.rope_fused),
            "norm_bf16_gain": int(self.norm_bf16_gain),
            "epsilon": self.eps,
            "distribution": self.distribution,
        }

    def label(self):
        s = self.selectors()
        if self.index_groups:
            return (
                f"Indexed QKV={self.shape} bf16 heads={self.heads} SND R={self.r} eps={self.eps} "
                f"weights={self.weight_shape} fp32 cos/sin={self.cache} fp32 "
                f"tokens=int{self.token_bits} groups=int{self.weight_bits} counts={self.index_counts} "
                f"{self.distribution} seed={self.seed}"
            )
        if self.pro_workload:
            return (
                f"SH3D QKV={self.shape} bf16 widths={self.sections} cos/sin={self.cache} fp32 "
                f"arith_mode={int(self.rope_fused)} norm_bf16_gain={int(self.norm_bf16_gain)} "
                f"k_cache_mode={self.k_cache_mode} ({K_CACHE_NAMES[self.k_cache_mode or 0]}) {self.distribution} seed={self.seed}"
            )
        return (
            f"{self.shape}/{self.heads} {self.dtype} {s['rope_mode']}[{s['rotary_dim']}] "
            f"R{self.r} cache={self.cache} cache_dtype={s['cache_dtype']} {s['output_layout']} "
            f"norm={self.norm} fp32={int(self.fp32)} "
            f"{'gamma=fp32 ' if self.fp32_gamma else ''}"
            f"rope_fused={int(self.rope_fused)} gain={int(self.norm_bf16_gain)} {self.distribution} seed={self.seed}"
        )

    def spec(self):
        params = asdict(self)
        if self.fp32_gamma:
            params["expected_key"] = self.expected_key
        else:
            # Preserve existing batch plans for resume.
            del params["fp32_gamma"]
        return {
            **params,
            "operator": OP,
            "qkv": self.shape,
            "weight_shape": self.weight_shape,
            "weight_dtype": "fp32" if self.index_groups or self.fp32_gamma else self.dtype,
            "cos_sin": self.cache,
            "outputs": self.outputs,
            "attrs": self.attrs(),
            "validate_indices": False if self.index_groups else None,
        }


def small_cases():
    # Distribute the orthogonal input geometries and distributions over the rotary branches.
    groups = (
        None,
        (96,),
        (32, 48, 48),
        (64, 32, 32),
        (32,) * 4,
        (16, 32, 48),
        (64, 64),
        (2, 30),
        (14, 2, 48),
        (2,) * 64,
        (2, 62, 4, 60),
    )
    sizes = (1, 2, 3, 16, 17, 33)
    heads = ((1, 1, 1), (3, 1, 1), (16, 8, 8), (17, 1, 1))
    geometries = [(128, g) for g in groups] + [(64, None), (64, (48,)), (64, (16, 32))]
    # Keep the unequal group-width regression last.
    geometries.append((128, (16, 56, 56)))
    for index, (dim, sections) in enumerate(geometries):
        # Cross the four mode/dtype pairs with the other attributes instead of taking their product.
        for j, (mode, dtype) in enumerate(product((0, 1), ("fp16", "bf16"))):
            compact = bool((index // 2 + mode + j) % 2)
            fp32 = bool((index + mode) % 2)
            if dim == 64 and sections == (16, 32) and mode:
                continue
            i = index * 4 + j
            batch = (0, 1, 2, 2)[(index + j) % 4]
            widths = sections
            if widths is None:
                widths = (48,) if dim == 64 else (None, (32,), (64,), (96,))[j]
            yield Case(
                sizes[(i + index) % 6],
                heads[(index + j + mode) % 4],
                widths,
                mode,
                dtype,
                compact,
                bool((index // 3 + j) % 2),
                fp32,
                ("normal", "uniform")[(index + int(dtype == "fp16") + mode) % 2],
                SEED + i,
                batch,
                dim,
                2 + (index + j + mode) % 2,
                2 + i % 3,
                bool((i // 3) % 2),
            )


def indexed_case(seq, groups, distribution, token_bits=64, weight_bits=32, counts=()):
    return Case(
        seq,
        (24,) * 3,
        (96,),
        1,
        "bf16",
        True,
        False,
        True,
        distribution,
        PERF_SEED,
        batch=0,
        rank=2,
        eps=1e-6,
        fp32_phase=True,
        index_groups=groups,
        token_bits=token_bits,
        weight_bits=weight_bits,
        index_counts=counts,
    )


def cache_case(seq, heads, fused, mode, distribution):
    return Case(
        seq,
        (heads,) * 3,
        (32,) if seq == 25 else (32, 48, 48),
        1,
        "bf16",
        True,
        False,
        False,
        distribution,
        PERF_SEED,
        batch=0,
        rank=2,
        eps=1e-6,
        rope_fused=fused,
        norm_bf16_gain=True,
        interleaved=True,
        fp32_phase=True,
        k_cache_mode=mode,
    )


def packed_case(widths, fp32, distribution):
    return Case(
        5672,
        (56,) * 3,
        widths,
        1,
        "bf16",
        False,
        True,
        fp32,
        distribution,
        PERF_SEED,
        batch=1,
        rank=4,
        shared=True,
    )


# Same tensor contracts for numerical checks, stability and kernel timing.
# Keep the two indexed cases adjacent for comparisons against the same baseline.
PROD = (
    packed_case((128,), False, "normal"),
    packed_case((96,), True, "uniform"),
    packed_case((48, 48), True, "normal"),
    Case(
        16512,
        (32,) * 3,
        (32, 48, 48),
        1,
        "bf16",
        True,
        True,
        True,
        "uniform",
        PERF_SEED,
        batch=1,
        rank=2,
        eps=1e-6,
        interleaved=True,
        fp32_phase=True,
    ),
    cache_case(3096, 8, False, 0, "normal"),
    cache_case(3096, 8, True, 2, "uniform"),
    cache_case(25, 8, False, 1, "normal"),
    cache_case(3096, 32, True, 0, "uniform"),
    indexed_case(28908, 1, "uniform", counts=(28644, 250, 14)),
    indexed_case(28908, 3, "normal", counts=(28644, 250, 14)),
)
PERF = tuple(replace(c, distribution="normal") for c in PROD)


def flags(case, profile=False):
    selectors = case.selectors()
    selectors["suite"] = case.suite
    if profile:
        selectors["cache_shape"] = list(case.cache)
    return " ".join(
        f"--{key.replace('_', '-')} " + (" ".join(map(str, value)) if isinstance(value, list) else str(value))
        for key, value in selectors.items()
        if key != "distribution" and value is not None
    )


def parser(kind):
    perf = kind != "accuracy"
    manual = kind == "profile"
    presets = PERF if perf else PROD
    rows = [f"{flags(c, profile=manual)}  # cache={c.cache} outputs={c.outputs} {c.distribution}" for c in presets]
    usage = {
        "accuracy": "NPU reference then bitwise stress, 1000 repeats per case by default.",
        "perf": "Ascend 950: 3 independent msprof op rounds, warmup 20 per round. Report minimum Task Duration.",
        "profile": "One forward. Custom non-indexed inputs require --qkv-shape and --heads for SND/BSND. "
        "Defaults: bf16, Half, one section of width D (48 for D=64), full cache, BNSD, norm_out_fp32=0.",
    }
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"{usage[kind]} Use physical parameters to filter the {len(presets)} presets. "
        "Omitted filters select every matching case. Index remapping requires token IDs, not just a matching shape.",
        epilog="Presets with output shapes and distribution\n" + "\n".join(rows),
    )
    p.add_argument("--suite", choices=("v2", "pro", "indexed"), help="Packed/BHS3D, SH3D with K cache, or indexed SND")
    p.add_argument("--weight-groups", type=int, choices=(1, 3), help="Indexed shared or per-row FP32 weights")
    if perf:
        p.add_argument("--triton-file", type=Path, help="Optional Python source for indexed comparison")
        p.add_argument("--path", choices=("v2", "triton"), help="Default: V2 plus Triton on indexed cases if supplied")
    p.add_argument("--qkv-shape", nargs="+", type=int, metavar="N", help="[B] S TOTAL_HEADS D, S H 3 D or B H S 3 D")
    p.add_argument("--rope-fused", "--arith-mode", type=int, choices=(0, 1), help="0 separate FP32, 1 FP32 FMA")
    p.add_argument(
        "--k-cache-mode", type=int, choices=(0, 1, 2), help="Implies --suite pro: 0 none, 1 raw K, 2 normalized K"
    )
    p.add_argument("--norm-bf16-gain", type=int, choices=(0, 1))
    p.add_argument("--cache-dtype", choices=("fp16", "bf16", "fp32"), help="Both phase tables. Default: QKV dtype.")
    p.add_argument("--epsilon", type=float)
    if manual:
        p.add_argument("--cache-shape", nargs="+", type=int, metavar="N", help="S W, Bc S W or Bc S 1 W")
    p.add_argument("--heads", type=int, nargs=3, metavar=("HQ", "HK", "HV"))
    for key in ("dtype", "rope_mode", "rotary_dim", "cache_width", "output_layout", "norm_out_fp32"):
        values = sorted({c.selectors()[key] for c in (PROD if manual else presets)})
        choices = values
        if manual:
            choices = {
                "dtype": ["bf16", "fp16"],
                "rope_mode": ["interleave", "half"],
                "output_layout": ["bnsd", "bsnd", "snd"],
            }.get(key, None if key == "rotary_dim" else values)
        p.add_argument("--" + key.replace("_", "-"), type=type(values[0]), choices=choices)
    p.add_argument(
        "--device-id",
        type=int,
        nargs="+" if not perf else None,
        help="Ascend 950 physical ID. "
        + ("Required for execution." if manual else "Default auto-selects one card.")
        + (" Space-separated list allowed." if not perf else " One device only."),
    )
    p.add_argument("--dry-run", action="store_true", help="Show the plan without device access or result files")
    if not perf:
        p.add_argument("--distribution", choices=("normal", "uniform"))
        p.add_argument("--mode", choices=("all", "accuracy", "stress"), help="Default all, accuracy before stress")
        p.add_argument("--stress-runs", type=int, help="Repetitions beyond the baseline, default 1000")
    if kind == "profile":
        p.add_argument("--msprof-mode", action="store_true", help="Single forward for msprof op or simulator")
    else:
        if perf:
            p.add_argument("--warmup", type=int, help="msprof op warmups only, default 20 (MSPROF_WARMUP)")
            p.add_argument("--runs", type=int, help="Independent captures, default 3 (TEST_COUNT)")
        p.add_argument(
            "--output", type=Path, help="Fresh batch directory, default logs/" + OP + "/<kind>_YYYYMMDD_HHMMSS"
        )
        p.add_argument("--resume", type=Path, help="Restore the saved plan, e.g. --resume /path/to/batch")
    return p


def parse(kind, argv=None):
    p = parser(kind)
    argv = list(sys.argv[1:] if argv is None else argv)
    if kind == "perf" and "--" in argv:
        argv.remove("--")
    args = p.parse_args(argv)
    if args.qkv_shape and len(args.qkv_shape) not in (3, 4, 5):
        p.error("--qkv-shape expects [B] S TOTAL_HEADS D, S H 3 D or B H S 3 D")
    if args.epsilon is not None and not (math.isfinite(args.epsilon) and args.epsilon > 0):
        p.error("--epsilon must be finite and positive")
    keys = [s.partition("=")[0].replace("--arith-mode", "--rope-fused") for s in argv if s.startswith("--")]
    if len(keys) != len(set(keys)):
        p.error("duplicate options are not allowed")
    if getattr(args, "resume", None) and getattr(args, "output", None):
        p.error("choose either --resume or --output")
    if args.suite == "v2" and args.k_cache_mode is not None:
        p.error("--k-cache-mode requires the pro suite")
    if kind == "perf" and not args.resume and args.device_id is None and "DEVICE_ID" in os.environ:
        if not re.fullmatch("[0-9]+", os.environ["DEVICE_ID"]):
            p.error("invalid DEVICE_ID")
        args.device_id = int(os.environ["DEVICE_ID"])
    devices = args.device_id
    if isinstance(devices, int):
        devices = [devices]
    if devices is not None and (min(devices) < 0 or len(set(devices)) != len(devices)):
        p.error("device IDs must be unique nonnegative integers")
    args.devices = devices
    if kind == "profile":
        if args.cache_shape and not (args.qkv_shape and (args.heads or interleaved_shape(args))):
            p.error("--cache-shape requires a custom QKV input")
        if devices is None and not args.dry_run:
            p.error("profile requires --device-id")
    if kind == "perf" and not args.resume:
        for key, env in (("warmup", "MSPROF_WARMUP"), ("runs", "TEST_COUNT")):
            if getattr(args, key) is None and env in os.environ:
                if not re.fullmatch("[0-9]+", os.environ[env]):
                    p.error(f"invalid {env}")
                setattr(args, key, int(os.environ[env]))
    for key in ("runs", "warmup", "stress_runs"):
        value = getattr(args, key, None)
        if value is not None and value < int(key != "warmup"):
            p.error(f"invalid {key}={value}")
    return args


def interleaved_shape(args):
    shape = args.qkv_shape
    return bool(shape and not args.heads and len(shape) in (4, 5) and shape[-2] == 3)


def custom_profile_case(args):
    dtype = args.dtype or "bf16"
    if args.cache_dtype not in (None, dtype) and not (dtype == "bf16" and args.cache_dtype == "fp32"):
        raise ValueError("Phase tables must match QKV dtype or be FP32 with BF16 QKV")
    if args.norm_bf16_gain and args.dtype == "fp16":
        raise ValueError("--norm-bf16-gain 1 requires bf16")
    shape = args.qkv_shape
    if min(shape) < 1 or math.prod(shape) > 2**31 - 1:
        raise ValueError("Expected positive QKV dimensions with at most INT32_MAX elements")
    interleaved = interleaved_shape(args)
    if interleaved:
        if len(shape) == 4:
            batch, seq, h, _, dim = (0, *shape)
        else:
            batch, h, seq, _, dim = shape
        heads = (h,) * 3
    else:
        if len(shape) not in (3, 4) or not args.heads:
            raise ValueError("Expected [B] S TOTAL_HEADS D with --heads, or S H 3 D / B H S 3 D without --heads")
        batch = shape[0] if len(shape) == 4 else 0
        seq, total, dim = shape[-3:]
        heads = tuple(args.heads)
        if min(heads) <= 0 or sum(heads) != total:
            raise ValueError("Positive Q/K/V head counts must sum to TOTAL_HEADS")
    if max(heads) > 128:
        raise ValueError("Ascend 950 requires each Q/K/V head count in [1,128]")
    mode = int(args.rope_mode != "interleave")
    sections = (48,) if dim == 64 and args.rotary_dim is None else None
    if args.rotary_dim not in (None, "none"):
        if not re.fullmatch(r"\d+(,\d+){0,63}", args.rotary_dim):
            raise ValueError("--rotary-dim must be none or 1 to 64 comma-separated widths")
        sections = tuple(map(int, args.rotary_dim.split(",")))
        if any(w <= 0 or w % 2 for w in sections):
            raise ValueError("Section widths must be positive even integers")
        if mode and len(sections) > 1 and dim != 128:
            raise ValueError("Grouped Half requires D=128")
    rotary = sum(sections) if sections else dim
    if rotary not in {128: (32, 64, 96, 128), 64: (48,)}.get(dim, ()):
        raise ValueError("Expected D=128 with R=32/64/96/128 or D=64 with R=48")
    if args.output_layout not in (None, "bnsd", "bsnd" if batch else "snd"):
        raise ValueError("Output must be BNSD or match the input layout")
    cache = args.cache_shape
    compact = args.cache_width == "half"
    if cache and args.cache_width is None:
        compact = cache[-1] == rotary // 2
    case = Case(
        seq,
        heads,
        sections,
        mode,
        dtype,
        compact,
        args.output_layout in (None, "bnsd"),
        bool(args.norm_out_fp32),
        "normal",
        PERF_SEED,
        batch=batch,
        dim=dim,
        norm=3,
        rank=len(cache) if cache else (2 if compact or not batch else 3),
        shared=cache[0] == 1 if cache else compact,
        eps=args.epsilon if args.epsilon is not None else 1e-5,
        rope_fused=bool(args.rope_fused),
        norm_bf16_gain=bool(args.norm_bf16_gain),
        interleaved=interleaved,
        fp32_phase=args.cache_dtype == "fp32",
    )
    if cache and (len(cache) not in (2, 3, 4) or tuple(cache) != case.cache):
        raise ValueError("Expected [S,W], [Bc,S,W] or [Bc,S,1,W] with Bc=1/B and W=R or R/2")
    return case


def suite_name(args, previous=None):
    if previous:
        if args.suite is not None and args.suite != previous["suite"]:
            raise ValueError("--suite conflicts with the saved plan")
        return previous["suite"]
    return args.suite


def selected(args, perf, previous=None):
    presets = PERF if perf else PROD
    suite = suite_name(args, previous)
    indices = previous["indices"] if previous else range(len(presets))
    result = {}
    for i in indices:
        case = presets[i]
        if suite and case.suite != suite:
            continue
        if getattr(args, "path", None) == "triton" and not case.index_groups:
            continue
        if getattr(args, "cache_shape", None) not in (None, list(case.cache)):
            continue
        if any(getattr(args, k, None) not in (None, value) for k, value in case.selectors().items()):
            continue
        result[i] = case
    if not result or (previous and list(result) != indices):
        raise ValueError("filters match no valid preset or conflict with the saved plan")
    return result


def triton_source(source):
    # Only load the reviewed external test module.
    file = Path(source).resolve()
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != "938502a80728ace184464b419c79c803833e49c1be215bd8f656ee52942f52f8"
    ):
        raise ValueError("SHA-256 mismatch for indexed_split_qkv_norm_rope.py")
    return file

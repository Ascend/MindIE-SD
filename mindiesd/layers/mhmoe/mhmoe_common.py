#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared device-topology, backend-availability, and argument helpers for Ascend 950 MH-MoE operators."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import os
from pathlib import Path

import torch

from ...utils import ParametersInvalid
from ...utils.get_platform import NPUDevice, get_npu_device

_MAX_AIC_GROUPS = 32
_CUST_OPAPI_LIB_NAME = "libcust_opapi.so"
_DEVICE_GROUPS_CACHE: dict[int, int] = {}
_ACLNN_AVAILABLE_CACHE: set[tuple[str, str, str]] = set()


def is_valid_int(val: object) -> bool:
    """Return True if ``val`` is an ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def resolve_device_index(device: torch.device | int | None = None) -> int:
    """Resolve an NPU device argument to a numeric device index."""
    if device is None:
        return int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0
    if isinstance(device, int):
        return device
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0


def probe_device_num_groups(device: torch.device | int | None = None) -> int | None:
    """Probe physical MIX AIC group count G in [1, 32] (V = 2 * G AIVs); None if probing fails.

    Only validated hardware topologies are cached so transient probe failures never poison
    subsequent calls on the same device.
    """
    dev_idx = resolve_device_index(device)
    cached = _DEVICE_GROUPS_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if not (hasattr(torch, "npu") and hasattr(torch.npu, "get_device_properties")):
        return None
    try:
        props = torch.npu.get_device_properties(dev_idx)
        cube = int(getattr(props, "cube_core_num", 0) or 0)
        vec = int(getattr(props, "vector_core_num", 0) or 0)
    except (RuntimeError, AttributeError, TypeError, ValueError):
        return None
    if cube <= 0:
        return None
    groups = min(cube, vec // 2, _MAX_AIC_GROUPS) if vec > 0 else min(cube, _MAX_AIC_GROUPS)
    if not (1 <= groups <= _MAX_AIC_GROUPS):
        raise ParametersInvalid(f"Unsupported NPU core topology resolved to G={groups} (expected 1..{_MAX_AIC_GROUPS})")
    _DEVICE_GROUPS_CACHE[dev_idx] = groups
    return groups


def resolve_num_aic(op_label: str, x: object, num_experts: object, num_aic: int | None) -> int:
    """Validate A5 NPU platform and resolve ``num_aic`` against the physical device core limit."""
    if not isinstance(x, torch.Tensor):
        raise ParametersInvalid(f"{op_label}: x must be a torch.Tensor, got {type(x).__name__}")
    if not is_valid_int(num_experts) or num_experts <= 0:
        raise ParametersInvalid(f"{op_label}: num_experts must be a positive int, got {num_experts!r}")
    if num_aic is not None and not is_valid_int(num_aic):
        raise ParametersInvalid(f"{op_label}: num_aic must be an int or None, got {num_aic!r}")
    if x.device.type != "npu" or get_npu_device() != NPUDevice.A5:
        raise ParametersInvalid(
            f"{op_label} requires Ascend 950 (NPUDevice.A5) NPU tensors, "
            f"got device={x.device} platform={get_npu_device()}"
        )
    max_device_groups = probe_device_num_groups(x.device)
    if max_device_groups is None:
        raise ParametersInvalid(
            f"{op_label}: failed to probe Ascend 950 device core topology "
            "(AIC/AIV count unavailable); cannot determine or validate num_aic hardware limit."
        )
    resolved = max_device_groups if num_aic is None else int(num_aic)
    max_aic = min(_MAX_AIC_GROUPS, max_device_groups)
    if not (1 <= resolved <= max_aic):
        raise ParametersInvalid(
            f"{op_label}: requires 1 <= num_aic <= {max_aic} "
            f"(device limit={max_device_groups}, kernel max={_MAX_AIC_GROUPS}), got num_aic={resolved}"
        )
    return resolved


def normalize_group_sizes(shared_group_sizes: Sequence[int] | None) -> list[int] | None:
    """Convert optional ``shared_group_sizes`` sequence to ``list[int]`` for TorchScript/custom ops."""
    if shared_group_sizes is None:
        return None
    if isinstance(shared_group_sizes, (str, bytes)) or not isinstance(shared_group_sizes, Sequence):
        raise ParametersInvalid(f"shared_group_sizes must be a sequence of ints or None, got {shared_group_sizes!r}")
    out: list[int] = []
    for val in shared_group_sizes:
        if not is_valid_int(val):
            raise ParametersInvalid(f"shared_group_sizes entries must be ints, got {shared_group_sizes!r}")
        out.append(int(val))
    return out


def _read_vendor_load_priority(vendors_dir: Path) -> list[str]:
    cfg = vendors_dir / "config.ini"
    if not cfg.is_file():
        return []
    try:
        for raw_line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if line.startswith("load_priority="):
                return [v.strip() for v in line[len("load_priority=") :].split(",") if v.strip()]
    except OSError:
        return []
    return []


def _candidate_cust_opapi_libs() -> tuple[str, ...]:
    """Locate ``libcust_opapi.so`` candidates mirroring ``csrc/plugin/find_op_path.cpp``."""
    raw_candidates: list[Path] = []

    custom_opp = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    for entry in custom_opp.split(":"):
        entry = entry.strip()
        if entry:
            raw_candidates.append(Path(entry) / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)

    pkg_vendors = Path(__file__).resolve().parents[2] / "ops" / "vendors"
    if pkg_vendors.is_dir():
        vendors = _read_vendor_load_priority(pkg_vendors)
        if not vendors:
            vendors = sorted(p.name for p in pkg_vendors.iterdir() if p.is_dir())
        for vendor in vendors:
            raw_candidates.append(pkg_vendors / vendor / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)

    ascend_opp = os.environ.get("ASCEND_OPP_PATH", "").strip()
    if ascend_opp:
        opp_vendors = Path(ascend_opp) / "vendors"
        for vendor in _read_vendor_load_priority(opp_vendors):
            raw_candidates.append(opp_vendors / vendor / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)

    seen: set[str] = set()
    resolved: list[str] = []
    for path in raw_candidates:
        if not path.is_file():
            continue
        real = str(path.resolve())
        if real not in seen:
            seen.add(real)
            resolved.append(real)
    return tuple(resolved)


def _has_aclnn_symbols(aclnn_symbol: str) -> bool:
    """Return True if both ``aclnn_symbol`` and ``<aclnn_symbol>GetWorkspaceSize`` exist in ``libcust_opapi.so``."""
    cache_key = (
        aclnn_symbol,
        os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""),
        os.environ.get("ASCEND_OPP_PATH", ""),
    )
    if cache_key in _ACLNN_AVAILABLE_CACHE:
        return True
    ws_symbol = f"{aclnn_symbol}GetWorkspaceSize"
    for lib_path in _candidate_cust_opapi_libs():
        try:
            handle = ctypes.CDLL(lib_path)
        except OSError:
            continue
        if hasattr(handle, aclnn_symbol) and hasattr(handle, ws_symbol):
            _ACLNN_AVAILABLE_CACHE.add(cache_key)
            return True
    return False


def is_op_backend_available(op_name: str, aclnn_symbol: str) -> bool:
    """Check both ``torch.ops.mindiesd.<op_name>`` schema registration and underlying ACLNN symbols."""
    ns = getattr(torch.ops, "mindiesd", None)
    if ns is None or not hasattr(ns, op_name):
        return False
    return _has_aclnn_symbols(aclnn_symbol)


def require_op_backend_available(op_name: str, aclnn_symbol: str) -> None:
    """Fail fast with ``ParametersInvalid`` when the custom op schema or ACLNN library symbol is missing."""
    if not is_op_backend_available(op_name, aclnn_symbol):
        raise ParametersInvalid(
            f"{op_name}: Ascend 950 operator backend is unavailable "
            f"(missing torch.ops.mindiesd.{op_name} schema or {aclnn_symbol} / "
            f"{aclnn_symbol}GetWorkspaceSize symbol in {_CUST_OPAPI_LIB_NAME})"
        )


def _require_tensor(op_label: str, name: str, val: object, *, optional: bool = False) -> None:
    if optional and val is None:
        return
    if not isinstance(val, torch.Tensor):
        expected = "torch.Tensor or None" if optional else "torch.Tensor"
        raise ParametersInvalid(f"{op_label}: {name} must be a {expected}, got {type(val).__name__}")


def validate_bf16_weight_tensors(
    op_label: str,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
) -> None:
    """Validate that raw BF16 weight arguments are ``torch.Tensor`` (or ``None`` for optional shared weights)."""
    _require_tensor(op_label, "w_gate", w_gate)
    _require_tensor(op_label, "w_up", w_up)
    _require_tensor(op_label, "w_down", w_down)
    _require_tensor(op_label, "w_shared_fc1", w_shared_fc1, optional=True)
    _require_tensor(op_label, "w_shared_fc2", w_shared_fc2, optional=True)


def validate_mixed_weight_tensors(
    op_label: str,
    w_gate: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    *,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc1_scale: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    w_shared_fc2_scale: torch.Tensor | None = None,
) -> None:
    """Validate that raw MXFP4/MXFP8 weight/scale arguments are ``torch.Tensor`` (or ``None`` if optional)."""
    for name, val in (
        ("w_gate", w_gate),
        ("w_gate_scale", w_gate_scale),
        ("w_up", w_up),
        ("w_up_scale", w_up_scale),
        ("w_down", w_down),
        ("w_down_scale", w_down_scale),
    ):
        _require_tensor(op_label, name, val)
    for name, val in (
        ("w_shared_fc1", w_shared_fc1),
        ("w_shared_fc1_scale", w_shared_fc1_scale),
        ("w_shared_fc2", w_shared_fc2),
        ("w_shared_fc2_scale", w_shared_fc2_scale),
    ):
        _require_tensor(op_label, name, val, optional=True)


validate_w8a8_weight_tensors = validate_mixed_weight_tensors
validate_w4a4_weight_tensors = validate_mixed_weight_tensors


def validate_router_weight_tensors(
    op_label: str,
    gate_hi: torch.Tensor,
    *,
    gate_lo: torch.Tensor | None = None,
    expert_bias: torch.Tensor | None = None,
) -> None:
    """Validate that raw router weight arguments are ``torch.Tensor`` (or ``None`` if optional)."""
    _require_tensor(op_label, "gate_hi", gate_hi)
    _require_tensor(op_label, "gate_lo", gate_lo, optional=True)
    _require_tensor(op_label, "expert_bias", expert_bias, optional=True)

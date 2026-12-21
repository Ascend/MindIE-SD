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

"""Internal Ascend 950 BF16 local MoE FFN API (no inter-card communication).

Provides ``local_moe_ffn`` with a unified two-group interface:
- Routed experts: ``x`` in ``[S, H, 256]`` or ``[S, 256]`` (``H=1``) with BF16 weights
  ``w_gate``, ``w_up``, ``w_down`` in 3D ``[H * E, ...]`` or 4D ``[H, E, ...]``.
- Optional unified shared/modality experts: ``x_shared`` in ``[M_sh, 3072]`` with
  stacked BF16 weights ``w_shared_fc1`` in ``[N, 2560, 3072]`` and ``w_shared_fc2``
  in ``[N, 3072, 1280]`` (``1 <= N <= 4``), where axis 0 stacks experts (index ``0``
  is the shared expert and indices ``1..N-1`` correspond to ``shared_group_sizes``).
  Axis 1 of ``w_shared_fc1`` (``2560 = 2 * 1280`` rows) uses a **row-interleaved**
  gate/up layout ``[g0, u0, g1, u1, ...]`` (even rows ``0::2`` are gate, odd rows
  ``1::2`` are up), NOT a concatenated ``[gate; up]`` layout.

When supported on Ascend 950 (``NPUDevice.A5``), dispatches zero-copy slices to the
underlying ``torch.ops.mindiesd.local_moe_ffn`` kernel; otherwise falls back to
an exact BF16 PyTorch reference implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import os
from pathlib import Path

import torch

from ..utils import ParametersInvalid
from ..utils.get_platform import NPUDevice, get_npu_device
from ._custom_ops import local_moe_ffn as _local_moe_ffn_op

D_HEAD: int = 256
D_EXPERT: int = 1280
D_HIDDEN_SHARED: int = 3072
D_INTER_SHARED: int = 1280
MAX_SHARED_GROUPS: int = 3
MAX_SHARED_EXPERTS: int = 1 + MAX_SHARED_GROUPS
SWIGLU_ALPHA: float = 1.702
SWIGLU_LIMIT: float = 7.0
EXP_ARG_CAP: float = 80.0

_TOP_K = 6
_MAX_AIC_GROUPS = 32
_FALLBACK_NUM_GROUPS = 20
_MAX_EXPERTS_PER_HEAD = 256
_MAX_OWN_EXPERTS_KERNEL = 96
_MAX_KERNEL_HEADS = 13
_TILE_M_SH = 128
_SH_MAX_TILES_PER_GROUP = 20
_MAX_N_CAP = ((1 << 31) - 1) // D_HEAD  # 8,388,607
_ACLNN_EXEC_SYMBOL = "aclnnLocalMoeFfn"
_ACLNN_WORKSPACE_SYMBOL = "aclnnLocalMoeFfnGetWorkspaceSize"
_CUST_OPAPI_LIB_NAME = "libcust_opapi.so"
_DEFAULT_PACKAGE_VENDORS = ("customize_transformer", "aie_ascendc", "customize")

_DEVICE_GROUPS_CACHE: dict[int, int] = {}
_ACLNN_SYMBOL_CACHE: dict[tuple[str, int, int, int], bool] = {}


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _device_matches(actual: torch.device, expected: torch.device | None) -> bool:
    if expected is None:
        return True
    if actual.type != expected.type:
        return False
    return expected.index is None or actual.index == expected.index


def _resolve_device_index(device: torch.device | int | None = None) -> int:
    if device is None:
        return int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0
    if isinstance(device, int):
        return device
    if device.index is not None:
        return int(device.index)
    return int(torch.npu.current_device()) if hasattr(torch, "npu") and torch.npu.is_available() else 0


def _probe_device_num_groups(device: torch.device | int | None = None) -> int | None:
    """Probe physical MIX AIC group count G in [1, 32] (V = 2 * G AIVs); return None if probing fails.

    Only validated hardware topologies are cached in ``_DEVICE_GROUPS_CACHE`` so transient probe errors
    never poison subsequent calls on the same device.
    """
    dev_idx = _resolve_device_index(device)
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


def _get_device_num_groups(device: torch.device | int | None = None) -> int:
    """Resolve physical MIX AIC group count G in [1, 32], falling back to 20 when probing fails."""
    probed = _probe_device_num_groups(device)
    return _FALLBACK_NUM_GROUPS if probed is None else probed


def _normalize_routed_inputs(
    x: object,
    topk_probs: object,
    topk_indices: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool]:
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.ndim not in (2, 3):
        raise ParametersInvalid(f"x must be BF16 2D [S, {D_HEAD}] or 3D [S, H, {D_HEAD}] tensor")
    if x.ndim == 2:
        if int(x.shape[1]) != D_HEAD:
            raise ParametersInvalid(f"x must have last dim {D_HEAD}, got {tuple(x.shape)}")
        s_len = int(x.shape[0])
        heads = 1
        x_3d = x.unsqueeze(1)
        squeeze_output = True
    else:
        if int(x.shape[2]) != D_HEAD:
            raise ParametersInvalid(f"x must have last dim {D_HEAD}, got {tuple(x.shape)}")
        s_len = int(x.shape[0])
        heads = int(x.shape[1])
        if heads <= 0:
            raise ParametersInvalid(f"x must have H > 0, got shape={tuple(x.shape)}")
        x_3d = x
        squeeze_output = False

    if not isinstance(topk_indices, torch.Tensor) or not isinstance(topk_probs, torch.Tensor):
        raise ParametersInvalid("topk_indices and topk_probs must be torch.Tensor")
    if topk_indices.device != x.device or topk_probs.device != x.device:
        raise ParametersInvalid("topk_indices and topk_probs must be on the same device as x")
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ParametersInvalid(f"topk_indices must be int32 or int64, got {topk_indices.dtype}")
    if not topk_probs.is_floating_point():
        raise ParametersInvalid(f"topk_probs must be floating-point tensor, got dtype={topk_probs.dtype}")

    if squeeze_output and topk_indices.ndim == 2 and tuple(topk_indices.shape) == (s_len, _TOP_K):
        idx_3d = topk_indices.unsqueeze(0)
    elif tuple(topk_indices.shape) == (heads, s_len, _TOP_K):
        idx_3d = topk_indices
    else:
        expected = f"{(s_len, _TOP_K)} or {(1, s_len, _TOP_K)}" if squeeze_output else f"{(heads, s_len, _TOP_K)}"
        raise ParametersInvalid(f"topk_indices must have shape {expected}, got {tuple(topk_indices.shape)}")

    if squeeze_output and topk_probs.ndim == 2 and tuple(topk_probs.shape) == (s_len, _TOP_K):
        probs_3d = topk_probs.unsqueeze(0)
    elif tuple(topk_probs.shape) == (heads, s_len, _TOP_K):
        probs_3d = topk_probs
    else:
        expected = f"{(s_len, _TOP_K)} or {(1, s_len, _TOP_K)}" if squeeze_output else f"{(heads, s_len, _TOP_K)}"
        raise ParametersInvalid(
            f"topk_probs must be floating-point tensor of shape {expected}, "
            f"got shape={tuple(topk_probs.shape)} dtype={topk_probs.dtype}"
        )

    return x_3d, probs_3d, idx_3d, s_len, heads, squeeze_output


def _flatten_routed_weight(tensor: torch.Tensor, heads: int, num_experts: int, d0: int, d1: int) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.view(heads * num_experts, d0, d1)
    return tensor


def _parse_shared_group_sizes(
    m_sh: int,
    shared_group_sizes: Sequence[int] | None,
    num_shared_experts: int,
) -> tuple[int, int, int]:
    if not _is_valid_int(num_shared_experts) or not (1 <= num_shared_experts <= MAX_SHARED_EXPERTS):
        raise ParametersInvalid(
            f"Shared expert count N must be in [1, {MAX_SHARED_EXPERTS}], got {num_shared_experts!r}"
        )
    if shared_group_sizes is None:
        if num_shared_experts != 1:
            raise ParametersInvalid(
                f"shared_group_sizes is required when w_shared_fc1/w_shared_fc2 have N={num_shared_experts} "
                f"experts (expected {num_shared_experts - 1} group sizes)"
            )
        return (m_sh, 0, 0)
    if isinstance(shared_group_sizes, (str, bytes)) or not isinstance(shared_group_sizes, Sequence):
        raise ParametersInvalid(
            f"shared_group_sizes must be a sequence of 1..{MAX_SHARED_GROUPS} ints, got {shared_group_sizes!r}"
        )
    n_groups = len(shared_group_sizes)
    if not (1 <= n_groups <= MAX_SHARED_GROUPS):
        raise ParametersInvalid(
            f"shared_group_sizes must have 1 to {MAX_SHARED_GROUPS} entries, got {shared_group_sizes!r}"
        )
    if num_shared_experts != 1 + n_groups:
        raise ParametersInvalid(
            f"Shared expert count N={num_shared_experts} must equal 1 + len(shared_group_sizes) ({1 + n_groups})"
        )
    parsed: list[int] = []
    for val in shared_group_sizes:
        if not _is_valid_int(val):
            raise ParametersInvalid(f"shared_group_sizes entries must be ints, got {shared_group_sizes!r}")
        ival = int(val)
        if ival < 0:
            raise ParametersInvalid(
                f"shared_group_sizes={tuple(shared_group_sizes)} must be nonnegative ints summing to M_sh={m_sh}"
            )
        parsed.append(ival)
    if sum(parsed) != m_sh:
        raise ParametersInvalid(f"shared_group_sizes={tuple(parsed)} must be nonnegative ints summing to M_sh={m_sh}")
    return (parsed[0], parsed[1] if n_groups > 1 else 0, parsed[2] if n_groups > 2 else 0)


def _check_bf16_tensor(
    tensor: object, expected_shapes: tuple[tuple[int, ...], ...], device: torch.device | None
) -> bool:
    if not isinstance(tensor, torch.Tensor):
        return False
    if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
        return False
    if not _device_matches(tensor.device, device):
        return False
    return tuple(tensor.shape) in expected_shapes


def _swiglu7_f32(gate_bf16: torch.Tensor, up_bf16: torch.Tensor) -> torch.Tensor:
    """Exact FP32 ClippedSwiGLU7 matching device VFs (BF16 clamp before FP32 math)."""
    g = gate_bf16.clamp(max=SWIGLU_LIMIT).to(torch.float32)
    u = up_bf16.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT).to(torch.float32)
    neg_arg = (-SWIGLU_ALPHA * g).clamp(max=EXP_ARG_CAP)
    return (g * (u + 1.0)) / (1.0 + torch.exp(neg_arg))


def torch_routed_moe_ffn_bf16_ref(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16 PyTorch reference for routed local MoE FFN (ClippedSwiGLU7)."""
    x_3d, probs_3d, idx_3d, seq_len, heads, squeeze_output = _normalize_routed_inputs(x, topk_probs, topk_indices)
    wg = _flatten_routed_weight(w_gate, heads, int(num_experts), D_HEAD, D_EXPERT)
    wu = _flatten_routed_weight(w_up, heads, int(num_experts), D_HEAD, D_EXPERT)
    wd = _flatten_routed_weight(w_down, heads, int(num_experts), D_EXPERT, D_HEAD)

    device = x_3d.device
    if seq_len == 0:
        empty = torch.empty((0, heads, D_HEAD), device=device, dtype=torch.bfloat16)
        return empty.squeeze(1) if squeeze_output else empty

    out_f32 = torch.zeros((seq_len, heads, D_HEAD), device=device, dtype=torch.float32)
    for h in range(heads):
        x_h = x_3d[:, h, :].to(torch.bfloat16)
        idx_h = idx_3d[h].to(torch.int64)
        prob_h = probs_3d[h].to(torch.float32)

        s_grid = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(1).expand_as(idx_h)
        flat_e = idx_h.reshape(-1)
        flat_s = s_grid.reshape(-1)
        flat_p = prob_h.reshape(-1)

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        sorted_s = flat_s[order]
        sorted_p = flat_p[order]

        counts = torch.bincount(sorted_e, minlength=num_experts).tolist()
        cursor = 0
        e_base = h * num_experts
        for local_e, m_e in enumerate(counts):
            if m_e == 0:
                continue
            stop = cursor + m_e
            tok_idx = sorted_s[cursor:stop]
            tok_prob = sorted_p[cursor:stop]
            cursor = stop

            fe = e_base + local_e
            x_e = x_h.index_select(0, tok_idx).to(torch.float32)
            gate_bf16 = (x_e @ wg[fe].to(torch.float32)).to(torch.bfloat16)
            up_bf16 = (x_e @ wu[fe].to(torch.float32)).to(torch.bfloat16)
            hidden_bf16 = _swiglu7_f32(gate_bf16, up_bf16).to(torch.bfloat16)
            y_e = (hidden_bf16.to(torch.float32) @ wd[fe].to(torch.float32)).to(torch.bfloat16)
            out_f32[:, h, :].index_add_(0, tok_idx, y_e.to(torch.float32) * tok_prob.unsqueeze(-1))

    out_bf16 = out_f32.to(torch.bfloat16)
    return out_bf16.squeeze(1) if squeeze_output else out_bf16


def torch_dense_moe_ffn_bf16_ref(
    x_shared: torch.Tensor,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    shared_group_sizes: Sequence[int] | None = None,
    *,
    row_chunk: int = 4096,
) -> torch.Tensor:
    """Exact BF16 PyTorch reference for unified shared + optional modality experts.

    ``w_shared_fc1`` has shape ``[N, 2560, 3072]`` where axis 1 uses row-interleaved
    gate/up layout ``[g0, u0, g1, u1, ...]`` (even rows ``0::2`` = gate, odd rows
    ``1::2`` = up), NOT concatenated ``[gate; up]``. ``w_shared_fc2`` has shape
    ``[N, 3072, 1280]``.
    """
    if not _is_valid_int(row_chunk) or row_chunk <= 0:
        raise ParametersInvalid(f"row_chunk must be a positive int, got {row_chunk!r}")
    if w_shared_fc1.ndim != 3 or w_shared_fc2.ndim != 3 or w_shared_fc1.shape[0] != w_shared_fc2.shape[0]:
        raise ParametersInvalid(
            f"w_shared_fc1 and w_shared_fc2 must be 3D tensors with matching expert count N, "
            f"got {tuple(w_shared_fc1.shape)} and {tuple(w_shared_fc2.shape)}"
        )
    m_sh = int(x_shared.shape[0])
    n_shared = int(w_shared_fc1.shape[0])
    group_sizes_3 = _parse_shared_group_sizes(m_sh, shared_group_sizes, n_shared)
    if m_sh == 0:
        return torch.empty((0, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=x_shared.device)

    # w_shared_fc1 axis 1 is row-interleaved [g0, u0, g1, u1, ...]: 0::2 is gate, 1::2 is up.
    w_base_fc1 = w_shared_fc1[0]
    w_base_fc2 = w_shared_fc2[0]
    w_sh1_g_t = w_base_fc1[0::2].to(torch.float32).t().contiguous()
    w_sh1_u_t = w_base_fc1[1::2].to(torch.float32).t().contiguous()
    w_sh2_t = w_base_fc2.to(torch.float32).t().contiguous()

    out_bf16 = torch.empty((m_sh, D_HIDDEN_SHARED), dtype=torch.bfloat16, device=x_shared.device)
    if n_shared > 1:
        n_groups = n_shared - 1
        cursor = 0
        for mod_id in range(n_groups):
            sz = group_sizes_3[mod_id]
            if sz == 0:
                continue
            wm1 = w_shared_fc1[1 + mod_id]
            wm2 = w_shared_fc2[1 + mod_id]
            wm1_g_t = wm1[0::2].to(torch.float32).t().contiguous()
            wm1_u_t = wm1[1::2].to(torch.float32).t().contiguous()
            wm2_t = wm2.to(torch.float32).t().contiguous()
            for c0 in range(0, sz, row_chunk):
                c1 = min(c0 + row_chunk, sz)
                part = x_shared[cursor + c0 : cursor + c1].to(torch.bfloat16).to(torch.float32)
                sh_h = _swiglu7_f32((part @ w_sh1_g_t).to(torch.bfloat16), (part @ w_sh1_u_t).to(torch.bfloat16)).to(
                    torch.bfloat16
                )
                mod_h = _swiglu7_f32((part @ wm1_g_t).to(torch.bfloat16), (part @ wm1_u_t).to(torch.bfloat16)).to(
                    torch.bfloat16
                )
                out_f32 = (sh_h.to(torch.float32) @ w_sh2_t) + (mod_h.to(torch.float32) @ wm2_t)
                out_bf16[cursor + c0 : cursor + c1] = out_f32.to(torch.bfloat16)
            cursor += sz
    else:
        for c0 in range(0, m_sh, row_chunk):
            c1 = min(c0 + row_chunk, m_sh)
            part = x_shared[c0:c1].to(torch.bfloat16).to(torch.float32)
            sh_h = _swiglu7_f32((part @ w_sh1_g_t).to(torch.bfloat16), (part @ w_sh1_u_t).to(torch.bfloat16)).to(
                torch.bfloat16
            )
            out_bf16[c0:c1] = (sh_h.to(torch.float32) @ w_sh2_t).to(torch.bfloat16)
    return out_bf16


def is_local_moe_ffn_bf16_weights(
    *,
    num_heads: int,
    num_experts: int,
    device: torch.device | str | None = None,
    w_gate: torch.Tensor | None = None,
    w_up: torch.Tensor | None = None,
    w_down: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    num_shared_experts: int | None = None,
) -> bool:
    """Return True iff the provided weights match the ``local_moe_ffn`` BF16 contract.

    Note: ``w_shared_fc1`` (shape ``[N, 2560, 3072]``) must use row-interleaved gate/up
    layout ``[g0, u0, g1, u1, ...]`` along axis 1 (even rows ``0::2`` = gate, odd rows
    ``1::2`` = up).
    """
    if not _is_valid_int(num_heads) or not _is_valid_int(num_experts) or num_heads <= 0 or num_experts <= 0:
        return False
    if num_shared_experts is not None and (
        not _is_valid_int(num_shared_experts) or not (0 <= num_shared_experts <= MAX_SHARED_EXPERTS)
    ):
        return False

    h = int(num_heads)
    e = int(num_experts)
    total_e = h * e
    dev = torch.device(device) if isinstance(device, str) else device
    routed_checks = (
        (w_gate, ((total_e, D_HEAD, D_EXPERT), (h, e, D_HEAD, D_EXPERT))),
        (w_up, ((total_e, D_HEAD, D_EXPERT), (h, e, D_HEAD, D_EXPERT))),
        (w_down, ((total_e, D_EXPERT, D_HEAD), (h, e, D_EXPERT, D_HEAD))),
    )
    resolved_dev = dev
    for tensor, shapes in routed_checks:
        if not _check_bf16_tensor(tensor, shapes, resolved_dev):
            return False
        if isinstance(tensor, torch.Tensor) and (resolved_dev is None or resolved_dev.index is None):
            resolved_dev = tensor.device

    if w_shared_fc1 is None and w_shared_fc2 is None:
        return num_shared_experts in (None, 0)
    if w_shared_fc1 is None or w_shared_fc2 is None:
        return False
    if not isinstance(w_shared_fc1, torch.Tensor) or not isinstance(w_shared_fc2, torch.Tensor):
        return False
    if w_shared_fc1.ndim != 3 or w_shared_fc2.ndim != 3:
        return False
    n_shared = int(w_shared_fc1.shape[0])
    if not (1 <= n_shared <= MAX_SHARED_EXPERTS) or int(w_shared_fc2.shape[0]) != n_shared:
        return False
    if num_shared_experts is not None and n_shared != int(num_shared_experts):
        return False

    sh_fc1_rows = 2 * D_INTER_SHARED
    shared_checks = (
        (w_shared_fc1, ((n_shared, sh_fc1_rows, D_HIDDEN_SHARED),)),
        (w_shared_fc2, ((n_shared, D_HIDDEN_SHARED, D_INTER_SHARED),)),
    )
    for tensor, shapes in shared_checks:
        if not _check_bf16_tensor(tensor, shapes, resolved_dev):
            return False
    return True


def _is_custom_op_registered() -> bool:
    if not hasattr(torch.ops, "mindiesd"):
        return False
    return hasattr(torch.ops.mindiesd, "local_moe_ffn")


def _get_package_vendors_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "ops" / "vendors"


def _parse_vendors_config(vendors_dir: Path) -> list[Path]:
    config_file = vendors_dir / "config.ini"
    if not config_file.is_file():
        return []
    try:
        with open(config_file, encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if line.startswith("load_priority="):
                    value = line[len("load_priority=") :]
                    return [
                        vendors_dir / vendor.strip() / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME
                        for vendor in value.split(",")
                        if vendor.strip()
                    ]
    except OSError:
        return []
    return []


def _iter_custom_opapi_lib_paths() -> list[str]:
    """Enumerate candidate ``libcust_opapi.so`` paths matching ``csrc/plugin/find_op_path.cpp``."""
    candidates: list[Path] = []
    custom_opp_path = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    for entry in custom_opp_path.split(":"):
        cleaned = entry.strip()
        if cleaned:
            candidates.append(Path(cleaned) / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)

    pkg_vendors = _get_package_vendors_dir()
    candidates.extend(_parse_vendors_config(pkg_vendors))
    for vendor in _DEFAULT_PACKAGE_VENDORS:
        candidates.append(pkg_vendors / vendor / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)
    if pkg_vendors.is_dir():
        try:
            subdirs = sorted(pkg_vendors.iterdir())
        except OSError:
            subdirs = []
        for subdir in subdirs:
            if subdir.is_dir():
                candidates.append(subdir / "op_api" / "lib" / _CUST_OPAPI_LIB_NAME)

    ascend_opp_path = os.environ.get("ASCEND_OPP_PATH", "").strip()
    if ascend_opp_path:
        candidates.extend(_parse_vendors_config(Path(ascend_opp_path) / "vendors"))

    resolved: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        real_path = os.path.realpath(str(candidate))
        if real_path not in seen:
            seen.add(real_path)
            resolved.append(real_path)
    return resolved


def _has_aclnn_symbols(lib_path: str) -> bool:
    try:
        st = os.stat(lib_path)
    except OSError:
        return False
    cache_key = (lib_path, st.st_mtime_ns, st.st_size, id(ctypes.CDLL))
    cached = _ACLNN_SYMBOL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        lib = ctypes.CDLL(lib_path)
    except OSError:
        _ACLNN_SYMBOL_CACHE[cache_key] = False
        return False
    has_both = hasattr(lib, _ACLNN_EXEC_SYMBOL) and hasattr(lib, _ACLNN_WORKSPACE_SYMBOL)
    _ACLNN_SYMBOL_CACHE[cache_key] = has_both
    return has_both


def _is_aclnn_op_available() -> bool:
    return any(_has_aclnn_symbols(lib_path) for lib_path in _iter_custom_opapi_lib_paths())


def _check_kernel_availability() -> str | None:
    if not _is_custom_op_registered():
        return "Custom operator torch.ops.mindiesd.local_moe_ffn is not registered."
    if not _is_aclnn_op_available():
        return (
            f"Underlying ACLNN implementation ({_ACLNN_EXEC_SYMBOL} / {_ACLNN_WORKSPACE_SYMBOL}) "
            f"was not found in {_CUST_OPAPI_LIB_NAME}."
        )
    return None


def _check_kernel_runtime_bounds(
    *,
    s_len: int,
    heads: int,
    num_experts: int,
    m_sh: int,
    group_sizes_3: tuple[int, int, int],
    resolved_aic: int,
    max_device_groups: int = _MAX_AIC_GROUPS,
) -> str | None:
    max_aic = min(_MAX_AIC_GROUPS, max_device_groups)
    if not (1 <= resolved_aic <= max_aic):
        return (
            f"requires 1 <= num_aic <= {max_aic} "
            f"(device limit={max_device_groups}, kernel max={_MAX_AIC_GROUPS}), got num_aic={resolved_aic}"
        )
    if s_len <= 0:
        return f"requires non-empty routed input (S > 0), got S={s_len}"
    if m_sh <= 0:
        return f"BF16 Ascend 950 kernel requires non-empty shared input (M_sh > 0), got M_sh={m_sh}"
    if not (1 <= heads <= _MAX_KERNEL_HEADS):
        return f"requires 1 <= H <= {_MAX_KERNEL_HEADS}, got H={heads}"
    if not (1 <= num_experts <= _MAX_EXPERTS_PER_HEAD):
        return f"requires 1 <= num_experts <= {_MAX_EXPERTS_PER_HEAD}, got num_experts={num_experts}"

    total_e = heads * num_experts
    max_e = 2 * resolved_aic * _MAX_OWN_EXPERTS_KERNEL
    if total_e > max_e:
        return f"requires H * num_experts <= {max_e} (V={2 * resolved_aic}), got {total_e}"

    n_cap = heads * s_len * _TOP_K + 15 * total_e + 16
    if n_cap > _MAX_N_CAP:
        return f"N_cap={n_cap} exceeds int32 row-offset limit ({_MAX_N_CAP})"

    total_sh_tiles = sum((m + _TILE_M_SH - 1) // _TILE_M_SH for m in group_sizes_3)
    m_max = max(1, (total_sh_tiles + resolved_aic - 1) // resolved_aic)
    if m_max > _SH_MAX_TILES_PER_GROUP:
        return f"M_max={m_max} shared tiles/AIC exceeds limit {_SH_MAX_TILES_PER_GROUP}"
    return None


def is_local_moe_ffn_supported(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    *,
    w_gate: torch.Tensor | None = None,
    w_up: torch.Tensor | None = None,
    w_down: torch.Tensor | None = None,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    num_aic: int | None = None,
) -> bool:
    """Return True if the Ascend 950 BF16 kernel can serve this ``local_moe_ffn`` call."""
    if not isinstance(x, torch.Tensor) or x.device.type != "npu":
        return False
    if get_npu_device() != NPUDevice.A5:
        return False
    if x_shared is None:
        return False
    if not _is_valid_int(num_experts) or num_experts <= 0:
        return False
    if num_aic is not None and not _is_valid_int(num_aic):
        return False

    try:
        _, _, _, s_len, heads, _ = _normalize_routed_inputs(x, topk_probs, topk_indices)
    except ParametersInvalid:
        return False

    if not isinstance(x_shared, torch.Tensor) or x_shared.ndim != 2 or x_shared.dtype != torch.bfloat16:
        return False
    if int(x_shared.shape[1]) != D_HIDDEN_SHARED or x_shared.device != x.device:
        return False
    if w_shared_fc1 is None or w_shared_fc2 is None:
        return False

    if not is_local_moe_ffn_bf16_weights(
        num_heads=heads,
        num_experts=int(num_experts),
        device=x.device,
        w_gate=w_gate,
        w_up=w_up,
        w_down=w_down,
        w_shared_fc1=w_shared_fc1,
        w_shared_fc2=w_shared_fc2,
    ):
        return False

    try:
        n_shared = int(w_shared_fc1.shape[0])
        group_sizes_3 = _parse_shared_group_sizes(int(x_shared.shape[0]), shared_group_sizes, n_shared)
        max_device_groups = _probe_device_num_groups(x.device)
    except (ParametersInvalid, TypeError, ValueError):
        return False
    if max_device_groups is None:
        return False
    resolved_aic = max_device_groups if num_aic is None else int(num_aic)

    if _check_kernel_availability() is not None:
        return False

    bound_err = _check_kernel_runtime_bounds(
        s_len=s_len,
        heads=heads,
        num_experts=int(num_experts),
        m_sh=int(x_shared.shape[0]),
        group_sizes_3=group_sizes_3,
        resolved_aic=resolved_aic,
        max_device_groups=max_device_groups,
    )
    return bound_err is None


def local_moe_ffn(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    *,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x_shared: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor | None = None,
    w_shared_fc2: torch.Tensor | None = None,
    shared_group_sizes: Sequence[int] | None = None,
    fused: bool | None = None,
    validate_indices: bool = False,
    num_aic: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Internal BF16 local MoE FFN forward (no inter-card communication).

    Args:
        x: Routed input tensor of shape ``[S, H, 256]`` or ``[S, 256]`` (``H=1``) in ``bfloat16``.
        topk_probs: Routing probabilities of shape ``[H, S, 6]`` (or ``[S, 6]`` when ``x`` is 2D).
        topk_indices: Local expert indices of shape ``[H, S, 6]`` (or ``[S, 6]`` when ``x`` is 2D),
            in ``int32`` or ``int64``.
        num_experts: Number of routed experts per head (``1 <= num_experts <= 256``).
        w_gate: Contiguous BF16 routed gate weight ``[H * E, 256, 1280]`` or ``[H, E, 256, 1280]``.
        w_up: Contiguous BF16 routed up weight ``[H * E, 256, 1280]`` or ``[H, E, 256, 1280]``.
        w_down: Contiguous BF16 routed down weight ``[H * E, 1280, 256]`` or ``[H, E, 1280, 256]``.
        x_shared: Optional shared/modality input tensor of shape ``[M_sh, 3072]`` in ``bfloat16``.
            When ``None``, ``w_shared_fc1``, ``w_shared_fc2``, and ``shared_group_sizes`` must also
            be ``None`` and the second output is ``None``.
        w_shared_fc1: Optional contiguous BF16 FC1 weight ``[N, 2560, 3072]`` (``1 <= N <= 4``),
            where index ``0`` is the shared expert and ``1..N-1`` are modality experts. Axis 1
            (``2560 = 2 * 1280`` rows) uses a **row-interleaved** gate/up layout
            ``[g0, u0, g1, u1, ...]`` (even rows ``0::2`` = gate, odd rows ``1::2`` = up), NOT
            concatenated ``[gate; up]``.
        w_shared_fc2: Optional contiguous BF16 stacked FC2 weight ``[N, 3072, 1280]`` matching ``N``.
        shared_group_sizes: Optional sequence of ``1..3`` nonnegative token counts summing to ``M_sh``.
            Must be ``None`` iff ``N == 1``; otherwise ``N == 1 + len(shared_group_sizes)``.
        fused: ``None`` auto-selects the Ascend 950 kernel when supported; ``True`` requires
            kernel execution and fails fast; ``False`` forces the exact PyTorch reference.
        validate_indices: If ``True``, validates ``0 <= topk_indices < num_experts`` before launch.
        num_aic: Optional MIX AIC group count override ``1 <= num_aic <= min(32, device_groups)``.

    Returns:
        Tuple ``(out_routed, out_shared)`` where ``out_routed`` matches ``x.shape`` in ``bfloat16``,
        and ``out_shared`` is BF16 ``[M_sh, 3072]`` when ``x_shared`` is provided or ``None`` otherwise.
    """
    if fused is not None and not isinstance(fused, bool):
        raise ParametersInvalid(f"fused must be bool or None, got {type(fused).__name__}")
    if not isinstance(validate_indices, bool):
        raise ParametersInvalid(f"validate_indices must be bool, got {type(validate_indices).__name__}")
    if not _is_valid_int(num_experts) or num_experts <= 0:
        raise ParametersInvalid(f"num_experts must be a positive int, got {num_experts!r}")
    if num_aic is not None and not _is_valid_int(num_aic):
        raise ParametersInvalid(f"num_aic must be an int or None, got {num_aic!r}")

    x_3d, probs_3d, idx_3d, s_len, heads, squeeze_output = _normalize_routed_inputs(x, topk_probs, topk_indices)

    if validate_indices and s_len > 0:
        min_idx = int(idx_3d.min().item())
        max_idx = int(idx_3d.max().item())
        if min_idx < 0 or max_idx >= num_experts:
            raise ParametersInvalid(
                f"topk_indices values must be in [0, {num_experts}), got range [{min_idx}, {max_idx}]"
            )

    if x_shared is None:
        if w_shared_fc1 is not None or w_shared_fc2 is not None or shared_group_sizes is not None:
            raise ParametersInvalid(
                "When x_shared is None, w_shared_fc1, w_shared_fc2, and shared_group_sizes must all be None"
            )
        if not is_local_moe_ffn_bf16_weights(
            num_heads=heads,
            num_experts=int(num_experts),
            device=x_3d.device,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
            num_shared_experts=0,
        ):
            raise ParametersInvalid(
                "Routed weights do not satisfy the local_moe_ffn BF16 contract: expected contiguous BF16 "
                f"w_gate/w_up=[{heads * num_experts}, {D_HEAD}, {D_EXPERT}] or [{heads}, {num_experts}, {D_HEAD}, "
                f"{D_EXPERT}], and w_down=[{heads * num_experts}, {D_EXPERT}, {D_HEAD}] or "
                f"[{heads}, {num_experts}, {D_EXPERT}, {D_HEAD}] on {x_3d.device}."
            )
        if fused is True:
            raise ParametersInvalid(
                "local_moe_ffn(fused=True): BF16 Ascend 950 kernel requires x_shared (M_sh > 0); "
                "use fused=None or fused=False for routed-only execution."
            )
        wg_3d = _flatten_routed_weight(w_gate, heads, int(num_experts), D_HEAD, D_EXPERT)
        wu_3d = _flatten_routed_weight(w_up, heads, int(num_experts), D_HEAD, D_EXPERT)
        wd_3d = _flatten_routed_weight(w_down, heads, int(num_experts), D_EXPERT, D_HEAD)
        out_routed = torch_routed_moe_ffn_bf16_ref(x_3d, probs_3d, idx_3d, int(num_experts), wg_3d, wu_3d, wd_3d)
        return (out_routed.squeeze(1) if squeeze_output else out_routed), None

    if not isinstance(x_shared, torch.Tensor) or x_shared.ndim != 2 or x_shared.dtype != torch.bfloat16:
        raise ParametersInvalid(f"x_shared must be BF16 2D tensor [M_sh, {D_HIDDEN_SHARED}]")
    if int(x_shared.shape[1]) != D_HIDDEN_SHARED:
        raise ParametersInvalid(f"x_shared must have last dim {D_HIDDEN_SHARED}, got {tuple(x_shared.shape)}")
    if x_shared.device != x_3d.device:
        raise ParametersInvalid(f"x_shared device {x_shared.device} != x device {x_3d.device}")
    if w_shared_fc1 is None or w_shared_fc2 is None:
        raise ParametersInvalid("w_shared_fc1 and w_shared_fc2 must both be provided when x_shared is not None")

    if not is_local_moe_ffn_bf16_weights(
        num_heads=heads,
        num_experts=int(num_experts),
        device=x_3d.device,
        w_gate=w_gate,
        w_up=w_up,
        w_down=w_down,
        w_shared_fc1=w_shared_fc1,
        w_shared_fc2=w_shared_fc2,
    ):
        raise ParametersInvalid(
            "Weights do not satisfy the local_moe_ffn BF16 contract: expected contiguous BF16 "
            f"w_gate/w_up=[{heads * num_experts}, {D_HEAD}, {D_EXPERT}] or [{heads}, {num_experts}, {D_HEAD}, "
            f"{D_EXPERT}], w_down=[{heads * num_experts}, {D_EXPERT}, {D_HEAD}] or "
            f"[{heads}, {num_experts}, {D_EXPERT}, {D_HEAD}], "
            f"w_shared_fc1=[N, {2 * D_INTER_SHARED}, {D_HIDDEN_SHARED}], and "
            f"w_shared_fc2=[N, {D_HIDDEN_SHARED}, {D_INTER_SHARED}] (1 <= N <= {MAX_SHARED_EXPERTS}) on {x_3d.device}."
        )

    m_sh = int(x_shared.shape[0])
    n_shared = int(w_shared_fc1.shape[0])
    group_sizes_3 = _parse_shared_group_sizes(m_sh, shared_group_sizes, n_shared)

    want_fused = fused is not False
    use_kernel = False
    resolved_aic = 0
    if want_fused:
        on_a5 = x_3d.device.type == "npu" and get_npu_device() == NPUDevice.A5
        if not on_a5:
            if fused is True:
                raise ParametersInvalid(
                    f"local_moe_ffn(fused=True) requires Ascend 950 (NPUDevice.A5) NPU tensors, "
                    f"got device={x_3d.device} platform={get_npu_device()}"
                )
        else:
            try:
                max_device_groups = _probe_device_num_groups(x_3d.device)
            except ParametersInvalid:
                if fused is True:
                    raise
                max_device_groups = 0
            if max_device_groups is None:
                if fused is True:
                    raise ParametersInvalid(
                        "local_moe_ffn(fused=True): failed to probe Ascend 950 device core topology "
                        "(AIC/AIV count unavailable); cannot determine or validate num_aic hardware limit."
                    )
            elif max_device_groups > 0:
                resolved_aic = max_device_groups if num_aic is None else int(num_aic)
                bound_err = _check_kernel_runtime_bounds(
                    s_len=s_len,
                    heads=heads,
                    num_experts=int(num_experts),
                    m_sh=m_sh,
                    group_sizes_3=group_sizes_3,
                    resolved_aic=resolved_aic,
                    max_device_groups=max_device_groups,
                )
                if bound_err is not None:
                    if fused is True:
                        raise ParametersInvalid(f"local_moe_ffn(fused=True): {bound_err}")
                else:
                    avail_err = _check_kernel_availability()
                    if avail_err is not None:
                        if fused is True:
                            raise RuntimeError(avail_err)
                    else:
                        use_kernel = True

    if use_kernel:
        group_sizes_list = None if shared_group_sizes is None else [int(v) for v in shared_group_sizes]
        out_routed, out_shared = _local_moe_ffn_op(
            x.contiguous(),
            topk_probs.to(torch.float32).contiguous(),
            topk_indices.to(torch.int32).contiguous(),
            int(num_experts),
            w_gate,
            w_up,
            w_down,
            x_shared.contiguous(),
            w_shared_fc1,
            w_shared_fc2,
            group_sizes_list,
            int(resolved_aic),
        )
        return out_routed, out_shared

    wg_3d = _flatten_routed_weight(w_gate, heads, int(num_experts), D_HEAD, D_EXPERT)
    wu_3d = _flatten_routed_weight(w_up, heads, int(num_experts), D_HEAD, D_EXPERT)
    wd_3d = _flatten_routed_weight(w_down, heads, int(num_experts), D_EXPERT, D_HEAD)
    out_routed = torch_routed_moe_ffn_bf16_ref(x_3d, probs_3d, idx_3d, int(num_experts), wg_3d, wu_3d, wd_3d)
    out_shared = torch_dense_moe_ffn_bf16_ref(x_shared, w_shared_fc1, w_shared_fc2, shared_group_sizes)
    return (out_routed.squeeze(1) if squeeze_output else out_routed), out_shared


__all__ = [
    "is_local_moe_ffn_bf16_weights",
    "is_local_moe_ffn_supported",
    "local_moe_ffn",
]

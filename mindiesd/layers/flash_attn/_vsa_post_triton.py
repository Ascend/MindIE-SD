# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Mulan PSL v2. See LICENSE in the project root.

"""Experimental eager VSA post-processing for single-head BF16 Ascend 950 inputs."""

import torch
import torch_npu

from ...utils.get_platform import is_a5_device
from ..triton_utils import _TRITON_ON_ASCEND, get_vectorcore_num


def _is_npu_device(tensor):
    return tensor.device.type == "npu"


def _same_device(left, right):
    return left.device == right.device


def can_fuse_vsa_post(query, key, value, gate):
    """Check backend, execution mode and input metadata without a device sync."""
    if torch.compiler.is_compiling():
        return False
    if not _TRITON_ON_ASCEND or not _is_npu_device(query):
        return False
    tensors = (query, key, value, gate)
    if any(
        # pylint: disable-next=unidiomatic-typecheck
        type(t) is not torch.Tensor
        or not _same_device(t, query)
        or t.shape != query.shape
        or t.layout != torch.strided
        or t.dtype != torch.bfloat16
        for t in tensors
    ):
        return False
    batch, rows, heads, width = query.shape
    if (batch, heads, width) != (1, 1, 128) or rows == 0:
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    with torch.npu.device(query.device):
        return is_a5_device() and not torch.npu.is_current_stream_capturing()


if _TRITON_ON_ASCEND:
    from ...parallel._quantized_payload_kernels import corrected_divide
    from ..triton_utils import tl, triton

    @triton.jit
    def _round_bf16(value):  # pragma: no cover - NPU kernel
        # Preserve the intermediate RNE that Ascend may elide on a BF16 round trip.
        bits = value.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        rounded = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC00000, rounded)
        return rounded.to(tl.float32, bitcast=True)

    @triton.jit(do_not_specialize=["rows"])
    def _fused_vsa_post(  # pragma: no cover - NPU kernel
        fine_ptr,
        denominator_ptr,
        normalizable_ptr,
        coarse_ptr,
        gate_ptr,
        output_ptr,
        rows,
        APPLY_PADDING_CORRECTION: tl.constexpr,
    ):
        lane = tl.arange(0, 16)
        channel = tl.arange(0, 128)
        for block in range(tl.program_id(0), rows // 16, tl.num_programs(0)):
            row = block * 16 + lane
            offset = row[:, None] * 128 + channel[None, :]
            fine = tl.load(fine_ptr + offset).to(tl.float32)
            if APPLY_PADDING_CORRECTION:
                denominator = tl.load(denominator_ptr + row)
                normalizable = tl.load(normalizable_ptr + row).to(tl.int1)
                corrected = corrected_divide(fine, denominator[:, None])
                fine = _round_bf16(tl.where(normalizable[:, None], corrected, 0.0))
            coarse = tl.load(coarse_ptr + (block // 8) * 128 + channel).to(tl.float32)
            gate = tl.load(gate_ptr + offset).to(tl.float32)
            weighted = _round_bf16(coarse[None, :] * gate)
            tl.store(output_ptr + offset, fine + weighted)


def fused_vsa_post(fine, denominator, normalizable, coarse, gate):
    """Correct raw BNSD fine output and combine it with the gated coarse branch."""
    return _launch_vsa_post(fine, coarse, gate, padding=(denominator, normalizable))


def fused_vsa_mul_add(fine, coarse, gate):
    """Combine already normalized BF16 BSND fine output with the gated coarse branch."""
    return _launch_vsa_post(fine, coarse, gate)


def _launch_vsa_post(fine, coarse, gate, *, padding=None):
    """Return padded BSND output or None when the fast path is unsupported."""
    if not _TRITON_ON_ASCEND or not _is_npu_device(gate) or gate.ndim != 4:
        return None
    rows = gate.shape[1]
    apply_padding = padding is not None
    fine_shape = (1, 1, rows, 128) if apply_padding else gate.shape
    inputs = (fine, coarse, gate)
    if rows == 0 or rows % 128 != 0 or gate.shape != (1, rows, 1, 128) or fine.shape != fine_shape:
        return None
    if coarse.shape not in ((1, rows // 128, 1, 128), (1, 1, rows // 128, 128)) or any(
        t.dtype != torch.bfloat16 for t in inputs
    ):
        return None
    denominator, normalizable = padding if apply_padding else (None, None)
    if apply_padding:
        if (
            denominator.shape != (1, 1, rows, 1)
            or normalizable.shape != denominator.shape
            or denominator.dtype != torch.float32
            or normalizable.dtype != torch.bool
        ):
            return None
        inputs += padding
    if any(
        not _same_device(t, gate) or not t.is_contiguous() or torch_npu.get_npu_format(t) not in (0, 2) for t in inputs
    ):
        return None
    output = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    with torch.npu.device(fine.device):
        programs = min(rows // 16, get_vectorcore_num())
        _fused_vsa_post[(programs,)](  # pylint: disable=possibly-used-before-assignment
            fine,
            denominator,
            normalizable,
            coarse,
            gate,
            output,
            rows,
            APPLY_PADDING_CORRECTION=apply_padding,
        )
    return output

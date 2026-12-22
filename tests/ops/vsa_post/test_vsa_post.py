# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Mulan PSL v2. See LICENSE in the project root.

import pytest
import torch

from mindiesd.layers.flash_attn._vsa_post_triton import (
    can_fuse_vsa_post,
    fused_vsa_mul_add,
    fused_vsa_post,
)
from mindiesd.layers.flash_attn.vsa_backend import apply_padding_correction
from mindiesd.layers.flash_attn.vsa_backend import padding_correction as _padding_correction
from mindiesd.utils.get_platform import is_a5_device


@pytest.mark.parametrize("sizes", [(128, 65), (128, 128, 47)])
@pytest.mark.parametrize("coarse_layout", ["BSND", "BNSD"])
@torch.inference_mode()
def test_fused_vsa_post_matches_eager(sizes, coarse_layout):
    if not is_a5_device():
        pytest.skip("VSA post fusion requires Ascend 950")
    rng = torch.Generator().manual_seed(42)
    blocks = len(sizes)
    rows = blocks * 128
    fine = torch.randn((1, 1, rows, 128), generator=rng, dtype=torch.bfloat16).to("npu")
    gate = torch.randn((1, rows, 1, 128), generator=rng, dtype=torch.bfloat16).to("npu")
    coarse = torch.randn((1, blocks, 1, 128), generator=rng, dtype=torch.bfloat16).to("npu")
    tile_sizes = torch.tensor(sizes, device="npu", dtype=torch.int32)
    mask = torch.ones((1, 1, blocks, blocks), device="npu", dtype=torch.bool)
    lse = torch.full((1, 1, rows, 1), 5.0, device="npu", dtype=torch.float32)
    lse[:, :, 0] = 0.0
    lse[:, :, 1] = float("nan")
    lse[:, :, 2] = float("-inf")
    # 1.5 * (1 + 2**-7) rounds to 1.515625 in BF16 before adding fine.
    lse[:, :, 3] = float("inf")
    fine[:, :, 3, 0] = -1.515625
    coarse[0, 0, 0, 0] = 1.5
    gate[0, 3, 0, 0] = 1.0078125
    denominator, normalizable = _padding_correction(lse, mask, tile_sizes, 128, 128)

    # The quotient rounds to an FP32 value exactly halfway between two BF16 values.
    denominator[:, :, 4] = 0.32997119426727295
    fine[:, :, 4, 1] = -0.89453125
    coarse[0, 0, 0, 1] = 2.03125
    gate[0, 4, 0, 1] = 0.44140625

    assert can_fuse_vsa_post(gate, gate, gate, gate), "Triton-Ascend is required on A5"
    corrected = apply_padding_correction(fine, denominator, normalizable)
    weighted = coarse.repeat_interleave(128, dim=1) * gate
    expected = (corrected + weighted).cpu().view(torch.int16)
    if coarse_layout == "BNSD":
        coarse = coarse.transpose(1, 2)

    actual = fused_vsa_post(fine, denominator, normalizable, coarse, gate)
    assert actual is not None
    assert torch.equal(actual.cpu().view(torch.int16), expected)

    mul_add = fused_vsa_mul_add(corrected, coarse, gate)
    assert mul_add is not None
    assert torch.equal(mul_add.cpu().view(torch.int16), expected)

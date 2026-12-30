# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
import torch

from mindiesd import vsa_attention
from mindiesd.utils.get_platform import is_a5_device


@pytest.mark.parametrize("tile_shape", [(4, 4, 4), (4, 4, 8)])
@torch.inference_mode()
def test_vsa_index_copy_packing_is_bitwise_equal(tile_shape):
    if not is_a5_device():
        pytest.skip("VSA Eagle QBSA requires Ascend 950")

    rng = torch.Generator().manual_seed(46)
    query, key, value, gate = (
        torch.randn((1, 160, 1, 128), generator=rng, dtype=torch.bfloat16).to("npu") for _ in range(4)
    )

    def run(fused_layout):
        return vsa_attention(
            query,
            key,
            value,
            prefix_segments=(),
            video_regions=((0, (4, 4, 10)),),
            tile_shape=tile_shape,
            sparsity=0.5,
            scale=128**-0.5,
            gate_compress=gate,
            fused_layout=fused_layout,
        )

    expected = run(False).cpu()
    actual = run(True).cpu()

    assert actual.shape == query.shape
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

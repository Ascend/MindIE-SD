# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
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

from mindiesd._parallel import _layers
from mindiesd._parallel.cp_strategy import merge_partial
from mindiesd.layers.triton_utils import _TRITON_ON_ASCEND
from mindiesd.utils.get_platform import is_a5_device


@pytest.mark.skipif(not (_TRITON_ON_ASCEND and is_a5_device()), reason="requires A5 and Triton-Ascend")
def test_fused_attention_merge():
    rows = torch.arange(33).view(1, 1, 33, 1)
    x = (rows + torch.arange(128)).to(device="npu", dtype=torch.bfloat16)
    merge = _layers.resolve_ring_merge(x.device)
    # Left empty, right empty, both empty, then extreme logits. Row 33 tests the partial tile.
    a = (rows.float() / 16).to(x.device)
    b = torch.ones_like(a)
    a[:, :, 0:3:2] = b[:, :, 1:3] = -torch.inf
    a[:, :, 3], b[:, :, 3] = 10000.0, -10000.0
    left = x.masked_fill(a.isneginf(), torch.nan)
    right = (x + 32).masked_fill(b.isneginf(), torch.nan)

    actual = expected = (left, a)
    for partial in [(right, b), (2 * x, torch.zeros_like(a))]:
        actual = merge(*actual, *partial)
        expected = merge_partial(*expected, *partial)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

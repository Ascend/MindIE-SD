# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindiesd import sol_attn
from mindiesd.utils.exception import ParametersInvalid


@pytest.mark.parametrize(
    ("shape", "dtype", "message"),
    [
        ((1, 64, 128), torch.bfloat16, "BSND"),
        ((1, 0, 1, 128), torch.bfloat16, "positive"),
        ((1, 64, 1, 128), torch.float32, "BF16"),
        ((1, 64, 1, 128), torch.bfloat16, "same NPU"),
    ],
)
def test_sol_attn_rejects_unsupported_inputs(shape, dtype, message):
    x = torch.empty(shape, dtype=dtype)
    with pytest.raises(ParametersInvalid, match=message):
        sol_attn(x, x, x)


def _npu_tensor(tokens):
    return SimpleNamespace(
        ndim=4,
        shape=(1, tokens, 2, 128),
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        is_contiguous=lambda: True,
    )


@pytest.mark.parametrize(
    ("sink_start", "sink_tokens", "blocks"),
    [(None, 0, (65, 65)), (None, 65, (63, 65)), (63, 2, (0, 2))],
)
def test_sol_attn_dispatches_once(monkeypatch, sink_start, sink_tokens, blocks):
    x = _npu_tensor(4097)
    result = (object(), object())
    launch = Mock(return_value=result)
    monkeypatch.setattr(torch.ops.mindiesd, "sol_attn", launch, raising=False)

    out, lse = sol_attn(x, x, x, sink_start=sink_start, sink_tokens=sink_tokens, return_lse=True)

    launch.assert_called_once_with(x, x, x, *blocks, 128**-0.5, 1.0)
    assert (out, lse) == result


def test_sol_attn_rejects_oversized_sequence_before_dispatch(monkeypatch):
    x = _npu_tensor(65536 * 64 + 1)
    launch = Mock()
    monkeypatch.setattr(torch.ops.mindiesd, "sol_attn", launch, raising=False)
    with pytest.raises(ParametersInvalid, match="KV blocks"):
        sol_attn(x, x, x)
    launch.assert_not_called()

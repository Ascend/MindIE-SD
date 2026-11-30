# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
import torch

from mindiesd.layers import _custom_ops


def _inputs():
    return {
        "x1": torch.empty((2, 23, 33), dtype=torch.int8),
        "x2": torch.empty((64, 33), dtype=torch.int8),
        "scale": torch.ones(64),
        "bias": torch.zeros(64),
        "pertoken_scale": torch.ones(23),
        "transpose_x2": True,
    }


def test_vae_fake_output():
    output = _custom_ops._eagle_quant_batch_matmul_swiglu_vae_fake(**_inputs())
    assert output.shape == (2, 23, 32)
    assert output.dtype == torch.float16


@pytest.mark.parametrize(
    "replacement",
    [
        {"bias": None},
        {"bias": torch.zeros(64, dtype=torch.float16)},
        {"bias": torch.zeros(32)},
        {"bias": torch.zeros(128)[::2]},
        {"output_dtype": torch.bfloat16},
        {"offset": torch.zeros(64)},
        {"pertoken_scale": None},
        {"group_size": 1},
        {"x1": torch.empty(33, dtype=torch.int8)},
        {"x2": torch.empty(64, dtype=torch.int8)},
    ],
)
def test_vae_fake_rejects_invalid_contract(replacement):
    inputs = _inputs()
    inputs.update(replacement)
    with pytest.raises(RuntimeError):
        _custom_ops._eagle_quant_batch_matmul_swiglu_vae_fake(**inputs)


def test_original_fake_still_rejects_bias():
    with pytest.raises(RuntimeError):
        _custom_ops._eagle_quant_batch_matmul_swiglu_fake(**_inputs())

# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os

import pytest


@pytest.fixture(scope="module")
def device():
    from tests.ops.eagle_quant_batch_matmul_swiglu.qbmm_common import initialize

    return initialize(int(os.environ.get("MINDIE_TEST_DEVICE_ID", "0")))


@pytest.mark.parametrize(
    "shape",
    [
        (1, 33, 64),
        (23, 33, 96),
        (129, 128, 4096),
        (1797, 2048, 16384),
        (23, 2048, 16384),
        (256, 2048, 16384),
        (257, 2048, 16384),
    ],
)
@pytest.mark.parametrize("weight_format", ["ND", "NZ"])
def test_vae_bias_and_fp16_rounding(shape, weight_format, device):
    torch, torch_npu = device
    m, k, n = shape
    generator = torch.Generator().manual_seed(9414)
    x = torch.randn(m, k, generator=generator, dtype=torch.float16).npu()
    weight = torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8).npu()
    scale = torch.linspace(0.0001, 0.0009, n).npu()
    bias = (torch.randn(n, generator=generator) * (0.001 if k == 2048 and m <= 257 else 1)).npu()
    quantized, token = torch_npu.npu_dynamic_quant(x)
    projected = torch_npu.npu_quant_matmul(
        quantized, weight.T, scale, pertoken_scale=token, bias=bias, output_dtype=torch.float16
    )
    expected = torch_npu.npu_swiglu(projected, dim=-1)
    if weight_format == "NZ":
        weight = torch_npu.npu_format_cast(weight, 29)
    for _ in range(3):
        actual = torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu_vae(
            quantized, weight, scale, bias=bias, pertoken_scale=token, transpose_x2=True
        )
        torch.npu.synchronize()
        assert actual.shape == (m, n // 2)
        assert actual.dtype == torch.float16
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_vae_registration_and_original_bias_rejection(device):
    torch, _ = device
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((23, 33), dtype=torch.int8, device="npu")
        weight = torch.empty((64, 33), dtype=torch.int8, device="npu")
        scale = torch.ones(64, device="npu")
        token = torch.ones(23, device="npu")
        bias = torch.zeros(64, device="npu")
        output = torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu_vae(
            x, weight, scale, bias=bias, pertoken_scale=token, transpose_x2=True
        )
        assert output.shape == (23, 32)
        assert output.dtype == torch.float16
        with pytest.raises(RuntimeError):
            torch.ops.mindiesd.eagle_quant_batch_matmul_swiglu(
                x, weight, scale, bias=bias, pertoken_scale=token, transpose_x2=True
            )

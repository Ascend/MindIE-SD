# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

"""Compare the operator with the checkpoint's FP16 eager arithmetic on NPU."""

import pytest
import torch

from tests.ops.device_support import init_test_device


@pytest.mark.parametrize(
    "batch,seq,rope_batch", [(1, 1, 1), (1, 2, 1), (1, 3, 1), (2, 6, 1), (1, 1797, 1), (4, 1797, 1), (2, 257, 2)]
)
@pytest.mark.parametrize("copy_value", [False, True])
def test_checkpoint_eager_bitwise(batch, seq, rope_batch, copy_value):
    device = init_test_device()
    import mindiesd

    generator = torch.Generator().manual_seed(120303)
    qkv = torch.randn((batch, seq, 32, 192), generator=generator).half().to(device)
    angles = torch.rand((rope_batch, seq, 1, 24), generator=generator) * 6.283185307179586
    cos, sin = [torch.cat((value, value), -1).half().to(device) for value in (angles.cos(), angles.sin())]
    norm = torch.nn.RMSNorm(64, eps=1e-5, elementwise_affine=False)
    with torch.inference_mode():
        expected = []
        for x in qkv.chunk(3, dim=-1)[:2]:
            normalized = norm(x.float()).half()
            prefix = normalized[..., :48]
            rotated = prefix * cos + torch.cat((-prefix[..., 24:], prefix[..., :24]), -1) * sin
            expected.append(torch.cat((rotated, normalized[..., 48:]), -1))
        if copy_value:
            expected.append(qkv[..., 128:])
        actual = torch.ops.mindiesd.h3_vae_qkv_norm_rope(qkv, cos, sin, 1e-5, copy_value).transpose(2, 3)
        for output, reference in zip(actual, expected):
            assert torch.equal(output.contiguous().view(torch.int16), reference.contiguous().view(torch.int16))


def test_token_limit_rejects_without_output_allocation():
    device = init_test_device()
    import mindiesd

    qkv = torch.empty((1, 262145, 32, 192), device=device, dtype=torch.float16)
    cos = torch.empty((1, 262145, 1, 48), device=device, dtype=torch.float16)
    sin = torch.empty_like(cos)
    before = torch.npu.memory_allocated(device)
    with pytest.raises(RuntimeError, match="packed token count"):
        torch.ops.mindiesd.h3_vae_qkv_norm_rope(qkv, cos, sin, 1e-5, True)
    assert torch.npu.memory_allocated(device) == before

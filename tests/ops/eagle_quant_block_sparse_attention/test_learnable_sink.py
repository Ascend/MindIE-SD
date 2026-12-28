# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A5 QMode1 sink uses the same sparse rows as the exported LSE."""

import pytest
import torch
import torch_npu

from tests.ops.device_support import init_test_device, require_support

from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import eagle_qbsa_quant_qkv
from mindiesd.layers._custom_ops import eagle_quant_block_sparse_attention


@pytest.mark.parametrize("length,q_heads,kv_heads", [(128, 4, 4), (1153, 4, 4), (128, 8, 1), (1153, 16, 2)])
def test_learnable_sink(length, q_heads, kv_heads):
    device = init_test_device()
    require_support("eagle_quant_block_sparse_attention")
    torch.manual_seed(42)
    q, k, v = [
        torch.randn((1, heads, length, 128), device=device, dtype=torch.bfloat16)
        for heads in (q_heads, kv_heads, kv_heads)
    ]
    x, y, z, xs, ys, zs = eagle_qbsa_quant_qkv(q, k, v, layout="BNSD")
    n = (length + 127) // 128
    mask = torch.ones((1, q_heads, n, n), device=q.device, dtype=torch.int8)
    if n > 1:
        mask[:, :, ::2, 1::2] = 0
    kwargs = dict(
        block_sparse_mask=mask,
        num_key_value_heads=kv_heads,
        scale_value=128**-0.5,
        actual_seq_lengths=[length],
        actual_seq_lengths_kv=[length],
        inner_precise=4,
        query_scale=xs,
        key_scale=ys,
        value_scale=zs,
        query_dtype=torch.int8,
        key_dtype=torch.int8,
        value_dtype=torch_npu.float8_e4m3fn,
        output_dtype=torch.bfloat16,
    )
    args = (x, y, z.view(torch.int8))
    # Vary the logit across query heads sharing the same KV head.
    sink = torch.linspace(0.0, 10.0, q_heads, device=q.device)
    sink[0], sink[-1] = -100.0, 120.0
    out, lse = eagle_quant_block_sparse_attention(*args, softmax_lse_flag=1, **kwargs)
    plain, _ = eagle_quant_block_sparse_attention(*args, **kwargs)
    assert torch.equal(plain, out)
    ref = out.float() * torch.sigmoid(lse - sink.view(1, -1, 1, 1))
    got, _ = eagle_quant_block_sparse_attention(*args, learnable_sink=sink, **kwargs)
    torch.testing.assert_close(got.float(), ref, rtol=0.01, atol=1e-6)
    assert torch.equal(got[:, 0], out[:, 0])
    with pytest.raises((RuntimeError, ValueError), match="learnable_sink"):
        eagle_quant_block_sparse_attention(*args, learnable_sink=sink[:2], **kwargs)
    for mode in (6, 7):
        kwargs["inner_precise"] = mode
        with pytest.raises((RuntimeError, ValueError), match="inner_precise"):
            eagle_quant_block_sparse_attention(*args, learnable_sink=sink, **kwargs)

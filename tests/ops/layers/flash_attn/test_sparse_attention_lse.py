# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Compare RF GQA with a hand-built block mask and the corresponding native BSA operator."""

import math
import os

import pytest
import torch

from tests.ops.device_support import current_device_family, init_test_device, require_support

ROWS = 653
START = 3
PROBE = START + 2 * 128 + 8
REVERSED_FRAME = 3
# Enable only with a matching INT8 Q/K plugin, host library and device kernel for mode 6.
MODES = [None, 6] if os.getenv("MINDIE_TEST_EQBSA_EXTENDED") == "1" else [None]


def _inputs(heads):
    rng = torch.Generator().manual_seed(137)
    q = torch.rand((1, ROWS, heads, 128), generator=rng) + 0.5
    q[:, :, 1::2].neg_()
    # Reverse one unprotected frame so blocks within a query head need different keys.
    start = START + REVERSED_FRAME * 128
    q[:, start : start + 128].neg_()
    q[:, PROBE] = 0
    k = torch.zeros(1, ROWS, heads // 8, 128)
    # Keep dot products inside the INT8 kernel's intermediate FP16 range.
    k[..., :24] = 0.03
    for frame, level in enumerate((-3, -2, -1, 1, 2)):
        start = START + frame * 128
        k[:, start : start + 128, :, :24] = level / 8
    k[:, :, 1::2].neg_()
    v = torch.randn(k.shape, generator=rng)
    v[..., 0] = 1
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _options(layout, heads, sparsity, mode, rf_v2):
    return dict(
        input_layout=layout,
        sparse_type="rf_v2" if rf_v2 else "rf_v3",
        precision="mix" if mode else "bf16",
        head_num=heads,
        num_key_value_heads=heads // 8,
        sparsity=sparsity,
        inner_precise=mode,
        video_spans=[{"start": START, "latent_shape": [5, 8, 16]}] if sparsity else None,
    )


def _reference_layout(heads, sparsity):
    positions = torch.arange(ROWS)
    if not sparsity:
        return positions, torch.ones(1, heads, 6, 6, dtype=torch.int8)
    # Pack each 8x16 frame as two 8x8 tiles, followed by both pieces of context.
    frames = positions[START : START + 640].reshape(5, 8, 2, 8)
    order = torch.cat((frames.transpose(1, 2).flatten(), positions[:START], positions[START + 640 :]))
    mask = torch.zeros(1, heads, 6, 6, dtype=torch.int8)
    mask[:, :, [0, 5], :] = 1
    mask[:, :, :, [0, 5]] = 1
    # Keep ceil(6 * 0.2) keys. Odd Q heads and the second KV head each reverse the ranking.
    low, high = [0, 1], [3, 4]
    for h in range(heads):
        normal, reversed_keys = (high, low) if h % 2 == h // 8 else (low, high)
        for frame in range(1, 5):
            best = reversed_keys if frame == REVERSED_FRAME else normal
            mask[0, h, frame, best] = 1
    return order, mask


def _native(q, k, v, mask, mode):
    import torch_npu

    from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import eagle_qbsa_quant_qkv

    options = dict(
        block_sparse_mask=mask,
        block_shape=[128, 128],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=k.shape[2],
        scale_value=128**-0.5,
        inner_precise=mode,
        actual_seq_lengths=[ROWS],
        actual_seq_lengths_kv=[ROWS],
        softmax_lse_flag=1,
    )
    if mode == 0:
        q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        return torch.ops.mindiesd.block_sparse_attention(query=q, key=k, value=v, **options)
    q, k, v, sq, sk, sv = eagle_qbsa_quant_qkv(q, k, v, block_size_q=64, layout="BSND")
    return torch.ops.mindiesd.eagle_quant_block_sparse_attention(
        query=q,
        key=k,
        value=v.view(torch.int8),
        query_scale=sq,
        key_scale=sk,
        value_scale=sv,
        query_dtype=torch.int8,
        key_dtype=torch.int8,
        value_dtype=torch_npu.float8_e4m3fn,
        output_dtype=torch.bfloat16,
        **options,
    )


def _check_zero_value_sink(out, lse, mask):
    # The zero query in block 2 sees zero logits and a unit first value channel on every live key.
    live = mask[0, :, 2].repeat_interleave(128, dim=1)[:, :ROWS].bool()
    logits = torch.zeros_like(live, dtype=torch.float32).masked_fill(~live, -torch.inf)
    torch.testing.assert_close(lse, logits.logsumexp(-1), rtol=0, atol=1e-5)
    sink = math.log(ROWS) + torch.linspace(-1, 1, lse.numel())
    weights = torch.cat((logits, sink[:, None]), dim=1).softmax(-1)
    values = torch.ones_like(weights)
    values[:, -1] = 0
    torch.testing.assert_close(out.float() * (lse - sink).sigmoid(), (weights * values).sum(-1), rtol=0, atol=1e-5)


@pytest.mark.parametrize("layout,heads", [("BSND", 8), ("BNSD", 16)])
@pytest.mark.parametrize("sparsity", [0.0, 0.8])
@pytest.mark.parametrize("rf_v2,extended_mode", [(True, None)] + [(False, m) for m in MODES])
@torch.inference_mode()
def test_sparse_attention_lse(layout, heads, sparsity, rf_v2, extended_mode):
    family = current_device_family()
    quantized = family == "A5" or extended_mode is not None
    if rf_v2 and family not in ("A2", "A3"):
        pytest.skip("RF-v2 CANN GQA requires A2/A3")
    if quantized:
        require_support("eagle_quant_block_sparse_attention")
    device = init_test_device()
    from mindiesd import sparse_attention

    mode = extended_mode or (4 if quantized else 0)
    inputs = _inputs(heads)
    order, mask = _reference_layout(heads, sparsity)
    reordered = [x.index_select(1, order).to(device) for x in inputs]
    expected_out, expected_lse = _native(*reordered, mask.to(device), mode)

    if layout == "BNSD":
        inputs = [x.transpose(1, 2).contiguous() for x in inputs]
    options = _options(layout, heads, sparsity, mode, rf_v2)
    out, lse = sparse_attention(*(x.to(device) for x in inputs), return_lse=True, **options)
    assert out.shape == inputs[0].shape and out.dtype == torch.bfloat16
    assert lse.shape == (1, heads, ROWS) and lse.dtype == torch.float32
    assert out.device == lse.device == device
    out = (out.transpose(1, 2) if layout == "BSND" else out).cpu()
    lse = lse.cpu()
    assert torch.equal(out.index_select(2, order).view(torch.uint8), expected_out.cpu().contiguous().view(torch.uint8))
    assert torch.equal(lse.index_select(2, order).view(torch.uint8), expected_lse.cpu().squeeze(-1).view(torch.uint8))
    _check_zero_value_sink(out[0, :, PROBE, 0], lse[0, :, PROBE], mask)

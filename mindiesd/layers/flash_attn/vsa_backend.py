# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared VSA/VSA2 routing and fine-attention backends.

Model policy supplies geometry, budgets, precision and compensation. BSA keeps
its LSE padding correction; paged FIA excludes padding through valid lengths.
Keeping these contracts separate preserves existing VSA numerical behavior.
"""

import math
import torch
from torch.nn import functional as F


def tile_scores(query_means, key_means, scale=None):
    """Compute pooled routing scores without changing the caller's precision."""
    scores = torch.matmul(query_means, key_means.transpose(-1, -2))
    return scores if scale is None else scores * scale


def select_tiles(scores, keep, *, sorted_indices=False):
    """Select a fixed budget; preserve each caller's established TopK ordering."""
    return scores.topk(keep, dim=-1, sorted=sorted_indices).indices


def paged_tile_attention(query, key, value, table, key_block, key_lengths, scale, *, query_lengths=None):
    """Execute prepacked single-head pages; lengths exclude partial-page padding."""
    import torch_npu

    kwargs = {} if query_lengths is None else {'actual_seq_lengths': query_lengths}
    output, _ = torch_npu.npu_fused_infer_attention_score(
        query,
        key,
        value,
        num_heads=1,
        num_key_value_heads=1,
        input_layout='BSH',
        scale=scale,
        block_table=table,
        block_size=key_block,
        actual_seq_lengths_kv=key_lengths,
        softmax_lse_flag=False,
        **kwargs,
    )
    return output


def unquantized_tile_attention(query, key, value, mask, sizes, scale, *, block_size, bsa_backend, dtype):
    from .sparse_flash_attn_rf_v3 import _bsa_dispatch

    q, k, v = (x.transpose(1, 2).to(dtype=dtype).contiguous() for x in (query, key, value))
    lengths = [q.shape[2]] * q.shape[0]
    kwargs = dict(
        query=q,
        key=k,
        value=v,
        block_sparse_mask=mask.to(torch.int8).contiguous(),
        block_shape=[block_size, block_size],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=q.shape[1],
        scale_value=scale,
        inner_precise=4,
        softmax_lse_flag=1,
        actual_seq_lengths=lengths,
        actual_seq_lengths_kv=lengths,
    )
    out, lse = _bsa_dispatch(kwargs, bsa_backend)
    return correct_padding(out, lse, mask, sizes, block_size, block_size).to(query.dtype)


def padding_correction(lse, mask, sizes, block_size, kv_block):
    # Zero K/V padding contributes exp(0) to the denominator and zero to the numerator.
    padded_keys = (mask * (kv_block - sizes)).sum(-1).repeat_interleave(block_size, dim=-1).unsqueeze(-1)
    fraction_valid = 1 - padded_keys * torch.exp(-lse.float())
    valid_query = (torch.arange(block_size, device=sizes.device) < sizes[:, None]).flatten()
    normalizable = valid_query[None, None, :, None] & torch.isfinite(fraction_valid) & (fraction_valid > 0)
    denominator = torch.where(normalizable, fraction_valid, 1.0)
    return denominator, normalizable


def apply_padding_correction(out, denominator, normalizable):
    corrected = torch.where(normalizable, out.float() / denominator, 0.0)
    return corrected.to(out.dtype).transpose(1, 2).contiguous()


def correct_padding(out, lse, mask, sizes, block_size, kv_block):
    denominator, normalizable = padding_correction(lse, mask, sizes, block_size, kv_block)
    return apply_padding_correction(out, denominator, normalizable)


def prepare_paged(q, k, v, lut, query_block, key_block):
    b, h, n, d = q.shape
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError('This backend only supports self attention')
    nq = math.ceil(n / query_block)
    nk = math.ceil(n / key_block)
    keep = lut.shape[-1]
    if lut.shape != (b, h, nq, keep) or keep < 1:
        raise ValueError('Invalid or empty routing table')
    # Place a selected partial tail last, so valid lengths mask only its padding.
    selected = lut.sort(-1).values
    offsets = torch.arange(b * h, device=q.device).reshape(b, h, 1, 1) * nk
    table = (selected + offsets).reshape(b * h * nq, keep).to(torch.int32)
    qi = F.pad(q, (0, 0, 0, nq * query_block - n)).reshape(b * h * nq, query_block, d)
    pk = F.pad(k, (0, 0, 0, nk * key_block - n)).reshape(b * h * nk, key_block, d)
    pv = F.pad(v, (0, 0, 0, nk * key_block - n)).reshape(b * h * nk, key_block, d)
    if n % key_block:
        lengths = (
            (keep * key_block - (selected[..., -1] == nk - 1).long() * (nk * key_block - n)).reshape(-1).cpu().tolist()
        )
    else:
        lengths = [keep * key_block] * (b * h * nq)
    return (qi, pk, pv, table, lengths)


def fine_paged(q, k, v, lut, query_block, key_block):
    b, h, n, d = q.shape
    qi, pk, pv, table, lengths = prepare_paged(q, k, v, lut, query_block, key_block)
    output = paged_tile_attention(qi, pk, pv, table, key_block, lengths, d ** (-0.5))
    return output.reshape(b, h, -1, d)[..., :n, :]

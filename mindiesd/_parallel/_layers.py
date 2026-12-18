# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""NPU sparse attention and quantization adapters."""

import torch


def eqbsa(q, kv, mask, *, scale, inner_precise):
    import torch_npu

    k, v = kv
    return torch.ops.mindiesd.eagle_quant_block_sparse_attention(
        query=q.payload.contiguous(),
        key=k.payload.contiguous(),
        value=v.payload.view(torch.int8).contiguous(),
        block_sparse_mask=mask,
        block_shape=[128, 128],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=1,
        scale_value=scale,
        inner_precise=inner_precise,
        actual_seq_lengths=[q.payload.size(2)],
        actual_seq_lengths_kv=[k.payload.size(2)],
        query_scale=q.scale,
        key_scale=k.scale,
        value_scale=v.scale,
        query_dtype=torch.int8,
        key_dtype=torch.int8,
        value_dtype=torch_npu.float8_e4m3fn,
        output_dtype=torch.bfloat16,
        softmax_lse_flag=1,
    )

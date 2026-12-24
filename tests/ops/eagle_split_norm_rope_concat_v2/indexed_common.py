# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent row gather, grouped scale selection and 96-channel Half rotation."""

import torch


def indexed_inputs(case, draw, generator, triton=False):
    if case.index_counts:
        if sum(case.index_counts) != case.seq:
            raise ValueError("Modality counts do not sum to the sequence length")
        labels = torch.repeat_interleave(torch.arange(3), torch.tensor(case.index_counts))
        modes = labels[torch.randperm(case.seq, generator=generator)]
    else:
        modes = torch.randint(3, (case.seq,), generator=generator)
    # Map output positions into the stable, modality-major source tensor.
    inverse = modes.argsort(stable=True).argsort()
    print(f"stable grouped inverse permutation, counts={torch.bincount(modes, minlength=3).tolist()} seed={case.seed}")
    token_ids = inverse.int() if case.token_bits == 32 else inverse
    weight_ids = modes.int() if case.weight_bits == 32 else modes
    x = draw("qkv", case.shape)
    # PR 1178 consumes deltas. Apply the same FP32 addition once on CPU for the V2 signature.
    qw, kw = (draw(name, case.weight_shape) for name in ("q_delta", "k_delta"))
    cos, sin = (draw(name, case.cache) for name in ("cos", "sin"))
    if triton:
        return x.view(case.seq, -1), qw.flatten(), kw.flatten(), torch.cat((sin, cos), -1), token_ids, weight_ids
    print("FP32 multiplier = 1 + delta for both Q and K")
    return x, 1 + qw, 1 + kw, cos, sin, list(case.heads), token_ids, weight_ids


def indexed_reference(inputs, case):
    x, qw, kw, cos, sin, _, order, modes = inputs
    q, k, v = x.index_select(0, order.long()).chunk(3, dim=1)

    def transform(values, scale):
        if scale.ndim == 2:
            scale = scale.index_select(0, modes.long())[:, None, :]
        z = values.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + case.eps) * scale
        left, right, tail = z.split((48, 48, 32), -1)
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.cat((left * c - right * s, right * c + left * s, tail), -1).bfloat16()

    return transform(q, qw), transform(k, kw), v.contiguous()


def grouped_reference(inputs):
    """Additional bitwise regression for stable modality-major inputs on Ascend 950."""
    x, qw, kw, cos, sin, _, inverse, modes = inputs
    counts = torch.bincount(modes.cpu().long(), minlength=3).tolist()
    gains = (qw, kw)
    import torch_npu

    def transform(values, weight):
        groups = weight.view(-1, 128)
        chunks = values.float().split(counts if len(groups) == 3 else [len(values)])
        normalized = [
            torch_npu.npu_rms_norm(chunk, gamma, epsilon=1e-6)[0] if len(chunk) else chunk
            for chunk, gamma in zip(chunks, groups)
        ]
        z = torch.cat(normalized).index_select(0, inverse.long()).unsqueeze(0)
        rotated = torch_npu.npu_rotary_mul(
            z[..., :96].contiguous(), cos.repeat(1, 2).view(1, -1, 1, 96), sin.repeat(1, 2).view(1, -1, 1, 96)
        )
        return torch.cat((rotated, z[..., 96:]), dim=-1).squeeze(0).bfloat16()

    q, k, v = x.chunk(3, dim=1)
    return transform(q, gains[0]), transform(k, gains[1]), v.index_select(0, inverse.long())

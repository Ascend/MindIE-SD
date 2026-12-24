#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import argparse
import json
from pathlib import Path

import torch
import torch_npu
from diffusers import QwenImageTransformer2DModel
from torch import nn


class CpuRMSNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().clone())
        self.eps = source.eps

    def forward(self, x):
        return nn.functional.rms_norm(x, self.weight.shape, self.weight, self.eps)


def cpu_norms(module):
    for name, child in list(module.named_children()):
        if child.__class__.__name__ == "RMSNorm":
            setattr(module, name, CpuRMSNorm(child))
        else:
            cpu_norms(child)


def build():
    torch.manual_seed(243)
    return QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        joint_attention_dim=32,
        axes_dims_rope=(8, 12, 12),
    ).eval()


def make_inputs(references):
    shapes = [(1, 4, 4)] + references
    image_tokens = sum(f * h * w for f, h, w in shapes)
    torch.manual_seed(244)
    return dict(
        hidden_states=torch.randn(1, image_tokens, 64),
        encoder_hidden_states=torch.randn(1, 8, 32),
        encoder_hidden_states_mask=torch.ones(1, 8, dtype=torch.long),
        timestep=torch.tensor([0.35]),
        img_shapes=[shapes],
        txt_seq_lens=[8],
        return_dict=False,
    )


def compare_case(cpu, npu, references):
    host = make_inputs(references)
    device = {k: v.to("npu") if isinstance(v, torch.Tensor) else v for k, v in host.items()}
    with torch.no_grad():
        expected = cpu(**host)[0]
        output = npu(**device)[0].cpu()
        repeat = npu(**device)[0].cpu()
    record = dict(
        reference_images=len(references),
        input_shape=list(host["hidden_states"].shape),
        output_shape=list(output.shape),
        target_output_shape=list(output[:, :16].shape),
        cpu_npu_max_abs=float((expected - output).abs().max()),
        npu_repeat_max_abs=float((repeat - output).abs().max()),
        finite=bool(torch.isfinite(output).all()),
        img_shapes=host["img_shapes"][0],
    )
    if not (expected.shape == output.shape == host["hidden_states"].shape):
        raise RuntimeError(
            f"Output shape mismatch: expected={list(expected.shape)}, "
            f"output={list(output.shape)}, input={list(host['hidden_states'].shape)}"
        )
    if not bool(torch.isfinite(expected).all()):
        raise RuntimeError(
            f"CPU reference output is non-finite for reference_images={len(references)}"
        )
    if not record["finite"]:
        raise RuntimeError(
            f"NPU output is non-finite for reference_images={len(references)}"
        )
    if not (record["cpu_npu_max_abs"] < 0.002):
        raise RuntimeError(
            f"CPU/NPU max abs error {record['cpu_npu_max_abs']} reached or exceeded threshold 0.002 "
            f"(reference_images={len(references)})"
        )
    if not torch.equal(repeat, output):
        raise RuntimeError(
            f"Repeated NPU forward is not bitwise equal: "
            f"npu_repeat_max_abs={record['npu_repeat_max_abs']} (reference_images={len(references)})"
        )
    return record


def run():
    parser = argparse.ArgumentParser(description="Reduced random-weight Qwen-Image-Edit-2509 transformer probe")
    parser.add_argument("--output", help="Optional JSON result path")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    cpu = build()
    npu = build().to("npu")
    npu.load_state_dict(cpu.state_dict())
    cpu_norms(cpu)
    result = dict(
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        cases=[compare_case(cpu, npu, references) for references in [[(1, 4, 4)], [(1, 4, 4), (1, 3, 4)]]],
        cpu_reference="torch.nn.functional.rms_norm replaces Diffusers NPU-only RMSNorm on CPU",
    )
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()

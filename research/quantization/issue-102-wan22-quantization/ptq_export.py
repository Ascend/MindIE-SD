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

"""Export a local Wan transformer using msmodelslim data-free W8A8 dynamic PTQ."""

import argparse
import gc
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def checkpoint_tensors(root):
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        filename = "diffusion_pytorch_model.safetensors"
        with safe_open(str(root / filename), framework="pt") as reader:
            mapping = dict.fromkeys(reader.keys(), filename)
    for filename in set(mapping.values()):
        if not (root / filename).resolve().is_relative_to(root.resolve()):
            raise ValueError("Checkpoint shard must stay inside the checkpoint directory")
    return mapping


def export_linear(linear, folder):
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig

    model = torch.nn.Sequential(linear)
    model.config = SimpleNamespace(torch_dtype=linear.weight.dtype)
    model.dtype = linear.weight.dtype
    model.device = torch.device("cpu")
    config = QuantConfig(
        w_bit=8,
        a_bit=8,
        is_dynamic=True,
        dev_type="cpu",
        disable_last_linear=False,
        mm_tensor=False,
    )
    calibrator = Calibrator(model, config)
    calibrator.run()
    calibrator.save(str(folder), save_type=["safe_tensor"])
    weights = load_file(str(folder / "quant_model_weight_w8a8_dynamic.safetensors"))
    description = json.loads(
        (folder / "quant_model_description_w8a8_dynamic.json").read_text(encoding="utf-8")
    )
    return weights, description


def export_transformer(checkpoint, destination):
    from accelerate import init_empty_weights
    from diffusers import WanTransformer3DModel

    root, destination = Path(checkpoint), Path(destination)
    mapping = checkpoint_tensors(root)
    config = WanTransformer3DModel.load_config(root)
    with init_empty_weights():
        model = WanTransformer3DModel.from_config(config)
    # Refuse reuse, including partial exports: the source checkpoint must never be overwritten.
    destination.mkdir(parents=True, exist_ok=False)
    tensors = {}
    description = {"model_quant_type": "W8A8_DYNAMIC"}

    def read_tensor(name):
        with safe_open(str(root / mapping[name]), framework="pt") as reader:
            return reader.get_tensor(name)

    quantized_keys = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or "time_embedder" in name:
            continue
        with torch.device("meta"):
            linear = torch.nn.Linear(
                module.in_features, module.out_features, module.bias is not None
            )
        linear.weight = torch.nn.Parameter(read_tensor(name + ".weight"), requires_grad=False)
        if module.bias is not None:
            linear.bias = torch.nn.Parameter(read_tensor(name + ".bias"), requires_grad=False)
        with tempfile.TemporaryDirectory(prefix="linear-", dir=destination) as scratch:
            weights, entries = export_linear(linear, Path(scratch))
            for key, tensor in weights.items():
                if not key.startswith("0."):
                    raise ValueError(f"Unexpected PTQ weight key: {key}")
                tensors[name + key[1:]] = tensor
            for key, value in entries.items():
                if key != "model_quant_type":
                    if not key.startswith("0."):
                        raise ValueError(f"Unexpected PTQ descriptor key: {key}")
                    description[name + key[1:]] = value
        quantized_keys.add(name + ".weight")
        if module.bias is not None:
            quantized_keys.add(name + ".bias")
        del linear, weights
        gc.collect()
        print(f"Exported {name}", flush=True)
    if not quantized_keys:
        raise ValueError("No Wan Linear weights were quantized")
    for key in mapping.keys() - quantized_keys:
        tensors[key] = read_tensor(key)
        description[key] = "FLOAT"
    save_file(tensors, str(destination / "quant_model_weight_w8a8_dynamic.safetensors"))
    output = destination / "quant_model_description_w8a8_dynamic.json"
    output.write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    return output


def load_offline_transformer(checkpoint, description, device="npu:0", offload_dir=None):
    if offload_dir is not None:
        offload_dir = Path(offload_dir)
        # Accelerate silently reuses existing indices, even for a different export.
        if offload_dir.exists() and (not offload_dir.is_dir() or any(offload_dir.iterdir())):
            raise FileExistsError("Offline weight storage must be a new or empty directory")

    from accelerate import cpu_offload, disk_offload, init_empty_weights
    from diffusers import WanTransformer3DModel

    from mindiesd import quantize
    from mindiesd.quantization.layer import W8A8QuantLinear
    from mindiesd.quantization.quantize import get_cfg_and_weights

    description = Path(description)
    config, weights = get_cfg_and_weights(str(description))
    if config.quant_algo.value != "W8A8_DYNAMIC":
        raise ValueError("Mapped offline loading requires a W8A8_DYNAMIC export")
    with init_empty_weights():
        model = WanTransformer3DModel.from_config(WanTransformer3DModel.load_config(checkpoint))
    quantize(model, str(description))
    # Quantized Linear buffers are nonpersistent. Remaining state_dict entries are
    # floating weights from the same export, never newly initialized parameters.
    # Match Diffusers from_pretrained: Wan deliberately retains sensitive modules
    # in FP32 even when its checkpoint and remaining model use BF16.
    keep_fp32 = WanTransformer3DModel._keep_in_fp32_modules
    floating = {
        name: weights.get_tensor(name).to(
            torch.float32 if any(part in name.split(".") for part in keep_fp32) else torch.bfloat16
        )
        for name in model.state_dict()
    }
    model.load_state_dict(floating, strict=True, assign=True)
    model.eval()
    if offload_dir is None:
        state = dict(model.named_parameters())
        state.update(dict(model.named_buffers()))
        cpu_offload(model, torch.device(device), offload_buffers=True, state_dict=state)
    else:
        # Accelerate writes state_dict only and otherwise keeps nonpersistent
        # buffers on the execution device. Persist this example's quantized
        # buffers so both transformers can release their NPU weights.
        for module in model.modules():
            if isinstance(module, W8A8QuantLinear):
                for name, value in module.named_buffers(recurse=False):
                    module.register_buffer(name, value, persistent=True)
        disk_offload(
            model,
            Path(offload_dir),
            execution_device=torch.device(device),
            offload_buffers=True,
        )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Transformer subdirectory")
    parser.add_argument("--output", type=Path, required=True, help="New export directory")
    args = parser.parse_args()
    print(export_transformer(args.checkpoint, args.output))


if __name__ == "__main__":
    main()

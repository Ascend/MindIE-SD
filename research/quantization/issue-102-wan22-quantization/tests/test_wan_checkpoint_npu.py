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

"""Opt-in full-checkpoint forward smoke; synthetic inputs are not video quality evidence."""

import gc
import json
import os
import time
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("component,timestep", [("transformer", 900), ("transformer_2", 100)])
def test_real_wan_checkpoint_npu_forward(component, timestep, monkeypatch):
    root = os.environ.get("MINDIE_WAN22_CHECKPOINT")
    if not root:
        pytest.skip("Set MINDIE_WAN22_CHECKPOINT to enable the full 14B checkpoint test")
    import torch_npu  # noqa: F401
    from diffusers import WanTransformer3DModel

    assert torch.npu.is_available(), "Checkpoint test requires an Ascend NPU"
    checkpoint = Path(root) / component
    index = json.loads((checkpoint / "diffusion_pytorch_model.safetensors.index.json").read_text())
    assert all((checkpoint / name).is_file() for name in set(index["weight_map"].values()))
    torch.npu.set_device(0)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(8)
    model = None
    handles = []
    calls = []
    try:
        model, info = WanTransformer3DModel.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
            output_loading_info=True,
        )
        assert not any(info.values()), info
        assert len(model.blocks) == 40
        model.eval().to("npu:0")
        for index, block in enumerate(model.blocks):

            def record_block(module, args, output, block_index=index):
                calls.append(block_index)

            handles.append(block.register_forward_hook(record_block))

        generator = torch.Generator(device="cpu").manual_seed(102)
        latent = torch.randn(1, model.config.in_channels, 2, 8, 8, generator=generator)
        text = torch.randn(1, 16, model.config.text_dim, generator=generator)
        inputs = {
            "hidden_states": latent.to(device="npu:0", dtype=torch.bfloat16),
            "encoder_hidden_states": text.to(device="npu:0", dtype=torch.bfloat16),
            "timestep": torch.tensor([timestep], device="npu:0"),
            "return_dict": False,
        }
        torch.npu.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
            expected = model(**inputs)[0].float().cpu()
            torch.npu.synchronize()
            started = time.perf_counter()
            actual_npu = model(**inputs)[0]
            torch.npu.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000
            actual = actual_npu.float().cpu()
        assert calls == list(range(40)) * 2
        assert actual.shape == (1, model.config.out_channels, 2, 8, 8)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(
            json.dumps(
                {
                    "component": component,
                    "blocks_per_forward": 40,
                    "forward_calls": 2,
                    "shape": list(actual.shape),
                    "timestep": timestep,
                    "timed_forward_ms": elapsed_ms,
                    "peak_allocated_gib": torch.npu.max_memory_allocated() / 2**30,
                    "input_kind": "synthetic_latent_and_text",
                    "video_quality_evaluated": False,
                }
            ),
            flush=True,
        )
        if os.environ.get("MINDIE_WAN22_TEST_QUANT") == "1":
            from mindiesd import quantize
            from mindiesd.quantization.config import OnlineQuantConfig
            from mindiesd.quantization.layer import W8A8OnlineQuantLinear
            from mindiesd.quantization.mode import QuantAlgorithm

            for handle in handles:
                handle.remove()
            handles.clear()
            model.to("cpu")
            del actual_npu
            torch.npu.empty_cache()
            linear_names = {
                name for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear) and "time_embedder" not in name
            }
            quantize(
                model,
                online_config=OnlineQuantConfig(
                    quant_type=QuantAlgorithm.W8A8_DYNAMIC,
                    fallback_layers={"*time_embedder*": QuantAlgorithm.W16A16},
                ),
                dtype=torch.bfloat16,
            )
            quant_layers = {
                name: module for name, module in model.named_modules()
                if isinstance(module, W8A8OnlineQuantLinear)
            }
            assert set(quant_layers) == linear_names
            assert all(module.weight.dtype == torch.int8 for module in quant_layers.values())
            model.to("npu:0")
            matmul_calls = []
            original_matmul = torch_npu.npu_quant_matmul

            def counted_matmul(*args, **kwargs):
                matmul_calls.append(1)
                return original_matmul(*args, **kwargs)

            monkeypatch.setattr(torch_npu, "npu_quant_matmul", counted_matmul)
            torch.npu.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast("npu", dtype=torch.bfloat16):
                quant_expected = model(**inputs)[0].float().cpu()
                torch.npu.synchronize()
                started = time.perf_counter()
                quant_output = model(**inputs)[0]
                torch.npu.synchronize()
                quant_ms = (time.perf_counter() - started) * 1000
                quant_actual = quant_output.float().cpu()
            assert len(matmul_calls) == len(quant_layers) * 2
            assert torch.isfinite(quant_actual).all()
            torch.testing.assert_close(quant_actual, quant_expected, rtol=0, atol=0)
            error = quant_actual - expected
            print(json.dumps({
                "component": component, "mode": "w8a8_dynamic",
                "quant_layers": len(quant_layers), "quant_matmul_calls": len(matmul_calls),
                "timed_forward_ms": quant_ms,
                "peak_allocated_gib": torch.npu.max_memory_allocated() / 2**30,
                "mse_vs_bf16": error.square().mean().item(),
                "max_abs_vs_bf16": error.abs().max().item(),
                "input_kind": "synthetic_latent_and_text", "video_quality_evaluated": False,
            }), flush=True)
    finally:
        for handle in handles:
            handle.remove()
        del model
        gc.collect()
        torch.npu.empty_cache()
        torch.set_num_threads(previous_threads)

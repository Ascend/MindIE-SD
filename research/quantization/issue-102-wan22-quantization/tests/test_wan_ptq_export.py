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

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

ARCHIVE_DIR = Path(__file__).resolve().parents[1]


def _load_archive_ptq_export():
    module_path = (ARCHIVE_DIR / "ptq_export.py").resolve()
    for existing in list(sys.modules.values()):
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == module_path:
            return existing
    mod_name = "ptq_export" if "ptq_export" not in sys.modules else "_wan22_archive_ptq_export"
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load ptq_export from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def test_archive_ptq_export_module_file_is_in_archive_dir():
    ptq_export = _load_archive_ptq_export()
    assert Path(ptq_export.__file__).resolve() == (ARCHIVE_DIR / "ptq_export.py").resolve()


@pytest.mark.parametrize("shard_size", ["20KB", "1GB"])
@pytest.mark.parametrize("storage", ["cpu", "disk"])
def test_msmodelslim_wan_export_roundtrip(tmp_path, shard_size, storage):
    pytest.importorskip("msmodelslim")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU required for offline execution")
    from diffusers import WanTransformer3DModel

    from mindiesd import quantize
    from mindiesd.quantization.layer import W8A8QuantLinear

    ptq_export = _load_archive_ptq_export()
    assert Path(ptq_export.__file__).resolve() == (ARCHIVE_DIR / "ptq_export.py").resolve()
    export_transformer = ptq_export.export_transformer
    load_offline_transformer = ptq_export.load_offline_transformer
    torch.manual_seed(102)
    model = WanTransformer3DModel(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_dim=64,
        text_dim=32,
        in_channels=4,
        out_channels=4,
        freq_dim=16,
    ).to(torch.bfloat16)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint, max_shard_size=shard_size)
    description = export_transformer(checkpoint, tmp_path / "export")
    data = json.loads(description.read_text())
    assert data["model_quant_type"] == "W8A8_DYNAMIC"
    assert data["blocks.0.attn1.to_q.weight"] == "W8A8_DYNAMIC"
    assert data["condition_embedder.time_embedder.linear_1.weight"] == "FLOAT"
    loaded = WanTransformer3DModel.from_pretrained(checkpoint, torch_dtype=torch.bfloat16)
    inputs = {
        "hidden_states": torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16).npu(),
        "timestep": torch.tensor([500.0], dtype=torch.bfloat16).npu(),
        "encoder_hidden_states": torch.randn(1, 4, 32, dtype=torch.bfloat16).npu(),
    }
    with torch.no_grad():
        expected_model = loaded.npu()(**inputs).sample
    loaded.cpu()
    original = loaded.blocks[0].attn1.to_q
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16).npu()
    expected = original.npu()(x)
    quantize(loaded, str(description))
    assert sum(isinstance(m, W8A8QuantLinear) for m in loaded.modules()) == 14
    actual = loaded.blocks[0].attn1.to_q.npu()(x)
    torch.npu.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
    with torch.no_grad():
        actual_model = loaded.npu()(**inputs).sample
    torch.testing.assert_close(actual_model, expected_model, atol=0.04, rtol=0.04)
    with safe_open(
        str(description.parent / "quant_model_weight_w8a8_dynamic.safetensors"), framework="pt"
    ) as weights:
        assert weights.get_tensor("blocks.0.attn1.to_q.weight").dtype == torch.int8
        torch.testing.assert_close(
            weights.get_tensor("patch_embedding.weight"), model.patch_embedding.weight.cpu()
        )
    with pytest.raises(FileExistsError):
        export_transformer(checkpoint, description.parent)

    offload_dir = tmp_path / "offload" if storage == "disk" else None
    offloaded = load_offline_transformer(checkpoint, description, "npu:0", offload_dir)
    if storage == "disk":
        index = json.loads((offload_dir / "index.json").read_text())
        assert "blocks.0.attn1.to_q.weight" in index
        assert offloaded.blocks[0].attn1.to_q.weight.device.type == "meta"
    assert all(p.device.type == "meta" for p in offloaded.parameters())

    with torch.no_grad():
        offloaded_output = offloaded(**inputs).sample
    torch.testing.assert_close(offloaded_output, actual_model, atol=0, rtol=0)
    assert all(p.device.type == "meta" for p in offloaded.parameters())
    if storage == "disk":
        assert offloaded.blocks[0].attn1.to_q.weight.device.type == "meta"


def test_export_rejects_shard_outside_checkpoint(tmp_path):
    ptq_export = _load_archive_ptq_export()
    (tmp_path / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "../outside.safetensors"}})
    )
    with pytest.raises(ValueError, match="inside"):
        ptq_export.checkpoint_tensors(tmp_path)


def test_offline_loader_rejects_existing_disk_weights(tmp_path):
    ptq_export = _load_archive_ptq_export()
    load_offline_transformer = ptq_export.load_offline_transformer

    offload_dir = tmp_path / "offload"
    offload_dir.mkdir()
    stale_index = offload_dir / "index.json"
    stale_index.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="empty"):
        load_offline_transformer(
            tmp_path / "checkpoint", tmp_path / "description.json", offload_dir=offload_dir
        )
    assert stale_index.read_text(encoding="utf-8") == "{}"

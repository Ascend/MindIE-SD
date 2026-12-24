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
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

ARCHIVE_DIR = Path(__file__).resolve().parents[1]


def _load_archive_module(name):
    module_path = (ARCHIVE_DIR / f"{name}.py").resolve()
    for existing in list(sys.modules.values()):
        existing_file = getattr(existing, "__file__", None)
        if existing_file and Path(existing_file).resolve() == module_path:
            return existing
    mod_name = name if name not in sys.modules else f"_wan22_archive_{name}"
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


example = _load_archive_module("quantization_example")
quantize_pipeline = example.quantize_pipeline


def test_archived_modules_resolve_inside_archive_dir():
    ptq_export = _load_archive_module("ptq_export")
    packer = _load_archive_module("pack_frames_for_vbench")
    assert Path(example.__file__).resolve() == (ARCHIVE_DIR / "quantization_example.py").resolve()
    assert Path(ptq_export.__file__).resolve() == (ARCHIVE_DIR / "ptq_export.py").resolve()
    assert Path(packer.__file__).resolve() == (ARCHIVE_DIR / "pack_frames_for_vbench.py").resolve()
    descriptor_path = ARCHIVE_DIR / "quant_descriptions" / "wan22_w8a8_rank0.json"
    assert descriptor_path.is_file()
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    assert descriptor["model_quant_type"] == "W8A8"
    assert "blocks.0.attn1.to_q" in descriptor


def test_wan22_descriptor_keys_match_real_transformer_layout():
    from diffusers import WanTransformer3DModel

    config_value = os.environ.get("MINDIE_WAN22_CONFIG")
    if not config_value:
        pytest.skip("ModelScope Wan2.2 config snapshot is not available")
    config_path = Path(config_value)
    if not config_path.is_file():
        pytest.fail(f"MINDIE_WAN22_CONFIG is not a config file: {config_path}")
    config = WanTransformer3DModel.load_config(config_path)
    config.update(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=16,
        ffn_dim=64,
        text_dim=32,
        in_channels=4,
        out_channels=4,
        freq_dim=16,
        rope_max_seq_len=64,
    )
    model = WanTransformer3DModel.from_config(config)
    module_names = dict(model.named_modules())
    # 按归档根目录定位描述文件：pytest 既可能从仓库根跑，也可能从归档目录或 tests/ 里跑，
    # 直接基于 __file__ 定位当前归档根目录下的 quant_descriptions。
    archive_root = ARCHIVE_DIR
    descriptor_path = archive_root / "quant_descriptions" / "wan22_w8a8_rank0.json"
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    assert all(name in module_names for name in descriptor if name != "model_quant_type")


def test_offline_mode_requires_description():
    args = argparse.Namespace(mode="offline", quant_description=None, quant_description_2=None)
    with pytest.raises(ValueError, match="quant-description"):
        quantize_pipeline(object(), args)


def test_online_and_offline_modes_are_explicit():
    args = argparse.Namespace(mode="invalid", quant_description=None, quant_description_2=None)
    with pytest.raises((ValueError, TypeError)):
        quantize_pipeline(object(), args)


class _Pipe:
    transformer = torch.nn.Linear(2, 2)
    transformer_2 = torch.nn.Linear(2, 2)


def test_online_quantizes_both_transformers(monkeypatch):
    calls = []

    def fake_quantize(module, **kwargs):
        calls.append((module, kwargs))
        return module

    monkeypatch.setattr("mindiesd.quantize", fake_quantize)
    args = SimpleNamespace(mode="online", quant_description=None)
    quantize_pipeline(_Pipe(), args)
    assert [call[0] for call in calls] == [_Pipe.transformer, _Pipe.transformer_2]
    assert all(call[1]["online_config"].fallback_layers for call in calls)


def test_offline_validates_both_descriptions_before_quantizing(tmp_path, monkeypatch):
    first = tmp_path / "first.json"
    first.write_text("{}")
    calls = []
    monkeypatch.setattr("mindiesd.quantize", lambda *args, **kwargs: calls.append(args))
    args = SimpleNamespace(
        mode="offline",
        quant_description=str(first),
        quant_description_2=str(tmp_path / "missing.json"),
    )
    with pytest.raises(FileNotFoundError):
        quantize_pipeline(_Pipe(), args)
    assert not calls


@pytest.mark.parametrize("placement", ["device", "cpu", "disk"])
def test_quantization_entry_keeps_pipeline_on_cpu_until_quantization(monkeypatch, capsys, placement):
    import diffusers
    import torch_npu  # noqa: F401

    assert Path(example.__file__).resolve() == (ARCHIVE_DIR / "quantization_example.py").resolve()

    events = []
    args = SimpleNamespace(
        model_config="local-checkpoint",
        mode="online",
        steps=1,
        seed=102,
        device="cpu",
        output_type="latent",
        cpu_offload=placement == "cpu",
        disk_offload="offload-root" if placement == "disk" else None,
    )

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == args.model_config
            assert kwargs == {"torch_dtype": torch.bfloat16, "local_files_only": True}
            events.append("load")
            return cls()

        def to(self, device):
            assert device == args.device
            events.append("move")
            return self

        def __call__(self, **kwargs):
            assert kwargs["num_inference_steps"] == args.steps
            assert torch.is_autocast_enabled("npu")
            if placement == "disk":
                assert kwargs["generator"].device.type == "cpu"
            events.append("forward")
            return SimpleNamespace(frames=torch.zeros(1, 16, 2, 8, 8))

        def enable_model_cpu_offload(self, device):
            assert device == args.device
            events.append("offload")

    def quantize_before_move(pipe, parsed_args):
        assert events == ["load"]
        assert parsed_args is args
        events.append("quantize")
        return pipe

    monkeypatch.setattr(example, "parse_args", lambda: args)
    monkeypatch.setattr(example, "quantize_pipeline", quantize_before_move)

    def disk_load(root, directory, mode, device):
        assert (root, directory, mode, device) == (
            args.model_config,
            args.disk_offload,
            args.mode,
            args.device,
        )
        events.append("disk_load")
        return FakePipeline()

    monkeypatch.setattr(example, "load_disk_offloaded_pipeline", disk_load)
    monkeypatch.setattr(diffusers, "WanPipeline", FakePipeline)
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "set_device", lambda device: None)
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.npu, name, lambda: 0)
    example.main()
    expected = (
        ["disk_load", "forward"]
        if placement == "disk"
        else [
            "load",
            "quantize",
            "offload" if placement == "cpu" else "move",
            "forward",
        ]
    )
    assert events == expected
    report = json.loads(capsys.readouterr().out)
    assert report["output_shape"] == [1, 16, 2, 8, 8]
    assert report["cpu_offload"] is args.cpu_offload
    assert report["disk_offload"] == args.disk_offload


def test_bf16_mode_does_not_quantize(monkeypatch):
    def unexpected_quantization(*args, **kwargs):
        pytest.fail("BF16 baseline must not invoke quantization")

    monkeypatch.setattr("mindiesd.quantize", unexpected_quantization)
    pipe = _Pipe()
    assert quantize_pipeline(pipe, SimpleNamespace(mode="bf16")) is pipe


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_offload_moves_each_transformer_to_cpu_after_conversion(monkeypatch, tmp_path, mode):
    events = []

    class Transformer:
        def to(self, device):
            events.append((self, device))
            return self

    pipe = SimpleNamespace(transformer=Transformer(), transformer_2=Transformer())
    description = tmp_path / "description.json"
    description.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("mindiesd.quantize", lambda model, **kwargs: events.append((model, "quantize")))
    quantize_pipeline(
        pipe,
        SimpleNamespace(
            mode=mode,
            cpu_offload=True,
            quant_description=str(description),
            quant_description_2=str(description),
        ),
    )
    assert events == [
        (pipe.transformer, "quantize"),
        (pipe.transformer, "cpu"),
        (pipe.transformer_2, "quantize"),
        (pipe.transformer_2, "cpu"),
    ]


def test_parse_bf16_cpu_offload_options(monkeypatch):
    parse_args = example.parse_args

    monkeypatch.setattr(
        "sys.argv",
        [
            "quantization_example.py",
            "--model-config",
            "checkpoint",
            "--mode",
            "bf16",
            "--cpu-offload",
        ],
    )
    args = parse_args()
    assert args.mode == "bf16"
    assert args.cpu_offload is True


@pytest.mark.parametrize("mode", ["bf16", "online"])
def test_disk_loader_offloads_before_loading_next_component(monkeypatch, tmp_path, mode):
    import accelerate
    import diffusers
    import transformers

    load_disk_offloaded_pipeline = example.load_disk_offloaded_pipeline

    events = []
    models = {}
    offload_directories = set()
    stale_index = tmp_path / mode / "transformer" / "index.json"
    stale_index.parent.mkdir(parents=True)
    stale_index.write_text("stale checkpoint", encoding="utf-8")

    class Component:
        @classmethod
        def from_pretrained(cls, root, subfolder, **kwargs):
            assert root == "checkpoint"
            assert kwargs["local_files_only"] is True
            assert kwargs["low_cpu_mem_usage"] is True
            events.append(("load", subfolder))
            models[subfolder] = torch.nn.Linear(2, 2)
            return models[subfolder]

    def offload(model, folder, **kwargs):
        name = next(name for name, value in models.items() if value is model)
        events.append(("offload", name))
        assert kwargs["execution_device"] == torch.device("npu:0")
        assert folder.name == name
        assert folder.parent.parent == tmp_path
        assert folder.parent.name.startswith(mode + "-")
        offload_directories.add(folder.parent)

    pipeline_type = diffusers.WanPipeline
    for model_type in (
        diffusers.WanTransformer3DModel,
        diffusers.AutoencoderKLWan,
        transformers.UMT5EncoderModel,
    ):
        monkeypatch.setattr(model_type, "from_pretrained", Component.from_pretrained)
    monkeypatch.setattr(accelerate, "disk_offload", offload)
    monkeypatch.setattr(example, "quantize_disk_component", lambda model: None)
    monkeypatch.setattr(pipeline_type, "from_pretrained", lambda *a, **kw: kw)
    result = load_disk_offloaded_pipeline("checkpoint", tmp_path, mode)
    for name in ("transformer", "transformer_2", "text_encoder", "vae"):
        assert result[name] is models[name]
    assert events == [
        (action, name)
        for name in ("transformer", "transformer_2", "text_encoder", "vae")
        for action in ("load", "offload")
    ]
    load_disk_offloaded_pipeline("checkpoint", tmp_path, mode)
    assert len(offload_directories) == 2
    assert stale_index.read_text(encoding="utf-8") == "stale checkpoint"


def test_online_disk_offload_restores_quantized_buffers(tmp_path):
    import torch_npu  # noqa: F401
    from accelerate import disk_offload

    quantize_disk_component = example.quantize_disk_component

    if not torch.npu.is_available():
        pytest.skip("Requires NPU quantization")
    model = torch.nn.Sequential(torch.nn.Linear(32, 16)).to(torch.bfloat16)
    quantize_disk_component(model)
    assert model[0].weight.dtype == torch.int8
    assert "0.weight" in model.state_dict()
    model.to("npu:0")
    x = torch.randn(2, 32, device="npu:0", dtype=torch.bfloat16)
    expected = model(x)
    model.to("cpu")
    disk_offload(model, tmp_path, execution_device=torch.device("npu:0"), offload_buffers=True)
    assert model[0].weight.device.type == "meta"
    actual = model(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert model[0].weight.device.type == "meta"


@pytest.mark.parametrize("mode", ["bf16", "online"])
def test_parse_disk_offload_options(monkeypatch, mode):
    parse_args = example.parse_args

    monkeypatch.setattr(
        "sys.argv",
        [
            "example",
            "--model-config",
            "checkpoint",
            "--mode",
            mode,
            "--disk-offload",
            "scratch",
        ],
    )
    args = parse_args()
    assert args.disk_offload == "scratch"
    assert not args.cpu_offload


@pytest.mark.parametrize("extra", [["--cpu-offload"]])
def test_parse_rejects_unsupported_disk_combinations(monkeypatch, capsys, extra):
    parse_args = example.parse_args

    monkeypatch.setattr(
        "sys.argv",
        [
            "example",
            "--model-config",
            "checkpoint",
            "--mode",
            "online",
            "--disk-offload",
            "scratch",
            *extra,
        ],
    )
    with pytest.raises(SystemExit):
        parse_args()
    assert "unrecognized arguments" not in capsys.readouterr().err


def test_parse_offline_disk_requires_existing_descriptions(monkeypatch, tmp_path):
    parse_args = example.parse_args

    description = tmp_path / "description.json"
    description.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "example",
            "--model-config",
            "checkpoint",
            "--mode",
            "offline",
            "--disk-offload",
            "scratch",
            "--quant-description",
            str(description),
            "--quant-description-2",
            str(description),
        ],
    )
    assert parse_args().mode == "offline"


def _example_argv(*extra):
    return ["example", "--model-config", "checkpoint", "--mode", "bf16", *extra]


def test_parse_accepts_vbench_geometry_and_frame_count(monkeypatch):
    parse_args = example.parse_args

    monkeypatch.setattr(
        "sys.argv",
        _example_argv("--height", "256", "--width", "256", "--num-frames", "17",
                      "--save-frames", "run/frames.npz", "--repeat", "2"),
    )
    args = parse_args()
    assert (args.height, args.width, args.num_frames) == (256, 256, 17)
    assert args.save_frames == "run/frames.npz"
    assert args.output_type == "np"
    assert args.repeat == 2


def test_parse_defaults_output_type_and_rejects_save_frames_with_latent(monkeypatch, capsys):
    parse_args = example.parse_args

    monkeypatch.setattr("sys.argv", _example_argv())
    assert parse_args().output_type == "latent"

    monkeypatch.setattr(
        "sys.argv",
        _example_argv("--save-frames", "run/frames.npz", "--output-type", "latent"),
    )
    with pytest.raises(SystemExit):
        parse_args()
    assert "pixel" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ("--height", "250"),          # not a multiple of 16
        ("--width", "0"),             # not positive
        ("--num-frames", "6"),        # num_frames % 4 != 1
        ("--num-frames", "0"),
        ("--repeat", "0"),            # no measured forward
    ],
)
def test_parse_rejects_geometry_violating_the_pipeline_contract(monkeypatch, capsys, extra):
    parse_args = example.parse_args

    monkeypatch.setattr("sys.argv", _example_argv(*extra))
    with pytest.raises(SystemExit):
        parse_args()
    assert "must" in capsys.readouterr().err


def test_save_frames_writes_pixels_and_provenance(tmp_path):
    save_frames = example.save_frames

    frames = np.linspace(0.0, 1.0, 1 * 5 * 8 * 8 * 3, dtype=np.float32).reshape(1, 5, 8, 8, 3)
    args = SimpleNamespace(prompt="a red kite over a mountain lake", seed=102, steps=4, mode="online")
    path = tmp_path / "nested" / "frames.npz"

    shape = save_frames(str(path), frames, args)

    assert shape == [1, 5, 8, 8, 3]
    with np.load(path) as stored:
        assert stored["frames"].shape == (1, 5, 8, 8, 3)
        assert float(stored["frames"].max()) <= 1.0 and float(stored["frames"].min()) >= 0.0
        assert str(stored["prompt"]) == args.prompt
        assert int(stored["seed"]) == 102
        assert int(stored["steps"]) == 4


def test_save_frames_scales_uint8_pixels_to_unit_range(tmp_path):
    save_frames = example.save_frames

    frames = np.full((1, 5, 4, 4, 3), 255, dtype=np.uint8)
    args = SimpleNamespace(prompt="p", seed=1, steps=1, mode="bf16")
    path = tmp_path / "frames.npz"

    assert save_frames(str(path), frames, args) == [1, 5, 4, 4, 3]
    with np.load(path) as stored:
        assert stored["frames"].dtype == np.float32
        assert float(stored["frames"].max()) == 1.0


def test_generate_forwards_the_configured_geometry(monkeypatch):
    captured = {}

    class FakePipe:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(frames=torch.zeros(1, 5, 2, 8, 8))

    pipe = FakePipe()
    args = SimpleNamespace(
        steps=4,
        output_type="np",
        height=256,
        width=256,
        num_frames=17,
        prompt="a corgi running along a sandy beach at sunset",
    )
    example.generate(pipe, args, torch.Generator().manual_seed(0))

    assert captured["height"] == 256 and captured["width"] == 256
    assert captured["num_frames"] == 17
    assert captured["num_inference_steps"] == 4
    assert captured["prompt"] == "a corgi running along a sandy beach at sunset"
    assert captured["guidance_scale"] == 1.0


def test_main_reports_cold_and_warm_latency_separately(monkeypatch, capsys):
    import diffusers
    import torch_npu  # noqa: F401

    args = SimpleNamespace(
        model_config="local-checkpoint",
        mode="bf16",
        steps=4,
        seed=102,
        device="cpu",
        output_type="np",
        cpu_offload=False,
        disk_offload=None,
        height=256,
        width=256,
        num_frames=5,
        prompt="p",
        save_frames=None,
        repeat=2,
    )

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(frames=torch.zeros(1, 5, 2, 8, 8))

    monkeypatch.setattr(example, "parse_args", lambda: args)
    monkeypatch.setattr(example, "quantize_pipeline", lambda pipe, a: pipe)
    monkeypatch.setattr(diffusers, "WanPipeline", FakePipeline)
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "set_device", lambda device: None)
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.npu, name, lambda: 0)
    example.main()

    report = json.loads(capsys.readouterr().out)
    assert report["repeat"] == 2
    assert len(report["latency_ms_per_attempt"]) == 2
    assert report["cold_latency_ms"] == report["latency_ms_per_attempt"][0]
    assert report["latency_ms"] == report["latency_ms_per_attempt"][-1]
    assert report["height"] == 256 and report["num_frames"] == 5


def test_generate_repeats_the_prompt_when_batching(monkeypatch):
    """批量吞吐对比只改变 batch：同一条 prompt 复制 N 份，其余参数不动。"""
    captured = {}

    class FakePipe:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(frames=torch.zeros(2, 5, 2, 8, 8))

    args = SimpleNamespace(
        steps=4,
        output_type="np",
        height=256,
        width=256,
        num_frames=17,
        prompt="a red kite over a mountain lake",
        batch_size=2,
    )
    example.generate(FakePipe(), args, torch.Generator().manual_seed(0))

    assert captured["prompt"] == ["a red kite over a mountain lake"] * 2
    assert captured["num_inference_steps"] == 4


def test_generate_sends_a_single_prompt_without_batching():
    captured = {}

    class FakePipe:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(frames=torch.zeros(1, 5, 2, 8, 8))

    args = SimpleNamespace(
        steps=2,
        output_type="np",
        height=64,
        width=64,
        num_frames=5,
        prompt="p",
        batch_size=1,
    )
    example.generate(FakePipe(), args, torch.Generator().manual_seed(0))

    assert captured["prompt"] == "p"


def test_main_reports_batched_throughput_per_video(monkeypatch, capsys):
    import diffusers
    import torch_npu  # noqa: F401

    args = SimpleNamespace(
        model_config="local-checkpoint",
        mode="online",
        steps=4,
        seed=102,
        device="cpu",
        output_type="np",
        cpu_offload=False,
        disk_offload=None,
        height=256,
        width=256,
        num_frames=17,
        prompt="p",
        batch_size=2,
        save_frames=None,
        repeat=2,
    )

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(frames=torch.zeros(2, 17, 256, 256, 3))

    # 两次计时各取一对起止值，都落在 2000 ms 上
    times = iter([1_000_000_000, 3_000_000_000, 5_000_000_000, 7_000_000_000])
    monkeypatch.setattr(example, "parse_args", lambda: args)
    monkeypatch.setattr(example, "quantize_pipeline", lambda pipe, a: pipe)
    monkeypatch.setattr(diffusers, "WanPipeline", FakePipeline)
    monkeypatch.setattr(torch.npu, "is_available", lambda: True)
    monkeypatch.setattr(torch.npu, "set_device", lambda device: None)
    monkeypatch.setattr(example.time, "perf_counter_ns", lambda: next(times))
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.npu, name, lambda: 0)
    example.main()

    report = json.loads(capsys.readouterr().out)
    assert report["batch_size"] == 2
    assert report["latency_ms"] == 2000.0
    # 批吞吐对比看摊到单条视频上的时间：2000 ms / 2 = 1000 ms
    assert report["latency_ms_per_video"] == 1000.0


def _install_fake_npu_env(monkeypatch):
    fake_torch_npu = ModuleType("torch_npu")
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        set_device=lambda device: None,
        synchronize=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)


def test_main_resets_generator_seed_before_each_repeat(monkeypatch, capsys):
    """重复推理每次计时前必须重置生成器，保证末次保存的帧可按单个 seed 重放。"""
    _install_fake_npu_env(monkeypatch)
    draws = []

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            noise = torch.randn((4,), generator=kwargs["generator"])
            draws.append(noise)
            return SimpleNamespace(frames=np.zeros((1, 5, 16, 16, 3), dtype=np.float32))

    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.WanPipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(
        example,
        "generate",
        lambda pipe, a, generator: pipe(generator=generator),
    )

    args = SimpleNamespace(
        model_config="local-checkpoint",
        mode="bf16",
        steps=2,
        seed=102,
        device="cpu",
        output_type="np",
        cpu_offload=False,
        disk_offload=None,
        height=16,
        width=16,
        num_frames=5,
        prompt="p",
        batch_size=1,
        save_frames=None,
        repeat=3,
    )
    monkeypatch.setattr(example, "parse_args", lambda: args)
    monkeypatch.setattr(example, "quantize_pipeline", lambda pipe, a: pipe)

    example.main()

    assert len(draws) == 3
    expected = torch.randn((4,), generator=torch.Generator(device="cpu").manual_seed(102))
    for sample in draws:
        assert torch.equal(sample, expected)
    report = json.loads(capsys.readouterr().out)
    assert report["repeat"] == 3


def test_offline_disk_loader_uses_sibling_ptq_export_and_keeps_stdout_single_json(
    monkeypatch, tmp_path, capsys
):
    """离线磁盘加载必须从归档同目录导入 ptq_export，且进度日志全部写入 stderr 保持 stdout 为单 JSON。"""
    _install_fake_npu_env(monkeypatch)
    ptq_export = _load_archive_module("ptq_export")
    assert Path(ptq_export.__file__).resolve() == (ARCHIVE_DIR / "ptq_export.py").resolve()

    desc1 = tmp_path / "desc1.json"
    desc2 = tmp_path / "desc2.json"
    desc1.write_text("{}", encoding="utf-8")
    desc2.write_text("{}", encoding="utf-8")

    offline_calls = []

    def fake_load_offline_transformer(checkpoint, description, device, offload_dir):
        offline_calls.append((Path(checkpoint).name, Path(description), device, Path(offload_dir).name))
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(ptq_export, "load_offline_transformer", fake_load_offline_transformer)

    class FakeComponent:
        @classmethod
        def from_pretrained(cls, root, subfolder, **kwargs):
            return torch.nn.Linear(2, 2)

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, root, local_files_only=True, **components):
            assert set(components) == {"transformer", "transformer_2", "text_encoder", "vae"}
            return cls()

        def __call__(self, **kwargs):
            return SimpleNamespace(frames=np.zeros((1, 5, 16, 16, 3), dtype=np.float32))

    fake_accelerate = ModuleType("accelerate")
    fake_accelerate.disk_offload = lambda model, folder, **kwargs: None
    fake_diffusers = ModuleType("diffusers")
    fake_diffusers.AutoencoderKLWan = FakeComponent
    fake_diffusers.WanTransformer3DModel = FakeComponent
    fake_diffusers.WanPipeline = FakePipeline
    fake_transformers = ModuleType("transformers")
    fake_transformers.UMT5EncoderModel = FakeComponent
    monkeypatch.setitem(sys.modules, "accelerate", fake_accelerate)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        example,
        "generate",
        lambda pipe, a, generator: pipe(generator=generator),
    )

    offload_root = tmp_path / "offload-root"
    args = SimpleNamespace(
        model_config=str(tmp_path / "checkpoint"),
        mode="offline",
        quant_description=str(desc1),
        quant_description_2=str(desc2),
        steps=1,
        seed=102,
        device="cpu",
        output_type="np",
        cpu_offload=False,
        disk_offload=str(offload_root),
        height=16,
        width=16,
        num_frames=5,
        prompt="p",
        batch_size=1,
        save_frames=None,
        repeat=1,
    )
    monkeypatch.setattr(example, "parse_args", lambda: args)

    example.main()

    assert [call[0] for call in offline_calls] == ["transformer", "transformer_2"]
    assert [call[1] for call in offline_calls] == [desc1, desc2]
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["mode"] == "offline"
    assert "Offload weights:" in captured.err
    assert "Mapped offline transformer" in captured.err
    assert "Disk-offloaded vae" in captured.err


def _write_fake_saved_frames(path, num_frames=5, height=16, width=16, prompt="p", seed=102, steps=4, mode="bf16"):
    frames = np.linspace(0.0, 1.0, num_frames * height * width * 3, dtype=np.float32).reshape(
        1, num_frames, height, width, 3
    )
    np.savez_compressed(
        path,
        frames=frames,
        prompt=np.asarray(prompt),
        seed=np.asarray(seed),
        steps=np.asarray(steps),
        mode=np.asarray(mode),
    )


def test_pack_frames_for_vbench_validates_duplicates_geometry_and_non_overwrite(tmp_path):
    packer = _load_archive_module("pack_frames_for_vbench")
    bf16_npz = tmp_path / "bf16.npz"
    online_npz = tmp_path / "online.npz"
    short_npz = tmp_path / "short.npz"
    wide_npz = tmp_path / "wide.npz"
    _write_fake_saved_frames(bf16_npz, num_frames=17, height=16, width=16, mode="bf16")
    _write_fake_saved_frames(online_npz, num_frames=17, height=16, width=16, mode="online")
    _write_fake_saved_frames(short_npz, num_frames=5, height=16, width=16, mode="online")
    _write_fake_saved_frames(wide_npz, num_frames=17, height=16, width=32, mode="online")

    dup_dir = tmp_path / "dup-out"
    with pytest.raises(ValueError, match="重复"):
        packer.adapt_runs([f"bf16:{bf16_npz}", f"bf16:{online_npz}"], dup_dir, fps=8)
    assert not dup_dir.exists()

    mismatch_frames_dir = tmp_path / "mismatch-frames"
    with pytest.raises(SystemExit):
        packer.adapt_runs([f"bf16:{bf16_npz}", f"online:{short_npz}"], mismatch_frames_dir, fps=8)
    assert not mismatch_frames_dir.exists()

    mismatch_res_dir = tmp_path / "mismatch-res"
    with pytest.raises(SystemExit):
        packer.adapt_runs([f"bf16:{bf16_npz}", f"online:{wide_npz}"], mismatch_res_dir, fps=8)
    assert not mismatch_res_dir.exists()

    out_dir = tmp_path / "valid-out"
    records = packer.adapt_runs([f"bf16:{bf16_npz}", f"online:{online_npz}"], out_dir, fps=8)
    assert len(records) == 2
    original_manifest = (out_dir / "results.jsonl").read_text(encoding="utf-8")

    # Reusing the same output directory with bad later input must fail without touching existing files.
    with pytest.raises(SystemExit):
        packer.adapt_runs([f"bf16:{bf16_npz}", f"online:{short_npz}"], out_dir, fps=8)
    assert (out_dir / "results.jsonl").read_text(encoding="utf-8") == original_manifest

    # Reusing the same output directory even with valid inputs must refuse overwriting existing outputs.
    with pytest.raises(FileExistsError):
        packer.adapt_runs([f"bf16:{bf16_npz}", f"online:{online_npz}"], out_dir, fps=8)
    assert (out_dir / "results.jsonl").read_text(encoding="utf-8") == original_manifest

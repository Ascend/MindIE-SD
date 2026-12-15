"""CPU oracle and Gloo tests for the distributed GroupNorm API."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional

from tests.utils.utils.dist_group_norm_cases import check_full_frame_reference


@pytest.mark.parametrize(
    ("layout", "shape", "dtype", "activation"),
    [
        ("NCHW", (2, 128, 7, 9), torch.float32, "identity"),
        ("NCHW", (1, 512, 7, 9), torch.bfloat16, "swish"),
        ("NCTHW", (2, 256, 3, 7, 9), torch.float32, "swish"),
        ("NCTHW", (2, 256, 3, 7, 9), torch.float16, "identity"),
        ("NHWC", (2, 128, 7, 9), torch.bfloat16, "identity"),
    ],
)
def test_local_group_norm(layout, shape, dtype, activation):
    check_full_frame_reference(layout, shape, "cpu", activation=activation, dtype=dtype)


def test_affine_rounding_before_activation():
    from mindiesd.layers.dist_group_norm import dist_group_norm

    x = torch.randn((1, 128, 7, 9), generator=torch.Generator().manual_seed(83)).bfloat16()
    expected = functional.silu(functional.group_norm(x.float(), 32, eps=1e-6).bfloat16().float())
    actual = dist_group_norm(
        x,
        32,
        None,
        None,
        1e-6,
        layout="NCHW",
        activation="swish",
        activation_dtype=torch.bfloat16,
        output_dtype=torch.float32,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"layout": "NCTHW"}, "matching rank"),
        ({"num_groups": 0}, "positive num_groups"),
        ({"num_groups": 3}, "channels divisible"),
        ({"x": torch.empty(1, 4, 0, 2)}, "nonempty tensor"),
        ({"activation": "relu"}, "activation must be"),
        ({"output_dtype": torch.int32}, "dtypes must be"),
        ({"weight": torch.ones(3)}, "channel vectors"),
        ({"bias": torch.zeros(4, dtype=torch.int32)}, "channel vectors"),
    ],
)
def test_rejects_invalid_group_norm_arguments(overrides, message):
    from mindiesd import dist_group_norm

    kwargs = {"x": torch.ones(1, 4, 2, 2), "num_groups": 2, "weight": None, "bias": None, "eps": 1e-6, "layout": "NCHW"}
    with pytest.raises(ValueError, match=message):
        dist_group_norm(**(kwargs | overrides))


def test_npu_dispatch_passes_rank_major_moments(monkeypatch):
    pytest.importorskip("triton")
    from mindiesd import dist_group_norm
    from mindiesd.layers import _dist_group_norm_triton, triton_utils

    x = torch.ones(1, 4, 2, 2)
    npu_input = Mock(spec=torch.Tensor, device=SimpleNamespace(type="npu"), shape=x.shape, ndim=x.ndim, dtype=x.dtype)
    npu_input.numel.return_value = x.numel()
    npu_input.contiguous.return_value = x
    local = torch.tensor([[1.0, 0.0, 8.0], [2.0, 0.0, 8.0]])
    remote = torch.tensor([[3.0, 2.0, 16.0], [4.0, 3.0, 16.0]])
    collect = Mock(return_value=local)
    apply = Mock(return_value=x)
    monkeypatch.setattr(_dist_group_norm_triton, "collect_stats", collect)
    monkeypatch.setattr(_dist_group_norm_triton, "apply", apply)
    monkeypatch.setattr(triton_utils, "_TRITON_ON_ASCEND", True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    spatial_group = object()
    guard = MagicMock()

    def gather(output, values, *, group):
        guard.return_value.__enter__.assert_called_once()
        assert values is local
        assert group is spatial_group
        output.copy_(torch.cat((values, remote)))

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    assert (
        dist_group_norm(
            npu_input, 2, None, None, 1e-6, layout="NCHW", device_group=spatial_group, communication_guard=guard
        )
        is x
    )
    collect.assert_called_once_with(x, 2, False)
    guard.assert_called_once_with("group norm statistics")
    assert apply.call_args.args[0] is x
    torch.testing.assert_close(apply.call_args.args[1], torch.cat((local, remote)))
    assert apply.call_args.kwargs == {"world": 2}


@pytest.fixture(name="triton_launches")
def record_triton_launches(monkeypatch):
    pytest.importorskip("triton")
    from mindiesd.layers import _dist_group_norm_triton as backend

    calls = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args):
                calls.append((self.name, grid, args))

            return launch

    for name in ("_collect", "_stripe_stats", "_merge", "_apply", "_stripe_apply"):
        monkeypatch.setattr(backend, name, Kernel(name))
    monkeypatch.setattr(backend, "get_vectorcore_num", lambda: 16)
    monkeypatch.setattr(torch.npu, "get_device_name", Mock(return_value="Ascend950DT"), raising=False)
    backend._is_ascend_950.cache_clear()
    yield backend, calls
    backend._is_ascend_950.cache_clear()


@pytest.mark.parametrize(
    ("shape", "nhwc", "world", "activation", "activation_dtype", "collect_kernels", "apply_kernels"),
    [
        ((1, 128, 8, 256), False, 2, "swish", torch.bfloat16, ("_collect", "_merge"), ("_stripe_apply",)),
        ((1, 128, 8, 256), False, 2, "swish", torch.float32, ("_collect", "_merge"), ("_merge", "_apply")),
        ((1, 256, 512, 2048), False, 1, "swish", torch.bfloat16, ("_stripe_stats", "_merge"), ("_stripe_apply",)),
        ((1, 128, 512, 2048), False, 1, "swish", torch.bfloat16, ("_stripe_stats", "_merge"), ("_apply",)),
        ((2, 7, 9, 128), True, 1, "identity", torch.float32, ("_collect",), ("_apply",)),
    ],
)
def test_triton_launch_paths(
    triton_launches, shape, nhwc, world, activation, activation_dtype, collect_kernels, apply_kernels
):
    backend, calls = triton_launches
    x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    local = backend.collect_stats(x, 32, nhwc)
    assert local.shape == (shape[0] * 32, 3)
    assert local.dtype == torch.float32
    assert tuple(name for name, _, _ in calls) == collect_kernels
    calls.clear()

    stats = local if world == 1 else local.new_empty((world * local.shape[0], 3))
    output = backend.apply(x, stats, 32, None, None, 1e-6, activation, nhwc, x.dtype, activation_dtype, world=world)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert tuple(name for name, _, _ in calls) == apply_kernels
    if apply_kernels == ("_stripe_apply",) and world == 2:
        _, grid, args = calls[0]
        assert args[1] is stats
        assert grid == (128,)
        assert args[-2:] == (2048, 2)
    if apply_kernels[0] == "_merge":
        # Rank-major input advances by all rows between two rank entries.
        assert calls[0][2][2:5] == (2, 3, local.shape[0] * 3)


def _gloo_worker(rank, rendezvous):
    from tests.utils.utils.torch_npu_mock import mock_torch_npu

    mock_torch_npu()
    from mindiesd.layers.dist_group_norm import dist_group_norm

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        for layout in ("NCHW", "NCTHW", "NHWC"):
            shape = (2, 128, 3, 7, 5) if layout == "NCTHW" else (2, 128, 7, 5)
            check_full_frame_reference(
                layout,
                shape,
                "cpu",
                activation="swish",
                dtype=torch.float32,
                rank=rank,
                group=dist.group.WORLD,
            )
        # Independent tiles on an initialized process group keep local statistics.
        x = torch.randn((2, 128, 7, 5), generator=torch.Generator().manual_seed(72)) + rank * 8
        actual = dist_group_norm(x, 32, None, None, 1e-6, layout="NCHW", local_only=True)
        expected = functional.group_norm(x, 32, eps=1e-6)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires two Gloo ranks")
def test_unequal_height_shards(tmp_path):
    mp.spawn(_gloo_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_flux2_decoder_with_dist_group_norm(monkeypatch):
    """Run the public Diffusers FLUX.2 decoder with identical weights and latent."""
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKLFlux2
    from mindiesd.layers.dist_group_norm import dist_group_norm

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        vae = AutoencoderKLFlux2(
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            block_out_channels=(64, 128),
            layers_per_block=1,
            latent_channels=32,
            norm_num_groups=32,
            sample_size=32,
        ).eval()
        latent = torch.randn(1, 32, 8, 8)

    with torch.inference_mode():
        expected = vae.decode(latent).sample
        calls = []

        def make_forward(norm):
            def forward(x):
                calls.append(norm)
                # Diffusers also uses GroupNorm inside its attention processor,
                # where the query grid has already been flattened to one axis.
                grid = x.unsqueeze(-1) if x.ndim == 3 else x
                return dist_group_norm(
                    grid.contiguous(),
                    norm.num_groups,
                    norm.weight,
                    norm.bias,
                    norm.eps,
                    layout="NCHW",
                    activation="identity",
                ).reshape_as(x)

            return forward

        norms = [layer for layer in vae.decoder.modules() if isinstance(layer, torch.nn.GroupNorm)]
        for norm in norms:
            monkeypatch.setattr(norm, "forward", make_forward(norm))
        actual = vae.decode(latent).sample
    assert norms and set(calls) == set(norms)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)

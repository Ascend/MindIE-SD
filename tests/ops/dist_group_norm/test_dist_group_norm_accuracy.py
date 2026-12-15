"""Compare on-device DistGN with CPU full-frame FP32 GroupNorm."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tests.utils.utils.dist_group_norm_cases import check_full_frame_reference


@pytest.mark.parametrize(
    ("layout", "shape"),
    [
        ("NCHW", (1, 512, 128, 128)),
        ("NCHW", (1, 512, 256, 256)),
        ("NCTHW", (1, 256, 2, 16, 32)),
        ("NHWC", (2, 128, 31, 17)),
    ],
)
@pytest.mark.parametrize("activation", ["identity", "swish"])
def test_dist_group_norm_npu(layout, shape, activation):
    check_full_frame_reference(layout, shape, "npu", activation=activation, dtype=torch.bfloat16)


@pytest.mark.parametrize("channels", [128, 256])
@pytest.mark.parametrize("height", [512, 1024])
def test_large_nchw_stripes(channels, height):
    from mindiesd.layers.dist_group_norm import dist_group_norm
    from mindiesd.layers.triton_utils import _TRITON_ON_ASCEND

    if not _TRITON_ON_ASCEND:
        pytest.skip("requires Ascend Triton")
    from mindiesd.layers._dist_group_norm_triton import _use_large_nchw_stripes

    # Each stripe has the same statistics as its representative value.
    width = 2048
    pixels_per_stripe = height * width // 32
    stripe_values = (torch.arange(channels * 32).reshape(1, channels, 32, 1) % 19 - 9).bfloat16()
    weight = torch.linspace(-1, 1, channels).bfloat16()
    bias = torch.linspace(0.25, 0.75, channels).bfloat16()
    expected = torch.nn.functional.group_norm(stripe_values.float(), 32, weight.float(), bias.float(), 1e-6)
    expected = torch.nn.functional.silu(expected.bfloat16().float()).bfloat16()
    x = stripe_values.to("npu").expand(1, channels, 32, pixels_per_stripe).contiguous().view(1, channels, height, width)
    assert _use_large_nchw_stripes(x, 32, False)
    output = dist_group_norm(
        x,
        32,
        weight.to("npu"),
        bias.to("npu"),
        1e-6,
        layout="NCHW",
        local_only=True,
        activation="swish",
        activation_dtype=x.dtype,
    )
    for offset in (0, 8191, 8192, pixels_per_stripe - 1):
        actual = output.view(1, channels, 32, pixels_per_stripe)[..., offset].cpu()
        torch.testing.assert_close(actual, expected.squeeze(-1), rtol=0.01, atol=1e-4)


@pytest.mark.skipif(os.environ.get("WORLD_SIZE") != "2", reason="run with torchrun --nproc-per-node=2")
def test_dist_group_norm_hccl_unequal_shards():
    import torch_npu

    local_rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        for layout in ("NCHW", "NCTHW", "NHWC"):
            shape = (2, 128, 3, 7, 17) if layout == "NCTHW" else (2, 128, 7, 17)
            check_full_frame_reference(
                layout,
                shape,
                f"npu:{local_rank}",
                activation="swish",
                dtype=torch.bfloat16,
                rank=dist.get_rank(),
                group=dist.group.WORLD,
            )
    finally:
        dist.destroy_process_group()

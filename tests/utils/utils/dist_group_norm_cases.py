"""Reference cases for spatially sharded GroupNorm on image and video VAEs."""

import torch
from torch.nn import functional


def check_full_frame_reference(layout, shape, device, *, activation, dtype, rank=None, group=None):
    from mindiesd.layers.dist_group_norm import dist_group_norm

    # Every worker builds the same full-frame input. Unequal shards have very
    # different means so per-rank GN and unweighted averaging both fail.
    generator = torch.Generator().manual_seed(47)
    x = torch.randn(shape, generator=generator)
    x[..., :2, :] += 8
    x = x.to(dtype)
    channels = shape[1]
    weight = torch.linspace(-1.3, 1.1, channels)
    bias = torch.linspace(-0.4, 0.9, channels)
    expected = functional.group_norm(x.float(), 32, weight, bias, 1e-6)
    if activation == "swish":
        expected = functional.silu(expected)
    expected = expected.to(dtype)

    if rank is not None:
        rows = slice(None, 2) if rank == 0 else slice(2, None)
        x = x[..., rows, :]
        expected = expected[..., rows, :]
    if layout == "NHWC":
        x = x.movedim(1, -1)
        expected = expected.movedim(1, -1)
    actual = dist_group_norm(
        x.contiguous().to(device),
        32,
        weight.to(device),
        bias.to(device),
        1e-6,
        layout=layout,
        activation=activation,
        device_group=group,
    )
    # Reordered FP32 reductions can round to adjacent BF16 or FP16 outputs.
    rtol = max(torch.finfo(dtype).eps, 2e-5)
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=2e-5)

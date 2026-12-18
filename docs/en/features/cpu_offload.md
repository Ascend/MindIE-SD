# CPU Offload

This document describes CPU offload for DiT model inference, which temporarily moves block weights to CPU memory and asynchronously loads them back to the accelerator when the model exceeds a single card's memory capacity, and explains how to enable it with the enable_offload API.

## General Principles

In DiT model inference, all block weights must reside in NPU memory. When the model size exceeds a single card's memory capacity, some block weights need to be temporarily offloaded to CPU memory and transferred back to NPU when computing those blocks. This technique is called offloading.

In synchronous offload mode, the NPU waits after computing each layer until the next layer's weights arrive from CPU memory. The NPU is idle during this transfer.

## Technical Features

This repository adopts an **Asynchronous Offload** approach to address the efficiency problem of synchronous mode.

Before block N runs, its forward pre-hook asynchronously loads the weights for block `N + min_reserved_blocks_count` if that block exists. The default value of `2` allows weights to be loaded two blocks ahead. Before using the current block's weights, the compute stream waits for their transfer to complete. Overlap with computation can hide some or all of the transfer time.

The following diagram compares synchronous and asynchronous offload flows:

![With synchronous offload, the compute stream waits for the current block's weights to load from CPU to NPU](../../figures/offload_process_image_en.png) ![With asynchronous offload, a later block's weight transfer can overlap with computation of the current block](../../figures/async_offload_image_en.png)

Implemented through the following mechanisms:

- **Independent copy streams**: `h2d_stream` (Host to Device) and `d2h_stream` (Device to Host) are separated from the compute stream, enabling parallel copy and computation.
- **Forward pre-hook**: Loads weights at the distance specified by `min_reserved_blocks_count`. A distance of `0` loads the current block.
- **Forward hook**: After execution, releases NPU storage only for blocks with indices at or above `min_reserved_blocks_count`. The initial reserved blocks stay on the NPU.
- **Reserved block count**: The `min_reserved_blocks_count` parameter controls the number of blocks always kept on NPU; remaining blocks are dynamically swapped in and out.

## API Reference

```python
from mindiesd.offload import enable_offload
```

### Function Signature

```python
enable_offload(model, blocks, min_reserved_blocks_count=2)
```

### Parameters

| Parameter | Type | Required | Default | Description |
| ------ | ------ | ------ | -------- | ------ |
|model| `torch.nn.Module` | Yes | - | Target model to enable offloading |
|blocks| `ModuleList` | Yes | - | Sequentially ordered block list in the model |
|min_reserved_blocks_count| `int` | No | `2` | Number of blocks always kept on NPU |

### Return Value

`None`: Modifies in-place, no return value.

### Usage Example

```python
from mindiesd.offload import enable_offload

# Create model
model = DiTModel(...)

# Enable offload, keep 2 blocks on NPU
enable_offload(model, model.blocks, min_reserved_blocks_count=2)

# Move model to NPU
model.to("npu")

# Normal inference; framework automatically manages async weight swapping
with torch.no_grad():
    output = model(x)
```

### Notes

- When used together with [Dynamic Expert Load Balancing](DyEPLB.md), bandwidth contention may occur. Adjust execution timing as needed to avoid mutual blocking.

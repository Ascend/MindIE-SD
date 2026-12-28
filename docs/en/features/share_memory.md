# Shared Memory

- **Core Problem**

  In multi-instance scenarios, multiple models on the same NPU device share the same weights (as shown below). Shared memory can reduce memory consumption.

    ![](../../figures/memory_share_image_1.png)
- **Theoretical Basis**

  Different tensors constructed with the same NPU physical address and offset can access the same memory region simultaneously.
- **Design Approach**

  Use an inter-process shared memory manager to manage memory; different processes use memory allocated by the manager for sharing.
- **Implementation Flow**

    ![](../../figures/memory_share_image_2.png)
  1. Process 0 calculates the required memory size offset and allocates memory through the inter-process shared NPU Allocator.
  2. The NPU Allocator returns the allocated physical memory address data_ptr to Process 0.
  3. Process 0 transmits the actual physical memory address data_ptr to Process 1 via inter-process communication.
  4. Process 0 triggers memory copy, copying CPU memory to the actual NPU physical address.
  5. Process 0 and Process 1 construct tensors using the physical memory address data_ptr and offset.

## API Reference

```python
from mindiesd.share_memory import init_share_memory, share_memory
```

### init_share_memory

Initialize the inter-process shared memory manager.

```python
init_share_memory(instance_world_size, instance_id, master_addr="127.0.0.1", base_port=5555)
```

| Parameter | Type | Required | Default | Description |
| ------ | ------ | ------ | -------- | ------ |
| `instance_world_size` | `int` | Yes | - | Total number of instances (`>= 1`) |
| `instance_id` | `int` | Yes | - | Current instance ID (0 is the primary instance; must be in `[0, instance_world_size)`) |
| `master_addr` | `str` | No | `"127.0.0.1"` | ZMQ communication master address (surrounding whitespace is stripped) |
| `base_port` | `int` | No | `5555` | ZMQ base port (must be in `(0, 65535]` with derived ports in range) |

Invalid arguments, or a port already in use on the primary instance, raise `ParametersInvalid`.

### share_memory

Move a model to shared NPU memory.

```python
share_memory(module, device=None, dtype=None)
```

| Parameter | Type | Required | Default | Description |
| ------ | ------ | ------ | -------- | ------ |
| `module` | `torch.nn.Module` | Yes | - | Model instance to be moved |
| `device` | `str` / `torch.device` | No | `None` | Target device, e.g. `"npu:0"` |
| `dtype` | `torch.dtype` | No | `None` | Target data type (floating point or complex only) |

**dtype behavior**: when the module already resides on the target NPU device and the requested
`dtype` differs from the current one, the dtype conversion is applied (previous versions silently
ignored `dtype`). When dtypes already match (or `dtype` is omitted), the original behavior is kept:
the module is returned without entering the sharing path. Parameters sharing one underlying storage (e.g. tied weights) keep sharing it after
migration; each unique storage is shared/rebuilt once. **The dedup unit is the "same source
view"** — a migration is reused only when the storage address, offset, shape, dtype, stride and
the conjugate/negative flags are **all identical**; any view differing in any of them (transposes,
equal-shaped slices at different offsets of the same storage, conjugate views) migrates
independently.

Invalid arguments (module type, dtype type) raise `ParametersInvalid`; views of one storage that
differ in offset, shape, dtype or stride (or the conjugate flags) migrate independently and are
not treated as a conflict; a timeout while waiting for the shared handle raises `TimeoutError`.

### Usage Example

Primary instance (loads weights and shares):

```python
from mindiesd.share_memory import init_share_memory, share_memory

init_share_memory(instance_world_size=2, instance_id=0)
model = ModelClass().to("npu")
model = share_memory(model, device="npu:0")
```

Secondary instance (receives shared memory):

```python
from mindiesd.share_memory import init_share_memory, share_memory

init_share_memory(instance_world_size=2, instance_id=1)
model = ModelClass()  # No weight loading
model = share_memory(model, device="npu:0")  # Build tensors via shared handles
```

The primary instance broadcasts the NPU physical address of weights to secondary instances via ZMQ. Secondary instances construct tensors using the same physical address, enabling multiple processes to share the same memory region.

**Security boundary**: the instance id on the REQ channel is only range-checked
(`1..instance_world_size-1`); it is not authentication. The protocol assumes no
malicious process within the same scheduling domain — isolate the link layer
otherwise (ports are predictable: `base_port + device_id + 100/101`).

**Synchronisation cost**: each **unique source view** (not "unique storage") costs a few
REQ/REP round trips (handshake + confirmation) that grow linearly with `instance_world_size`
(~5 messages/view at ws=2, ~29 at ws=8). Note: views of one storage with different
offsets/strides are broadcast **separately**, so counting by "unique storage" **underestimates**
the traffic. Large models (thousands of views) therefore see measurable extra load time;
a batched protocol would be needed for extreme cases (this implementation prefers determinism).

**Failure semantics**: migration proceeds storage by storage. If a `TimeoutError`
is raised midway, earlier storages are already migrated and the module is left in
a partially migrated state (objects were modified in place) — discard the module
instance instead of continuing to use it. Retrying the same `share_memory` call is
unsafe (the protocol advances a sequence per call); re-initialise the manager first.

**Recovering after a failure**: all instances must stop **together** (the session is a
synchronous protocol — restarting one side alone desynchronises it). The master must
**close its old manager first** (or every instance must switch to a fresh port range);
otherwise the master still holds the listening port and the new manager's bind fails
again. Then re-run `init_share_memory` with the same parameters on every instance and
call `share_memory` again on a **new** module.

**Non-contiguous parameters**: the dedup check distinguishes strides (transposed views migrate
independently); **the master calls `contiguous()` before sharing and the slave also rebuilds in
contiguous layout**, so both ends always agree (no more "non-contiguous master / contiguous slave"
element misalignment).

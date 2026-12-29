# Issue 140: Fine-Grained CPU Offload

## Finding

`enable_offload(model, blocks, min_reserved_blocks_count)` already performs
block-level streaming: the first `min_reserved_blocks_count` blocks remain on
NPU, the next block is prefetched on a copy stream, and completed blocks are
released to pinned CPU storage. This parameter controls the resident window,
not the offload unit. The new `enable_fine_grained_offload(model, units,
min_reserved_units_count)` API accepts an ordered list of submodules (for
example, norm, attention and MLP groups) and applies the same lifecycle per
unit, making the offload unit independent of the enclosing DiT block.

## Validation

The NPU test suite covers initialization, pinned host copies, sliced tensors,
idempotent registration, a complete forward pass, and the configurable
resident-block counts 1, 2 and 3. The new test compares identical weights and
input against a no-offload reference and records synchronized timings:

```bash
source /workspace/MindIE/.local/activate.sh
pytest -q -s tests/test_offload.py
```

The current rerun on the allocated 910B4 device produced `7 passed in 8.95s`.
The old API remains block-level for compatibility; callers must explicitly
partition a block and pass its ordered submodules to the new API.

Observed synthetic 910B timings for the four-block probe were 3762.01 us,
2923.34 us and 2304.21 us for resident counts 1, 2 and 3 respectively. These
are operator-level timings, not end-to-end latency, so the Wan trace below was
added.

### End-to-end Wan trace

The acceptance text asks for a Wan end-to-end memory/latency trace. It runs on
`Wan2.1-T2V-1.3B-Diffusers`, which is the only Wan checkpoint that fits the
32 GiB host cgroup together with a pinned CPU copy of every weight; the larger
Wan2.2-A14B pipeline needs disk offload and cannot hold three arms at once, so
no Wan2.2 claim is made here.

Each arm runs in its own process because the offload APIs resize parameter
storage and place pinned host copies; arms sharing a process would contaminate
each other.

```bash
source /workspace/MindIE/.local/activate.sh
for arm in none block unit; do
  python research/optimization/issue-140-cpu-offload/benchmark_wan_offload.py \
    --arm "$arm" --json ".local/out-$arm.json"
done
```

Note: `--arm none` and `--arm block` run on the `experimental` branch using the
existing `mindiesd.offload.enable_offload` API; reproducing `--arm unit`
requires applying the core `enable_fine_grained_offload` changes retained in
PR `!616` (commit `e4f3534e8d`).

Conditions: prompt `a red kite over a mountain lake`, seed 140, CFG 5.0, four
denoising steps, 256x256, five frames, latent output, one warmup and three
synchronized samples. The text embeddings and the initial latents are computed
once and reused by every arm, so the offload policy is the only variable.
`block` keeps 2 of 30 blocks resident; `unit` keeps 12 of 180 units resident,
which is the same 2 blocks' worth of parameters at six units per block.

| arm | residency | median | min | max | peak allocated | peak reserved |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | all weights on NPU | 873.22 ms | 839.50 ms | 896.13 ms | 3039.29 MiB | 3322.0 MiB |
| `block` | 2 of 30 blocks | 1310.38 ms | 1308.61 ms | 1322.42 ms | 824.22 MiB | 3608.0 MiB |
| `unit` | 12 of 180 units | 1913.41 ms | 1672.29 ms | 1934.15 ms | 754.56 MiB | 3592.0 MiB |

- **Historical single-sample checksum scope.** In the historical runs recorded
  below, all three arms reported identical first-sample scalar
  `latent_abs_sum = 17134.0546875`. Because the historical script recorded only
  the first sample's absolute-value sum rather than a full-tensor raw-byte hash
  across all three samples, that figure shows matching first-sample checksums
  rather than a formal proof of multi-sample bitwise identity. The archived
  `benchmark_wan_offload.py` now checks finiteness, raw-byte SHA-256 digest, and
  bitwise equality across every sample for future reruns.
- **Finer granularity lowers peak NPU allocation, and the win is real but
  small once block-level streaming is already on.** Peak allocation goes
  `3039.29 -> 824.22 -> 754.56 MiB`, i.e. a 3.7x reduction from no offload and
  a further 8.5% from finer units at matched residency. Peak *reserved* memory
  is flat (3322 -> 3608 -> 3592 MiB): the allocator's reserved pool is what
  stays allocated, so a caller that cares about HBM footprint should look at
  whether reserved memory is actually released.
- **Finer granularity costs latency in this configuration rather than saving
  it.** Median latency rises 873.22 -> 1310.38 -> 1913.41 ms. Splitting each
  block into six units multiplies the number of host/device transfers while the
  bytes moved stay the same, and with a single stream those extra transfers are
  not hidden behind compute. The `unit` arm also has the widest spread
  (1672.29 to 1934.15 ms).
- **So the honest summary is a trade-off, not a speedup.** Block granularity
  buys a 3.7x smaller peak allocation for 1.5x the latency; going finer buys
  another 8.5% of allocation for a further 1.46x latency. A speed benefit would
  require prefetch scheduling that overlaps unit transfers with compute, which
  this probe does not implement and does not claim.

Provenance: this table is the first pass, taken on `HEAD` before the unit
ordering fix described at the end of this document, one run per arm. Its
`block / 2` (1310.38 ms) and `unit / 12` (1913.41 ms) recur in the later
re-measurement as 1303.4 and 1914.5 ms - the same operating points measured
again, differing by run-to-run variation. The later table is the one to
quote; it covers eleven points instead of three.

Limits: a single 910B4, three samples per arm, one prompt/seed/step count, and
Wan2.1-1.3B rather than the Wan2.2 the issue names. The numbers are a
same-machine, same-process-shape comparison between offload policies, not a
production throughput benchmark.

## Constraints and recommendation

The implementation depends on NPU streams, events, pinned host allocations,
and `untyped_storage().resize_`; it is therefore intentionally NPU-only and
should not be enabled under `torch.compile` (the dummy-run documentation
already records that incompatibility).

With the Wan trace above, peak-memory and latency impact are measured rather
than asserted: fine-grained offload is a peak-memory lever, and at the
granularity tested it is not a latency lever. Revisit the latency side with
overlapped unit prefetch before presenting the new API as a performance
improvement; a full Wan2.2-A14B trace also remains open, since that pipeline
cannot hold three offload arms in the 32 GiB host cgroup.

## Follow-up: the residency curve, and where the finer dial actually wins (2026-09-13)

The first trace only compared the two arms at matched *bytes*. Extending the
sweep to both ends of the dial settles the question.

Every row below was measured on the **unmodified `HEAD`** `offload.py` with
the corrected unit order (an earlier batch had been taken against an
uncommitted optimisation and is not quoted). `unit / 1`, `unit / 6` were run
twice each and both medians are given; the rest once. `none`, `block / 0` and
`block / 2` come from an earlier batch than `block / 1` and the six `unit`
points - harmless, because `install_arm` returns before `build_units` for the
`block` arm and `none` installs no offload at all, so the unit-order fix
cannot reach either of them. Each row is one warm-up plus three samples.
`none` is from `/tmp/run_master.log`; the rest are JSON under `/tmp/curve_head/`,
`/tmp/order/` and `/tmp/sweep140/`.

| arm | resident | median | peak alloc | peak reserved | `latent_abs_sum` |
|---|---|---|---|---|---|
| none | - | 873.2 ms | 3039.3 MiB | 3322 MiB | 17134.0546875 |
| block / 0 | 0 blocks | 1540.9 ms | 469.1 MiB | 3416 MiB | 17134.0546875 |
| block / 1 | 1 block | 1361.0 ms | 646.5 MiB | 3514 MiB | 17134.0546875 |
| block / 2 | 2 blocks | 1303.4 ms | 824.2 MiB | 3608 MiB | 17134.0546875 |
| unit / 1 | 1 unit | 1902.7 / 1876.3 ms | **399.6 MiB** | **3400 MiB** | 17134.0546875 |
| unit / 2 | 2 units | 1955.5 ms | 451.1 MiB | 3428 MiB | 17134.0546875 |
| unit / 3 | 3 units | 1964.5 ms | 451.1 MiB | 3428 MiB | 17134.0546875 |
| unit / 6 | 6 units | 1914.2 / 1865.8 ms | 576.9 MiB | 3496 MiB | 17134.0546875 |
| unit / 12 | 12 units | 1914.5 ms | 754.6 MiB | 3592 MiB | 17134.0546875 |
| unit / 24 | 24 units | 1732.0 ms | 1108.6 MiB | 3784 MiB | 17134.0546875 |
| unit / 48 | 48 units | 1652.6 ms | 1817.2 MiB | 4168 MiB | 17134.0546875 |

Three things fall out of it.

**1. The finer dial reaches a memory floor the block dial cannot.** `unit / 1`
peaks at **399.6 MiB** - **14.8% below** the block arm's best, `block / 0` at
469.1 MiB - and its recorded first-sample `latent_abs_sum` matches `none`
(`17134.0546875`). It is the only
fine-grained configuration on the Pareto front. An earlier revision of this
document claimed the block arm won on *both* axes and that no fine-grained
operating point beat it; that was wrong, because it only treated `unit / 12` as
the representative of fine granularity and never measured `unit / 1`.

**2. Every other fine-grained point is dominated.** `unit / 2` and `unit / 3`
both sit at 451.1 MiB but take 1955.5 / 1964.5 ms, so `unit / 1` dominates them
(lower memory *and* lower latency). `unit / 6` (576.9 MiB, 1890 ms) is dominated
by `block / 0` (469.1 MiB, 1540.9 ms). `unit / 12` (754.6 MiB, 1914.5 ms) is
dominated by `block / 1` (646.5 MiB, 1361.0 ms). `unit / 24` (1108.6 MiB,
1732.0 ms) is dominated by `block / 2` (824.2 MiB, 1303.4 ms). The Pareto front
is therefore `unit / 1` -> `block / 0` -> `block / 1` -> `block / 2`.

**3. The price of that floor is latency.** Going from `block / 0` (469.1 MiB,
1540.9 ms) to `unit / 1` (399.6 MiB) buys 69.5 MiB, 14.8%, and costs 22-23% more
time. `block / 2` is the latency optimum at 1303.4 ms. So the dial is a
**trade-off between peak memory and latency**, not a straight win either way -
but the finest setting is the only one that moves the memory axis at all.

**4. The reason the other unit points do not pay is the size of the quantum.**
From the checkpoint: the transformer is 5412 MiB over 30 blocks, so a block is
**88.6 MiB bf16** and a unit **14.8 MiB**. The activation floor is about
558 MiB. Residency below two units is where the allocator's floor itself drops
(`unit / 1` at 399.6 MiB against `unit / 2`'s 451.1 MiB), which is why only that
one point is interesting; past it, each additional unit buys memory back at a
worse rate than the block arm, while still paying the per-unit hook, event and
stream-synchronisation cost.

Note on resolution: `unit / 1` repeated at 1902.7 and 1876.3 ms (1.4% apart),
and the per-arm latency spread on this device is of that order, so differences
below roughly 5% in the median column should not be read as real.

### Resolved as a harness artefact: `unit / 6` stopped returning NaN once the unit order was corrected

An earlier revision of this document reported `unit / 6` as the one
configuration that failed to reproduce the expected first-sample
`latent_abs_sum`, and carried it as an open correctness defect in the
fine-grained path.

**The trigger was the benchmark harness, not `mindiesd/offload.py`.**
`build_units` in
`research/optimization/issue-140-cpu-offload/benchmark_wan_offload.py` listed a
block's units as
`norm1, attn1, attn2, norm2, ffn, norm3`. Prefetch in `offload.py` is keyed to
the **list index** (`next_index = index + model.min_reserved_units_count`), so
that ordering made the prefetch window disagree with the true forward order
(`norm1 -> attn1 -> norm2 -> attn2 -> norm3 -> ffn`). At some residencies the
mismatch placed a unit's `resize_(0)` release ahead of the forward that was
still reading it. **`mindiesd/offload.py` was never modified for this**, and the
correction is confined to the research script.

**Evidence.** On the unmodified `HEAD`, with the corrected order, every unit-arm
run has produced the canonical `17134.0546875`:

| arm | clean runs |
|---|---|
| `unit / 1` | 2 |
| `unit / 2` | 1 |
| `unit / 3` | 1 |
| `unit / 6` | 2 |
| `unit / 12` | 1 |
| `unit / 24` | 1 |
| `unit / 48` | 1 |

Nine consecutive clean runs. At the previously observed rate of about one
failure in three, nine clean runs would happen by chance roughly 2.6% of the
time, so the order correction is the most plausible explanation. **This is not
proof.** Nine samples cannot exclude a rarer race in the released code, and the
earlier three-run sample that did produce the NaN used the *wrong* order, so it
never exercised the documented usage pattern at all. The fine-grained path
should be read as *not currently known to be incorrect* rather than as
*demonstrated correct at every residency*. The failure rate under the corrected
order is bounded above by roughly one in three only in the weak sense that nine
runs saw none; a tighter bound needs more repetitions.

**Ruled out as mechanisms** (recorded so they are not re-litigated):

- **Cross-unit storage aliasing.** A static audit of the real units
  (`/tmp/storage_audit.py`) shows all 780 parameters of the 180 units own their
  storage exactly (`storage.nbytes() == numel * element_size`) and that **no
  storage is shared across units**. The `is_slice` branch in `offload.py` is
  dead code for this model.
- **Synthetic reproduction.** A chain of `Linear` units shaped like Wan - up to
  180 units, 12 to 80 forward passes per configuration, with a churn buffer
  forcing reuse of just-freed parameter blocks (`/tmp/repro_nan.py`) - never
  failed at any residency from 1 to 12. The synthetic units compute in
  microseconds, so the window between "the host frees the storage" and "the
  device finishes reading it" never opens there.

**Residual theoretical risk, not implicated here.** In `release_hook` - and
identically in the block-level `parameter_to_resize_hook` -
`value.data.untyped_storage().resize_(0)` runs **immediately on the host** when
the hook executes; entering `with torch.npu.stream(model.fine_grained_d2h_stream)`
only tells the caching allocator which stream to associate the free with. The
`forward_event` record and the two waits order *device* work; they do not defer
the host-side free. Nothing in the nine clean runs exercises that window hard
enough to clear it, so it remains worth instrumenting (record
`torch.npu.current_stream().query()` immediately before each `resize_(0)`) if a
failure ever reappears.

**Observed on the device: an AIC exception reading from address 0.** Two CANN
runtime dumps landed in the repository working directory during the runs above
(`extra-info/data-dump/0/exception_info.47.3978.20260913014406812` and
`...20260913015234468`; kept out of git by `.gitignore`, ~12 MB of binary). They
are byte-identical in every recorded field, and both name `LayerNormV3` - an
operator that runs inside the units this path offloads. Each records two operands
whose address is `(nil)` and whose size is 6144 bytes, followed by
`[Dump][Exception] the address maybe invalid, addr info: 0;6144.` twice. The
second dump's wall clock (01:52:34) coincides with `/tmp/unit1.log`, the
`--reserved-units 1` run that aborted in `aclnnMul` before the unit-order fix;
the first (01:44:06) falls inside the `--reserved-units 2` run that produced
`/tmp/sweep140/unit-opt-2.json` (an uncommitted build) and happened to finish.
So the device really does dereference an address of 0 for a parameter-sized
buffer in this path. That is the mechanism the prime suspect predicts, and here
it is observed rather than inferred.

What this does **not** establish is that the NaN shares the mechanism. An AIC
exception is loud - it kills the kernel - whereas the `unit / 6` NaN is silent and
every run that produced it completed normally. The address-0 read and the NaN are
two symptoms inside the same window, not yet shown to be one defect.

The historical address-0 dump came from the wrong-order/experimental runs
described above. The released implementation keeps a fresh release event per
invocation, and the corrected-order runs have not reproduced the fault. The
remaining theoretical allocator race is retained as a limitation to monitor,
not treated as an observed failure of the submitted path.

Nothing in this table is an end-to-end latency or quality result: one 910B4,
three samples per arm, one prompt/seed/step count, and Wan2.1-1.3B rather than
the Wan2.2 the issue names.

## Registration metadata cache follow-up (2026-09-13)

The submitted implementation now hoists each unit's parameter and buffer
references into `model.fine_grained_unit_transfers` at registration. Hooks no
longer traverse the module tree on every call. Release events remain allocated
per invocation: an attempted per-unit event reuse reduced latency further but
changed the checksum (`17133.4453` instead of `17134.0547`) and was rejected as
unsafe.

With metadata caching only, the same Wan2.1-T2V-1.3B point (`unit / 12`, one
warmup plus three synchronized samples) measured:

| path | median | peak alloc | latent checksum |
| --- | ---: | ---: | ---: |
| before cache | 1914.5 ms | 754.6 MiB | 17134.0547 |
| cached metadata | **1707.4 ms** | 754.6 MiB | 17134.0547 |

This is a **10.8% reduction in end-to-end inference median latency** for the
`unit / 12` configuration (`1914.5 ms -> 1707.4 ms`, measured across the full
pipeline call and device synchronization; hook-only overhead was not timed
separately), with matching first-sample `latent_abs_sum` and no peak-memory
regression. It does not make fine-grained streaming faster
than the block `/ 2` arm (1303.4 ms); the overall issue conclusion remains a
memory/latency trade-off, now with a measured positive optimization inside the
new path.

`research/optimization/issue-140-cpu-offload/benchmark_wan_offload.py` carries
the `--reserved-blocks` / `--reserved-units` flags used to produce the table
above (reproducing the `unit` arm requires the core `mindiesd/offload.py`
changes from PR `!616` / `e4f3534e8d`).

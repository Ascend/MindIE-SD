# Non-Absorb MLA Prolog MC2 with fused latent AllGather

Optional, inference-only CATLASS kernel for two HCCL ranks on Atlas A2/A3.
The device pipeline computes Q and KV projections, RMS normalization and
rotary embedding, exchanges packed latent rows, and emits logical BSND.
Attention, layout conversion for attention, and cache lifetime remain outside
this operator. No third-party runtime registry is needed.

## Build

Use a clean source checkout, CANN 9.3, a matching torch / torch_npu installation,
and CATLASS v2.2.0 headers (6c0a3242b2effd861ac91aab1999f2226b643614).
The default package list and an omitted operator selection skip MC2 even if
CATLASS is installed. Select `mla_prolog_no_absorb_mc2` by name or pass
`ALL` or `all` to include it for `ascend910b` (A2) and `ascend910_93` (A3).
If CATLASS headers are missing on a supported target, `ALL` and `all` warn
and skip MC2 while building the other operators. Naming MC2 explicitly makes
missing headers a configuration error. If no supported target is present,
a named request fails and `ALL` skips MC2.
Pass the prefix containing `include/catlass` to CMake for this build only.
To generate both kernels in one package, run from the project root

```bash
export ASCEND_COMPUTE_UNIT='ascend910b;ascend910_93'
export ASCEND_OP_NAME='mla_prolog_no_absorb_mc2;laser_attention;la_preprocess'
(cd build && CMAKE_PREFIX_PATH=/path/to/catlass bash build_ascendc_ops.sh \
    -n "$ASCEND_OP_NAME" -c "$ASCEND_COMPUTE_UNIT" && bash build_plugin.sh)
cp -rn build/vendors mindiesd/ops/
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$PWD/mindiesd/ops/vendors/aie_ascendc:${ASCEND_CUSTOM_OPP_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=32
```

For a single target set `ASCEND_COMPUTE_UNIT` to just `ascend910b` or `ascend910_93`.
For a clean, single-PyTorch-version wheel, include mla_prolog_no_absorb_mc2
in ASCEND_OP_NAME alongside the other required operators. Build the plugin
after the device package. Only packages with the generated operator header
register the optional PyTorch schema. The multi-version wheel helper prebuilds plugins
before the device package and is not supported for this operator.

## Verification

Keep the environment above and select two free devices. Profiling requires CANN msprof on PATH. Run from the repository root.

```bash
op_tests=tests/ops/mla_prolog_no_absorb_mc2
python -m pip install -r requirements-test.txt
MINDIESD_TEST_REQUIRE_MC2=1 python tests/scripts/run_suites.py --npu_only "$op_tests"
bash "$op_tests/run_mla_prolog_no_absorb_mc2_prod_accuracy.sh" 10
bash "$op_tests/run_mla_prolog_no_absorb_mc2_msprof_op.sh" "$PWD/msprof_mc2"
```

For the A2 half-window regressions, use a fresh process group for each buffer size.
These runs cover odd and even row counts, the half-window boundary and
multi-chunk transfers at the maximum supported prefix and sequence length.

```bash
for size in 1 9 19; do
    HCCL_BUFFSIZE="$size" torchrun --standalone --max-restarts=0 --nproc-per-node=2 \
        tests/ops/plugin/mla_prolog_no_absorb_mc2_cp2.py --window-boundary --repeat 3 || exit 1
done
```

The small suite checks fallback before communication, invalid dtypes for all
11 inputs, swapped ranks, a real single-rank group, and joint
and cached calls for (P, T) = (1, 2), (2, 1) and (1024, 1). The first joint case has three
local rows, one wave and no valid prefix row on rank 1. To print the small-case
metrics directly, run
`torchrun --standalone --nproc-per-node=2 tests/ops/plugin/mla_prolog_no_absorb_mc2_cp2.py --small`.

The production script covers eight shapes with seed 2243. Its argument is the
number of calls per mode with fixed inputs. Each repeat must exactly match the
first output. For each of Q, K and V, rank 0 prints the maximum absolute error
and maximum `abs(got-ref)/(0.018+0.018*abs(ref))` across both ranks. A ratio
above 1 fails. Cached K/V prefixes are also checked for exact equality.
The msprof script captures 20 calls per mode at P=40, T=2048. Filter the
operator summary for MlaPrologNoAbsorbMc2 to exclude reference and check kernels.

## Fullmesh communication

The rounds attribute selects joint or cached mode and requests a wave count.
Tiling validates it and reads `Short_SoC_version` from the target platform
for each plan. A missing or unsupported platform fails before HCCL setup.
On A3, CANN 9.3 fullmesh
places the peer slice at the send count. Use one contiguous AllGather to keep
its location identical to the per-rank stride. On A2, align the receive stride
to 16 KiB and use one wave when the second window offset could cross a half-window
boundary. Only the receive workspace includes gaps. The input and logical K/V
remain dense. Both ranks must load the same build and use the same configuration.

On A2 the CANN 9.3 AICPU fullmesh path sends 576 BF16 elements per local
row. The largest single wave is 8704 rows, or 10,027,008 bytes per rank.
The backend splits large transfers into window-sized copies and a final
remainder. A 1 MiB window therefore takes ten copies for that wave.
This is a bound for the supported input shapes, not a general HCCL limit.

## Contract

Import mla_prolog_no_absorb_mc2 and is_available from mindiesd.layers.mla_prolog_no_absorb_mc2.
All tensors are BF16 except the FP32 cosine and sine tables. Pass, in order,

- Hidden states [R, 2048], cos and sin [R, 32].
- KV-A [576, 2048], KV gamma [512], KV-B [8960, 512].
- Q-A [768, 2048], Q-B [5120, 768], Q gamma [768].

Keyword arguments are group (two-rank ProcessGroup), prefix_len P in [1, 1024],
and optionally both prefix_k and prefix_v [P, 20, 256]. Each rank contributes
T target rows in [1, 8192]. For a joint call R = ceil(P / 2) + T with the
prefix shard first. For a cached call R = T. Both ranks must agree on P, T,
mode and collective order. Never retry a partially submitted collective.

Returns Q [1, R, 20, 256], K and V [1, P + 2T, 20, 256]. Cached prefix
rows must match exactly. The two-rank Torch reference checks each output
with atol and rtol of 0.018, including odd prefixes and rectangular loads.

The plugin resolves the HCCL communicator and verifies its size and local rank
before submitting the operation. The optional try_mla_prolog_no_absorb_mc2
entry returns None for a missing schema or unsupported group before requesting
a communicator name. The kernel also checks the actual group size and rank before AllGather for
direct ACLNN callers. Invalid communication metadata, a failed submission or
a failed wait raises a device exception. As with other asynchronous failures,
the error may surface at synchronization. Stop the distributed job on error.
Do not retry the collective or consume its outputs. Use a supervisor such as
torchrun with zero restarts to stop the whole group on any worker failure.
A local validation error before submission cannot notify a peer already inside
AllGather. Do not rely on HCCL_EXEC_TIMEOUT alone for peer termination.

For diagnosis, retain the worker logs from both ranks. Host tiling failures
identify the failing MC2 configuration step and its status. With device
printing enabled, search for `MLA MC2` in the failing worker's output.
For example, `MLA MC2 rank=1 Wait wave=0 handle=-1 status=-1` identifies
the first wait on rank 1. Multiple vector cores can report the same error.
The runtime may still surface a generic device exception at synchronization.
Disabling device printing suppresses the diagnostic, but the kernel still
traps on failure.

Host validation errors before dispatch leave the communicator available
for a new request if neither rank submitted work. After a device trap,
terminate the workers and create a new process group. Do not attempt to
finalize a partially completed collective from just one rank.

# Multi-card EPLB Integration Verification

Four BF16 hardware smoke runs passed: two-card A2A, AG, and EX, plus four-card A2A. Each run executes two load-drift and layout-update phases. These results verify EPLB components with an expert-parallel (EP) forward fixture.

A2A, AG, and EX select scheduler layout algorithms. Every forward in this experiment uses `dist.all_to_all_single`. These are not full-model tests. The AG result does not cover a complete all-gather forward path.

## Example and production path

In phase 0 of the two-card A2A run, input routes to experts 0 and 1. After the scheduler update, four global experts change owner rank. Every card still uses the weights for the same global expert ID. ON and OFF outputs are bitwise equal.

The production EPLB path is:

1. `ExpertLoadCollector.collect_expert_load` receives sorted global expert IDs. `npu_moe_compute_expert_tokens` creates cumulative boundaries, which the collector accumulates.
2. `ProfileTaskTransfer` emits a profile task at `lb_interval`. `task_manager.expert_info_transfer_pool` reads the task. `handle_profile_task` reads the load and current local expert list, then puts them in the upload queue.
3. `eplb_scheduler` collects the same layer's profiles from all ranks. It converts cumulative boundaries to expert loads and calls the A2A, AG, or EX service in `greedy_algorithm.py`.
4. The scheduler returns the new device map, local map, local expert list, and expert transfer tensor through the manager instruction queue.
5. `handle_update_layout_task` selects the new layout from complete CPU expert weights. It transfers maps and weights on the transfer stream and calls `DynamicDispatcher.copy_module_weight_and_map`.
6. The forward path calls `DynamicDispatcher.check_consistency` for cross-rank consistency. It then calls `update_module_weight_and_map` to consume the update. `get_device_indices` selects each token's owner rank.

The fixture calls the production collector, worker pool, scheduler IPC, and EPLB dispatcher directly. Expert forward uses `torch_npu.npu_grouped_matmul`. The independent reference executes ordinary per-expert matmul by global expert ID and does not use EPLB maps.

`mindiesd.eplb.dispatcher.DynamicDispatcher` and `mindiesd.layers.moe.token_dispatcher.DynamicDispatcher` are different classes. The regular `fused_moe(dispatcher_type="dynamic")` path does not automatically install the EPLB collector, scheduler worker, or migration update.

## Frozen configuration and identity

The baseline is `f56b2f4490f143021988553dd38918fd0e6271b3`. These results use that baseline plus the authentication fix and new tests. They record the candidate before final formatting. The controller must revalidate the final commit source.

Parameters are 8 experts, 1 layer, hidden size 128, intermediate size 256, 128 tokens per rank, top-k 2, BF16, and seed 270. Each arm has one warmup followed by three hot samples. The scheduler uses `max_move=2`, `redundant=0`, and `block_num=1`. `sync_diagnostic=false`.

The recorded environment is Python 3.12.13, PyTorch 2.10.0+cpu, and torch_npu 2.10.0.post6. The launch script sources CANN 9.1.0 `set_env.sh`. The controller's resource record identifies the machine and card set.

The model identity is `eplb-arbitrary-layout-fixture-v1`. Each layer's complete global weight fingerprints are:

- `weight1_sha256=1cb0d5aa37112ffc6a9a3ef03e73c47df2ac79a906cbbf6af97823b6e40a62b9`
- `weight2_sha256=12325eec86209218191a790f427187570d482308ae490d6a3cda64b1253cbc32`

Identify a configuration with `world_size + configuration_hash`. The current hash excludes card count and some launch parameters. Keep source and launch records with the joint identifier. The two-card and four-card A2A hashes are equal.

| world_size | scheduler_algorithm | configuration_hash |
| --- | --- | --- |
| 2 | A2A | `241a65aae103edebfa4aa7af20bd2b5015e1b9a02db83fbc1bd9dfaa16e3e65d` |
| 2 | AG | `34003abbbbb24d6ffd76eb9560a56838832784dc535fe7002b8c6175974e89f4` |
| 2 | EX | `194072016212ee3f5fd3ca78bf834f490fac8b2176e0e76acde032f94c24496a` |
| 4 | A2A | `241a65aae103edebfa4aa7af20bd2b5015e1b9a02db83fbc1bd9dfaa16e3e65d` |

## Functional results

Profile, update, and dispatch counts below are per rank. Changed-owner counts are global.

| Cards | Algorithm | dtype | Layers | Owners changed in phases 0/1 | Profile/update per rank | Dispatch per rank | ON/OFF | Reference | Exit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | A2A | BF16 | 1 | 4/6 | 2 / 2 | 8 | PASS | PASS | 0 |
| 2 | AG | BF16 | 1 | 4/6 | 2 / 2 | 8 | PASS | PASS | 0 |
| 2 | EX | BF16 | 1 | 2/2 | 2 / 2 | 8 | PASS | PASS | 0 |
| 4 | A2A | BF16 | 1 | 6/5 | 2 / 2 | 8 | PASS | PASS | 0 |

Every rank in each run passed these gates:

- Both collected profiles match the expected cumulative boundaries.
- Both updates are consumed. At least one global expert changes owner in each phase.
- Every migrated local weight is bitwise equal to the original full weight for that global expert.
- Device and local maps match the layouts gathered from all ranks.
- Each ON phase makes `warmup + repeats = 4` real dispatcher calls. OFF makes none.
- ON/OFF output is bitwise equal. ON/reference and OFF/reference pass the BF16 gate with `rtol=atol=0.01`.
- Rank reports, phase reports, and ON/OFF/reference tensor dumps are saved.

The independent reference groups matmul differently. The numeric gate includes relative and absolute tolerance. A maximum absolute error above 0.01 alone does not imply failure. The bitwise claim applies only to ON/OFF.

## CPU tensor IPC authentication fix

In the first multi-card run, the worker passed manager authentication. Reading tensor storage from the scheduler still raised `AuthenticationError: digest received was wrong`. An independent CPU subprocess regression reproduced it: 1 failed and 1 passed.

Manager proxy authentication and multiprocessing tensor-storage `resource_sharer` authentication use separate entry points. The scheduler set its process authkey. The independent worker retained its default process authkey.

The fix is in `mindiesd/eplb/task_manager.py` (`connect_to_schedule_manager`), preserved in `PR !724` (`6389499f9b`) and not modified on this pure-archive `experimental` branch. After manager connection succeeds, it sets `multiprocessing.current_process().authkey` before obtaining queue proxies. On the `PR !724` patched branch, the combined authentication suite reported 9 passed and 14 subtests passed. The log also records 15 warnings, mainly PyTorch deprecation and multi-threaded process fork warnings. This CPU regression does not use an NPU.

## Same-window timing and noise

The order is OFF→ON→OFF. Each sample synchronizes the NPU before and after forward. The report uses the maximum rank latency. Scheduler wait is recorded separately and excluded from steady-layout forward timing.

Let `B1` and `B2` be the means of the two OFF arms. The control is `(B1+B2)/2`. The noise floor is the larger of the population standard deviation across OFF samples and `abs(B1-B2)/2`. The fixture reports `resolved` only when `abs(ON-control) > 3*noise_floor`.

| Cards / algorithm | Phase | Control mean | ON mean | Noise floor | ON-control | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 2 / A2A | 0 | 4.3197 | 4.2575 | 0.4258 | -0.0621 | Inside noise |
| 2 / A2A | 1 | 3.9873 | 4.1256 | 0.2406 | +0.1383 | Inside noise |
| 2 / AG | 0 | 4.2691 | 4.7419 | 0.1861 | +0.4728 | Inside noise |
| 2 / AG | 1 | 4.3023 | 4.3737 | 0.1378 | +0.0714 | Inside noise |
| 2 / EX | 0 | 3.9904 | 4.0078 | 0.3210 | +0.0174 | Inside noise |
| 2 / EX | 1 | 4.0742 | 4.3477 | 0.1708 | +0.2735 | Inside noise |
| 4 / A2A | 0 | 5.1537 | 5.1912 | 0.3404 | +0.0375 | Inside noise |
| 4 / A2A | 1 | 4.9473 | 5.1822 | 0.0776 | +0.2348 | Resolved; ON slower |

No phase demonstrates a performance gain. Four-card A2A phase 1 is about 0.235 ms slower with ON, slightly above three times the noise floor. This is an observation from this short historical run (collected prior to the review fix that removed a redundant `owner_and_slot` call from the ON timed path) and needs more same-window repeats; post-fix measurements must be recorded separately from these historical samples. Absolute timings from separate card-count or algorithm windows are not compared.

<details>
<summary>Three hot samples in milliseconds</summary>

| world_size / mode | phase | off_before | on | off_after |
| --- | --- | --- | --- | --- |
| 2 / A2A | 0 | 4.5173, 3.9282, 3.8368 | 4.3626, 4.2304, 4.1796 | 5.1280, 4.2642, 4.2436 |
| 2 / A2A | 1 | 3.8465, 3.9504, 4.5198 | 4.1510, 4.1829, 4.0428 | 3.8483, 3.8726, 3.8863 |
| 2 / AG | 0 | 4.6433, 4.1359, 4.0731 | 4.8656, 4.6772, 4.6830 | 4.1928, 4.2332, 4.3363 |
| 2 / AG | 1 | 4.4984, 4.4284, 4.3762 | 4.3928, 4.3436, 4.3846 | 4.2027, 4.1439, 4.1640 |
| 2 / EX | 0 | 4.6105, 4.1707, 3.9474 | 4.1140, 3.9642, 3.9453 | 3.6912, 3.7118, 3.8107 |
| 2 / EX | 1 | 3.9239, 4.4245, 3.9034 | 4.7800, 4.1693, 4.0936 | 4.0678, 4.0536, 4.0719 |
| 4 / A2A | 0 | 5.8675, 5.0921, 4.8872 | 5.2259, 5.1782, 5.1695 | 4.8512, 5.2016, 5.0228 |
| 4 / A2A | 1 | 5.0275, 4.9189, 5.0220 | 5.1598, 5.2134, 5.1733 | 4.8542, 5.0147, 4.8468 |

</details>

## Reproduction

Source the matching CANN environment first and run from the repository root. The scheduler and every worker must use the same non-empty `EPLB_AUTH_KEY`. The operator supplies the variables below. Use an independent output directory for each run. (Note: `../README_multicard.md` also preserves an earlier historical three-round in-process-queue two-card prototype record; the archived `run_multicard_eplb.py` executes the two-phase external-scheduler IPC experiment below.)

~~~shell
source "$CANN_ROOT/set_env.sh"
export PYTHONPATH="$PWD"
export EPLB_AUTH_KEY="$KEY"
python -m mindiesd.eplb.eplb_scheduler \
  --world_size 2 --host 127.0.0.1 --port "$PORT" \
  --mode A2A --expert_num 8 --block_num 1 \
  --max_move 2 --redundant 0
~~~

After the scheduler is ready, run in the same environment:

~~~shell
torchrun --standalone --nproc_per_node=2 \
  research/multicard/issue-270-eplb-multicard/run_multicard_eplb.py \
  --mode A2A --layers 1 --dtype bfloat16 \
  --tokens-per-rank 128 --warmup 1 --repeats 3 \
  --scheduler-port "$PORT" --output-dir "$OUT"
~~~

The fixture does not start a scheduler. When changing mode, use the same `mode` for scheduler and fixture. When changing card count, match `world_size` and `nproc_per_node`. Use an independent tmux session for long tasks. On completion, stop only that run's scheduler PID and retain the exit code and cleanup snapshot.

Run standalone CPU support checks directly on this archive branch:

~~~shell
python -m unittest discover -s research/multicard/issue-270-eplb-multicard -p test_multicard_support.py -v
python research/multicard/issue-270-eplb-multicard/multicard_support.py --selftest
~~~

`research/multicard/issue-270-eplb-multicard/test_tensor_ipc_auth.py` validates the `mindiesd/eplb/task_manager.py` `authkey` fix preserved in `PR !724` (`6389499f9b`) and imports shared helpers from `tests/eplb/test_scheduler_auth.py` (also located in `PR !724` and not archived in this PR). On an unpatched branch without `PR !724`, it is expected to fail (missing helper module or reproducing `AuthenticationError: digest received was wrong`) and should be run only together with the `PR !724` patch:

~~~shell
python -m unittest research/multicard/issue-270-eplb-multicard/test_tensor_ipc_auth.py -v
~~~

## Evidence index and limits

The task evidence root is `work-20261010-multicard-close/`. These are run artifacts and are not installed package content.

| Content | Path relative to task root |
|---|---|
| Two-card A2A | `evidence/270/smoke-2-a2a-fixed/summary.json` |
| Two-card AG | `evidence/270/ag-2-fixed/summary.json` |
| Two-card EX | `evidence/270/ex-2-fixed/summary.json` |
| Four-card A2A | `evidence/270/a2a-4-fixed/summary.json` |
| Before/after authentication logs | `logs/tensor-auth-baseline.log`, `logs/tensor-auth-fixed.log` |
| Tensor dumps | `rank-*-phase-*-layer-*.pt` in each run directory |

Coverage is BF16, one layer, eight experts, and no redundancy. Four-card AG/EX, more layers, FP16, redundant layouts, and complete models remain untested.

`task_handler.py` performs asynchronous H2D on a transfer stream. Its interface does not expose a completion event to forward. Passing a short run does not replace separate verification of that synchronization boundary.

Functional smoke results, performance observations, and production model wiring are separate conclusions. This page records the first two. Model wiring remains a caller responsibility.

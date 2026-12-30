# LaserAttention Layer Comparison Test

This directory tests the complete layer: from the raw input entering the function to the returned final output, including dtype conversion, layout conversion, padding, contiguity, the LA operator, output cropping, and layout restoration. Input creation and host-to-device transfer are outside the timing. The current path directly calls the production code `AscendLaserAttention.forward_attn_bnsd`; the legacy path is preserved in `LegacyLaserAttention`, corresponding to the conversion behavior of commit `07b8d842`. The production layer adds no branch for this test.

## Scenarios and Timing Boundaries

The business input uses the BSND (batch, sequence, heads, head dim) layout: Q is `[1,5280,24,128]`, K/V are `[1,8800,24,128]`, and all three are BF16. The output is `[1,5280,24,128]`, BF16. `mask=None` and `scale=128**-0.5`; the non-empty mask behavior of the current layer is out of scope for this test.

| Path | Input conversion inside timing | LA operator output | Output conversion inside timing |
|------|----------------|-------------|----------------|
| current | V: BF16 -> FP16; Q/K stay BF16 | BF16 | No dtype conversion |
| legacy | Q/K/V: BF16 -> FP16 | FP32 | FP32 -> FP16 -> BF16 |

Both paths convert to BNSD inside the layer, pad the Q sequence to 5376 and K/V to 8960, and pass `pre_tokens=160` to mask the padded KV. The valid lengths and BSND are restored at the end. Converting QKV outside the timing is prohibited, and no extra `contiguous()` call is made on the return value.

Data generation uses the fixed seed `20260921`, with a 50/50 mixture of uniform `U[-5,5]` and normal distributions; the normal mean is drawn from `[-5,5]` and the standard deviation from `[0.1,2]`. Both paths use the same business input, and independent profiling processes rebuild the input with the same seed.

## Execution

On a 910B / 910_93 environment where the current operator and plugin are compiled and `mindiesd` of this repository is importable, run from the repository root:

```bash
# Automatic card selection; current 20 rounds first, then legacy 20 rounds.
bash tests/layers/flash_attn/laser_attention/run_laser_attention_layer_msprof.sh

# Specify the physical card, the number of formal timing iterations per round, the number of independent profiling rounds per path, and the empty output directory.
bash tests/layers/flash_attn/laser_attention/run_laser_attention_layer_msprof.sh \
  --device-id 3 --iterations 10 --runs 20 --output /tmp/la_layer_comparison

# Run Python directly, keeping the same warm-up, timing count, rounds, and scenario order.
bash tests/layers/flash_attn/laser_attention/run_laser_attention_layer_msprof.sh \
  --device-id 3 --no-msprof --output /tmp/la_layer_direct
```

Each round corresponds to an independent msprof profiled process and runs only one path. A fixed manual warm-up of **5** iterations is followed by **10** formal calls by default, each measuring the complete layer with an NPU Event, and the minimum of the 10 durations is taken as the result of the round. All rounds of current complete first, then all rounds of legacy, for 40 collections by default. There is no extra no-profiler control process.

`--iterations` controls the number of formal timing iterations per round, and `--runs` controls the number of independent profiling rounds per path; the defaults are 10 and 20, and both must be positive integers. The warm-up is fixed at 5, and no `--warmup` parameter is provided.

`--no-msprof` replaces each round with a direct Python launch, without invoking or requiring msprof, and without checking PROF, timeline, or CSV exported by the tool. The default mode still performs msprof collection only, without inserting a direct run.

The sh references `tests/tools/select_npu_device.py` in the repository, selects the card only once, and all processes use the same physical ID; `ASCEND_RT_VISIBLE_DEVICES` is cleared before collection. Python sets the target device before importing MindIE-SD / the layer helper. The output directory is converted to an absolute path, and an existing non-empty directory is rejected. The `PYTHON` environment variable can specify the interpreter.

## Event Timing

An independent start/end Event pair is created in advance for each formal call, and each is recorded once before the warm-up to initialize the underlying resources. After the warm-up, "start[i] -> complete layer call -> end[i]" is submitted in sequence; after all formal calls are submitted, the Events are traversed once to read each duration. No duration is read and no explicit wait is performed inside the submission loop, so each dispatch does not wait for the previous call to complete. The calls still execute in order in the same current stream; cross-stream business must ensure that all profiled tasks join before the corresponding end Event.

`start.elapsed_time(end) * 1000` converts milliseconds to microseconds. This protocol relies on the target torch_npu's `elapsed_time()` internally waiting for both events to complete before reading the duration; see the [official implementation](https://github.com/Ascend/pytorch/blob/master/torch_npu/csrc/core/npu/NPUEvent.cpp). No explicit synchronize, CPU wall clock, or range marker is added. Input preparation is outside the timing, and the shape, dtype, and finite-value checks of the last output are performed after all timing completes.

The result of each round is the minimum Event duration of a single complete layer, not the total of 10 runs divided by 10, and not the LA Task Duration from the CSV. The Event covers the device tasks of the complete layer and possible wait gaps, reusing the same input to form a warm-cache scenario; the summary clearly indicates whether msprof was used.

The collection command uses `msprof`, not the kernel replay parameters of `msprof op`:

```bash
msprof --output=/absolute/path/current --task-time=on \
  --ascendcl=on --runtime-api=on \
  python3 tests/layers/flash_attn/laser_attention/profile_laser_attention_layer.py \
  --device-id 3 --path current --iterations 10 --msprof-mode \
  --output /absolute/path/current/profiled_timing.json
```

## Summary and Raw Outputs

The per-round table on the terminal and in `summary.txt` lists the following four columns, first completing the V-only conversion scenario, then the QKV-and-output conversion scenario:

| Column | Meaning |
|------|------|
| Scenario | Full scenario name including the input cast, LA output type, and output cast |
| Test | Which round of independent profiling for this path |
| Layer Duration(us) | Minimum of the formal Event samples of this round, the complete layer duration |
| DataDir | In msprof mode, the corresponding `PROF_*` absolute path; in direct mode, the result directory of the round |

The scenario names are `CastV(BF16->FP16)+LA(BF16-out)` (current) and `CastQKV(BF16->FP16)+LA(FP32-out)+CastOut(FP32->FP16->BF16)` (legacy). Both receive and return BF16 and include layout conversion, padding, and output cropping; the names show the cast difference between the two.

After the per-round table, one final performance result is printed for each scenario, taking the minimum duration of all rounds of that scenario. Some machine models may show increased durations across different tests, so this minimum is the best performance observed under the current test conditions and does not mean the fluctuation is eliminated. `best_results` in `summary.json` stores the minimum, the scenario name, the corresponding round, and the data directory; `rows` keeps all per-round results. When `--runs` is overridden, the summary uses the actual number of rounds.

The raw outputs of each round are in `run_NN/current/` or `run_NN/legacy/`, containing `msprof.log`, `profiled_timing.json`, and `PROF_*`. The timing JSON stores `warmup=5`, `iterations`, `samples`, all `event_samples_us`, the minimum `event_us`, plus the process, device, version, and input configuration. The summary JSON keeps all Event samples and `profile_dir` of each round.

In direct mode, `timing.log` and `timing.json` are saved instead, `profiled=false`, and no PROF directory is generated. Both modes save `event_samples.csv`, listing `Path,Sample,Layer Duration(us)` one per execution in order, with 10 formal samples per round by default (warm-up excluded). `data_dir` and `timing_file` in the summary JSON point to the data of that round; in direct mode, `profile_dir` is null.

The summarizer reads only the Python timing JSON, checking the mode, sample count, finite positive durations, the minimum, and configuration consistency; it does not read the CSV durations. In msprof mode, it additionally locates the unique `PROF_*` directory, and the sh checks the non-empty `op_summary*.csv` and `msprof_*.json` for viewing raw tasks and the timeline. Each process runs 5 warm-up iterations and 10 formal layer calls by default; initialization, transfer, warm-up, and output checks may also appear in the collection files and must not be summed over the whole table as the layer duration.

`environment.log` and each round's `device_before.log` / `device_after.log` save tool and device snapshots, keeping warnings when a query is unsupported. These are out-of-process snapshots and do not represent the frequency during kernel execution. Taking the minimum across rounds forms the agreed performance result and does not mean cross-launch fluctuation is resolved.

Existing collection results with the same protocol can be re-summarized:

For direct-mode results, append `--no-msprof` to the following command; do not mix data from the two modes.

```bash
python3 tests/layers/flash_attn/laser_attention/summarize_laser_attention_layer.py \
  --output /tmp/la_layer_comparison --runs 20
```

## Verification

```bash
# Protocol and summary tests without torch/NPU dependencies.
python3 -m unittest discover -s tests/layers/flash_attn/laser_attention -p test_measurement_protocol.py -v
python3 -m unittest discover -s tests/layers/flash_attn/laser_attention -p test_run_summary.py -v

# CPU contract and real-NPU numerical tests.
MINDIE_TEST_MODE=CPU pytest tests/layers/flash_attn/laser_attention -q
MINDIE_TEST_MODE=ALL DEVICE_ID=3 pytest \
  tests/layers/flash_attn/laser_attention/test_laser_attention_layer.py -q -s
```

The contract tests cover FP16/BF16, BSND/BNSD, KV padding of 0/1/128/255, D=64 padding, dtype propagation, and output cropping, and lock the legacy path with a double-rounding case. The NPU numerical tests compare the new and legacy complete layers against FAS (Fused Attention Score), using a cosine similarity >= 0.99 and a norm ratio in `[0.9,1.1]`; bit-for-bit equality between the new and legacy paths is not required. The performance scripts check only the output shape, dtype, and finite values; accuracy tests run separately.

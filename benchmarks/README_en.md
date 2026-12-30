# MindIE-SD Benchmarks

A performance benchmark tool for core operators (FA / BSA / EQBSA / GMM / MM) that measures MFU / MBU / latency on Ascend NPUs.

## Quick Start

Before running a benchmark, install the dependencies in the Python environment used to run it (from the repository root):

```bash
python -m pip install -r benchmarks/requirements.txt
```

```bash
# One-shot: sequence sweep (four operators FA/MM/GMM/BSA, 1k to 256k) + HTML report generation
bash benchmarks/example/run_benchmark.sh

# Equivalent manual commands (fill in peak_flops/peak_bw with measured device values, see below):
python benchmarks/scripts/mindie_bench.py run \
    --op "{fa: {}, mm: {}, gmm: {}, bsa: {}}" \
    --config "{seqlen: [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144], timeout: 300, peak_flops: 377.78, peak_bw: 2000}" \
    --report-dir reports/seqlen_all

python benchmarks/scripts/mindie_bench.py report \
    --report-dir reports/seqlen_all --baseline-dir baselines
```

Outputs: `reports/benchmark-report_<*time*>.html` + `reports/<op>.csv` (open the HTML in a browser).

## CLI Reference (`benchmarks/scripts/mindie_bench.py`)

| Subcommand | Purpose |
|---|---|
| `run` | Runs benchmarks (parameters are expressed inline through `--op` / `--config`) |
| `report` | Generates the baseline + HTML report (`--render` re-renders) |
| `compare` | Compares against the baseline and exits with code 1 over the threshold (CI gate, `--threshold 0.03`) |

| `run` parameter | Description |
|---|---|
| `--op` | Operator selection + structural parameters (fa/bsa: num_heads/head_dim, eqbsa: num_heads/num_kv_heads/head_dim, gmm: hidden_size/moe_inter/experts/top_k, mm: K/N + reserved key `func` = kernel source label); value `{}` (default specifications) or an object; omitted = all operators. Note: **kernel implementations are dispatched automatically by dtype/quant_algo** (for example, fa bf16 to npu_fusion_attention and mxfp4 to torch.ops.mindiesd.quant_flash_attn). `func` is only recorded as a report series label (fn=) and does not switch the kernel |
| `--config` | Sweep matrix + peaks: `seqlen` / `dtype` / `sparse` / `quant_algo` / `seed` / `timeout` / **`peak_flops`** / **`peak_bw`**; a list = Cartesian product, a scalar = fixed |
| `--devices` | NPU devices: `0` by default; `0,2` for multi-card parallelism; `auto` to automatically detect idle cards |
| `--report-dir` | Result directory of run (automatically set to `reports/run_<*timestamp*>` when omitted); outputs of `report` are written to `reports/` |

- **`--op` / `--config` values must be quoted** (required in both bash and PowerShell): `--op "{fa: {num_heads: 32}}"`. Without quotes, bash performs brace expansion and word splitting on `{...}` containing commas, breaking the argument apart and causing an argparse error
- **Peak values are mandatory**: `--config {..., peak_flops: <measured>, peak_bw: <measured>}`. The code does not bake in any peak values; both MFU and MBU use the peak values you enter as the denominator (the CUBE peak of an A310-class device = 425/9 x 8 = 377.78 TFLOPS)
- **`timeout` is mandatory for long sequences**: `--config {..., timeout: 300}` (the default 5 s skips large levels)
- **Reproducibility**: `--config {..., seed: 42}` fixes the input tensors

## Workloads

| Type | Usage |
|---|---|
| Sequence sweep | Default section of `run_benchmark.sh` (one command, four operators). seqlen is the shared sweep axis (fa/bsa to q_len, gmm to num_tokens, mm to M), 1k to 256k (sequence levels can be adjusted as needed) |
| Model workload | Model section of `run_benchmark.sh` (commented out by default): enabled for packed sequences of real models (Wan2.2 / MiniMax-H3 / images) |

Default specifications per operator (`--op {<op>: {}}`): fa heads=32/head_dim=128, bsa heads=32/sparsity=0.8, eqbsa q-heads=32/kv-heads=32/head_dim=128/sparsity=0.8/fp8, gmm hidden_size=1536/moe_inter=3200/experts=128/top_k=16, mm K=5120/N=13824. For more variants, see `benchmarks/example/README.md`.

## Metrics

- **MFU** (compute utilization) = measured TFLOPS / `peak_flops`; **MBU** (bandwidth utilization) = measured bandwidth / `peak_bw`
- Displayed as a **percentage** (for example, 59.74%); FA/BSA/MM display only MFU, while GMM displays both MFU and MBU
- **No built-in peaks**: `peak_flops` / `peak_bw` must be entered by the user through `--config` (no peak values are hardcoded in the code). When `peak_bw` is missing, the MBU of GMM is displayed as n/a
- **Sparse accounting (EQBSA)**: FLOPs are converted based on the blocks **actually retained** in the mask, not on the requested `sparsity`. The mask is rounded at block granularity and retains at least 1 block (kv_len=4096 and sparsity=0.99 means only 1 of 32 KV blocks is retained = 3.125%, not 1%), and the tail block is counted at its real length only. The actual block sparsity (1 - retained blocks / total blocks) is recorded as `actual_sparsity` and saved together with the run's jsonl / baseline / `<op>.csv`

## Report (HTML)

- All outputs are in `reports/`: `benchmark-report_<*time*>.{json,html}` + one CSV per op (`reports/<op>.csv`)
- **The CSV is the data source**: each row contains `peak_flops` / `peak_bw` (BSA/EQBSA rows also contain `sparsity` / `actual_sparsity`). After you update the peaks in the CSV and rerun `report`, the MFU/MBU of each op is recalculated with the new peaks, and the "Peak config" section is updated accordingly (when the CSV is unchanged, the peaks from the run's `--config` prevail)
- One section per operator: an overview chart (all series) + a data table by series below the chart; BSA uses a sparsity pivot table (metric x sparsity, no latency column), while other ops use a seq len / latency / MFU... table
- The "Command" section: the exact command that generated the report (reproducible)
- The "Peak config (CUBE flops / bandwidth)" section: the `peak_flops` / `peak_bw` entered through `--config` for this run
- **Merging multiple runs**: place the results of multiple `run` invocations in the same report parent directory, and `report --report-dir <parent directory>` merges them into a single HTML

## Common Scenarios

```bash
# Single-operator parameter sweep (FA seqlen x dtype)
python benchmarks/scripts/mindie_bench.py run --op "{fa: {}}" \
    --config "{seqlen: [1024, 4096, 16384, 65536], dtype: [bf16, mxfp8], timeout: 300, peak_flops: 377.78}"

# sparse_block_estimate (Ascend 950, operator name sbe). Q is fixed at [1,32,2304,128], and seqlen sweeps K.
# Do not merge this into the four-operator command above. Replace peak_flops with the measured CUBE peak
# of the card before reading the MFU.
python benchmarks/scripts/mindie_bench.py run --op "{sbe: {}}" \
    --config "{seqlen: [30757, 65536, 425984], dtype: [bf16], timeout: 300, peak_flops: 377.78, peak_bw: 2000}" \
    --report-dir reports/sbe

python benchmarks/scripts/mindie_bench.py report --report-dir reports/sbe --baseline-dir baselines

# BSA sparsity sweep
python benchmarks/scripts/mindie_bench.py run --op "{bsa: {}}" \
    --config "{seqlen: [8192, 32768, 131072], dtype: [bf16], sparse: [0.6, 0.8, 0.95, 0.99], timeout: 300, peak_flops: 377.78}"

# EQBSA (Q/K INT8 + V FP8) sparsity sweep
python benchmarks/scripts/mindie_bench.py run --op "{eqbsa: {}}" \
    --config "{seqlen: [4096, 8192, 131072], sparse: [0.6, 0.8, 0.95, 0.99], timeout: 300, peak_flops: 804, peak_bw: 2000}"

# MM quantization levels
python benchmarks/scripts/mindie_bench.py run --op "{mm: {}}" \
    --config "{seqlen: [4096, 65536], quant: [NO_QUANT, W8A8, W8A8_MXFP8, W4A4_MXFP4], timeout: 300, peak_flops: 377.78}"

# Record the FA function label (func does not change the execution path)
python benchmarks/scripts/mindie_bench.py run --op "{fa: {func: torch_npu.npu_fusion_attention}}" \
    --config "{seqlen: [4096, 8192], dtype: [bf16], timeout: 300, peak_flops: 377.78}"
```

## Offline Unit Tests

```bash
python -m pytest tests/UT/benchmark -q
```

## Directory Structure

```text
benchmarks/
├── common/              # Shared accounting (MFU/MBU formulas / schema; peaks are not built in and are provided through --config)
├── scripts/             # mindie_bench.py (CLI) + benchmark_report.py (report)
├── xpu-perf-plugin/     # Runtime (legacy entry npu_launch.py / backend_npu.py / op_defs / vendor_ops)
├── example/             # Sample script run_benchmark.sh + usage guide (see example/README.md)
└── tests/UT/benchmark/  # Offline unit tests
```

Development and troubleshooting of the toolchain are carried by the **`benchmark-dev`** skill in the agent skill layer (for the index entry of in-repository skills, see the "AI Agent support" section of the repository root `README.md`; **this directory does not list cross-layer paths** — the dependency direction is skills -> benchmarks, and references from this directory to skills would break as the skill structure changes).

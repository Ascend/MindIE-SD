# MindIE SD Evals — Generation Quality Gate

This directory hosts end-to-end generation quality evaluation for lossy optimization (S4 quantization/sparse/cache/step reduction, and so on), complementing `benchmarks/` (operator-level speed benchmarking, mindie_bench):

| Directory | Target | What it judges |
|---|---|---|
| `benchmarks/` | Core operators FA/BSA/GMM/MM | Speed: MFU/MBU/latency, implementation-level selection |
| `evals/` | Diffusion model end-to-end outputs (images/video frames) | Quality: quantitative metrics + visual artifacts + attribution verification |

> Naming disambiguation: this directory is the quality gate of the product repository. The `evals.json` of the skill layer (the trigger tests in the skill-creator sense) is a separate thing and unrelated to this directory.
>
> **Dependency direction (mandatory)**: **skills reference evals** (skills read the contracts in this directory and call the scripts in this directory); this directory **does not reference skill-layer paths in the reverse direction** — reverse references would let the product-side assets rot as the skill tree is reorganized (historical case: this file once pointed to `quality-gate.md` after it was moved out of skills, which became a dead link immediately after the migration).

## Gate Contract (Lossy Optimization Acceptance = Performance Gate + Quality Gate)

| Gate | What it judges | Who provides it | Description |
|---|---|---|---|
| artifact | Run outputs are complete (frames/reports/technical counts) | The runner | No quality judgment starts if outputs are missing |
| official_config | Same settings as the comparable target baseline | The runner | Resolution/steps/seed/prompts aligned, see `profiles/` |
| performance | Faster than the selected baseline (threshold is user-defined) | `benchmarks/` + profiling loop | Speed side, not judged in this directory |
| off_identity | Disabling the technique should restore baseline behavior | Attribution in this directory | Artifact/gain attribution evidence |
| quantitative_quality | Simple visual metrics within tolerance | `scripts/quality_compare.py` | PSNR/SSIM built in; LPIPS enabled when available |
| visual_artifact | Visual grading finds no new material-level artifacts | `rubrics/visual-artifact-gate.md` | Use VLM if available; otherwise side-by-side manual review |

Minimal promotion rules (adapted from the cross-stack quality gate methodology, borrowing the discipline and structure only):

```text
artifact == pass
official_config == pass
performance == pass
off_identity == pass or not_applicable
quantitative_quality == pass or explicitly_deferred (reason + side-by-side outputs required)
visual_artifact == pass
```

> Calibration experience (first real case minimax-h3, 2026-09-05): frame-level similarity across different configurations of diffusion video with the same prompt is naturally low (chaotic trajectories). Quantitative metrics (psnr/ssim) serve only for **baseline registration and regression comparison, with no absolute threshold**; the primary evidence for lossy levels is visual_artifact + off_identity. First calibration profile: `profiles/minimax-h3.toml`.
>
> Profile evolution (2026-09 refactor): `profiles/{model}.toml` stores only **the contract + judgment outcomes ([domain]/[decisions]) + pointers ([baseline]/[last_verified])**. Quality values are **computed on the fly** from the frozen outputs in `runs/` by `scripts/quality_compare.py` and stored in `{run}/quality.json` (not committed to git), and **must be registered line by line with the report** (overview quality column + detail-report section E comparison against the benchmark of each run) — see the "no values in the repository" convention in `profiles/README.md`.

## Usage (S4 / Closed-Loop Re-verification)

This directory hosts **contracts, judgment criteria, baseline profile conventions, and tools**; "when to use / process / boundaries with neighbors" are carried by **the corresponding skills** (skills -> evals one-way reference; this directory does not list cross-layer paths).

```bash
# Frame-level quantitative comparison (baseline vs config, same frame index, runs on CPU; optional fail-closed threshold)
python evals/scripts/quality_compare.py --baseline {baseline_frames_dir} \
    --config {config_frames_dir} --metric ssim --output evals_out/quality.json

# Visual artifact grading: organize VLM or manual side-by-side comparison per rubrics/visual-artifact-gate.md
```

Outputs are recommended to land in the closed-loop output directory `runs/YYYYMMDD_{model}_optimization/` (the layout convention is carried by the orchestration-layer skill).

## Directory Structure

```text
evals/
├── README.md                        # This file: gate contract
├── rubrics/
│   └── visual-artifact-gate.md      # Visual artifact judgment criteria (categories/timing/pass rules)
├── profiles/
│   ├── README.md                    # Baseline comparison profile conventions (contract/decisions/pointers, no values in the repository)
│   └── _template.toml               # The only profile form in the repository (concrete model profiles are generated by the process and not committed)
└── scripts/
    ├── quality_compare.py           # Quantitative comparison (psnr/ssim built in, lpips optional) -> runs/{id}/quality.json
    ├── gen_profile.py               # Generates the concrete model profile after S0 freezes the baseline -> runs/{task}/profiles/
    └── check_profile.py             # Mandatory pre-close validation (profile completeness + consistency with evidence + no-repository constraint)
```

## Maintenance and Updates

- Concrete model profiles are always generated by the process: after S0 freezes the baseline, run `scripts/gen_profile.py` to generate `runs/{task_id}/profiles/{model}.toml` (**not committed to the repository**); before close, `scripts/check_profile.py` performs a mandatory validation (profile complete, frozen_hash non-empty, quality_json pointer, evidence consistent, no concrete profile in the repository).
- The repository maintains only `profiles/_template.toml` (the contract skeleton) and `profiles/README.md` (the conventions). When the first real NPU lossy case is backfilled and new fields are needed, update _template + gen_profile/check_profile first, then generate.
- Gate contract/structure changes -> **synchronized by the skills side** (skills reference this directory; this directory does not reference skills in reverse, so the synchronization obligation lies with the referencing party).

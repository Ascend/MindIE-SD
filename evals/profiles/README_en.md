# Baseline Comparison Profile (Contract + Decisions + Pointers)

Lossy quality comparison must use a "comparable target baseline": the same model, the same inference entry point, and the same prompt set/seed/resolution/frame count/step count, with only the optimization item allowed to differ. Concrete model profiles (`profiles/{model}.toml`) are **not committed to the repository**: the process generates them into `runs/{task_id}/profiles/{model}.toml` through `scripts/gen_profile.py` after S0 freezes the baseline, and `scripts/check_profile.py` performs a mandatory validation before close.

## A Profile Stores Only Three Types of Content (2026-09 Refactor)

| Content | Committed | Description |
|------|----------|------|
| **Contract**: model/geometry/steps/seed/prompts/entry placeholders | ✅ | Required for reproduction, invariant across runs |
| **Judgment outcomes** (one-time semantic judgments that cannot be derived) | ✅ | `[domain]` classification basis, visual pass/fail/inconclusive, off-identity conclusion, semantics such as "no absolute threshold in weak visual domains" |
| **Pointers**: frozen baseline reference + `last_verified` | ✅ | runs directory + md5/hash + date |
| **Derivable values** (psnr/ssim/delta/md5, and so on) | ❌ **not committed** | **Computed on the fly** by `scripts/quality_compare.py` from the frozen outputs in `runs/` and stored in `{run}/quality.json`; the benchmark quality information of each run **must be registered with the report** (detail-report section E, carried by the skill side) |

> Principle: a profile in the repository is a "contract + judgment record + pointers"; values are always reproducible and do not drift. This is consistent with the "zero data in the repository" rule of `artifact-layout.md` (frames/media/raw outputs stay in runs/ only, and evidence.json stores pointers only).

## Template

The only profile form in the repository is `profiles/_template.toml` (the contract skeleton). To generate a concrete model profile:

```bash
python evals/scripts/gen_profile.py --model {model} \
    --task-dir runs/{task_id}_{model}_optimization \
    --domain video_chaos|image_seed_deterministic \
    --resolution {WxH} --frames {N} --steps {N} \
    --topology <*same topology, same card group*> --frozen-hash <*md5 of the baseline frame set*> \
    --seed {N} --off-identity <*pass/notes*> --prompts {*prompt set file*}
```

For field semantics and the skeleton, see the comments in `_template.toml` (required sections/fields, the domain protocol, and the no-prefilled-values principle). The field mapping from the template to the generated artifact is implemented by gen_profile.py; changing the template requires synchronously updating the REQUIRED_* validations in gen_profile.py and check_profile.py.

- **The domain and the threshold semantics of that domain are hard-required and have no defaults**: `[profile] domain` has no default value (a missing or invalid value in gen_profile.py fails closed with a non-zero exit and nothing written to disk); `[decisions] threshold_policy` is uniquely determined by the domain (video_chaos -> `baseline_regression_only`, image_seed_deterministic -> `absolute_threshold_allowed`), and `[decisions] threshold_source` always points to the true source of the thresholds: the domain threshold contract of this directory (`evals/README.md` + this file; threshold numbers are not committed, only fields and pointers are stored). check_profile.py strictly validates that all three exist, have valid values, and are self-consistent with the domain and the expected domain. **A legacy profile (without domain fields) raises an error requiring regeneration with gen_profile.py** (no crash, no silent pass).
- **`--prompts` must point to a real prompt set file**: the default placeholder value is rejected by check_profile as "missing or placeholder" (gen_profile prints a warning and no longer silently generates a profile that cannot pass the gate).

## Conventions

- A failed quantitative metric may be `explicitly_deferred`, but the report must state the reason and attach side-by-side comparison outputs. Silent skipping is not allowed.
- Changing the resolution/step count/seed means a new comparison; cross-profile mixing is prohibited.
- Baseline frames are not modified after freezing; config frames correspond to baseline frames one to one by index (`evals/scripts/quality_compare.py` aligns by file name or sorted index).
- Quality pass must not be claimed before thresholds are calibrated; the weak visual domain (video_chaos) does only baseline registration and regression comparison, with no absolute threshold (calibration experience of the first case minimax-h3, 2026-09-05).
- **Image model sampling convention (second case calibration on 2026-09-05/06, Qwen-Image-2512 x vllm-omni, V3)**: images have no frame axis, so quality comparison uses a **fixed 21-seed same-seed pixel pair** (same-seed generation is deterministic, so 1 image per seed; 21 seeds for averaged statistics, file names within the directory aligned as sNNNN.png, and quality_compare.py pairs by name), which is equivalent to 21 sampled frames of video. **The same-seed pixel quality domain of images (for example, w8a8 PSNR 37.5/SSIM 0.986) is far higher than the video level (H3 19.6/0.679, no trajectory chaos), so threshold/value domains must not be transferred across task types**; the `domain` field exists for exactly this classification and drives the automatic selection of the protocol.
- **The benchmark quality information of each run is a mandatory report item**: the quality values and judgment outcomes of each lossy/combined level are registered line by line with the `overview_report.md` quality column + `detail_report.md` section E (values computed on the fly and referencing runs/{id}/quality.json; judgment outcomes referencing the [decisions] of this profile) — a run without quality evidence must not claim quality pass, and missing quality evidence is treated as a delivery gap.
- First calibration cases: the **calibration conclusions** of MiniMax-H3 x vllm-omni (2026-09-05, 950PR, video_chaos domain) and Qwen-Image-2512 (2026-09-06, image_seed_deterministic domain) have been consolidated into the conventions of this section and the case files. Their runtime profiles are generated by the process from `_template.toml` (not committed); the committed historical versions `profiles/minimax-h3.toml` / `profiles/qwen-image-2512.toml` have been deprecated and deleted. Build new model profiles after them (contract + domain + decisions + last_verified; values not prefilled).

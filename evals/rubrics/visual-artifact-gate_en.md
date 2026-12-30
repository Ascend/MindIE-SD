# Visual Artifact Gate Judgment Criteria (Visual Artifact Gate)

> Source adaptation: cross-stack visual artifact grading methodology template
> (the grading method and timing rules are hardware-independent; only the structure is borrowed). This file is the version adapted for MindIE SD
> (Ascend NPU / multimodal diffusion, image and video models).

## Purpose and Inputs

Compare the end-to-end outputs of the config (after optimization) against the official/frozen baseline, and judge whether **new, perceivable** visual artifacts are introduced. Inputs:

- baseline sampled frames + config sampled frames (**frame indices must be aligned**; same seed/prompt/resolution/step count, see `evals/profiles/README.md`)
- optional side-by-side video or side-by-side sampled frames
- config manifest and performance summary

> Observe by frame sequence (temporal input); do not treat independent screenshots as conclusions: flicker/jumps/block-boundary popping between adjacent frames counts as a temporal artifact even if a single frame looks normal. Block boundaries are visible only during motion but must still be reported as
> `patch_boundary_discontinuity` and `temporal_flicker_popping`.

## Artifact Categories

**Video models are judged against all 12 categories; image models are judged against the 10 non-temporal categories only (excluding the temporal categories marked with *).**

| key | Category | Applicable |
|---|---|---|
| snow_static_speckle | Snow/static noise | Image + video |
| blur_detail_loss | Blur/detail loss | Image + video |
| mosaic_blocking_patch_artifacts | Mosaic/blocking artifacts | Image + video |
| patch_boundary_discontinuity | Patch boundary discontinuity/collage texture misalignment | Image + video |
| banding_posterization | Banding/posterization | Image + video |
| oversaturation_color_shift | Oversaturation/color shift | Image + video |
| ghosting_smearing | Ghosting/smearing | Image + video |
| melting_morphing_structure | Structure melting/morphing | Image + video |
| degraded_text_faces_hands | Text/face/hand degradation | Image + video |
| composition_or_motion_regression | Composition regression (video also includes motion regression) | Image + video |
| temporal_flicker_popping * | Inter-frame flicker/jumping/unstable brightness-detail | Video only |
| loss_of_temporal_coherence * | Loss of temporal coherence (motion stutter/fragmentation/ghosting) | Video only |

## Judgment Output (JSON)

```json
{
  "overall": "pass | fail | inconclusive",
  "new_artifacts": [
    {
      "category": "blur_detail_loss",
      "severity": "low | medium | high",
      "frame_indices": [12, 24],
      "evidence": "*short evidence sentence (location/phenomenon)*"
    }
  ],
  "temporal_checks": {
    "flicker_or_popping": "pass | fail | uncertain",
    "patch_boundary_stability": "pass | fail | uncertain",
    "motion_coherence": "pass | fail | uncertain",
    "detail_degradation": "pass | fail | uncertain"
  },
  "baseline_notes": "*brief description of baseline phenomena*",
  "config_notes": "*brief description of config phenomena*",
  "recommendation": "promote | tune | reject | rerun"
}
```

## Pass Rules

- `overall=pass` only when there are **no new medium/high-level artifacts**.
- Low-level differences may pass, but only if the config has clear gains and the artifact does **not** fall into any of the following never-release categories: temporal flicker/popping, loss of temporal coherence, patch boundary discontinuity, mosaic/blocking, snow/static noise, ghosting/smearing, motion break, or major blur.
- A normal single frame with cross-frame inconsistency in the same region is judged as a temporal artifact; block boundaries visible only during motion are judged as `patch_boundary_discontinuity` + `temporal_flicker_popping`.

## Grading Method

- **VLM/multimodal grading (use when available)**: provide the "Artifact Categories" and "Pass Rules" sections as the judge prompt, feed in the aligned frames/side-by-side video, and require the JSON output above.
- **No VLM**: manual side-by-side comparison + quantitative results from `evals/scripts/quality_compare.py`, output `inconclusive` or a manual conclusion with the basis recorded; "no VLM" must not be treated as an equivalent of a quality pass.

---
id: T-035
title: Extend the H3 baseline with neutral geometry, word frequency and layer-0 geometry
status: done
phase: 3
priority: P1
depends_on: [T-022]
owner: claude
estimate: S
tags: [analysis, exp2]
updated: 2026-11-09
---

# T-035 — Extend the H3 baseline with neutral geometry, word frequency and layer-0 geometry

## Context
H3 says the in-context shift predicts held-out accuracy *beyond neutral geometry* (PLAN §2, §6.6). `scripts/run_exp2_h3.py` compared the shift score only with label bias + m, so the claim as phrased was untestable: a shift score could win simply because it carries the neutral separability of the items or their word frequency. Found in the 2026-10-27 report review; the student chose to extend the baseline (2026-11-09), before any Exp 2 test data exists.

## Tasks
- [x] Per-prompt baseline features that use no in-context activations: the query item's neutral projection on a neutral cued axis at the selected layer (axis fit on val items only), the same at layer 0 (embedding geometry), the Zipf frequency of the query item, and its token count.
- [x] `run_exp2_h3.py`: report the old baseline (label bias + m), the full baseline, and the incremental AUROC of the shift score over **each**. The headline H3 number is the gain over the full baseline.
- [x] Tests on synthetic data with a known answer.
- [x] Update the H3 wording in the report skeleton and the robustness script if they name the baseline.

## Acceptance criteria
- [x] The H3 report shows the shift score's incremental AUROC over the full baseline, with a CI, on test.
- [x] No baseline feature uses test items when fitting axes.
- [x] Fast tests and lint pass; the script runs end to end on the 0.8B smoke runs.

## Outputs
- `scripts/run_exp2_h3.py`, `src/icl_geometry/analysis/exp2.py`, tests.

## Notes & pitfalls
- The neutral projection must use the *neutral* axis, not the in-context axis; otherwise it leaks the thing being tested.
- Task-level neutral SNR is constant within (domain, cued attribute), so at the prompt level it only helps as a between-task predictor; the per-item neutral projection is the prompt-level counterpart.

## References
- PLAN §6.6, §6.9 item 2; T-033; PROGRESS.md (PLAN vs code, item 5)

## Work log
<!-- Append dated entries: YYYY-MM-DD (who): what was done, decisions made (link docs/DECISIONS.md), where results live. -->
- 2026-11-09 (claude): Implemented. `analysis/exp2.py`: `neutral_feature_from` (signed distance of the query's neutral rep from the midpoint of the neutral cued axis; axis from fit-split items, each counted once) and `item_baselines` (Zipf frequency, token count). `scripts/run_exp2_h3.py` now reports label bias + m, neutral geometry alone, the full baseline, the shift score, full baseline + shift and the circular reference, plus the shift's incremental AUROC over the full baseline (headline) and over label bias + m. `summary.json` keeps `incremental_shift` (now over the full baseline) and adds `incremental_shift_over_bias_m`. Decision logged as D-018; report skeleton and the H3 figure title updated.
  - Test: `tests/test_shift.py::test_neutral_feature_uses_only_fit_items_and_neutral_reps` (score depends on the item only; held-out items don't affect the axis; undefined when the fit items have one class).
  - Plumbing run on the 0.8B smoke runs (64 test prompts, **not a result**): `results/20261109-2335_exp2h3_qwen3.5-0.8b_h3/`. Lint clean, fast tests pass.
  - The robustness script's H3 claim is the raw shift-score AUROC, so it needed no change.

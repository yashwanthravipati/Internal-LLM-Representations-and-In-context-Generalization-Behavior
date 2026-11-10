---
id: T-025
title: Prompt-level test of H1: prototype learner on each prompt's own demos
status: done
phase: 2
priority: P1
depends_on: [T-021]
owner: claude
estimate: M
tags: [analysis, exp1]
updated: 2026-11-10
---

# T-025 — Prompt-level test of H1: prototype learner on each prompt's own demos

## Context
The preliminary Exp 1 (T-024 Work log, 2026-11-10) found that the task-level theory predicts LLM error only weakly (ρ ≈ 0.25, ceiling 0.67), that centroid distance alone does as well, and that the LLM makes far more errors than a prototype learner on its own representations. A task-level test averages over which demos and which query a prompt happened to get, and that sampling is most of the variance. Sorscher's theory is the *average-case* analysis of a specific learner: the nearest-prototype rule applied to the m demos actually shown. That learner can be run on each prompt directly, which tests the mechanism at the level where the behavior is measured. Exploratory extension of H1 (PLAN §6.9 item 1 is unchanged).

## Tasks
- [x] For each Exp 1 prompt, take the neutral reps (per layer) of its demo items and its query: prototype margin = distance to the wrong-class prototype minus distance to the right-class prototype (the quantity whose sign is the prototype learner's answer).
- [ ] Predict the LLM's per-prompt margin and correctness from the prototype margin: Spearman / AUROC by layer, with a bootstrap over query items; baselines m, relatedness, word frequency, token count; fit on val, report on test once the test run exists.
- [ ] Compare learning rules on the same prompts: nearest prototype, nearest exemplar, and (optional) a max-margin classifier. Which one does ICL resemble?
- [ ] The same with in-context reps of the demo items (needs demo-position activations; only if the neutral version shows signal).
- [x] Tests on synthetic data with a planted prototype learner.

## Acceptance criteria
- [x] A report with the per-prompt predictive value of the prototype margin by layer, against the baselines, labelled exploratory.
- [x] Unit tests pass; the script runs on the existing `exp1_prelim_val` behavior run without new model runs.

## Outputs
- `src/icl_geometry/analysis/exp1.py` (or a new module), `scripts/run_exp1_prompt_level.py`, tests, `results/<run>/REPORT.md`.

## Notes & pitfalls
- Neutral reps involve no behavior, so using all items for prototypes does not leak; any fitted mapping (e.g. a gain) is fit on val only.
- This is not the pre-specified primary statistic. Report it next to the task-level number, not instead of it.

## References
- PLAN §6.2, §6.6; `docs/background/sorscher_theory.md`; T-024 Work log (2026-11-10)

## Work log
<!-- Append dated entries: YYYY-MM-DD (who): what was done, decisions made (link docs/DECISIONS.md), where results live. -->
- 2026-11-10 (claude): Built `src/icl_geometry/analysis/prompt_level.py` (margins of three learners on neutral reps: prototype of the shown demos, nearest shown exemplar, whole-category centroid with the query left out; within-m and within-task Spearman; partial correlations), `scripts/run_exp1_prompt_level.py` (category bootstrap, permutation nulls, figure `exp1_prompt_level`), `tests/test_prompt_level.py` (direct computation, planted prototype vs centroid learners, undefined groups). Plumbing run on the 0.8B pilot: `results/20261110-1501_exp1prompt_qwen3.5-0.8b_smoke`.
  - **2B-Base, val, EXPLORATORY** (27,872 prompts, 1,742 tasks, knowledge-filtered centroids): `results/20261110-2003_exp1prompt_qwen3.5-2b-base_prompt-level`. At layer 7 (highest on the same data; the profile is flat at 0.10–0.13 from layer 4 to 24): demo prototype ρ = 0.130 [0.099, 0.161] within m and 0.094 [0.071, 0.118] within task; nearest exemplar 0.122 / 0.077; whole-category centroid 0.065 / 0.038. Permutation null 95th percentile 0.011 / 0.010. Partial ρ: prototype given centroid 0.117, centroid given prototype −0.030. Relatedness −0.059, frequency −0.036, token count 0.030.
  - The prototype learner itself is 0.96 (m = 2) and 0.98 (m = 4) correct on these prompts, against the LLM's 0.61 and 0.86; their answers agree 0.61 / 0.86 of the time, barely above the 0.60 / 0.85 expected if independent. So the LLM's margin carries some of the learner's demo-by-demo sensitivity, but its errors are mostly not the learner's errors.
  - Calibrated margins (`…_prompt-level-cal`): prototype 0.147 / 0.103, exemplar 0.148 / 0.094, centroid 0.081 / 0.052.
  - Not done: the max-margin learner, the in-context version (needs demo-position activations), and the test split. Acceptance criteria met; status → `done`. The open parts become follow-ups when the test runs exist.

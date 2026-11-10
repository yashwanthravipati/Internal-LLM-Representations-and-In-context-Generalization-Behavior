---
id: T-025
title: Prompt-level test of H1: prototype learner on each prompt's own demos
status: in-progress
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
- [ ] For each Exp 1 prompt, take the neutral reps (per layer) of its demo items and its query: prototype margin = distance to the wrong-class prototype minus distance to the right-class prototype (the quantity whose sign is the prototype learner's answer).
- [ ] Predict the LLM's per-prompt margin and correctness from the prototype margin: Spearman / AUROC by layer, with a bootstrap over query items; baselines m, relatedness, word frequency, token count; fit on val, report on test once the test run exists.
- [ ] Compare learning rules on the same prompts: nearest prototype, nearest exemplar, and (optional) a max-margin classifier. Which one does ICL resemble?
- [ ] The same with in-context reps of the demo items (needs demo-position activations; only if the neutral version shows signal).
- [ ] Tests on synthetic data with a planted prototype learner.

## Acceptance criteria
- [ ] A report with the per-prompt predictive value of the prototype margin by layer, against the baselines, labelled exploratory.
- [ ] Unit tests pass; the script runs on the existing `exp1_prelim_val` behavior run without new model runs.

## Outputs
- `src/icl_geometry/analysis/exp1.py` (or a new module), `scripts/run_exp1_prompt_level.py`, tests, `results/<run>/REPORT.md`.

## Notes & pitfalls
- Neutral reps involve no behavior, so using all items for prototypes does not leak; any fitted mapping (e.g. a gain) is fit on val only.
- This is not the pre-specified primary statistic. Report it next to the task-level number, not instead of it.

## References
- PLAN §6.2, §6.6; `docs/background/sorscher_theory.md`; T-024 Work log (2026-11-10)

## Work log
<!-- Append dated entries: YYYY-MM-DD (who): what was done, decisions made (link docs/DECISIONS.md), where results live. -->

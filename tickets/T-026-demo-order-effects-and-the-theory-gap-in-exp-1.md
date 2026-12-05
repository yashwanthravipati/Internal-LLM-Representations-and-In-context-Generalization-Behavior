---
id: T-026
title: Demo-order effects and the theory gap in Exp 1
status: review
phase: 2
priority: P1
depends_on: [T-025]
owner: claude
estimate: M
tags: [analysis, exp1, feedback]
updated: 2026-11-29
---

# T-026 — Demo-order effects and the theory gap in Exp 1

## Context
Midterm feedback (D-022): explain the gap between predicted and actual error (LLM 0.39 vs theory 0.10 at m = 2), and check whether easy contrasts (animate vs inanimate) fail too. A check of the val run on 2026-11-28 found that at m = 2 the model largely continues the pattern of the demo labels: with alternating labels it is right 99% of the time when the answer continues the alternation and 5% when it breaks it, for easy pairs as much as for hard ones. The prototype learner of Sorscher's theory ignores order. Prompt orders are drawn at random per prompt, so the pattern mix also differs between tasks (1 to 12 alternating prompts of 16 at m = 2) and shifts task-level error.

## Tasks
- [x] `src/icl_geometry/analysis/order.py` (label sequence, pattern, pattern answer, leave-pair-out order adjustment, cross-validated prediction of the LLM margin) with `tests/test_order.py`; `split_half_frame` split out of `analysis/exp1.py` (same results).
- [x] `scripts/run_exp1_order.py` and the figure `make_figures.py::exp1_order` (covered by `tests/test_figures.py`).
- [x] Exploratory run on the 2B val data (no model run).
- [ ] The same check on Exp 2: do demo orders drive incongruent-query errors there too (m = 2, 4, 8)?
- [ ] Freeze, in a DECISIONS entry before any test-split run, the order-aware statistics to confirm on test: (a) accuracy when the answer breaks vs continues the pattern at m = 2; (b) the out-of-fold R² gain of order over geometry for the LLM margin; (c) the D-016 statistic on order-adjusted error, with its noise ceiling.
- [ ] Run on the test split (after the T-024 test behavior run) and on 9B-Base (T-051).

## Acceptance criteria
- [ ] The frozen statistics are reported on the test split with CIs, and on 9B-Base on val.
- [ ] `results/INDEX.md` lists the canonical runs.

## Outputs
- `results/<id>_exp1order_<model>_order/` (REPORT.md, order_effects.csv, easy_pairs.csv, gap.csv, predictors_cv.csv, sensitivity.csv, theory_link.csv, prompts.parquet, figure).

## Notes & pitfalls
- Everything on val is exploratory: the analysis was designed after seeing the val behavior, and the learner (7) and theory (16) layers were selected on the same data.
- "Other" sequences are not order-neutral: at m = 2 they still show recency (the model favors the last demo's label).
- The order adjustment subtracts cell means estimated from *other* category pairs, so a task's own prompts never define its correction.

## References
- D-016, D-022; Lu et al. 2022 (order sensitivity); Zhao et al. 2021 (recency and majority-label bias); sequential effects in two-choice tasks (e.g. Yu & Cohen 2009).

## Work log
- 2026-11-28 (claude): Exploratory val run `results/20261128-1605_exp1order_qwen3.5-2b-base_order` (inputs: behavior `20261110-1811_..._prelim-val`, learner margins `20261110-2003_..._prompt-level` at layer 7, theory `20261110-1836_..._prelim-soft` at layer 16; the raw statistic reproduces D-016's ρ = 0.247 exactly). Results:
  - **Order effects, m = 2:** alternating, answer continues the pattern 0.993 [0.986, 0.998], breaks it 0.047 [0.026, 0.072]; blocked 0.784 vs 0.621; other 0.616. At m = 4 almost all prompts are "other" (94%): 0.878. The rare alternating/blocked prompts at m = 4 show the same effect (breaks 0.22 / 0.38, continues 1.00 / 0.995).
  - **Easy contrasts (feedback):** animate vs inanimate pairs are not easier: 0.628 at m = 2 (0.341 when the answer breaks the pattern, 0.905 when it continues it), 0.881 at m = 4; other unrelated pairs 0.613 / 0.873; related pairs 0.586 / 0.816.
  - **Gap:** the prototype learner on each prompt's own demos (neutral reps) is right on 95–96% of m = 2 prompts whatever the order, and theory accuracy is 0.90. The LLM: 0.33 (breaks), 0.89 (continues), 0.62 (no simple pattern). At m = 4 without a simple pattern: LLM 0.88, prototype 0.98, theory 0.96. So order explains much of the m = 2 gap, but a gap remains where order gives no simple cue.
  - **Predicting the LLM's margin per prompt** (out-of-fold, folds = category pairs): base (m, label) R² 0.230; + order 0.581; + learner margins 0.248; order + margins 0.599. Order adds +0.352 [0.316, 0.396] over the margins; the margins add +0.019 [0.012, 0.026] over order. The sign of the order + geometry prediction matches whether the LLM is right on 82.7% of prompts (m = 2: 77.6% vs 61.3% majority).
  - **Semantic sensitivity:** ρ(LLM margin, prototype margin) is 0.05 in alternating m = 2 prompts, 0.09–0.11 in the other m = 2 patterns and 0.22 in m = 4 "other" prompts: the evidence counts least when the pattern suggests an answer.
  - **Theory link:** raw ρ = 0.247 [0.127, 0.361], ceiling 0.669; order-adjusted ρ = 0.272 [0.134, 0.408], ceiling 0.778 (reliability 0.447 → 0.606). Removing order makes task difficulty more reliable but barely improves the theory's fit: there is reliable task-level structure the theory does not capture.
- 2026-11-28 (claude): `analysis.order.pattern_effect` (continues − breaks accuracy at a given m, one-sided within-task permutation p; tested on planted and null data) is now reported by `run_exp1_order.py`; it is P2 of the draft confirmatory plan (D-023). On the prelim val run: +0.556 at m = 2 (9,932 patterned prompts), p at the floor (null 95th percentile 0.065). The main Exp 1 sets now balance demo orders by design (D-010 update), so order no longer differs between tasks; the order-adjusted statistic becomes a secondary check.
- 2026-11-29 (claude): Pre-run review fixes (D-028): the balanced design now crosses the label sequence with the label word (12 demo sets, 48 prompts per task direction; A1); P2 has a category-bootstrap CI and its own script `run_exp1_p2.py` that needs only behavior (B3, B7); the order run's theory link uses the category-relabelling null (B2). Prompt sets regenerated; no runs.
- 2026-11-29 (claude): For the write-up (second review): every m = 4 task, in val and test, uses the same three complement pairs of demo-label sequences (12 demo sets leave 6 pattern slots per label combination).
- 2026-12-02 (claude): Gap split, exploratory (D-032): `scripts/run_exp1_gap.py` on test (`results/20261205-1654_exp1gap_qwen3.5-2b-base_gap-test (regenerated 2026-12-05 from a clean commit)`) and val (`results/20261205-1655_exp1gap_qwen3.5-2b-base_gap-val (regenerated 2026-12-05 from a clean commit)`). At m = 2 the theory gap (LLM error 0.392 vs Eq. 1 0.077) comes 5% [4, 7] from prompts whose answer continues the label pattern, 63% [61, 65] from those where it breaks it and 32% [31, 33] from those with no simple pattern (val: 6%, 62%, 32%); a linear decoder of the LLM's answer-position state errs 9-13% in every cell; easy (animate vs inanimate) pairs show the same split. By sequence: 0101 0.765 error, 1100 0.578, 0110/1001 0.386/0.369, 0011/1010 0.135/0.118. Figure `exp1_gap`.
- 2026-12-02 (claude): Correction to the gap-split reading (review): the 5/63/32% shares are an accounting split, not causal. Prompts with no simple label pattern already carry a gap of 0.301 (m-level 0.315); the order effect mostly moves errors between continues (0.049) and breaks (0.595) prompts, about +0.02 net. So most of the gap exists without any pattern. With the soft error the split is 18/48/34%. The decoder errs 9-13% in the m = 2 cells and 3% at m = 4 (decision state 20). D-032 updated; the report and figure now say so and name each learner's state.
- 2026-12-02 (claude): D-035 (student's go): the readout bottleneck. On m = 2 no-pattern prompts the prototype learner on own demos is right on 96%, the theory 92%, a decoder of the model's own states 87-88%, the model 62% (decoder right, model wrong on 31%); calibration does not explain it. Figure `readout_bottleneck` (2B: `readout_bottleneck_2b`; 9B pending).
- 2026-12-05 (claude): D-036 prior checks (`results/20261205-1657_exp1priorchecks_qwen3.5-2b-base_prior-checks`): a batch estimate of each context's bias lifts val fixed-context accuracy from 0.716 to 0.812-0.835 ("N/A" calibration: 0.715); the label sequence explains 68% of the prior (alternation, else recency); the theory's rho rises from 0.398 to 0.449 once the prior is removed; m-shot prototype on the model's own states 87% vs model 62% on no-pattern prompts. Gap split regenerated with the corrected Eq. 1 (4/64/32%).

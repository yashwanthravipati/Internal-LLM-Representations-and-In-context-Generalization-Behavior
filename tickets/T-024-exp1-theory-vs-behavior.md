---
id: T-024
title: "Experiment 1 analysis: theory vs LLM few-shot behavior (MVP)"
status: review
phase: 2
priority: P0
depends_on: [T-016, T-021, T-023]
owner: unassigned
estimate: L
tags: [analysis, exp1, milestone, core]
updated: 2026-12-07
---

# T-024 — Experiment 1 analysis: theory vs LLM few-shot behavior (MVP)

## Context
This is **the core Project 5 deliverable and milestone M2.** Does Sorscher-theory error computed from neutral item representations predict LLM in-context error across category pairs and shot counts (H1)? Lock the primary metrics (PLAN §6.9, D-005) **before** running the final analysis.

## Tasks
- [x] Set D-005 to accepted (lock the primary metrics) before looking at test-split results. Locked 2026-11-09, with the Exp 1 statistic as amended by D-016.
- [ ] Final Exp 1 behavioral sweep: all category pairs × m ∈ {1, 2, 4, 8} × counterbalancing, on the main model(s) (T-015 harness).
- [ ] For each task (pair, direction a→b, m) and each layer, compute: theory error (Eq. 1), prototype-simulation error (T-023), and LLM error (raw and calibrated).
- [ ] **Layer selection on validation** (held-out categories/items); headline numbers on **test**.
- [ ] Figures:
  1. predicted vs LLM error scatter at the selected layer;
  2. Spearman ρ by layer (full profile, normalized depth);
  3. learning curves vs m, theory vs LLM;
  4. term decomposition: how much each geometric term (signal, bias, D, overlaps) explains;
  5. **asymmetry test:** theory-predicted ε_a − ε_b vs LLM asymmetry, controlling for label bias.
- [ ] Baselines: word frequency; category size; signal-only (centroid distance) predictor; layer-0 (embedding) geometry. Does the full Eq. 1 beat the signal-only predictor?
- [ ] Optional: compare LLM error with exemplar/SVM learners (T-023 note) to ask which learning rule ICL resembles.
- [ ] Write `results/exp1/REPORT.md`: Spearman ρ with bootstrap CIs over categories, the shuffled baseline, and an interpretation in plain language (including if H1 fails).

## Acceptance criteria
- [ ] The primary metric (PLAN §6.9 item 1, as amended by D-016) is computed on the held-out split and reported with a CI and the shuffled baseline.
- [ ] All five figures produced by a script (not just a notebook).
- [ ] Report written; status → `review` for the student to read the interpretation.

## Outputs
- `src/icl_geometry/analysis/exp1.py`, `scripts/run_exp1_analysis.py`, `results/exp1/REPORT.md`, `figures/exp1_*`.

## Notes & pitfalls
- Tasks share categories, so they aren't independent. Bootstrap over **categories**, not tasks.
- If the theory predicts the prototype learner well but the LLM poorly, that's a real result: ICL isn't prototype-like at these layers. Discuss why.

## References
- PLAN §2 (H1), §4.2, §6.2–6.3, §6.8–6.9

## Work log
- 2026-11-09 (claude): Logged work that had been done without a ticket entry. On 2026-10-28 the analysis was rewritten (`src/icl_geometry/analysis/exp1.py`, `scripts/run_exp1_analysis.py`, `tests/test_exp1.py`): primary statistic = Spearman ρ within m on soft error, category bootstrap, within-m permutation null, split-half noise ceiling, SNR gain α, learning-curve slopes, and held-out R² gain over m + relatedness + word frequency + token count. Plumbing check on the 0.8B pilot (val only, EXPLORATORY, not a result): `results/20261028-1528_exp1_qwen3.5-0.8b_smoke/`. The decision is now recorded as **D-016** and accepted, and D-005 is locked. Not started: any 2B-Base run. Status stays `todo` until T-016 and T-021 land.
- 2026-11-10 (claude): **Preliminary Exp 1 on the val split (EXPLORATORY: layer selected and evaluated on the same split; test untouched).** Prompt set `exp1_prelim_val` (27,872 prompts; 31 categories, 465 pairs, 1,742 tasks; m ∈ {2, 4}; 16 prompts per task direction; knowledge-filtered). Behavior: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val` (accuracy 0.61 at m = 2, 0.86 at m = 4). Analyses: `results/20261110-1836_exp1_qwen3.5-2b-base_prelim-soft` (pre-specified soft error) and `…-1841_…_prelim-cal` (calibrated soft error).
  - **Primary statistic (soft error):** ρ within m = 0.247 [0.127, 0.361] at layer 16, permutation p = 0.001 (null 95th percentile 0.039). Noise ceiling ρ ≈ 0.67 (reliability 0.45 at 16 prompts per task, up from 0.06 at 4). The layer choice barely matters: ρ is 0.20–0.25 from layer 5 to 24 and ≈ 0 at layers 0–2.
  - **The full theory does not beat centroid distance alone:** −signal gives ρ = 0.275 [0.172, 0.379]. Relatedness alone gives 0.169; word frequency and token count are near 0. Held-out R² gain of theory error over m + relatedness + frequency + tokens: 0.009 [−0.003, 0.023].
  - **Absolute level is off:** mean LLM 0/1 error 0.39 (m = 2) and 0.14 (m = 4) against theory 0.10 and 0.04; fitted SNR gain α = 0.39 (1 = prototype learner). Per-direction learning-curve slopes of theory and LLM are negatively correlated (−0.26).
  - Calibrated soft error: ρ = 0.301 [0.151, 0.444] at layer 10, ceiling 0.76, R² gain 0.019 [0.001, 0.042].
  - Follow-up: T-025 (prompt-level test).
- 2026-11-28 (claude): Test-split design updated at the student's request (D-010 update; no runs): balanced demo orders (`order_design: balanced`, every task and both split halves see the same label sequences), 32 prompts per task direction, two label pairs (foo/bar, zip/zap). `configs/prompts/exp1_main_{val,test}.yaml` regenerated locally (val 55,744 prompts, test 59,520; checked: identical label-sequence mix for all 930 m = 2 tasks and all m = 4 tasks), run configs save query, decision and demo-item states (demo states every 2nd layer). The val split is rerun with this design and selects the layer for the test (D-023 P1). Draft confirmatory plan: D-023 (proposed).
- 2026-12-02 (claude): D-033: Eq. 1 corrected for unequal category sizes. P1 as pre-registered stays 0.384 (confirmed); corrected at the frozen state 9 it is 0.419 (scratch recomputation; val would now pick state 13, tied with 9, test 0.398). Corrected reruns of the affected analyses are pending a clean commit (docs/RUNLOG.md, D-033 reruns). The confirmatory runner gained cross-checks (P2/P6 read P1's test behavior, P6's fit theory run is P1's, P5 reads the H2 source and has no --layer override); the real D-023 inputs pass them.
- 2026-12-05 (claude): D-033 reruns from clean commits: corrected Exp 1 analysis `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (val selects state 13; test rho 0.398 [0.236, 0.522]; 0.419 at the frozen state 9); corrected P6 0.0129 [0.0093, 0.0163]. Figures `*_eq1fix` added; the pre-registered figures keep the frozen runs.
- 2026-12-07 (claude): Status to review.
  - **Done:** the primary metric is on the held-out split with CI and permutation null (P1, D-023: 0.384 [0.221, 0.508]; corrected D-033: 0.398 at state 13). Figures by script: `exp1_scatter`, `exp1_rho_by_layer`, `exp1_learning_curves` (+ `_eq1fix`). Report: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix/REPORT.md`.
  - **Not produced:** the term-decomposition and asymmetry figures (tasks 4-5).
  - **Superseded by D-010:** the m grid, now m = 2, 4.
  - Summary in `docs/RESULTS_SUMMARY.md`.

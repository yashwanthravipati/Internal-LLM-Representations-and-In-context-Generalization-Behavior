---
id: T-103
title: Knock out the components carrying the label-order habit (D-040)
status: review
phase: 4
priority: P2
depends_on: [T-049]
owner: claude
estimate: M
tags: [exploratory, causal, observer]
updated: 2026-12-09
---

# T-103 — Knock out the components carrying the label-order habit (D-040)

## Context
This is an LLM analogue of Akrami et al. (2018), where silencing rat PPC removed the bias from past stimuli and improved performance. We find the heads and MLPs that write the label-order habit into the answer position, knock them out, and test two things:
- whether the habit drops and accuracy rises;
- whether the observer (D-037) predicts the effect, with its prior weight falling and its evidence weight unchanged.

The student gave the go on 2026-12-09, including the GPU runs. The design and criteria are in DECISIONS D-040.

## Tasks
- [x] Feasibility check from existing val results (D-040, "Why it makes sense")
- [x] `models/ablation.py` (per-head and MLP mean ablation at the answer token), `analysis/ablation.py`, `scripts/run_ablation.py` (select / test), tests
- [x] Smoke run on Modal (a few components), then the val select run
- [x] Local val analysis, observer prediction, freeze (`configs/ablation_frozen.yaml`); commit
- [x] Exploratory pure ranking on val (job 18), frozen as a second test
- [x] Test run once; pull; stop the app
- [x] Test evaluation (A1-A3, B1-B2, secondary, exploratory); figure; results into D-040, RESULTS_SUMMARY, results/INDEX, RUNLOG

## Acceptance criteria
- [x] Components, k, controls and the observer prediction fixed on val and committed before the test run
- [x] The test is evaluated once from a clean tree

## Outputs
- `results/*_ablation_*`, `results/*_ablationobserver_*`
- `configs/ablation_frozen.yaml`
- `figures/ablation.*`, `figures/ablation_pure.*`

## Notes & pitfalls
- Mean ablation removes all of a component's prompt-specific information at the answer token, evidence included. So a component that carries both shows up with a negative evidence score, and the damage check guards the set.
- Later components can compensate (self-repair). The measured effect is the net one, which is what matters for behaviour.
- Report a null accuracy change plainly. It would mean the habit and the evidence share components.

## References
- Akrami, Kopec, Diamond & Brody 2018
- DECISIONS D-030, D-031, D-035, D-037, D-038
- `docs/background/history_bias_ablation.md` (literature check)

## Work log
- 2026-12-09 (claude):
  - **Feasibility:** post hoc removal of the predicted prior gains +0.04 on val, and batch calibration +0.10. D-031's 17% removal predicts ≤ +0.01, so its null was underpowered.
  - **Code and tests:** 10 tests on a tiny hybrid Qwen3.5, including both script modes end to end. They caught a control-draw bug (a control could repeat a selected component), now fixed.
- 2026-12-09 (claude): val runs.
  - **Job 17** (push ranking): the strongest habit carriers also carry evidence (r = 0.75 across components), and no k passed the damage check. The committed fallback chose L23.mlp, which scales the prior and the evidence alike (ρ_Q 0.64, ρ_E 0.54).
  - **Job 18** (exploratory pure ranking): 16 mid-layer carriers. Ablated together, the order effect goes 0.544 → 0.198 and accuracy +0.04 beyond matched; ρ_Q 0.34, ρ_E 0.96.
  - **Freeze:** b2071aa. Test jobs 19 (push + extra sets) and 20 (pure) submitted.
- 2026-12-09 (claude): test results. Jobs 19/20 ran from b2071aa and were evaluated once from fb33b61. Details in D-040.
  - **Pre-registered L23.mlp:** A1, A3 and B2 met; A2 and B1 not met. Accuracy −0.021, and both observer weights fall alike.
  - **Exploratory pure k = 16:** A1-A4 and B1 met; B2 not met. Accuracy 0.608 → 0.647, order effect 0.545 → 0.207, ρ_Q 0.32, ρ_E 0.96.
  - **Evidence suppressors** (8): accuracy 0.603 → 0.756.
  - **Evidence carriers** (8): the double dissociation.
  - Figures `ablation`, `ablation_pure`. The Modal app was stopped. Status: review.

---
id: T-028
title: Sorscher theory with a sequence prior (method B)
status: in-progress
phase: 2
priority: P1
depends_on: [T-026]
owner: claude
estimate: M
tags: [analysis, exp1, feedback]
updated: 2026-11-28
---

# T-028 — Sorscher theory with a sequence prior (method B)

## Context
D-024: a better predictor of the model's behavior. Eq. 1 says P(correct) = Φ(SNR) for a prototype learner. The LLM also follows the demo-label sequence (T-026). Method B models each prompt as P(correct) = Φ(α·SNR + order terms + label intercepts): discriminability from the geometry, a criterion shift from the sequence (signal-detection terms; sequential effects in two-choice tasks). Combined with method A (T-047) by taking the SNR from a lens representation.

## Tasks
- [x] `analysis/sequence_theory.py`: probit fit (MLE), design for the models theory / theory_alpha / order / theory + order, out-of-fold prediction (folds = category pairs), scores; tests recover planted parameters and reduce to Φ(SNR) with nothing fitted.
- [x] `scripts/run_exp1_sequence_theory.py`: out-of-fold or fit-on-val / evaluate-on-test (`--fit-behavior`, layer taken from the fit run), calibration by m × pattern answer, task-level ρ and MAE, parameters with category-bootstrap CIs, the log-likelihood gain (D-023 P6); figure `exp1_sequence_theory`; end-to-end tests.
- [ ] Run on `exp1_main_val` (after the fresh val run) with the full-state SNR and with A's representations; freeze the model in D-023 P6.
- [ ] Confirmatory run on test (fit on val).

## Acceptance criteria
- [ ] Val results recorded in `results/INDEX.md`; the frozen model in D-023; the test result reported whatever its outcome.

## References
- D-022, D-023, D-024; T-026.

## Work log
- 2026-11-28 (claude): Implementation only, no runs. A code check on the prelim val data in memory (not a recorded run) showed the fits converge at full scale (27,872 prompts).

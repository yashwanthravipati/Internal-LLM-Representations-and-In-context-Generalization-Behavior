---
id: T-100
title: Logistic model of the Exp 1 behavior with clustered uncertainty (was hierarchical)
status: in-progress
phase: 2
priority: P1
depends_on: [T-026]
owner: claude
estimate: S
tags: [analysis, exp1, stats]
updated: 2026-11-29
---

# T-100 — Logistic model of the Exp 1 behavior with clustered uncertainty (was hierarchical)

## Context
D-026: items recur across hundreds of tasks and categories across dozens of pairs, so prompts are not independent. One model with fixed effects for Eq. 1's SNR, demo order, m and label gives the geometry and order effects next to the bootstrap-based primary statistics (D-023). **Changed 2026-11-29 (D-028, review C4; the student's choice):** maximum-likelihood logistic model with category-bootstrap (primary) and pair-clustered intervals, replacing the crossed-random-effects model fitted by variational Bayes, whose intervals were 1.5–3× too narrow and whose starting fit did not converge.

## Tasks
- [x] `analysis/glmm.py` (statsmodels BinomialBayesMixedGLM, variational Bayes started from the posterior mode, convergence recorded) and `scripts/run_exp1_glmm.py` (with and without the SNR; any theory source of method B); test recovering planted fixed effects and the item SD; end-to-end test; figure `exp1_glmm`.
- [x] Scale check on the prelim val data (in memory, not a recorded run): from the default start the VB fit did not converge; from the mode with gradient tolerance 1e-3 it converged in ~50 s, with the same variance estimates.
- [x] Replaced (2026-11-29): `analysis/clustered_logit.py`, `scripts/run_exp1_logit.py`, figure `exp1_logit`; the VB files are deleted. Tests: planted effects recovered; with a task-level SNR that shares category structure with the outcome and no SNR effect, pair-clustered SEs are only ~1.4× the naive ones while the category-bootstrap interval is ~6× wider and covers 0.
- [ ] Run on the fresh val run and on test (secondary to P1/P2, D-023).

## Notes & pitfalls
- Logit link. Pair clusters miss the dependence across pairs that share a category; the category bootstrap is the reported interval.

## References
- D-016, D-023, D-026.

## Work log
- 2026-11-29 (claude): Implemented; no runs.
- 2026-11-29 (claude): Review C4: replaced the VB GLMM with a clustered logistic model (D-028). No runs.

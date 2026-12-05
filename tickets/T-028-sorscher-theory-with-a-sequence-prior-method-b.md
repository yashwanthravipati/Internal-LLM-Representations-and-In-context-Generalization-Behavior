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
- 2026-12-02 (claude): Exploratory follow-up to P6 (D-032): `scripts/run_exp1_prompt_predictor.py` (`results/20261205-1652_exp1promptpred_qwen3.5-2b-base_prompt-predictor (regenerated 2026-12-05 from a clean commit)`). Models now carry an intercept per m (`design_columns(..., m_levels=...)` in analysis/sequence_theory.py, tested). With it, calibration by m and pattern answer is right in every cell, theory + order beats order by +0.0028 [0.0007, 0.0048] (P6, without an m term: +0.0119), and the prototype margin on each prompt's own demos + order beats theory + order by +0.0062 [0.0038, 0.0088]; task-level SNR adds nothing beyond it. P6 stands as pre-registered; the write-up should say part of its gain reflects SNR standing in for m.
- 2026-12-02 (claude): D-033: P6's SNR comes from P1's run, so the corrected Eq. 1 changes it (review recomputation 0.0129 vs 0.0119; still confirmed); rerun pending. Prompt-predictor figure: P6's model dropped from the bar panel (it was shown against an order baseline with an m term).
- 2026-12-02 (claude): D-035: the model's query-blind prior (`cf_margin`, the answer with the query replaced by "N/A") as a per-prompt measured sequence prior in the prompt predictor. Val out of fold: prior + order +0.059 nats/prompt over order (prototype + order +0.009); a scratch test run agrees (+0.059 [0.053, 0.066]); the prototype adds +0.010 and the theory +0.004 beyond the prior. Prior removal with w from val (0.6). Tests: `tests/test_prompt_predictor.py`. Final numbers come from the D-033 rerun.
- 2026-12-05 (claude): Prompt predictor regenerated (clean commit, corrected Eq. 1): prior + order +0.059 [0.053, 0.066] over order; prototype +0.010 beyond the prior, theory +0.004. D-036 checks: see T-026 and DECISIONS.

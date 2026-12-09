---
id: T-048
title: Lens tracking of the observer's order prior and evidence; size of each order's bias (D-038)
status: in-progress
phase: 4
priority: P2
depends_on: [T-102, T-046]
owner: claude
estimate: M
tags: [exploratory, observer, jlens]
updated: 2026-12-09
---

# T-048 — Lens tracking of the observer's order prior and evidence; size of each order's bias (D-038)

## Context
The student's final-report plan (2026-12-08) has two pieces:
- **A, "use the Jacobian lens to track both signals across layers"**: find where the label order begins to outweigh the category evidence.
- **B, "refine its predictions of how large that bias will be"**: the frozen observer (D-037) ranked the 70 new m = 4 orders correctly (6b) but compressed their range (predicted accuracy 0.85-0.91, observed 0.54-0.97).

Both reuse existing results, so no model runs are needed:
- the J-lens and logit-lens label readouts of T-046 (per prompt and lens layer, val and test);
- the frozen D-037 observer;
- the 70-order behavior run.

The design and the test claims are in DECISIONS D-038.

## Tasks
- [x] Check the J-lens readout against the official `jlens` code and the literature (Gurnee et al. 2026, Halawi et al. 2024, Belrose et al. 2023)
- [x] `analysis/lens_profile.py`: per-layer regression on Q and E with label-word intercepts, from task Gram matrices; exact category bootstrap
- [x] `scripts/run_exp1_lens_observer.py` (part A), with a guard that a test-split run needs a clean tree and the fixed window
- [x] `scripts/run_exp1_order_size.py` (part B, leave one order out)
- [x] Figures `lens_observer` and `order_size`; unit tests; figure fixtures
- [x] Val design run; fix WINDOW and the test claims in D-038
- [ ] Independent code review; fix findings
- [ ] Commit (the student's OK), then the test run of part A once and the clean run of part B
- [ ] Results into D-038, RESULTS_SUMMARY, results/INDEX, the manifest

## Acceptance criteria
- [ ] Part A on test from a clean commit, with WINDOW fixed on val before it
- [ ] Part B from a clean commit, with every order predicted from a fit that excluded it
- [ ] Tests pass; figures regenerate from the manifest

## Outputs
- `src/icl_geometry/analysis/lens_profile.py`
- `scripts/run_exp1_lens_observer.py`, `scripts/run_exp1_order_size.py`
- `tests/test_lens_profile.py`, `tests/test_lens_observer_scripts.py`
- `results/*_exp1lensobserver_*`, `results/*_exp1ordersize_*`
- `figures/lens_observer.*`, `figures/order_size.*`

## Notes & pitfalls
- **The lens is observational.** Where a signal is readable is not where it is used. The causal counterpart is the patching of D-030.
- **Late layers are close to the output.** The output is the end point, and the claims rest on the middle layers.
- **Part B is post hoc.** The 70-order data were seen in D-037's 6b. The primary model ("prior weight") was fixed in code before the first run.

## References
- Gurnee et al. 2026 (J-lens)
- Halawi, Denain & Steinhardt 2024 (layer-wise decoding of ICL, "critical layer")
- Belrose et al. 2023 (tuned lens; the logit lens's biases)
- Notes: `docs/background/jacobian_lens.md`

## Work log
- 2026-12-09 (claude): code, tests and the val design run.
  - **Method check:** a literature and code check found our readout identical to `jlens` (lm_head(final_norm(J h)) on block outputs, no bias). Every decision position is at token 17 or later, inside the lens's fitting range (16+).
  - **Val (`results/20261209-0026_exp1lensobserver_qwen3.5-2b-base_lens-observer-val`):** in the J-lens at m = 2, the evidence is readable from lens layer 11 and the prior from layer 12, and the prior stays ahead from layer 14.
  - **Window:** WINDOW = (11, 12), fixed in D-038.
  - **Part B dry run (NOT FROZEN, dirty tree):** `results/20261209-0030_exp1ordersize_qwen3.5-2b-base_order-size-loo-dryrun`. It runs; the canonical run follows the commit.

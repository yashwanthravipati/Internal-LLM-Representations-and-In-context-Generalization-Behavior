---
id: T-036
title: Bias-corrected intervals for the H2 window statistics (and check the Modal thread caps)
status: todo
phase: 3
priority: P1
depends_on: []
owner: unassigned
estimate: S
tags: [analysis, exp2]
updated: 2026-11-13
---

# T-036 — Bias-corrected intervals for the H2 window statistics (and check the Modal thread caps)

## Context
The H2 window statistics (D-021, T-032) put a 95% bootstrap interval over query items on each window mean. Resampling items with repeats shrinks within-class spread, which biases SNR-type statistics upward. On the val run (`results/20261112-0048_exp2h2_qwen3.5-2b-base_h2`, `h2_windows.csv`) the interval for decision-position ΔSNR_cued is [0.0315, 0.0451] around an estimate of 0.0336. In the label-control run (`results/20261112-0306_exp2h2label_qwen3.5-2b-base_label-control`) the raw ΔSNR_uncued interval [0.0181, 0.0300] does not contain its own estimate (0.0175). After subtracting the predicted-label mean, the cued gain's interval includes 0 (−0.011 to 0.066) while the permutation test is at its floor (p 0.005). For now the midterm rests the H2 claims on the permutation tests and calls the intervals approximate.

This should land **before** the H2 test-split run, so the test numbers carry intervals that can be trusted.

The same rerun is the first chance to check the thread caps from `a52a764` on Modal. The last successful H2 run (serial, 4 cores) took 2 h 4 min, 87 min of it in the first layer profile, which was blamed on thread oversubscription.

## Tasks
- [ ] Choose the interval method: BCa on the item bootstrap, or a subsampling (m-out-of-n, without replacement) bootstrap that avoids duplicate items. Log the choice in `docs/DECISIONS.md`. It changes how the intervals are computed, not the primary statistic or the permutation test.
- [ ] Implement it in `run_exp2_h2.py` and `run_exp2_h2_label_control.py`, keeping the existing percentile interval as a reported column for comparison.
- [ ] Unit test on synthetic data with a known SNR: the new interval covers the true value at about the nominal rate, and the old one shows the upward bias.
- [ ] Rerun both scripts on the val cache (Modal CPU, `make remote-cpu`; ask the student first). Record the wall time and per-stage timing, to confirm the thread caps.
- [ ] Update the logged intervals if they change materially.

## Acceptance criteria
- [ ] For every window claim, `h2_windows.csv` and `h2_label_control.csv` report the new interval, and it contains the point estimate.
- [ ] The test passes; lint is clean.
- [ ] The T-032 Work log records the timing of the Modal rerun, so the thread caps are confirmed or the slowdown is diagnosed.

## Outputs
- Changes to `src/icl_geometry/analysis/robustness.py` (`h2_window`, `h2_bootstrap`), both H2 scripts, tests, a DECISIONS entry, rerun directories under `results/`.

## Notes & pitfalls
- The permutation test stays the primary inference for H2 (D-021). This ticket is about honest interval reporting.
- Per-label centering in the label control interacts with duplicated rows; a without-replacement scheme may fix both problems at once.

## References
- D-021; T-032 Work log (2026-11-11 entries); `a52a764`

## Work log
- 2026-11-13 (claude): Created from the housekeeping pass. No code or runs yet. The student asked for no new runs for now.

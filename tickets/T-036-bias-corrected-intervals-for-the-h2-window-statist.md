---
id: T-036
title: Bias-corrected intervals for the H2 window statistics (and check the Modal thread caps)
status: in-progress
phase: 3
priority: P1
depends_on: []
owner: claude
estimate: S
tags: [analysis, exp2]
updated: 2026-11-29
---

# T-036 — Bias-corrected intervals for the H2 window statistics (and check the Modal thread caps)

## Context
The H2 window statistics (D-021, T-032) put a 95% bootstrap interval over query items on each window mean. Resampling items with repeats shrinks within-class spread, which biases SNR-type statistics upward. On the val run (`results/20261112-0048_exp2h2_qwen3.5-2b-base_h2`, `h2_windows.csv`) the interval for decision-position ΔSNR_cued is [0.0315, 0.0451] around an estimate of 0.0336. In the label-control run (`results/20261112-0306_exp2h2label_qwen3.5-2b-base_label-control`) the raw ΔSNR_uncued interval [0.0181, 0.0300] does not contain its own estimate (0.0175). After subtracting the predicted-label mean, the cued gain's interval includes 0 (−0.011 to 0.066) while the permutation test is at its floor (p 0.005). For now the midterm rests the H2 claims on the permutation tests and calls the intervals approximate.

This should land **before** the H2 test-split run, so the test numbers carry intervals that can be trusted.

The same rerun is the first chance to check the thread caps from `a52a764` on Modal. The last successful H2 run (serial, 4 cores) took 2 h 4 min, 87 min of it in the first layer profile, which was blamed on thread oversubscription.

## Tasks
- [x] Choose the interval method: BCa on the item bootstrap, or a subsampling (m-out-of-n, without replacement) bootstrap that avoids duplicate items. Log the choice in `docs/DECISIONS.md`. It changes how the intervals are computed, not the primary statistic or the permutation test.
- [x] Implement it in `run_exp2_h2.py` and `run_exp2_h2_label_control.py`, keeping the existing percentile interval as a reported column for comparison.
- [x] Unit test on synthetic data with a known SNR: the new interval covers the true value at about the nominal rate, and the old one shows the upward bias.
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
- 2026-11-29 (claude): Implemented, no runs (D-027). Method chosen on simulated SNR statistics: BCa fails under strong duplicate bias (degenerate intervals), the jackknife over query items does not duplicate items and is conservative (SE ~1.5x the true SD for a difference of SNRs). `analysis/intervals.py` (jackknife SE and interval, z-based TOST), `h2_window(jackknife=True, equivalence_delta=...)` adds `jack_se`, `jack_ci_low/high`, `n_jack` and `tost_p` (query-item ΔSNR_cued only) next to the percentile CI; `run_exp2_h2.py --equivalence-delta` and `--no-jackknife`; the label-control script gets the jackknife too. Tests: `tests/test_intervals.py`, `tests/test_robustness.py::test_h2_window_jackknife_intervals_and_equivalence`, and the H2 script end to end into the confirmatory family (`tests/test_pipeline_exp1.py`). Remaining: rerun H2 on the val cache on Modal (student's go), which is also the check of the thread caps.
- 2026-11-29 (claude): Review B1/B6 (D-028): the permutation now swaps each main prompt with its random-label twin (`robustness.twin_pairs`; the group shuffle ignored the pairing and was ~5× too wide in simulation), 2,000 draws by default, `--perm-positions` to run it only where a test needs it, `--groups-from` to keep the val groups on test, and the 90% jackknife CI for P4. The val rerun on the rebuilt cache (§4b step 3) times one evaluation and gives δ. No runs.

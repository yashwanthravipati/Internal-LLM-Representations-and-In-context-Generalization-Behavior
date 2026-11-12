---
id: T-032
title: "Layer-wise H2 test: representational shift vs readout selection"
status: in-progress
phase: 3
priority: P1
depends_on: [T-031]
owner: claude
estimate: M
tags: [analysis, exp2, milestone, science]
updated: 2026-10-26
---

# T-032 — Layer-wise H2 test: representational shift vs readout selection

## Context
This is the central neuroscience question of Exp 2 (PLAN §2, §6.5):
- **H2a (Flesch-like):** the query item's own representation shifts toward the cued attribute, and the uncued attribute is compressed.
- **H2b (Mante-like):** both attributes stay decodable at the query item; selection happens only at the decision position.

## Tasks
- [ ] For each layer × position (`query_item`, `decision`) × condition: cued and uncued decodability, ΔSNR_cued, and RSA partial correlations. Report everything **relative to the random-label control**.
- [ ] Key figure: metrics vs normalized depth, with panels for `query_item` vs `decision` and lines for cued vs uncued, plus control bands.
- [ ] Interpret against the prediction table in PLAN §6.5. Give a verdict: H2a / H2b / mixed (say which layers and positions) / inconclusive, with statistics (bootstrap over items).
- [ ] Do it per domain as well as pooled. Domains may differ (semantic vs surface attributes).
- [ ] Write `results/exp2/H2_REPORT.md`.

## Acceptance criteria
- [ ] Report with the key figure and an explicit verdict.
- [ ] Analysis reproducible from a script.
- [ ] Status → `review` (interpretation needs the student).
- [ ] Milestone M3 is reached together with T-033.

## Outputs
- `src/icl_geometry/analysis/exp2_h2.py`, `results/exp2/H2_REPORT.md`, `figures/exp2_h2_*`.

## Notes & pitfalls
- Link the result to the task/function-vector literature: decision-position selection with item-position stability would fit ICL implemented as a readout "task vector".

## References
- PLAN §2, §6.5; Mante et al. 2013; Flesch et al. 2022; `docs/background/neuro_connections.md`

## Work log
- 2026-10-26 (claude): `src/icl_geometry/analysis/exp2.py` (`cell_metrics`, `layer_profile`: ΔSNR cued/uncued, decoding (prototype decoder, item-grouped CV, control task), CCGP, all vs the random-label control) and `scripts/run_exp2_h2.py` (per domain × cue × m × position × layer → `h2_metrics.parquet`, key figure, `H2_REPORT.md`). Smoke-tested end to end on the tiny 0.8B set. Fixed along the way: run-ID collisions within a minute (io.Run now suffixes `-2`), and degenerate manifolds (identical embeddings at layer 0) now give NaN instead of crashing. Not run on real data.
- 2026-11-10 (claude): **Preliminary H2 on the val run (EXPLORATORY).** `results/20261110-1828_exp2h2_qwen3.5-2b-base_h2`. Means over the 22 domain × cue × m groups, with a bootstrap over groups (groups share items, so the intervals are rough; I computed them outside the script):
  - `query_item`, layers 5–14: ΔSNR_cued = 0.000 [−0.002, 0.002]; decoding of the cued attribute is the same in main and control (about 0.80). No shift of the item's own representation in the middle layers. In layers 20–24 both attributes rise (cued +0.021, uncued +0.015; the difference is not distinguishable from 0).
  - `decision`, layers 15–19: ΔSNR_cued = +0.034 [0.017, 0.054], uncued +0.018 [0.009, 0.027], cued − uncued +0.016 [0.005, 0.030]; Δ decoding accuracy cued +0.029 [0.014, 0.046], uncued +0.008 [−0.004, 0.020].
  - Across the 22 groups, decision-position ΔSNR_cued tracks incongruent accuracy (Spearman 0.86); the cues the model does not learn (parity, coast, domestication) show no effect. **Circularity caveat:** decision-position states in the upper layers are close to the output, so this partly restates the behavior.
  - Reading: so far this favours selection at the readout (H2b) over a shift of the item representation (H2a). It needs the test split, pre-specified layer windows and the script's own permutation null before it is a result.
- 2026-11-11 (claude): Window statistics (D-021) on the val run, computed by `run_exp2_h2.py`: `results/20261112-0048_exp2h2_qwen3.5-2b-base_h2` (`h2_windows.csv`, `behavior_by_group.csv`). 200 bootstrap draws over query items, 200 within-group label permutations. **EXPLORATORY** (windows fixed from this val run).
  - `query_item` 5–14: ΔSNR_cued +0.0001 [−0.0013, 0.0014], perm p 0.52; selectivity −0.0004 [−0.0021, 0.0014], p 0.54.
  - `decision` 15–19: ΔSNR_cued +0.0336 [0.0315, 0.0451], perm p 0.005 (the floor at 200 shuffles); selectivity +0.0161 [0.0088, 0.0215], p 0.010.
  - The bootstrap interval for decision ΔSNR_cued lies mostly above the estimate: resampling items with repeats shrinks within-class spread, which biases SNR-type statistics upward. Lean on the permutation test for that claim; a bias-corrected interval (BCa) or a subsampling bootstrap is the fix if it matters.
  - By cue, the decision-position gain tracks how well the cue is learned (magnitude, category, class, continent show it; domestication, coast, parity do not).
  - Getting this run done took six attempts (2026-11-10/11): a client disconnect without `--detach`, Modal preemptions, `--detach` runs cancelled when the laptop's client lost its connection, and joblib/loky workers that never completed a batch inside Modal's gVisor containers. Fixes: an exact per-group span reduction (`robustness.reduce_to_group_spans`, tested equal to the full computation), batched workers, `::submit` to a deployed app, non-preemptible containers, thread caps. The run that worked was serial (`--n-jobs 1`) on 4 cores: 2 h 4 min, of which 87 min was the first layer profile (thread oversubscription; capped since in `a52a764`, not yet verified on Modal).
- 2026-11-11 (claude): **Label control** (`scripts/run_exp2_h2_label_control.py`, tests in `tests/test_robustness.py`): `results/20261112-0306_exp2h2label_qwen3.5-2b-base_label-control`, decision 15–19, 200 + 200 draws. After subtracting, within each group × condition, the mean state of prompts with the same predicted label: ΔSNR_cued +0.0371 [−0.0111, 0.0660], perm p 0.005 (null 95th percentile 0.027); ΔSNR_uncued +0.0137 [−0.0228, 0.0486], p 0.16; selectivity +0.0235 [−0.0343, 0.0575], p 0.11. Raw for comparison: +0.0336 (p 0.005), +0.0175 (p 0.005), +0.0161 (p 0.01).
  - Label mappings are counterbalanced within each group (both maps × both label sets), so a pure label-*word* code cannot make the cued classes separable; the concern raised in the 2026-11-11 review was partly mistaken for that reason. The residualization confirms the cued effect is not the label word. It cannot separate the cued category from the model's abstract decision ("class-A answer"), which coincide on correct trials. Reported in the midterm as "the decision position carries the cued category as the decision variable, beyond the label word".
  - Bootstrap and permutation disagree for the residualized cued gain (wide CI including 0, permutation at floor); the item bootstrap's duplicate rows interact badly with the per-label centering. Treat the size as uncertain.


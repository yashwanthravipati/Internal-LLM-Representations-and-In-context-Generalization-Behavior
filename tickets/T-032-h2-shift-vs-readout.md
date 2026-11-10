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

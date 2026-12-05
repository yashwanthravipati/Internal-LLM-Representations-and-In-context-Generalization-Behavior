---
id: T-047
title: J-space geometry as the Exp 1 predictor, against full states and matched random subspaces
status: review
phase: 4
priority: P1
depends_on: [T-026]
owner: claude
estimate: L
tags: [jlens, exp1, feedback]
updated: 2026-12-02
---

# T-047 — J-space geometry as the Exp 1 predictor, against full states and matched random subspaces

## Context
The feedback asks for a better predictor of behavior (D-022). H5 asked whether J-space geometry predicts Exp 2 generalization better than full states at matched dimension; it only ran as a 0.8B smoke test. Here the same comparison feeds the main experiment: Sorscher's theory and the prompt-level learners computed in each item's J-space (sparse non-negative combination of ≤ 25 lens vectors, `lens/jspace.py`), in full states, in PCA subspaces and in random subspaces of the same dimension, at the middle layers where the J-space is coherent.

## Tasks
- [ ] J-space coordinates of the neutral reps (all Exp 1 items, carrier mean) at 3 middle layers (gradient pursuit; GPU-sized, `run_exp3_jspace.py` has the machinery).
- [ ] Theory error and learner margins per representation (J-space, full, PCA-r, random-r × several draws); task-level D-016 statistic (raw and order-adjusted, T-026) and the prompt-level CV of T-026, with category-bootstrap CIs.
- [ ] Freeze the comparison for the test split.

## Notes & pitfalls
- Lens fits exist only for 2B-Base and 9B-Base (and 0.8B dev); the 4B lens is for the post-trained model.
- A J-space win only counts against the dimension-matched baselines.

## References
- D-022; T-042, T-043; Gurnee et al. 2026.

## Work log
- 2026-11-28 (claude): Implementation of method A (D-024), no runs. `lens/codes.py` (J-space component and concept-score code per item, J-lens or logit lens), `scripts/make_lens_codes.py` (step 1, needs the model: codes of every neutral item at 3 middle lens layers, category names always in the vocabulary) and `scripts/run_exp1_lens_geometry.py` (step 2, CPU: Eq. 1 and the prompt-level learners in each representation — full, jspace, jspace_logit, concepts, concepts_logit, PCA and random subspaces matched to the J-space rank and the concept-code size — the D-016 statistic and the order + learner CV per representation and layer, the paired ρ difference to full at the selected layers, and a tasks table for method B). Figure `exp1_lens_geometry`; end-to-end test on the tiny model. Lens fits exist for 2B-Base and 9B-Base.
- 2026-12-02 (claude): Done through the D-023 runs: lens codes (`results/20261130-0340_lenscodes_qwen3.5-2b-base_neutral`), the val comparison (`results/20261130-0422_exp1lensgeom_qwen3.5-2b-base_lens-geometry`: J-space -0.217 [-0.360, -0.068] vs full states, so method A was not chosen for P6) and the test run with layers from val (`results/20261130-1940_exp1lensgeom_qwen3.5-2b-base_lens-geometry-8650c9`: J-space rho 0.193 vs full 0.384, difference CI [-0.358, -0.027]; PCA and random subspaces of matched size are close to full). Answer: J-space geometry does not predict Exp 1 difficulty better than full states.
- 2026-12-02 (claude): Review: the dimension-matched baselines were degenerate (J-space codes span all 724 item dimensions, so pca_724 = full). Replaced by `jspace_random` (the same pursuit over random atoms); `jspace_logit` (rho 0.336 vs J-space 0.193 vs full 0.384) is the existing sparsity-matched control. `effective_dim` added. Rerun pending (with D-033). Limitation: the concept vocabulary is mostly code tokens.
- 2026-12-05 (claude): Rerun with the corrected Eq. 1 and the random-atom control (`results/20261205-1645/1648_exp1lensgeom_…-eq1fix`): test J-space 0.248 vs full 0.398 (CI [-0.320, +0.018]); random atoms 0.378, logit-lens atoms 0.351: J-lens atoms do worse than random atoms of the same sparsity.

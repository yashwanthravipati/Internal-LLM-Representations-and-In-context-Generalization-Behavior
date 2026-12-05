---
id: T-046
title: "J-lens on demo-order conflicts: which label is the model poised to say, layer by layer"
status: in-progress
phase: 4
priority: P1
depends_on: [T-026, T-027]
owner: claude
estimate: M
tags: [jlens, exp1, feedback, model-run]
updated: 2026-11-28
---

# T-046 — J-lens on demo-order conflicts: which label is the model poised to say, layer by layer

## Context
At m = 2, when the correct answer breaks an alternating label pattern, the LLM is right on 5% of prompts while a prototype learner on the same demos is right on 96% (T-026). Does the model represent the right category and lose it at the readout, or does the pattern win from the start? With the corrected windows (T-041 log, 2026-11-28) the J-lens reads a *stated* rule better than the logit lens at states 15–19 (+0.092 vs +0.057), though not an inferred one. Reading the two label tokens layer by layer is the direct test.

## Tasks
- [x] Script: at the decision position, per lens layer, the lens logit difference (correct − incorrect label token) under the J-lens and the logit lens (J = I), from the T-027 cache.
- [ ] Profiles by pattern answer (continues / breaks / none) and m; the layer where the pattern label overtakes the correct one, if it does; per-prompt correlation of the middle-layer readout with the prototype margin.
- [ ] The same on 9B-Base (lens `qwen3.5-9b-pt/jlens`).

## Acceptance criteria
- [ ] Layer profiles with CIs on val (exploratory) and a frozen statistic for the test split.

## Notes & pitfalls
- Late decision states are the output (PLAN §5): claims rest on the middle layers, and the J-lens must beat the logit lens to add anything.
- Lens layer l reads state l + 1 (`state_index`).

## References
- D-022; Kirsanov et al. 2025 (ICL failures from readout misalignment); Mante et al. 2013 (late selection).

## Work log
- 2026-11-28 (claude): Implementation, no runs. `lens/readout.py::token_logits` (lens logits of a few tokens via the final norm and those unembedding rows; equals the model's own logits at the last block, tested on the tiny model) and `scripts/run_exp1_label_readout.py` (readout margin correct − incorrect per lens layer, by m × pattern answer; `--logit-lens` baseline; the last layer where the correct label leads on "breaks" prompts), with a figure and an end-to-end smoke test. Needs the decision states of the T-027 states run.
- 2026-12-02 (claude): The test J-lens label readout (`results/20261130-1937_exp1labelreadout_qwen3.5-2b-base_jlens-4f7757`) is combined with the val decoder profile and the patching recovery in `exp1_layer_story` (exploratory): on m = 2 pattern-breaking prompts the lens stays at chance until state ~19 and favours the wrong label at states 20-23, while a decoder reads the correct label at ~0.88 from state 16 and patching recovery rises from state 12.
- 2026-12-02 (claude): Review: the crossover 13 had no uncertainty (the mean margin is a small leftover of label priors). With category-bootstrap CIs the last lens layer where the correct label reliably leads on breaks prompts is 12 (+0.026 [0.012, 0.040]; label sets agree). `run_exp1_label_readout.py` now reports CIs and `--from-run` recomputes from a saved run. D-034.

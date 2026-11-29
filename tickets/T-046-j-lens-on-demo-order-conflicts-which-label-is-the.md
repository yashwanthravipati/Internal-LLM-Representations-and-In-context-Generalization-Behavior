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

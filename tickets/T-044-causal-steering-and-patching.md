---
id: T-044
title: "Causal tests: activation patching (Exp 2 interchange, Exp 1 order), then J-lens steering"
status: in-progress
phase: 4
priority: P1
depends_on: [T-026, T-041]
owner: claude
estimate: M
tags: [causal, exp1, exp2, jlens]
updated: 2026-11-29
---

# T-044 — Causal tests: activation patching (Exp 2 interchange, Exp 1 order), then J-lens steering

## Context
Promoted from a stretch goal by D-026: every result so far is correlational ("decodable is not used", the decoding-vs-perturbation debate in neuroscience). Interchange interventions turn the readout-vs-representation account into a test, the analogue of a perturbation experiment.

- **Exp 2 (Mante vs Flesch):** for incongruent main-condition queries, replace the query item's states over the D-021 query window (states 5–14) with the same item's states from the shuffled-label twin or from a prompt cued on the other attribute; replace the answer position's states over the decision window (15–19) likewise. Selection at the readout (H2b) predicts: item patches barely change accuracy; decision patches from the other cue make the answer follow the source.
- **Exp 1 (order effect):** targets whose answer breaks an alternating label sequence get the decision or query-item state, one state at a time, from the same demos in a non-alternating order that also ends on the correct label. The layer where accuracy recovers shows where the order takes over.

## Tasks
- [x] `models/patching.py` (float32 capture, batched patched forward with per-row patches), `analysis/causal.py` (pairs, recovery, bootstrap over items), `scripts/run_patching.py` (exp2 and exp1-order designs), the `patch_pairs` order design in `tasks/prompts.py` and `configs/prompts/exp1_orderpairs_val.yaml` (3,840 prompts, 1,920 pairs), figure `patching`; tests with exact known answers on the tiny model (self-patch changes nothing; the last state at the final token transplants the source's answer) and end-to-end.
- [ ] Runs on val (student's go): exp2 on `exp2_fixedctx_val` (~600 targets × 4 conditions, minutes); exp1-order on `exp1_orderpairs_val` with `--limit 1000` (~48k patched passes, ~20 min of A10G).
- [ ] If clear, decide (DECISIONS) whether to confirm a patching result on test.
- [ ] Optional, J-lens: steering with concept vectors (h ← h + α·v_word in the layers where the stated-rule readout peaks), matched random directions, ablation of the cued words' vectors; dose-response with label mass tracked.

## Acceptance criteria
- [ ] Patching results with item-bootstrap CIs on val, recorded in `results/INDEX.md`, with a statement of what they show for H2a/H2b and for the order effect.

## Notes & pitfalls
- Decision-position patches at late states copy the source's answer by construction; the informative part is where the effect starts.
- Positions are matched by role (query item's last subtoken, final token), not by absolute index.

## References
- D-021, D-023, D-026; Mante et al. 2013; Flesch et al. 2022; `docs/background/jacobian_lens.md`.

## Work log
- 2026-11-29 (claude): Patching implemented and tested; no runs (the student said to wait).
- 2026-11-29 (claude): Review C1/C2 (D-028): every margin, the source's included, is scored on the target's labels (for other-cue sources the source's own correct label is the target's wrong one); the other-cue source is now the new `swapped_cue` twin (same demos in the same order, relabelled by the other attribute), added to `exp2_fixedctx_val` (4,416 prompts). Tests updated. No runs.
- 2026-11-29 (claude): Second review: noted for the write-up that the swapped-cue source's demo-label sequence always differs from the target's (so does the shuffled twin's); items and demo order are matched, the label sequence is not (D-028, `analysis/causal.py`).

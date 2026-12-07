---
id: T-044
title: "Causal tests: activation patching (Exp 2 interchange, Exp 1 order), then J-lens steering"
status: review
phase: 4
priority: P1
depends_on: [T-026, T-041]
owner: claude
estimate: M
tags: [causal, exp1, exp2, jlens]
updated: 2026-12-07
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
- 2026-12-02 (claude): Val patching analysed (exploratory): `scripts/analyze_patching.py` -> `results/20261205-1644_patchinganalysis_qwen3.5-2b-base_patching-analysis (regenerated 2026-12-05 from a clean commit)` (bootstrap CIs over query items for recovery, paired changes and follows-source shifts; helpers `group_bootstrap`, `recovery_ci`, `paired_change_ci` in analysis/causal.py, tested). Exp 1: answer-position recovery is reliably above 0 from state 12, passes 0.5 at state 16 and peaks at 0.94 [0.87, 1.01] at state 17 (before the near-output states); query-word patches restore at most 0.03. Exp 2: query-window patches change nothing (other cue - shuffled +0.004 [-0.007, +0.015]); decision-window patches move answers to the source, the other cue 0.117 [0.080, 0.151] more than the shuffled twin. Figures `patching_summary`, `exp1_layer_story`.
- 2026-12-02 (claude): Prepared, not run: D-030 (proposed) test-split confirmation (prompt sets `exp1_orderpairs_test`, `exp2_fixedctx_test`, test items only; `configs/patching_confirmatory.yaml` with `frozen: false`; evaluator `scripts/run_patching_confirmatory.py`, tested, dry-run on the val runs; `run_patching.py --exp1-windows`, and runs now record the prompt-set hash and splits). D-031 (proposed) order-direction ablation: `analysis/steering.py`, `models/steering.py`, `scripts/run_steering.py` (select on val, test once), tested end to end on the tiny model. Commands: docs/RUNLOG.md, "Next compute batch".
- 2026-12-02 (claude): D-031 approved by the student; still not run. Added a variance-matched random-direction control (`matched_random_directions`, analysis/steering.py, tested): isotropic random directions barely move a residual state, so the select step now picks the state against matched controls, and the test run reports the ablation minus the matched controls on the same prompts (`beyond_matched.csv`, bootstrap over category pairs), with isotropic directions for reference. Figure `steering` (make_figures.py, pending entry in the manifest). Run-log commands updated.
- 2026-12-02 (claude): Review fixes. D-030: Exp 2 bootstraps demo contexts (val C3 CI [-0.171, -0.068]); the evaluator refuses non-finite results, under 99% finite draws, a changed prompt file and another model revision; `run_patching.py` refuses a full test run before the freeze. Wording: the Exp 2 decision contrast 0.117 is in accuracy (the follows-source difference is 0.069). D-031: the ablated direction is orthogonal to the correct-label direction; matched controls also avoid the label-set axis; a correct-label ablation is the positive control; state selection has a damage check on no-pattern prompts; CIs use the category bootstrap; one reference population for all directions; the theory run is checked before GPU work; full test runs need a clean tree. All tested (tiny model).
- 2026-12-05 (claude): D-030 signed off by the student and frozen (`frozen: true`); the test runs wait for the student's go on deployment.
- 2026-12-07 (claude): The compute batch ran on Modal from clean commit 978dfa2 (the student's go, 2026-12-06).
  - **D-030 confirmatory, all four claims confirmed:** `results/20261207-0212_patchingconfirmatory_qwen3.5-2b-base_d030`; Holm p = 0.002 each.
    - C1: 0.996 [0.942, 1.050].
    - C2: 0.027 [0.013, 0.041].
    - C3: −0.116 [−0.177, −0.056].
    - C4: −0.002 [−0.013, 0.009].
  - **D-031 steering (exploratory):** state 19; order effect −0.093 [−0.110, −0.077]; beyond matched random −0.073 [−0.103, −0.043]; accuracy unchanged. Runs `…0547_steering_…_select-311300`, `…0614_steering_…_test-79fde9`.
  - **Figures:** `patching`, `patching_summary_test`, `steering`. Details in DECISIONS D-030, D-031.
- 2026-12-07 (claude): Status to review. Patching and steering results on test are in `results/INDEX.md` (canonical runs) and `docs/RESULTS_SUMMARY.md`. For H2a/H2b and the order effect, what changes the answer is carried at the answer position, not the query word (C1-C4). J-lens-based steering was not run; D-031 used the order direction instead.

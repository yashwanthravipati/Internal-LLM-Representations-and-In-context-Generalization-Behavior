---
id: T-027
title: In-context representations and alternative learning rules for Exp 1
status: in-progress
phase: 2
priority: P1
depends_on: [T-026]
owner: claude
estimate: L
tags: [analysis, exp1, feedback, model-run]
updated: 2026-11-29
---

# T-027 — In-context representations and alternative learning rules for Exp 1

## Context
Midterm feedback (D-022): predict behavior from contextualized representations and try other learning rules (e.g. nearest neighbour). T-026 shows that even without a simple label pattern (m = 4 "other" prompts) the LLM is right on 88% of prompts where a prototype learner on *neutral* reps is right on 98%. Two candidate reasons: the model classifies with its *in-context* representations of the demos and query, which differ from neutral ones (Kirsanov et al. 2025: demonstrations reshape item representations in early-middle layers relative to no prompt); or its rule is not a prototype rule (exemplar models: Medin & Schaffer 1978, Nosofsky 1986; recency-weighted evidence, T-026).

## Tasks
- [x] Record hidden states at each demo item's last subtoken (new position `demo_items`, [n_prompts, 2m, states, d]) in `models/activations.py` / `run_behavior.py`, with a test that the positions match the tokenized demo spans. Estimate storage (2B, val: 27,872 prompts × up to 8 demos × 25 states × 2048 × fp16) and store a layer subset if needed.
- [ ] One GPU run (student's go): the Exp 1 val prompts on 2B with `query_item`, `decision` and `demo_items` cached. Same prompts, model, dtype and device as `20261110-1811`; check that the behavior matches it (max |Δ margin|). The same states serve T-046.
- [ ] Learners on in-context reps, each per prompt: prototype, nearest exemplar, exemplar with softmax similarity (GCM), recency-weighted prototype; with and without the order cells of T-026. Score: out-of-fold prediction of the LLM margin (T-026's CV) and the task-level D-016 statistic (raw and order-adjusted).
- [ ] Query-item geometry in context vs neutral (the Kirsanov comparison; Exp 2 already shows no main − random-label difference at the query item).
- [ ] The same on 9B-Base (T-051), in the same run batch.

## Acceptance criteria
- [ ] A table of learners × representation (neutral, in context) × model with out-of-fold R² and task-level ρ, with CIs, on val; the winners frozen for the test split.

## Notes & pitfalls
- In-context states of the query at late layers carry the model's answer (PLAN §5): learners should use the middle layers, chosen on val.
- Demo states depend on the order and on the labels shown before them; keep the order cells as covariates.

## References
- D-022; T-025 (`analysis/prompt_level.py` already computes prototype, exemplar and centroid margins on neutral reps); Kirsanov, Chou, Cho & Chung 2025 (arXiv:2502.08009).

## Work log
- 2026-11-28 (claude): Implementation, no runs (the student asked for code only; nothing on Modal). Also adds the methodology points from reading Kirsanov et al. 2025 in full (`docs/background/related_work.md`).
  - **Demo-item states:** `demo_items` position in `behavior/scoring.py` (spans recomputed from each record and checked against its text, so prompt files and their hashes are unchanged), stored once per demo context (prompts with the same demo prefix share states exactly under a causal model; 13,933 contexts for the 27,872 Exp 1 val prompts), optional state subset (`demo_states`: all, `step:k` or a list). Cache files `demo_items.npy`, `demo_index.parquet`, `demo_contexts.parquet`, `demo_states.json`; `io.load_demo_states`. Tests (`tests/test_demo_states.py`, tiny random Llama + GPT-2 tokenizer from `tests/conftest.py`): spans, context sharing, equality with a direct forward pass, cache round trip.
  - **No-demo baseline:** `experiment: nodemo` prompt sets (each val item alone, "stork ->"); `configs/prompts/nodemo_val.yaml` (419 items).
  - **Fixed contexts:** `n_queries_per_class: -1` (Exp 1) / `n_queries_per_cell: -1` (Exp 2) make every remaining item a query of each demo context. `configs/prompts/exp1_fixedctx_val.yaml` (6,492 prompts, 452 contexts, median 14 queries), `exp2_fixedctx_val.yaml` (2,448 prompts, 112 contexts, median 20; main and random label). The generator change reproduces the committed generator's output for every existing config (checked; `test_existing_prompt_sets_are_unchanged`).
  - **Learners and decoders:** `analysis/incontext.py` (prototype, nearest exemplar, GCM, recency-weighted prototype on in-context states; out-of-fold prototype/ridge decoders; two-class geometry), `geometry/capacity.py` (simulated manifold capacity; matches Cover's theorem: critical dimension 14.1 vs 14 exactly), with tests.
  - **Scripts:** `run_exp1_incontext.py` (learners in context vs neutral, predicting the LLM margin with T-026's CV), `run_readout_alignment.py` (decoder vs model by stratum; `--train-on other`), `run_context_geometry.py` (in context vs no demos, per fixed context; Exp 2 main vs random label), figures in `make_figures.py`; end-to-end smoke tests on the tiny model (`tests/test_new_scripts.py`).
  - **Run configs (not launched):** `configs/runs/exp1_states_val_2b-base.yaml` (~14 GB cache), `exp1_fixedctx_val_2b-base.yaml`, `exp2_fixedctx_val_2b-base.yaml`, `nodemo_val_2b-base.yaml`; RUNBOOK §4b has the order. The Modal GPU container now requests 48 GB host memory for the states run.
- 2026-11-29 (claude): `exp1_states_val_2b-base.yaml` removed: the main val run of the D-010 design (`exp1_main_val_2b-base.yaml`) now saves query, decision and demo-item states (demo states every 2nd layer) and is the input of these analyses; a 2,000-prompt reproduction run (`exp1_repro_2b-base.yaml`, compared with `scripts/compare_behavior.py`) checks the changed scoring code against the midterm run.
- 2026-11-29 (claude): Pre-run review fixes (D-028): no-demo prompts get the D-011 prefix ("Next line:\n{item} ->"), so no query sits at token 0 (A3); `demo_index.parquet` stores each demo's token position and the in-context report splits prompts by whether the first demo is at token 0; `--state`/`--state-from` fix the state from val on test (B7); readout alignment gets `--states`/`--state-from`. No runs.
- 2026-12-02 (claude): In the prompt-level predictor (D-032, `results/20261205-1652_exp1promptpred_qwen3.5-2b-base_prompt-predictor (regenerated 2026-12-05 from a clean commit)`), no learner on in-context representations beats the prototype learner on neutral representations of the prompt's own demos (val out-of-fold selection among 8 learners; best in-context: exemplar, +0.003 nats/prompt over theory + order on test, vs +0.006 for the neutral prototype). The decoder-vs-model figure is now drawn as bars when the state is fixed from val (it was empty), with a test.
- 2026-12-02 (claude): Review: `exp1_incontext` was an empty figure (one fixed state; now bars). The script's comparison (all in-context margins vs all neutral margins) is not D-023's wording (best in-context learner from val vs the neutral prototype); that comparison is the prompt predictor's (D-032, D-034). Context-geometry CIs now resample clusters of contexts sharing query items.
- 2026-12-02 (claude): D-035: Kirsanov analysis held out. Test prompt sets `exp1_fixedctx_test` (10,836 prompts) and `nodemo_test` (601), test items only; run configs for them and for `exp2_fixedctx_test` with query-item states. Val reruns (clustered CIs) and test runs are jobs 6-12 in docs/RUNLOG.md. Val reading: demos raise category separability at the query item (Exp 1); in Exp 2 the rise is identical for cued, uncued, random-label and swapped-cue contexts.
- 2026-12-07 (claude): D-035 Kirsanov held out on test (Modal, 978dfa2): Exp 1 `…0759_ctxgeom_…-c67b81`, Exp 2 `…0604_ctxgeom_…-874c14`; val reruns `…0548_ctxgeom_…-6d2921`, `…0658_ctxgeom_…-4a04db`.
  - **Exp 1:** a demo context raises the query items' category separation at states 4-14 (+0.21 to +0.39).
  - **Exp 2:** a small, equal rise for the cued and the uncued attribute, the same under random-label and swapped-cue demos, so the change is not specific to the cued grouping.
  - Figures `context_geometry_exp1/exp2`; D-035.

---
id: T-051
title: "Larger model: Qwen3.5-9B-Base (scaling across model sizes)"
status: review
phase: 5
priority: P1
depends_on: [T-026]
owner: claude
estimate: M
tags: [scaling, feedback, model-run]
updated: 2026-12-07
---

# T-051 — Larger model: Qwen3.5-9B-Base (scaling across model sizes)

## Context
Promoted from a stretch goal by the midterm feedback (D-022): performance is low even on easy contrasts (T-026), so the TA suggested a larger model. Qwen3.5-9B-Base is the choice: same family and vocabulary (248,320) as 2B-Base, a base model, and a plain J-lens fit exists (`neuronpedia/jacobian-lens`, `qwen3.5-9b-pt/jlens`, 1.04 GB, 31 layers × 4096²). 32 layers, hidden size 4096, untied embeddings. Qwen3.5-4B-Base is optional for a third point (its only lens is for the post-trained 4B, so no lens analyses). The question: does a larger model follow demo order less, err less, and come closer to the theory?

## Tasks
- [x] Code prep (2026-11-28): lens file for 9B in `lens/jlens_wrapper.py::LENS_FILES`; `MODEL_LAYERS` in `make_figures.py`; a large-GPU Modal function (`make remote-large`, `NEURO240_GPU_LARGE`, default A100-80GB, 96 GB host memory) so 2B jobs stay on the A10G (D-017).
- [ ] Wait for T-027's `demo_items` position, so the 9B Exp 1 run saves every state the analyses need in one pass.
- [ ] Runs (student's go; time a small batch first and report the cost): `check_tokenization.py` (tokenizer only, writes `data/items/token_info_qwen3.5-9b-base.parquet`, needed by every Exp 1 analysis), `run_knowledge.py`, `run_neutral.py`, then the Exp 1 val behavior with states on the same prompt set as 2B (`data/prompts/exp1_prelim_val.jsonl`, items filtered by 2B's knowledge check, so the stimuli are identical).
- [ ] Analyses on val: Exp 1 (D-016), prompt level (T-025), order (T-026), learners (T-027), lens readout (T-046).
- [ ] If the result is a headline claim: the 9B test-split run too.
- [ ] Exp 2 on 9B only if the Exp 1 result warrants it. The D-021 windows are 2B state indices: on 9B pass depth-matched windows (`query_item:7-19,decision:20-25`, 2B index × 32/24) and log them as a decision.

## Acceptance criteria
- [ ] Exp 1 statistics, order effects and the gap for 2B and 9B side by side, on the same val prompts, in `results/INDEX.md`.

## Notes & pitfalls
- float32 (D-017): ~36 GB of weights, so an 80 GB GPU (A100-80GB or H100). Not on the laptop (24 GB).
- `--knowledge qwen3.5-2b-base` when analysing the shared prompt set; 9B's own knowledge table is reported as a check (does 9B know the items 2B knows?).
- Never edit `knowledge:` in an existing prompt config: `make_prompts.py` would overwrite the JSONL the 2B runs point to. A 9B-filtered set needs a new prompt config name.

## References
- PLAN §4.1, §4.5; D-017, D-022.

## Work log
- 2026-11-28 (claude): Readiness audit (read-only) and code prep, no runs. Hard breaks fixed: missing 9B lens file and layer count. Remaining blockers are order-of-operations (token info, knowledge table and neutral cache must exist before the analyses).
- 2026-11-28 (claude): Run configs, not launched: `configs/runs/exp1_timing_9b-base.yaml` (500 prompts, to time H100 vs A100-80GB first), `exp1_states_val_9b-base.yaml` (same val prompts as 2B, query/decision/demo states, demo states every 2nd layer: ~27 GB), `nodemo_val_9b-base.yaml`. `scripts/download_model.py` fetches the weights and the lens on a CPU container so no GPU is billed for the ~19 GB download. Run order in RUNBOOK §4b.
- 2026-11-29 (claude): The student added the instruction-tuned Qwen3.5-2B as a comparison (D-025): configs `configs/runs/exp1_main_val_2b-instruct.yaml` and `nodemo_val_2b-instruct.yaml` (same prompts as 2B-Base, raw prompts), lens and figure registrations. It also needs `check_tokenization.py`, `run_neutral.py` and `make_lens_codes.py` with `--model Qwen/Qwen3.5-2B`. No runs yet (the student said to wait).
- 2026-11-29 (claude): The 9B configs now use the D-010 design's val prompts (`exp1_main_val`), like the 2B runs: `exp1_main_val_9b-base.yaml` (renamed from exp1_states_val), `exp1_timing_9b-base.yaml`. Preflight: the 2B-Base, 2B and 9B-Base tokenizers are identical (same vocabulary hash; labels single tokens); weights (4.5 / 4.5 / 19.3 GB) and lens files exist on Hugging Face; 9B states ~53 GB in memory, within the large container's 96 GB.
- 2026-12-02 (claude): Test replication prepared, not run: `configs/runs/exp1_main_test_9b-base.yaml` (behavior only, no activation cache; the 9B neutral cache is local). Commands and the local P1/P2 analyses: docs/RUNLOG.md, "Next compute batch".
- 2026-12-02 (claude): D-035: the 9B test run now caches query-item and decision states, for the decoder-vs-model analysis on 9B (does scale improve the readout or the representation?). Val: 9B right on 70% of m = 2 prompts vs 61% (2B), 53% vs 34% where the answer breaks the pattern, 96% vs 88% at m = 4. The batch runs in yravipati (9B weights and val cache there); the 9B chain of analyses is listed in docs/RUNLOG.md.
- 2026-12-07 (claude): 9B test (job 3, `…0547_exp1_qwen3.5-9b-base_main-test-db54d9`; acc 0.825, calibrated 0.888) and the local 9B chain:
  - **Theory:** test rho 0.405 [0.260, 0.530], state 20 (`…0229_…_analysis-9b`).
  - **Order effect:** +0.355 [0.326, 0.382] (`…0243_exp1p2_…`).
  - **Other chain runs:** prompt level `…0246`, order `…0252`, prompt predictor `…0256`, gap `…0929_exp1gap_…` (m = 2 error 0.311 vs answer-position decoder 0.064, theory 0.092).
  - **Decoder:** val `…0759_readoutalign_…-3966a7`, test `…1422_readoutalign_…-03588b`.
  - **Observer test:** `…0931_exp1observer_…-9b` (readout efficiency m = 2 0.36-0.48, m = 4 0.83-0.98).
  - Figure `readout_bottleneck` now has both models. Exploratory (T-051 is a stretch item).
- 2026-12-07 (claude): Status to review. 2B and 9B side by side (Exp 1 statistic, order effect, gap, decoder, observer) on the same val and test prompts: `results/INDEX.md` (canonical runs) and `docs/RESULTS_SUMMARY.md`. Exp 2 on 9B was not run (not warranted by the plan).

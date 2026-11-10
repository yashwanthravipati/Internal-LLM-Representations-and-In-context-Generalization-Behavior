---
id: T-013
title: Zero-shot knowledge verification
status: done
phase: 1
priority: P0
depends_on: [T-012, T-015]
owner: claude
estimate: M
tags: [tasks, behavior, controls]
updated: 2026-11-10
---

# T-013 — Zero-shot knowledge verification

## Context
If a model doesn't know that a duck is a bird, a failed in-context trial is a **knowledge** failure, not a **learning** failure. Filter items per model so that ICL errors reflect a failure to learn the grouping. The same explicit-question prompts double as the **positive control** for the J-lens rule readout (T-041): the J-lens paper found implicit properties enter the workspace when the question asks for them.

## Tasks
- [ ] For every item × attribute (Exp 2) and item × category (Exp 1), ask zero-shot forced-choice questions in ≥ 2 phrasings, with both option orders. Example: `Q: Is a duck a mammal or a bird?\nA:`, comparing log p(" mammal") vs log p(" bird"). Reuse the T-015 scoring harness.
- [ ] Pass rule (decide and log): correct in all phrasings and orders (strict), or above a margin threshold. Record the margin anyway.
- [ ] Per-model validity tables: `data/items/knowledge_<model>.parquet` (item, attribute, pass, margins).
- [ ] Report pass rates per domain/cell/category; flag cells that fall below the minimum counts.
- [ ] Save the explicit-question prompt set for reuse in T-041.

## Acceptance criteria
- [x] Validity tables exist for all main models.
- [x] A pass-rate report exists (`results/knowledge_check/REPORT.md`).
- [x] The prompt generator (T-014) can filter by these tables.

## Outputs
- `src/icl_geometry/tasks/knowledge.py`, `data/items/knowledge_<model>.parquet`, the report, the explicit-question prompt set.

## Notes & pitfalls
- Don't filter the numbers domain on knowledge (it should pass trivially). If it doesn't, that's informative about the model.
- Low pass rates in a domain for the 0.8B model are expected. Decide per model whether the domain stays.

## References
- PLAN §4.7, §10; Gurnee et al. 2026 (implicit properties appear when asked)

## Work log
- 2026-11-10 (claude): Ran the check on Qwen3.5-2B-Base on Modal. L4 capacity was unavailable (queued 25+ min, cancelled, never ran), so the runs used an **A10G** (`NEURO240_GPU=A10G`); float32 as in D-017.
  - Smoke (200 questions): `results/20261110-0510_t013_qwen3.5-2b-base_knowledge/`. Full run (12,672 questions, 25,344 sequences, ~3 min of scoring): `results/20261110-0511_t013_qwen3.5-2b-base_knowledge/`; table `data/items/knowledge_qwen3.5-2b-base.parquet`; report `results/knowledge_check/REPORT_qwen3.5-2b-base.md`. Metadata: commit dc068df, `dirty: false`, GPU NVIDIA A10. Run ids are in container time (UTC).
  - **Strict pass rates:** categories 0.61 (question accuracy 0.91); animals class 0.95, domestication 0.79; countries continent 0.83, coast 0.27; words category 0.44, first letter 1.00. Cells passing both attributes: animals 16/16, 16/30, 19/20, 25/30; countries 0/29, 7/10, 0/30, 13/15; words 3/19, 2/20, 15/19, 14/20.
  - **The strict rule is not a clean knowledge measure** (analysis in D-020): one coast question is biased 6.2 nats toward " landlocked", one words question 1.9 nats toward " food", and Exp 1 failures are often against unrelated foils. **D-020 is `proposed`; the student decides the rule.** Nothing was filtered and no result depends on the table yet.
  - Prompt generator: `PromptConfig.knowledge` (off by default) drops items failing `pass_strict` after split assignment; test in `tests/test_prompts.py`. It will need to follow whatever rule D-020 settles on. No prompt config uses it yet.
  - Open: criterion 1 for the dev model (no 0.8B table), and the rule itself. Status stays `in-progress`.
- 2026-11-10 (claude): D-020 decided (the student delegated the choice) and implemented: `knowledge.template_bias`, `debias`, and a `pass` column in the validity table; tests in `tests/test_knowledge.py`. Rerun on 2B-Base with the rewritten coast question: `results/20261110-1757_t013_qwen3.5-2b-base_knowledge/` (A10G, float32, clean commit), report `results/knowledge_check/REPORT_qwen3.5-2b-base.md`.
  - Pass rates: categories 0.85 (780 of 885 high-confidence items; lowest categories footwear 11, herb 12, device 13); animals class 1.00, domestication 0.84; countries continent 0.94, coast 0.82; words category 0.81, first letter 1.00. Cells passing both attributes: animals 14/16, 22/30, 18/20, 27/30; countries 18/29, 10/10, 26/30, 11/15; words 16/19, 15/20, 15/19, 17/20.
  - The rewritten coast question is still biased 3.4 nats toward " landlocked" (raw accuracy 0.00 on coastal countries), down from 6.2. After the bias correction its accuracy is 0.83 / 0.92, in line with the other phrasing (0.85 / 0.92), so the rule works as intended, but the question itself is not fixed.
  - The main prompt configs and `exp1_prelim_val` use `knowledge: qwen3.5-2b-base`; `run_exp1_analysis.py --knowledge` estimates manifolds from the same filtered items. No 0.8B table exists (the dev model is not used for results). Status → `done`.

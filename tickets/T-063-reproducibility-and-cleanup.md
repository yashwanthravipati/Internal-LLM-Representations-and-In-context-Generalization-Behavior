---
id: T-063
title: Reproducibility pass & cleanup
status: todo
phase: 6
priority: P1
depends_on: []
owner: unassigned
estimate: S
tags: [reproducibility, infra]
updated: 2026-10-25
---

# T-063 — Reproducibility pass & cleanup

## Context
The final code submission (if the course requires one), and the project's credibility, depend on someone being able to reproduce the headline results from a fresh clone.

## Tasks
- [ ] On a fresh clone, follow the README to reproduce: environment → prompts → behavior → activations → Exp 1 analysis → figures (on the dev model if compute is limited). Fix anything that breaks.
- [ ] README: a full "Reproduce the results" section with commands and approximate runtimes.
- [ ] Pin everything (uv.lock, the jlens commit, model revisions/hashes, lens file revisions).
- [ ] Remove dead code and stale notebooks (or move them to `notebooks/archive/`); ensure `ruff` and `pytest` pass.
- [ ] Archive the `results/*/REPORT.md` summaries; close or `wontfix` the remaining tickets with notes; regenerate the board.

## Acceptance criteria
- [ ] A fresh-clone reproduction of the Exp 1 headline figure succeeds, following only the README.
- [ ] `python3 scripts/tickets.py check` passes; no ticket is left `in-progress`.

## Outputs
- Updated README, pinned environment, a clean repo.

## References
- PLAN §7; CLAUDE.md (traceability)

## Work log
- 2026-10-27 (claude): Early pieces, ahead of the dependency: `.github/workflows/tests.yml` (uv sync, ruff, fast tests, ticket check on push/PR; not yet run on GitHub) and a `Makefile` wrapping the RUNBOOK stages (`make help`). Fixed a `RunConfig.from_yaml` bug: reloading a saved `config.yaml` nested `extra` under `extra["extra"]`, so options such as `eval_split` or `limit` were invisible to scripts that re-read a run's config (`check_integrity.py` silently ignored `limit`). Regression test in `tests/test_io.py`.
- 2026-11-27 (claude): Cleanup pass, no runs. Modal default GPU L4 → A10G, the GPU of every main-model run (D-017 update). RUNBOOK documents the deployed-app `submit` flow, `run_exp1_prompt_level.py`, `run_exp2_h2_label_control.py` and `run_exp3_readout_stats.py`; README status updated. Lint clean; fast tests 106 passed, 1 failed: `test_h2_window_same_result_with_parallel_batches` needs process semaphores, which the agent sandbox blocks (it passed in GitHub CI on 39fbbce). Dead-code scan (vulture): only `subspaces.mean_difference_basis`, `jlens_wrapper.top_tokens` and `JSpace.dense` are unused and untested; left in place.
- 2026-11-27 (claude): With the user's OK: new `results/INDEX.md` (canonical run per reported number; superseded and failed runs; Modal run IDs are UTC). Deleted 11 interrupted/preempted H2 attempts (2026-11-10 to 11-12; config and metadata only, no outputs, referenced nowhere) locally, on the `neuro240-results` volume and in `results/.modal_pull.json`. Deleted the local `data/hf_home` weight cache (6.1 GB; nothing references it, weights are on the `neuro240-hf` volume and re-download to ~/.cache/huggingface for slow tests). PROGRESS.md cut to the current state (old session logs are in the tickets and git).
- 2026-11-28 (claude): Found while checking the prompt generator: three local prompt files are stale relative to their configs, generated before the D-020 knowledge filter was added (2026-11-10): `data/prompts/exp1_main_val.jsonl`, `exp1_main_test.jsonl` (Oct 28) and `exp2_main_test.jsonl` (Oct 26). No run has used them (no main-split runs exist). `make_prompts.py` must be rerun for them before the test-split runs (RUNBOOK §4–5 do this); the files in use (`exp1_prelim_val`, `exp2_main_val`, pilots) regenerate identically.

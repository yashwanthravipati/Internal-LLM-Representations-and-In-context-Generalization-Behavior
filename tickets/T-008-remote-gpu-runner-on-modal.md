---
id: T-008
title: Remote GPU runner on Modal
status: done
phase: 0
priority: P0
depends_on: [T-003, T-005]
owner: claude
estimate: S
tags: [infra, compute]
updated: 2026-11-29
---

# T-008 — Remote GPU runner on Modal

## Context
The student doesn't want experiments running on their MacBook, the agent sandbox can't use the Apple GPU or SSH, and course compute is still unknown (T-001). Every model stage in `docs/RUNBOOK.md` (knowledge filter, pilot, neutral reps, Exp 1–3 forward passes, J-space) therefore needs a remote GPU. The student chose Modal (D-017): per-second billing, no idle cost, HTTPS API, image built from `uv.lock`.

## Tasks
- [x] `scripts/modal_app.py`: runs any `scripts/*.py` command on a Modal GPU (`run_gpu`, default L4) or CPU container (`run_cpu`); image from `uv.lock` (same versions as local), local tree uploaded per launch.
- [x] Persistent volumes: `neuro240-results` (results/), `neuro240-cache` (data/cache/), `neuro240-hf` (HF_HOME).
- [x] Outputs come back: new/changed results files are pulled after each run (`::pull` for detached runs); files written elsewhere in the tree (e.g. `data/items/knowledge_<model>.parquet`) are kept under `_tree/` on the results volume and restored to their paths.
- [x] Traceability: the launcher passes the local git commit + dirty flag (`ICL_GIT_COMMIT`, `ICL_GIT_DIRTY`), which `io.git_state` records in `metadata.json`.
- [x] `modal` client in a `remote` dependency group (lock adds packages only; no existing pin changed). Makefile targets `remote`, `remote-cpu`, `remote-pull`. RUNBOOK and COMPUTE docs.
- [x] Student: create a Modal account and run `uv run --group remote modal token new` (done 2026-11-06).
- [x] First remote checks (cheap): `check_tokenization.py` on CPU (tests the `_tree/` round trip), then `smoke_test.py` on an L4 (throughput; fills the HF volume).

## Acceptance criteria
- [x] Unit tests for change detection, pull paths, command parsing and the git-state override pass (`tests/test_modal_app.py`, `tests/test_io.py`).
- [x] A real launch builds the image, runs `smoke_test.py` on CUDA, and records throughput in `docs/COMPUTE.md`.
- [x] A run's outputs (a results file + a `_tree/` file) appear locally after the pull.
- [x] `git.commit` is set in `metadata.json`: confirmed on 2026-11-10 (commit dc068df, `dirty: false`, `results/20261110-0511_t013_qwen3.5-2b-base_knowledge/metadata.json`).

## Outputs
- `scripts/modal_app.py`, `tests/test_modal_app.py`, `Makefile` (remote targets), `docs/RUNBOOK.md` §0b, `docs/COMPUTE.md` (Remote GPU), D-017.

## Notes & pitfalls
- Run analyses from inputs that share device and dtype. Modal GPU runs use bf16 and local CPU runs used fp32, so don't mix them in one analysis (D-017).
- Activation caches stay on the `neuro240-cache` volume. Analysis that reads them runs remotely with `--cpu`, or fetch one with `modal volume get`.
- Prompt sets are made locally (`make_prompts.py`, seconds, no model) and uploaded with the next launch. Running `make_prompts.py` remotely also works, because the generated file comes back via `_tree/`.
- Launching from the agent sandbox works: the client reads `~/.modal.toml` and goes through the sandbox's HTTP proxy. That needs the `modal[api-proxy-support]` extra (`python-socks`, `aiohttp-socks`), which the `remote` group installs. Without it the client reports "Could not connect to the Modal server" or "aiohttp-socks package is not installed".
- Not verified without an account: whether files uploaded with `add_local_dir` can be overwritten inside the container. `check_tokenization.py --cpu` tests this cheaply.

## References
- D-017; `docs/RUNBOOK.md` §0b; `docs/COMPUTE.md`; Modal docs: modal.com/docs

## Work log
<!-- Append dated entries: YYYY-MM-DD (who): what was done, decisions made (link docs/DECISIONS.md), where results live. -->
- 2026-11-06 (claude): Built `scripts/modal_app.py` (modal 1.6.3) + tests, `remote` dependency group, Makefile targets, docs; D-017. `ruff` clean; `pytest -m "not slow"`: 85 passed. Not yet launched on Modal: no account/token exists (`modal app list` → "Token missing"). Status `review` until the student has a token and the first two remote checks pass.
- 2026-11-06 (claude): Modal is now reachable from the sandbox. It needs the `modal[api-proxy-support]` extra (python-socks, aiohttp-socks) to go through the sandbox's HTTP proxy, so the `remote` group now pins that. The student authenticated (`~/.modal.toml`, workspace yashwanth-ravipati). Three launches followed:
  - **`check_tokenization.py --model Qwen/Qwen3.5-2B-Base` (CPU):** the image built in about 75 s on the first launch and is cached since. Both outputs came back, including the `_tree/` file `data/items/token_info_qwen3.5-2b-base.parquet`, which shows uploaded dirs are writable. They're identical to the local copies made 2026-10-26: the report is byte-identical, and the parquet's 2,634 rows are equal.
  - **`smoke_test.py` on an L4:** bf16 runs at 60 prompts/s at batch 16 but shows right-pad diff 0.25; fp32 runs at 19 prompts/s with diff 2e-5. Recorded in `docs/COMPUTE.md`; fp32 proposed in D-017.
  - **Open:** this project folder has no `.git` (`git rev-parse` fails), so every launch from here records `git.commit: null`. That needs fixing before runs that feed a report. Modal app runs: ap-2mmhhibJ8GJiM53LEUPRyQ (tokenization), ap-SMSKc4Y9VQE7g7JUs6JNme (bf16 smoke).
- 2026-11-09 (claude): The "no `.git`" problem is gone: the folder is a git repo (HEAD 1cdbeaf at the start of this session, remote on GitHub), and `git_env()` returns the commit. Two traceability fixes:
  - `.gitignore` used `results/*`, which only ignores top-level entries, so every file inside a run directory was untracked and the tree could never be clean. It is now `results/**` with markdown reports kept, matching the stated intent.
  - The dirty flag (`io.git_state`, `modal_app.git_env`) now ignores `results/`, so a report pulled from one run doesn't mark the next run's code as dirty. Test: `tests/test_io.py::test_git_state_dirty_ignores_run_outputs`.
  - Still to confirm on the next launch: `metadata.json` carries the commit and `dirty: false`. Status stays `review` until then.
- 2026-11-10 (claude): The T-013 launches record the launching commit and `dirty: false`, and the `_tree/` round trip returned `data/items/knowledge_qwen3.5-2b-base.parquet`. All criteria met; status → `done`. Operational note: L4 capacity can be unavailable for 25+ minutes; `NEURO240_GPU=A10G` worked immediately. Keep one GPU type across the runs that feed one analysis and record it.
- 2026-11-29 (claude): The student connected a new Modal account as profile/workspace `yravipati` (now active; `yashwanth-ravipati` kept). Checked from the sandbox with read-only calls: profile active, workspace empty (no volumes or apps). The Makefile now exports `MODAL_PROFILE ?= yravipati` so this project's launches go there whatever profile is active elsewhere. First launches rebuild the 2B neutral cache and the Exp 2 val activations (RUNBOOK §0b, D-017 update).
- 2026-11-29 (claude): Review A6/D (D-028): the image carries the git state of the code it runs (so `submit` records deploy-time state); the dirty flag covers only src, scripts, configs, pyproject.toml, uv.lock and tracked data/items; states stream to the cache's memmaps during the forward pass, so memory no longer grows with the prompt count; the HF commit of each loaded model is recorded. No runs.

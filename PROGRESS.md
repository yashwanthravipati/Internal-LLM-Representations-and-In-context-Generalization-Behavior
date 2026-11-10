# Progress report

_Last updated 2026-11-10. The tickets (`tickets/`, `python3 scripts/tickets.py list`) and
`docs/DECISIONS.md` hold the full detail; this page is the overview._

## Where things stand

The experimental infrastructure for all three experiments is built, unit-tested and
smoke-tested end to end on the 0.8B development model. **No real experiment has been run on the
main model (Qwen3.5-2B-Base), and there are no results yet.** Every number below comes from a
smoke test or a math check on the dev model, never from a hypothesis test.

## First main-model runs (2026-11-10)

Both ran on Qwen3.5-2B-Base on Modal (A10G, float32, clean commits recorded). The pilot is on the val split and exists to fix task parameters; it is not a hypothesis test.

**Knowledge check (T-013, `results/knowledge_check/REPORT_qwen3.5-2b-base.md`).** Question accuracy is 0.91 for Exp 1 categories, but the coded strict rule (every question right) passes only 61% of items and breaks two Exp 2 domains: 0 of 59 coastal countries pass, because one question is biased 6.2 nats toward " landlocked". The rule needs your decision (**D-020**, proposed). Nothing is filtered yet.

**Pilot (T-016, `results/pilot/REPORT.md`).**
- **Exp 2 works:** incongruent accuracy 0.68 in the main condition against 0.53 for the random-label control and 0.82 with an explicit rule. Most cues rise from chance at m = 2 to about 0.9 at m = 8. Parity is not learned.
- **Exp 1 has range across m** (0.50, 0.61, 0.89, 0.96 at m = 1, 2, 4, 8; arrow template) **but not yet across tasks:** with 4 prompts per task the task-level soft error has split-half reliability 0.06, a noise ceiling of ρ ≈ 0.24 for the primary statistic. The calibrated soft error reaches 0.24 (ceiling ≈ 0.48).

What stands between here and real results, in order:

1. **D-020:** the knowledge-filter pass rule.
2. **D-010:** template, m grid, label sets and prompts per task, given the pilot. The Exp 1 noise ceiling is the main issue.
3. **Neutral representations** (T-021), then **Experiment 1** (T-024), in `docs/RUNBOOK.md` order.

## Decisions and cleanup (2026-11-09)

**Signed off by you:**
- **D-016 (new entry) and D-005:** the Exp 1 primary statistic is Spearman ρ within m on soft error, with a noise ceiling, and the primary metrics are now locked. The code had cited D-016 since 2026-10-28 without a log entry. The entry records that the change followed 0.8B dev-model pilot data and came before any main-model data.
- **D-007:** all four Exp 2 domains kept. The thin cells (6 domestic birds, 8 Asia-landlocked countries) are a stated limitation, and results are reported per domain.
- **D-008, D-011, D-012, D-013, D-015:** accepted as proposed. D-012 still needs its variance re-check on 2B-Base.
- **T-001:** closed as `wontfix`. Deadlines and deliverable format are not tracked in this repo.
- **H3 baseline (D-018, T-035, done):** the shift score's incremental AUROC is now measured over a full baseline with neutral geometry, layer-0 geometry, word frequency and token count. Checked end to end on the 0.8B smoke runs (plumbing only).

**Tickets:** T-010, T-011, T-012, T-014 and T-015 are `done`. Your 50-item spot-check moved to its own ticket, T-017, so it no longer holds up the knowledge filter. If it changes items after runs exist, those runs must be redone.

**Fixes:**
- **`.gitignore`:** `results/*` only ignored top-level entries, so every file inside a run directory was untracked and the tree could never be clean. Run directories are now ignored except their markdown reports.
- **Dirty flag:** run metadata's `git.dirty` now ignores `results/`, so a report pulled from one run doesn't mark the next run as dirty.
- **PLAN matches the code** on the val/test split (D-009), the signal normalization tr(C_a) (D-013) and the concept-vector formula with the RMSNorm gain (also fixed in `CLAUDE.md` and `jacobian_lens.md`).
- **T-008:** the "no `.git`" blocker is gone. The recorded commit will be confirmed on the next Modal launch.

## Remote GPU runner on Modal (2026-11-06, T-008, D-017)

Model stages now run on a Modal cloud GPU instead of the laptop.

- **How:** `make remote CMD="scripts/<x>.py ..."`, with `make remote-cpu` for analysis on cached activations and `make remote-pull` after detached runs (`scripts/modal_app.py`).
- **Image and storage:** the image is built from `uv.lock`. Results, activation caches and model weights live on Modal volumes. Results, plus any files a run writes elsewhere, are pulled back to the same paths locally.
- **Traceability:** run metadata records the GPU and your local git commit and dirty flag.
- **Verified:** lint clean; fast tests pass. The token exists (workspace `yashwanth-ravipati`), and two launches ran on 2026-11-06: `check_tokenization.py` on CPU and `smoke_test.py` on an L4 (T-008 Work log). The connection was re-checked on 2026-11-09 with read-only calls.

## Done in this session (2026-10-27, no model runs)

### Figure pipeline (T-060)

Every report figure now comes from a script that reads saved run outputs. No figure is
hand-made or built in a notebook.

- **What was built:**
  - `scripts/make_figures.py`: 9 figure functions, covering the theory validations, Exp 1 (ρ by layer, scatter, learning curves), H2, H3, H4 and H5.
  - `figures/manifest.yaml`: maps each figure to the `results/<run_id>` directories it reads.
  - Each figure is written as PNG + PDF, plus a `.source.json` file recording the source run IDs and git commits.
- **Guardrail built in:** entries marked `status: smoke` go to the gitignored `figures/smoke/` with a diagonal "SMOKE TEST: NOT A RESULT" watermark, so they can't drift into the report (D-014). Entries whose runs don't exist yet print `PENDING`.
- **Shared style** (`src/icl_geometry/plotting.py`): fixed colors per role (cued/uncued, conditions, representations, models), and layers on a normalized depth axis (0–100).
- **Verified:**
  - All 9 figures render from the 0.8B smoke runs, and I checked them for layout problems.
  - `tests/test_figures.py` renders every figure from synthetic run directories, so CI covers it without real data.
- **Your step:** after the real runs, paste their run paths into `figures/manifest.yaml` and run `make figures`.

### Theory vs simulation on real LLM states (T-023)

- **What it does:** `scripts/validate_theory_neutral.py` compares the Sorscher Eq. 1 prediction with Monte Carlo prototype and exemplar learners. It uses cached neutral item representations and runs no model.
- **Dev-model math check** (0.8B; `results/20261027-1509_t023_qwen3.5-0.8b_dev/`; not a result). Setup: 300 category pairs × 5 depths × m ∈ {1, 2, 4, 8}.
  - Theory and simulation agree well: Spearman ρ 0.85–0.99 and mean absolute gap 0.028.
  - At the embeddings, the theory underestimates error by 0.01–0.04.
  - At later layers with m = 1–2, it overestimates by 0.01–0.04.
  - For m ≥ 4 the gap is at most 0.015.
  - So the port of the theory behaves sensibly on real LLM geometry, not only on synthetic Gaussians.
- **Next:** rerun on 2B-Base once its neutral cache exists.

### Exp 2 controls and robustness (T-034, code only)

- **What was built:**
  - `src/icl_geometry/analysis/robustness.py`, `scripts/run_exp2_robustness.py` and `tests/test_robustness.py`.
  - The script produces `ROBUSTNESS.md`: a table of claims (H2 ΔSNR_cued, H2 selectivity, H3 shift AUROC) × variations, with each cell marked holds / weakens / fails / n/a.
  - Variations covered: label set, label mapping (counterbalancing), demo order, template, m, single carriers instead of the carrier mean (D-011), and outlier handling (D-012).
- **New permutation null** for ΔSNR: main/random-label assignments are shuffled within each group.
- **Classification rules** are proposed in **D-015** and need your sign-off.
- **Tests:** a planted effect present only for label_map 0 is classified correctly.
- **Smoke run:** `results/20261027-1510_exp2robust_qwen3.5-0.8b_smoke/` (plumbing only).
- **Still needs model runs:** the second-model-size check.

### Reproducibility (part of T-063)

- **`.github/workflows/tests.yml`:** runs lint, fast tests and the ticket check on every push or PR. It hasn't run on GitHub yet: it's uncommitted, and pushing workflow files may need a token with the `workflow` scope.
- **`Makefile`:** shortcuts for every RUNBOOK stage (`make help`). Targets that need a model are marked.

### Fixes and doc cleanup

- **Bug fixed:** `RunConfig.from_yaml` nested `extra` inside `extra` when it reloaded a saved run config. As a result, scripts that re-read a run's config couldn't see options such as `eval_split`, and `check_integrity.py` silently ignored `limit`. A regression test is in `tests/test_io.py`.
- **New option:** `scripts/run_exp1_analysis.py` takes `--desc` (e.g. `smoke`). I ran it on the cached 0.8B pilot data as a plumbing check: `results/20261027-1507_exp1_qwen3.5-0.8b_smoke/`.
- **Doc updates:**
  - `docs/RUNBOOK.md` covers the new scripts.
  - `CLAUDE.md` no longer says the package is "not created yet", and describes the plain J-lens fits now used (D-003).
  - D-007 now lists dax/mip instead of dax/wug.

### Verification

- `ruff check src scripts tests`: clean.
- `pytest -m "not slow"`: 74 passed.
- `python3 scripts/tickets.py check`: ok (36 tickets).

## Things that need your judgment

**Decisions waiting on you:**
- D-010 (template, m grid, label sets), after the 2B-Base pilot;
- the item spot-check (T-017);
- D-012's variance re-check on 2B-Base, once the neutral cache exists.

**PLAN vs code:** no known disagreements remain. Resolved on 2026-11-09: the split wording, the signal normalization and the concept-vector formula; the decoder, the H5 representation list, mixed effects and the Exp 2 m grid (PLAN updated to the code, D-019); the H3 baseline (T-035, D-018); the missing git commit in run metadata.

**Other notes:**
- The robustness script's H2 layer is selected on val as the maximum ΔSNR_cued at `query_item`, and on smoke data that was the last state. It isn't circular (it's the query position, not the decision readout), but you may prefer to pass `--h2-layer` or restrict selection to middle layers. If so, log it in D-015.
- The linear-SVM learning rule (an optional part of T-023) is not implemented.

## What runs where

| Needs | Stages |
|---|---|
| Nothing (CPU, seconds to minutes) | `make test`, `make figures`, `make theory-synthetic`, `make theory-neutral` (after neutral cache), all `exp2-*` analysis on cached activations |
| Model forward passes (GPU/MPS recommended) | knowledge filter (T-013), pilot (T-016), neutral reps (T-021), Exp 1/2 behavior + activation runs, H4 readout, H5 J-space (gradient pursuit) |
| Infeasible on CPU | fitting our own lens (T-045, contingency only) |

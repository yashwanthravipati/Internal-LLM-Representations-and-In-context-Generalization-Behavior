# Progress report

_Last updated 2026-11-13. The tickets (`tickets/`, `python3 scripts/tickets.py list`) and
`docs/DECISIONS.md` hold the full detail; this page is the overview._

## Where things stand

The infrastructure for all three experiments is built, unit-tested and smoke-tested on the 0.8B
development model. On the main model (Qwen3.5-2B-Base), Exp 1, the Exp 2 representational test
(H2) and the J-lens readout (H4) have **preliminary results on the validation split only** (next
section). **No test-split data exists, so there is no confirmatory result yet.** H3 (shift
predicts accuracy) and H5 (J-space vs matched baselines) have only run as 0.8B smoke tests.

**Current focus (2026-11-13): no new runs.** The test-split runs wait on your sign-off of D-010 and D-021.

## Main-model results so far (2026-11-10 to 11-12)

Everything below is Qwen3.5-2B-Base on Modal (A10G, float32, clean commits recorded), **validation split only**. The Exp 1 and Exp 2 numbers are **preliminary and exploratory**: layers were chosen and evaluated on the same split, and the test split has not been run.

| What | Result | Source |
|---|---|---|
| Knowledge filter (D-020) | 85% of Exp 1 items pass (≥ 10 of 12 questions); Exp 2 cells keep 9–27 items | `results/knowledge_check/REPORT_qwen3.5-2b-base.md` |
| Pilot behavior | Exp 2 incongruent accuracy 0.68 vs 0.53 random-label control; Exp 1 accuracy 0.50 / 0.61 / 0.89 / 0.96 at m = 1 / 2 / 4 / 8 | `results/pilot/REPORT.md` |
| Neutral representations | 31 categories decodable at 0.94 from layer 3 on; top dimension ≤ 3.4% of variance | `results/neutral_reps/qwen3.5-2b-base/REPORT.md` |
| Theory vs simulation | Eq. 1 matches a simulated prototype learner on 2B-Base geometry, MAE 0.032 | `results/20261110-1806_t023_qwen3.5-2b-base_theory-vs-mc` |
| Exp 1, preliminary | Theory error vs LLM soft error within m: ρ = 0.25 [0.13, 0.36], ceiling 0.67, null 95th percentile 0.04 | `results/20261110-1836_exp1_qwen3.5-2b-base_prelim-soft` |
| Exp 2, preliminary | Cue-specific geometry appears at the decision position (layers 15–19: cued ΔSNR +0.034, permutation p 0.005; cued − uncued +0.016, p 0.01), not at the query item in layers 5–14 (0.000, p 0.52) | `results/20261112-0048_exp2h2_qwen3.5-2b-base_h2` |
| Exp 1, prompt level (T-025) | The LLM's margin tracks a prototype learner run on the prompt's own demos: ρ = 0.13 [0.10, 0.16] within m, 0.09 within task; the whole-category centroid adds nothing beyond it | `results/20261110-2003_exp1prompt_qwen3.5-2b-base_prompt-level` |
| J-lens readout (H4, T-041) | A stated rule is readable at the decision position (+0.11); an inferred rule is not (+0.0005 vs +0.0019 random-label control) | `results/20261110-1958_exp3readout_qwen3.5-2b-base_jlens` |

**What the Exp 1 and Exp 2 results say, and their limits:**
- **Exp 1.** Geometry does predict which category pairs are harder, well above chance, at every layer from 5 up. But centroid distance alone does as well as the full theory (ρ = 0.28), the theory adds almost nothing over relatedness and frequency (R² gain 0.009 [−0.003, 0.023]), and the model makes far more errors than the theory predicts (0.39 vs 0.10 at m = 2). The model is not behaving like a prototype learner on its own representations at small m.
- **Exp 2.** The model follows the demonstrated grouping (0.65 vs 0.48 control). Relative to the random-label control, the query item's representation does not change in layers 5–14 (ΔSNR_cued +0.000 [−0.001, 0.001], permutation p 0.52). At the decision position in layers 15–19 the cued attribute gains (+0.034, p 0.005), and gains more than the uncued one (cued − uncued +0.016 [0.009, 0.021], p 0.01). Subtracting the mean state of prompts with the same predicted label leaves the cued gain (+0.037, p 0.005), so it is not just the label word, but it cannot be separated from the model's decision (`results/20261112-0306_exp2h2label_qwen3.5-2b-base_label-control`). That favours selection at the readout (H2b) over a representational shift (H2a), with the caveat that upper-layer decision states are close to the output.

**Known caveats (fixes need a run, deferred for now):**
- **H2 bootstrap intervals are biased upward.** Resampling query items with repeats shrinks within-class spread, which inflates SNR-type statistics. The decision ΔSNR_cued interval [0.032, 0.045] sits mostly above its estimate (0.034), and the raw ΔSNR_uncued interval in the label-control run [0.018, 0.030] misses its estimate (0.0175). The H2 claims rest on the permutation tests; the midterm says so. A bias-corrected interval is T-036, to land before the test-split H2 run.
- **Modal thread caps unverified.** `a52a764` caps math-library threads at the reserved cores, which should remove the 87-minute first layer profile in the last H2 run. Nothing has run on Modal since. The T-036 rerun is the check.

## Next steps (updated 2026-11-13, most valuable first)

Done from the earlier list: the prompt-level test (T-025), the J-lens readout with intervals (T-041, `496f096`), the Exp 2 window statistics (D-021, T-032) and the H2 label control. Long Modal jobs now go through `modal run scripts/modal_app.py::submit` on a deployed app (see the docstring of `scripts/modal_app.py`); `modal run` clients that lose their connection get the job cancelled.

1. **Yours:** confirm D-010 and D-021 before the test-split runs; the item spot-check (T-017).
2. **Bias-corrected H2 intervals (T-036),** which also checks the Modal thread caps. Before the test-split H2 run.
3. **Exp 1 and Exp 2 on the test split, then H3 (T-024, T-030, T-033).** The pre-specified tests, with the layer windows fixed from val.
4. **Explain the Exp 1 gap.** A prototype learner on neutral reps is 96–98% correct on the same prompts; the model is 61–86%. Next check: demo and query reps *in context* instead of neutral (needs demo-position activations, T-020).
5. **H4 copying control.** A stated-rule control that names the attribute but not its values, so the stated-rule readout can't come from copying.
6. **J-space geometry vs matched baselines (H5, T-042/T-043).** The last part of the lens extension.
7. **Causal check (T-044, stretch)** and **second model size (T-051, stretch).**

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
- D-010 (template, m grid, label sets, prompts per task) and D-021 (H2 layer windows), both before the test-split runs;
- the item spot-check (T-017).

D-012's variance re-check on 2B-Base is done (2026-11-10: top-1 dimension ≤ 3.4% of variance at every layer).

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

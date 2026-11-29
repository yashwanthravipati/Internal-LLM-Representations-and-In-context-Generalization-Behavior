# Follow-up review of the D-028 fixes (commit 60e1949, 2026-11-29)

This checks the fixes for `docs/REVIEW_2026-11-29_pre-run.md` and looks for new bugs. Nothing in
the repo was changed except this file. `docs/` is outside the dirty-flag pathspec, so this
file doesn't affect runs.

**Status (2026-11-29): every item in sections 1-3 is fixed, the design notes are recorded; see
the "Second review" part of D-028 in `docs/DECISIONS.md`. Kept as the record behind it.**

**Verdict.** Almost every item in the first review is fixed correctly, and the nulls are
calibrated in simulation. Four things remain:
- Three small fixes are needed before the val runs (section 1).
- The confirmatory runner's guards check that a setting is present, not that it has the frozen
  value (section 2). Fix this before the test split.
- A BFGS warning could wrongly block P6 (section 2).
- The rest is secondary-analysis cleanup (section 3).

Tests: 210 pass. The one sandbox-only loky test was deselected. Lint is clean.

Evidence tags:
- **[executed]:** confirmed by running code.
- **[read]:** found by reading the code.

---

## 1. Fix before the val runs (small; they affect what the runs record)

### 1a. The model revision is always `null` [executed]
- **Where:** `src/icl_geometry/models/loading.py:80` reads `model.config._commit_hash`. The
  locked transformers 5.20.2 discards that field (`configuration_utils.py:486`, "not used
  anymore").
- **Effect:**
  - Run with a fake hub cache, `metadata.json` gets `"model_revisions": {"<id>": null}`.
  - `null` looks like a recorded value, so nobody would notice.
  - No test covers this.
- **Fix:**
  - Resolve the sha first, with `huggingface_hub` (snapshot of the cached repo) or
    `transformers.utils.hub` (returned the right sha in the test). Pass `revision=sha` to both
    the model and tokenizer `from_pretrained` calls, and record it.
  - Also write it into the neutral cache's `meta.json`. `run_neutral.py` doesn't use
    `io.Run`, so it records no revision today.
  - Record the lens files' revision too (`hf_hub_download` has none).
  - Add a test against a fake hub cache that asserts the sha is not None.

### 1b. `compare_behavior.py` passes in two failure cases [executed]
- **Problem 1:** when one run lacks the calibration columns, `cf_margin`/`cf_label_mass`
  are skipped (`:38-39`, `continue`) and the check passes.
- **Problem 2:** ±inf in the same row of both runs gives a NaN difference. `NaN > limit` is
  False, so it passes.
- **Why it matters now:** the step-1 preflight relies on this script.
- **Fix:** fail when the two runs' `COLUMNS` differ, and fail on any non-finite value, not
  just NaN.
- (NaN, partial overlap, no overlap, duplicate ids and a 0.05 calibration shift already fail
  correctly.)

### 1c. fp16 overflow is counted, but the cache is still accepted [executed]
- **Where:** `scoring.py:225-228`, `run_behavior.py:101-104`.
- **What happens:**
  - Out-of-range states are stored as inf in a finalized cache with `status: ok`.
  - The count lives only in that run's metadata.
  - A later run that reuses the cache prints "matches; scoring behavior only", and analyses
    then read inf.
- **Likely real case:** the first demo's state at token 0 (the attention sink) in
  ~17-21% of contexts. Sink-position activations are the largest in Qwen-type models.
- **Fix:**
  - Write the overflow counts into a `meta.json` inside the cache, and have `cache_matches`
    and the loaders refuse (or warn loudly) when they are non-zero.
  - Add to RUNBOOK step 1: check that the repro run's `fp16_overflow` is `{}` before the main
    val run. The repro run is the first to write demo states.

### Low, latent (fix when convenient)
- **`io.py:299`:** `ActivationWriter.allocate` sets `written[:] = True` up front, so
  `close()`'s "rows never written" guard no longer protects streamed positions. Today it is
  safe: crashes leave only `<hash>.partial`, and the rerun rebuilt an identical cache
  [executed]. A future skipped batch would finalize zero rows silently. Mark rows written
  per batch.
- **`run_behavior.py:80-87`:** the cache key is the prompt hash only, with no dtype, revision
  or format version.
  - On the old workspace, the pre-fix `exp2_main_val` cache (same hash, no `pos` column) would
    be reused.
  - The new workspace is empty, so this only matters there.
  - Fix: save a cache `meta.json` and check it in `cache_matches`. It can share the file with
    1c.

---

## 2. Fix before the test split (the confirmatory runner and P6)

### 2a. The runner checks that settings are present, not their frozen values [executed]
Each case below was run through `run_confirmatory.py` with fake run folders and passed as
CONFIRMATORY:

| Test | Where | Passes today | Should require |
|---|---|---|---|
| P4 | `run_confirmatory.py:95` | `--equivalence-delta 10` (any non-None δ), so equivalence is trivially "shown" | δ = 0.25 × the val run's decision-window `h2_delta_snr_cued` (within rounding) |
| P3/P4 | `:97` | `--groups-from <a test run>` keeps all 24 groups | `prompt_splits(config(groups_from).prompt_set) == {"val"}` |
| P6-A | `:126` | `--select-from <another test run>`, so layers are chosen on test | the select-from run is on val, and evaluated `full` at every state |
| P1 | `:62-70` | `--error error`, no `--knowledge`, the 0.8B model, `n_perm` = 5 | `soft_error`, `knowledge == qwen3.5-2b-base`, `Qwen/Qwen3.5-2B-Base`, `n_perm` ≥ a minimum |
| P2 | `check_p2` | any `n_perm` (a power loss only) | `n_perm` ≥ a minimum |

**Fix:** a frozen `configs/confirmatory.yaml`, written at the D-023 freeze, holding:
- the val run ids;
- δ;
- the P1 layer;
- the P6 method and representation.

The runner then checks every input against it, and refuses any run that isn't a descendant of
those val runs. This also prevents running both P6-A and P6-B on test and keeping the better
one.

### 2b. A BFGS warning can wrongly block P6-B [executed]
- **Where:**
  - `analysis/sequence_theory.py:99-100` records `res.success`.
  - `run_exp1_sequence_theory.py:142` puts the val fits into `converged`.
  - `run_confirmatory.py:123` refuses P6 if any value is False.
- **Problem:**
  - BFGS returns `success=False` ("precision loss") at the optimum.
  - On midterm val, 2 of 30 category-bootstrap refits of theory + order reported False, with
    max|grad| of 1.5e-5 and 1.5e-4.
  - With four val fits checked, a false refusal is plausible (roughly 1 in 4), and it would
    surface only after the test data exist.
- **Related:**
  - Refits flagged as failed still enter the parameter CIs (`:180-187`).
  - The `cv_predict` fold fits aren't tracked.
  - A summary with no `converged` key passes, because `all({}.values())` is True.
- **Fix:**
  - Count a fit as converged if `res.success` or max|grad| is below a tolerance (e.g. 1e-3 ×
    n). Alternatively, fit with Newton/IRLS or statsmodels Probit.
  - Drop failed refits from the CIs, as `clustered_logit` does.
  - Require `converged` to be non-empty.

### 2c. Smaller runner and procedure gaps
- **Unpaired twins dropped silently [executed]:** a main row with no twin is left out of the
  pairs and keeps its label in every draw (`robustness.py:118-133`).
  - This is conservative, not anti-conservative.
  - Real sets pair fully: test 3,072/3,072, val 2,816/2,816.
  - Fix: `check_h2` should require n_twins = #main = #random_label, or `twin_pairs` should
    raise.
- **Crashes and NaNs [executed]:**
  - A missing decision row in `h2_windows.csv` raises `IndexError` (`:165`) instead of
    listing a problem.
  - NaN CIs pass for P3 (a `--no-jackknife` run) and for P2.
  - Fix: check that the CIs are finite.
- **The documented P6-A command would be refused [read]:**
  - `run_exp1_lens_geometry.py:73` defaults to `--n-boot 500`; the runner requires ≥ 2,000.
  - The RUNBOOK §4c P6-A line also omits `$M` and `$K`.
  - Fix: default to 2,000, and fix the line.
- **B7 sources unchecked [read]:** `--layer-from`, `--state-from` and `--select-from` don't
  check that the source run is a val run of the same model. Low; it would be covered by the
  frozen config in 2a for anything primary.

---

## 3. Fix before reporting the secondary results

- **Robustness table, wrong groups [executed group count]:** `run_exp2_robustness.py`
  averages over all 24 test groups, while P3/P4 use the 22 val groups (`--groups-from`). The
  "all" row and `ref_sign` therefore differ from the confirmatory estimate. Add `--groups-from`.
- **Robustness transforms fitted at the wrong layer [read]:**
  - `transform_variants` is fitted on the H3-layer query states (`run_exp2_robustness.py:88`)
    and applied to all 10 query states and all 5 decision states (`robustness.py:493`).
  - So "standardized" decision selectivity is divided by another layer's and position's SD,
    and drop-top5 removes dimensions chosen elsewhere.
  - Fix: fit per (position, state) on that array's val main rows.
- **`prompt_level.py:72`:** the exemplar margin `(db - da) / (db + da)` is NaN when the query
  equals the nearest exemplar of both classes, e.g. all-zero sparse J-space codes
  [executed]. Add an epsilon, as `_unit_margin` now has.
- **D-015 not amended [read]:**
  - D-015 still says "95% bootstrap CI" and "fewer than 20 valid bootstrap draws".
  - The table now uses a 20-block grouped jackknife with z = 1.96, not D-027's
    leave-one-item-out. A t(19) quantile would be about 6% wider.
  - Amend D-015, or switch to the t quantile.

## Design notes (no change needed; know them when writing up)
- **m = 4 sequences:** with 12 demo sets and one shared list, every m = 4 task in val *and*
  test uses the same 3 complement pairs of label sequences. Seed 1 is used for both, so the
  sets are identical; none is fully alternating or blocked. The m = 4 results generalise over
  those three sequences only (accepted in D-028).
- **`swapped_cue` sequences differ:** a `swapped_cue` twin's label sequence always differs from
  its target's (0 of 720 share one), because the labelling changes. Whether the last demo
  carries the target's correct label is roughly balanced over the four combinations
  (192/184/178/166). Keep this in mind when reading "other cue" patching effects.

---

## Verified fixed (no action)

**A, stimuli and run hygiene:**
- **A1 [executed]:** in `exp1_main_val`, `exp1_main_test` and `exp1_main_test_io`, every task
  direction has the identical (m = 2 sequence × correct label word) table:
  - 2 prompts per alternating or blocked × continues/breaks × word cell, 4 per "other" × word.
  - Both split halves have the same mix.
- **A2 [executed]:** no item string, demo or query, appears in any val set and any test set.
  All 10 prompt files on disk regenerate exactly from their configs. `exp2_main_val`
  (28412d6c97ea) and `exp1_prelim_val` (6b8a88b2c4b1) still match the midterm runs, so the
  preflight comparisons are valid.
- **A3 [executed]:**
  - No-demo prompts read `Next line:\n{item} ->`. Their query states equal the fourth
    carrier's neutral states exactly (60 items, 28 multi-token).
  - `demo_index.pos` is each demo's last subtoken (500/500).
  - The in-context token-0 split matches an independent computation.
- **A4 [read]:**
  - In RUNBOOK §4b-§4c, every remote input is produced earlier on the same volumes.
  - The local steps read only pulled runs.
  - The only midterm ids left are the two preflight references, both present locally with
    matching hashes.
- **A5 [executed]:** every consumer uses `find_neutral_cache`, and no "last one" lookup
  remains.
- **A6 [executed]:**
  - io.py and modal_app.py share `local_git_state`.
  - Untracked files in `data/items` and `tickets` don't trip the flag; one in `src` does.
  - The image carries the deploy-time commit.
  - The `make remote*` targets expand correctly.

**B, primary statistics:**
- **B1 [executed]:**
  - The twin swap uses the observed statistic, and n_perm defaults to 2,000.
  - Under H0 on the real val design it rejects 5.3% at .05 and 1.0% at .01. The old group
    null rejected 0%, and its power was 0% vs 12.7% for the twin null on a small planted
    effect.
  - `--groups-from` keeps the 22 val groups (8,448 of 9,216 test prompts).
- **B2 [executed]:**
  - One π per draw across both m.
  - 5.25% / 1.0% under H0 with category effects. The old task-shuffle null rejected 35%.
- **B3 (what works) [executed]:**
  - Holm always runs over six, and a missing test or NaN counts as p = 1.
  - Rejection is at adjusted p ≤ α, and bootstrap p is (1 + k)/(1 + n).
  - P2 has its category-bootstrap CI, and P4 reports the 90% CI.
  - Every key read matches its producer.
- **P2 [executed]:** within-task permutation 4.4% at .05 under H0 with category and
  label-word effects on the real m = 2 test design.
- **B4 [executed]:** `full` is evaluated at every state like P1, with the same draws for the
  CI and p.
- **B5 [read]:** order-alone has the same order terms and label intercepts, everything is
  fitted on val, the gain is per prompt on test, and n_boot = 2,000.
- **P5 [read]:** val features are cross-fitted (GroupKFold over query items), and axes are
  fitted on val only.
- **B7 [read]:** the fixed-layer and state flags bypass selection, and the split-mixing guards
  are present in every Exp 1 script that pools behavior.

**C, secondary analyses:**
- **C1/C2 [executed]:**
  - All 720 other-cue sources share the target's demos, order and query, and their correct
    label is the target's incorrect one (720/720).
  - `recovery`, `source_accuracy` and `follows_source` match hand computation.
  - State L transplants the answer; L−1 doesn't.
  - `swapped_cue` draws no random numbers, so the other conditions are unchanged.
- **C4 [executed]:**
  - The pair-clustered SE equals statsmodels `cov_type='cluster'` exactly.
  - The category bootstrap covers 0.90 under category-structured H0, against 0.50 for pair
    clusters.
  - The midterm fit and all 300 bootstrap refits converge.
  - The tests catch the wrong bootstraps.
- **C5 [read/executed]:** H3 cross-fitting is right. The equal-P check doesn't touch the P1
  values. `_unit_margin` is safe with its 1e-12 epsilon.

**D, run logistics:**
- **Scoring [executed]:** on a tiny Llama/GPT-2 and a tiny Qwen3.5 with the real tokenizer,
  112 real prompts of every condition and template, at batch sizes 1/4/5/16, all behavior
  columns equal the old code within 1e-6, with identical `correct` flags.
- **Calibration dedup [executed]:** maps back exactly.
- **Context key [executed]:** now includes labels (the old code mislabelled 5 of 5
  shared-context prompts).
- **Streaming caches [executed]:**
  - Bit-identical to the old path, and nothing builds up in RAM.
  - A positions-only config works.
  - Non-finite values raise and leave no cache.
  - The cache check runs before the forward pass.
- **Docs [read/executed]:** documented cache sizes (30 / 33 / 80 GB) match a computation
  (30.2 / 32.5 / 79.4 GB). RUNBOOK §5 uses `make remote`.

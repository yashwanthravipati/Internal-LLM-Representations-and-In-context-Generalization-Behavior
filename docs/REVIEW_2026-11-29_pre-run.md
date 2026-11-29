# Pre-run code review (2026-11-29)

Review of the code and prompt sets before the 2B val runs and the test split (RUNBOOK §0b, §4b,
§4c; D-023). Read-only review: nothing in the repo was changed except this file.

**Status (2026-11-29): every item below is fixed; see D-028 in `docs/DECISIONS.md` for what
changed and the student's choices (48 prompts per task, P6-B against order alone, val items
dropped from test, a clustered logistic model). Kept as the record behind D-028.**

**Verdict.** The model-facing code is sound. Positions, padding, demo-state sharing, row
alignment, scoring, patching state indices and lens conventions were all checked by running them
on a tiny random Qwen3.5 with the real tokenizer. Every prompt file regenerates exactly from its
config. 192 of 193 tests pass; the one failure,
`test_h2_window_same_result_with_parallel_batches`, is the sandbox blocking joblib's process pool,
not a code bug. Lint is clean.

The problems are in the **stimulus design**, the **split hygiene**, and several **pre-registered
statistics**. Section A needs fixing before any paid val run. Section B needs fixing before the
test split; those items change D-016, D-021 or D-023, so each needs a DECISIONS entry first.

Evidence tags:
- **[verified]:** re-checked by the reviewing session by running code.
- **[executed]:** a review agent ran code to confirm it.
- **[read]:** found by reading the code.

---

## A. Fix before the 2B val runs (these get baked into paid runs)

### A1. The "balanced" Exp 1 order design ties the demo pattern to the label set and map, and so to the label word [verified]
- **Where:** `src/icl_geometry/tasks/prompts.py:247-278` (slot index `combo * half + ds // 2` into one permuted list) and `balanced_patterns` (`:181-194`).
- **Problem:** each (label_set, label_map) combo gets a random subset of the complement-closed pattern list. The pattern is therefore confounded with which label token is correct.
- **On `exp1_main_val.jsonl`, m = 2 (same in test):**
  - Alternating prompts: 5,580 with label_map 0 vs 1,860 with label_map 1.
  - Correct label is foo/zip in 25% of alternating-breaks prompts vs 75% of alternating-continues.
  - Blocked: 67% (breaks) vs 33% (continues).
  - Per label word, alternating-continues is 50% foo / 0% bar.
  - "Other" prompts are 83% zip/zap.
  - The two directions of a pair see different (sequence, correct label) multisets.
- **Why it matters:** the midterm val run has strong label-word priors (m = 2: bar 0.71 vs foo 0.52; blocked-breaks: bar 0.88 vs foo 0.38).
  - Feeding the midterm cell accuracies through the new composition inflates P2's expected value by about +0.04 to +0.08 [executed].
  - It breaks the exchangeability that P2's within-task permutation assumes.
  - It confounds the order terms with the label intercepts in method B (P6) and the GLMM (T-100).
  - The pooled share of the first label is 50/50 for breaks vs continues only by luck of seed 1; seed 3 gives 0.8 vs 0.2 [executed].
- **Fix:** every label combo uses the same complement-closed pattern list, i.e. index by `ds // 2` (and order), not by `combo`.
- **Catch:** at m = 2 there are exactly 3 complement pairs (alternating, blocked, other). Slots per combo must be a multiple of 3 for every pattern to appear under every label combo.
  - 8 demo sets give 4 slots per combo, which can't balance.
  - Options: 12 demo sets (48 prompts per task direction, +50% prompts, still ~30-40 min of A10G), or 6 (24 prompts, lower reliability).
  - This is a D-010 amendment, so it is the student's call.
  - Then regenerate `exp1_main_val`, `exp1_main_test` and `exp1_main_test_io`, and add a test that the (pattern × label word) table is balanced per task direction.

### A2. Val/test split leaks through the confidence filter [verified]
- **Where:** `prompts.py:328-329` runs `assign_splits` after `_filter_conf`, so an item's split depends on the confidence setting.
- **Configs:** `configs/prompts/nodemo_val.yaml` and `exp2_fixedctx_val.yaml` lack `min_confidence_by_domain: {animals: medium}`, which `exp2_main_{val,test}.yaml` have.
- **Result:**
  - `gorilla` is in `exp2_fixedctx_val` and `nodemo_val`, and also in `exp2_main_test`.
  - Six `exp2_main_val` animals are missing from `nodemo_val`: parakeet, pigeon, kingfisher, turkey, lovebird, poodle.
  - Across experiments: `chicken` is in every Exp 1 val set and in `exp2_main_test`; `rhino`, `pear`, `pudding` and `kingfisher` are in Exp 2 val sets and Exp 1 test sets.
- **Fix:**
  - Add the override to both configs and regenerate them (no runs on them yet).
  - Better: split before filtering, so the split never depends on a filter.
  - Decide the policy for items shared between the Exp 1 and Exp 2 banks.
  - Add a test that no item string appears in both a val and a test prompt set.

### A3. No-demo prompts put the item at token 0 [verified]
- **Where:** `nodemo_val` prompts are literally `"dog ->"`. Qwen has no BOS token, so token 0 is the attention-sink position that D-011 forbids for neutral states.
- **Effect:** the no-demo baseline (the Kirsanov comparison, T-027) mixes "no demos" with "no preceding context". 71 of 419 query items have their last subtoken at token 0 [executed].
- **Related:** in the arrow template the first demo item also has no preceding context. Its last subtoken is token 0 in 16.8% of `exp1_main_val` contexts (18.5% in test) [executed].
- **Fix:**
  - Give no-demo prompts a neutral prefix (e.g. `"Next line:\n{item} ->"`, the D-011 carrier) before running `nodemo_val`.
  - Store each demo state's token position in `demo_index.parquet`, so the in-context learners can test or exclude k = 0.

### A4. The new Modal workspace starts empty, so the runbook's order of operations breaks [verified]
- **Background:** `make remote*` now targets workspace `yravipati`, whose volumes are empty. Remote analyses only see runs that exist on the new results volume, and nothing uploads local `results/` (`modal_app.py` `UPLOAD` list).
- **Problem:** RUNBOOK §4b's `run_exp1_incontext.py --neutral-prompt-level results/<T-025 run>` points at the midterm run, which is on the old volume and on the old prompt set. The script will exit with "does not cover these prompts".
- **Fix:** make the order explicit in §4b:
  1. `run_neutral`.
  2. `run_exp1_analysis` (val → val) and `run_exp1_prompt_level` on the new `exp1_main_val` run.
  3. Only then incontext, order, sequence theory, GLMM, lens geometry and human geometry.
  4. Run anything later read remotely with `make remote-cpu`, not on the laptop.

### A5. Neutral-cache lookup picks the alphabetically last hash [read]
- **Where:** `analysis/exp2.py:131` (`neutral_lookup`) and `scripts/run_exp1_analysis.py:65` use `sorted(glob("neutral_*"))[-1]`.
- **Why it matters now:** T-017 runs first. If it changes any item, a second neutral cache with a new hash appears, and the lookup can silently use the stale one.
- **Fix:** resolve the path with `run_neutral.neutral_cache_dir(model, items)`, or assert there is exactly one cache.

### A6. Commit, then launch [verified]
- **Uncommitted:** about 2,200 lines (patching, confirmatory, GLMM, THINGS, intervals, D-026/D-027, three tickets).
- **Dirty-flag pathspec:** `io.py:26` and `modal_app.py:172` cover the whole repo except `results/`. So a ticket edit between commit and launch, or a pulled untracked file (`data/items/knowledge_qwen3.5-9b-base.parquet`, `token_info_*.parquet`), records `dirty: true`. D-023 requires `dirty: false` for the test runs.
- **Fix:** narrow the pathspec to `src scripts configs pyproject.toml uv.lock data/items` in both places, or adopt "commit immediately before launch, touch nothing until it starts".
- **`submit`** (`modal_app.py:245`) records the git state at submit time, while the deployed image runs the code from deploy time. Bake `git_env()` in at deploy.

---

## B. Fix before the test split (the pre-registered family; each needs a DECISIONS entry)

### B1. P3/P4 permutation null ignores the main/control twin pairing [verified]
- **Where:** `src/icl_geometry/analysis/robustness.py:232-239` (`h2_window`). Same pattern in `delta_snr_permutation_null` (`:108-123`).
- **Problem:** the null shuffles condition labels over all rows of a group. But every main prompt has a random-label twin with the same query item, demos and order (3,072 exact pairs in `exp2_main_test` [verified]), so item effects cancel in the observed statistic and not in the shuffles.
- **Evidence:**
  - On the val run, the query-window null's 95th percentile is 0.021, against an interval of ±0.0014.
  - In simulation the within-group null was about 5× wider than the true sampling SD; a within-twin swap matched it [executed].
- **Why it matters:** P3 on val had p = 0.00995, and Holm's smallest threshold with six tests is 0.0083.
- **Fix:** swap main ↔ random_label within each twin with probability ½. Twin key: (domain, cued_attr, m, label_set, label_map, demo_set, order, query_item).
- **Also fix:** the permutation resolution. `run_exp2_h2.py` defaults to `--n-perm 200`, so p ≥ 0.005. Fix n_perm in D-023 (≥ 1,000).
  - First time the T-036 val rerun: the jackknife adds 163 evaluations on test, and one Modal launch times out at 6 h.

### B2. P1 permutation null ignores the category structure (anti-conservative) [executed on saved midterm tasks]
- **Where:** `src/icl_geometry/analysis/exp1.py:234-248` permutes the LLM error across tasks within m. But tasks share categories, and category main effects explain 30-59% of within-m variance in both variables.
- **Measured on the midterm tasks:**
  - Task-permutation null: 95th percentile 0.042.
  - A null that relabels categories on the theory side, x(a,b,m) → x(π(a),π(b),m), Mantel-style: 95th percentile 0.105.
  - A test ρ of about 0.05-0.10 would be "significant" under the current null while its own category-bootstrap CI includes 0.
  - The midterm ρ = 0.247 survives either way.
- **Fix:** category-relabelling permutation (amends D-016).

### B3. `run_confirmatory.py` accepts non-confirmatory inputs, and its p-values and CIs have gaps [executed]
- **No guards:** it took an exploratory val → val P1 run and a cross-validated P6 run, and put P6 into Holm with p = 0.0.
  - Assert: P1 `eval_split == test` and not exploratory; P2 split = test; P6 `fit_split = val` and not exploratory; method A has `select_from`; P4 `tost_p` finite; P3/P4 layers equal the D-021 windows.
- **`p_le_0` without a +1 correction** (sequence theory, lens geometry, `prediction.incremental` for P5) can be exactly 0. Use (k+1)/(n+1).
  - `run_exp1_sequence_theory.py` defaults to `--n-boot 200`; use ≥ 2,000 for P5/P6.
- **P2 has no CI:** D-023 promises a category-bootstrap CI, but `analysis/order.py::pattern_effect` has none, and the runner writes NaN.
- **Missing tests shrink the family:** Holm drops absent tests, which weakens the six-test correction. Count a missing test as p = 1.
- **P4 interval level:** the runner reports the 95% jackknife CI, but D-023's rule is the 90% CI inside ±δ. Report the 90% CI too.
- **Nit:** `confirmatory.py:20` rejects on `<` rather than `<=` α.

### B4. P6 method A compares against a weaker full-state baseline than P1 [verified]
- **Where:** `scripts/run_exp1_lens_geometry.py:106, 147-156`. "full" is evaluated only at the 3 lens layers from `make_lens_codes` (default: middle layers), not at P1's layer chosen from all 25 states.
- **Failure:** "J-space beats full" can be a win over a weaker baseline.
- **Fix:** take the full-state layer from the P1 val run, or add it to the lens layers.
- **Nit:** `:170` `np.nanmean(boots <= 0)` counts NaN draws as > 0, while the CI drops them.

### B5. P6 method B mostly re-tests P2 [read; design question for the student]
- **Problem:** D-023 P6-B is the log-likelihood gain of theory + order over theory_alpha. On the midterm data order alone adds R² +0.35, so the gain is mostly the order effect, which P2 already tests.
- **Alternative:** theory + order vs order alone would test whether geometry adds anything beyond order.

### B6. The Exp 2 test set has groups that val lacks [executed]
- **Problem:** `exp2_main_test` has countries × {coast, continent} at m = 8 (24 groups; val has 22). P4's δ came from the 22-group val estimate.
- **Fix:** state in D-023 whether test averages over all groups or only the val groups.
- **δ:** 0.25 × 0.0336 = 0.0084 (RUNBOOK says 0.0085). Recompute it from the T-036 val rerun on the rebuilt cache.

### B7. Held-out discipline in the secondary analyses [verified]
- **Problem:** `run_exp1_prompt_level.py`, `run_exp1_incontext.py` and `run_readout_alignment.py` always choose their layer or state on the data they're given; there is no `--layer`/`--select-from`. D-023 lists these choices "from val".
- **Knock-on:** `run_exp1_order.py` won't run without `--prompt-level` and `--exp1`. Getting P2 on test therefore forces a test-chosen learner layer, and the secondary "R² gain of order over geometry" uses it.
- **Fix:** add `--layer`/`--state` flags, and let `run_exp1_order` compute P2 from behavior alone.
- **Pooling:** `run_exp1_lens_geometry`, `run_exp1_human_geometry` and `run_exp1_prompt_level` lack the "behavior spans several splits" guard that `run_exp1_order` and `run_exp1_sequence_theory` have. Passing val and test runs together would silently pool tasks.

---

## C. Fix before reporting the exploratory and secondary results

### C1. Patching: `recovery` and `source_accuracy` are wrong for the other-cue rows [verified]
- **Where:** `scripts/run_patching.py:126, 136-142` score the source against its own labels. For other-cue pairs, the source's correct label is the target's incorrect label (all 468 pairs [executed]).
- **Fix:** score the source margin on the target's labels, or report only `follows_source` for exp2 (that one is computed correctly).

### C2. Patching: other-cue sources share no demo items with their targets [executed]
- **Where:** `analysis/causal.py:38-50`. 0 of 468 other-cue sources share demos with their target, so the cue is confounded with demo content.
- **Fix:** build the source from the same demo items in the same order, relabelled by the other attribute. Main demos are balanced over all four cells, so this is valid.

### C3. Robustness table (T-034) [read]
- `robustness.py:373` (`h2_bootstrap`) still uses the item-bootstrap percentile CI, which D-027 found biased upward. That inflates "holds" verdicts.
- It checks only one query-position layer, never the decision-window selectivity (P3).
- The legend that `run_exp2_robustness.py:101-104` writes into `ROBUSTNESS.md` contradicts `classify_cell` and D-015.

### C4. GLMM (T-100) [executed on midterm val]
- **Intervals too narrow:** VB posterior sds come out 1.5-3× smaller than a pair-clustered GLM's SEs (e.g. intercept 0.017 vs 0.050; snr_z 0.018 vs 0.026).
- **Hidden non-convergence:** the MAP starting fit did not converge (|grad| 2.6e13; the item and pair log-SDs ran to −20 and −28), and `glmm.py:70-74` throws its flag away.
- **Weak test:** `test_glmm` plants the SNR effect per prompt, never the real case of a task-level SNR confounded with pair and category effects.
- **Fix:** report MAP convergence; take intervals from a category bootstrap, or label them as approximate.

### C5. Smaller analysis points
- **H3** (`run_exp2_h3.py:79-88`, `exp2.py:150-163`): the logistic models train on in-sample val shift scores and are scored on out-of-sample test scores. Type I error is fine; power and gain size may suffer. Cross-fit the val features with GroupKFold over items.
- **Eq. 1's dimension term tracks category size:** P = 11-43 items per category; Spearman(P, D) = 0.94 at layer 16. Add a sensitivity check with categories subsampled to equal P.
- **Convergence flags:** `sequence_theory.py:98` ignores `res.success` (fits converged on the midterm data, but report it).
- **`prompt_level._unit_margin`** has no epsilon: two coinciding prototypes (possible with sparse J-space codes) give NaN.

---

## D. Run logistics and nits

- **Memory** (`io.py:268`, `values.astype(np.float16)` always copies): all states sit in RAM until the end, then get copied.
  - Peaks: 2B val about 26 GB, 2B test about 28 GB (48 GB container); 9B about 68 GB (96 GB container).
  - Use `copy=False`, or open the `ActivationWriter` before `score_records` and write batch by batch.
  - The docs' sizes are wrong (`RUNBOOK.md:270`, `modal_app.py:137`): real sizes are 20 / 22 / 53 GB.
- **fp16 overflow:** values with |x| > 65504 become inf silently. Add an `np.isfinite` check before the cast.
- **Cache check timing** (`run_behavior.py:68`): it checks for an existing cache only after the full forward pass, and only that the folder exists. Check before, and check that the expected files (`demo_items`, `demo_states.json`) match.
- **`compare_behavior.py`:**
  - It checks only `margin`, and NaN rows pass (pandas `max` skips NaN).
  - It doesn't check that the shared row count equals the smaller run.
  - Add `cf_margin` and `label_mass`, and fail on NaN.
  - The repro config doesn't exercise the demo-state path, but behavior was confirmed identical with and without state capture.
- **Context key** (`scoring.py:75`) stops at the last demo item, so it ignores the last demo's label. Safe for the current sets (verified); assert that labels agree within a context.
- **No model revision** is pinned or recorded in `metadata.json`, though a lens is valid only for its exact checkpoint. Record the HF commit sha.
- **GPU time:** content-free calibration prompts repeat within a context (27,867 unique of 55,744), and logits are computed at every position. Deduplicating and computing only the last position saves about 35-40% of GPU time, which matters for 9B.
- **Positions-only config:** a config with only `demo_items` as a position makes `ActivationWriter.close()` raise after the forward pass.
- **RUNBOOK §5** regenerates and reruns Exp 2 val locally (`uv run python ...`). For the test run it should be `make remote` with the test split only.
- **m = 2 random-label control:** at m = 2 it is always the XOR labelling (forced by one demo per cell). Document this as a design property.

## Checked and found correct (no action)

- **Prompt sets:** all 9 prompt sets regenerate exactly from their configs (same `prompt_set_hash`).
  - `exp2_main_val` regenerates to the hash of the midterm Exp 2 run (28412d6c97ea).
  - Counts match D-010: val 55,744, test 59,520, io 15,360.
- **Exp 1 prompts:**
  - Texts re-render exactly; query spans are right; no query appears among its own demos.
  - Labels match categories and label maps; every item passes the 2B knowledge filter.
  - Every task direction has 32 prompts with all four label combos.
  - m = 2 pattern counts are 8 / 12 / 12 per task direction.
  - io is an exact 120-pair subset of test with only the template changed.
  - Exp 1 val ∩ test and Exp 2 main val ∩ test items are empty.
- **`patch_pairs`:** target 0101, source 1001; both share the query, the demo multiset and the within-class order; correct-label tokens are balanced.
- **`exp2_main_test`:** same design as val; random-label twins have identical demos and order; main demos are balanced on the uncued attribute.
- **Model code (tiny Qwen3.5 with the real tokenizer):**
  - Positions are right; padding is right-side and consistent; batch-size invariance holds.
  - `hs[0]` is the embeddings and `hs[l+1]` block l, with the last state taken from the hook.
  - Demo-state sharing matches a direct forward pass for 50 real prompts.
  - Patching with a prompt's own states reproduces it; patching state L transplants the source's answer, and state L−1 does not (no off-by-one).
  - Lens layer l reads state l+1. All five `LENS_FILES` exist and match their checkpoints.
  - `run_behavior`, `run_patching`, `run_exp1_label_readout`, `run_neutral` and `make_lens_codes` run end to end.
- **`h2_window`:** jackknife SE matches a hand computation to 1e-12; TOST is correct; `reduce_to_group_spans` is exact; parallel batching restores the right order.
- **H3:** axes fitted on val only; `summary.json` keys match what `run_confirmatory.py` reads (every P1-P6 key does).
- **P1:** layer chosen on val only; p uses (k+1)/(n+1); within-m weights are right; noise ceiling from the eval split.
- **P6-B:** every parameter comes from val; the design is full rank on the new prompts; fits converge.
- **CV and bootstrap:** folds are `GroupKFold` by unordered pair; the category bootstrap weights tasks correctly.
- **THINGS:** the OSF URLs download and `fetch_things.check()` passes (370 items match, 17 categories with ≥ 10 items).
- **CLI flags:** every flag used in RUNBOOK §0b-§6 exists.
- **Runtime:** the 2B main val run is estimated at 21-25 min on an A10G.

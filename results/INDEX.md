# Results index

Which run each reported number comes from. Cite the **canonical** run; the others are kept for
the record. Update this file whenever a run becomes canonical or is superseded.

- Run directories hold `config.yaml` and `metadata.json` (commit, dirty flag, device). Only
  their markdown reports are in git; the full outputs are on the `neuro240-results` Modal volume
  and pulled to `results/`. Activation caches are on the `neuro240-cache` volume.
- Run IDs are start times in the host's clock: **UTC on Modal** (`host: modal`), local time on
  the laptop. So IDs from the two hosts don't sort chronologically.
- Main model: Qwen/Qwen3.5-2B-Base, float32 (D-017), on A10G/A10 GPUs (D-017 update).

## Canonical runs for the final report (updated 2026-12-07)

Cite these. The sections after this one are the history up to 2026-11-29: kept for the record, superseded where a run below replaces them. The headline numbers and their status are in `docs/RESULTS_SUMMARY.md`.

**Pre-registered**

| What | Canonical run |
|---|---|
| D-023 family (P1-P6, Holm) | `20261130-1424_confirmatory_-_d023` |
| Exp 1 behavior, test / val (2B) | `20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` / `20261130-0339_exp1_qwen3.5-2b-base_main-val` |
| Exp 2 behavior, test (2B) | `20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae` (9,216 prompts) |
| P5 (H3) | `20261130-1658_exp2h3_qwen3.5-2b-base_h3-f49b0b` |
| P3/P4 (Exp 2 H2) | `20261130-1916_exp2h2_qwen3.5-2b-base_h2-95e231` |
| D-030 patching family (C1-C4) | `20261207-0212_patchingconfirmatory_qwen3.5-2b-base_d030`; runs `20261207-0547_patching_qwen3.5-2b-base_exp1-order-5f1811`, `20261207-0547_patching_qwen3.5-2b-base_exp2-4dd0ff` |

**Corrected Eq. 1 (D-033), cite next to P1/P6**

| What | Canonical run |
|---|---|
| Exp 1 analysis (state 13, rho 0.398) | `20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` |
| P6 settings (+0.0129) | `20261205-1647_exp1seqtheory_qwen3.5-2b-base_seqtheory-full-eq1fix` |

**Secondary**

| What | Canonical run |
|---|---|
| Template robustness (io) | behavior `20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b`; P1 `20261207-0939_exp1_qwen3.5-2b-base_analysis-io-eq1fix` (replaces `…1706_…_analysis-io-fffcb5`); P2 `20261130-1706_exp1p2_qwen3.5-2b-base_p2-io-f97434` |
| Human geometry (test) | `20261205-1645_exp1human_qwen3.5-2b-base_human-geometry-eq1fix` (val: `…1644_…-eq1fix`) |
| Logistic model | `20261205-1649_exp1logit_qwen3.5-2b-base_logit-eq1fix` |
| Order vs geometry (test / val) | `20261205-1647_exp1order_qwen3.5-2b-base_order-eq1fix` / `20261205-1651_exp1order_qwen3.5-2b-base_order-val-eq1fix` |
| Method A, lens geometry (test / val) | `20261205-1648_exp1lensgeom_qwen3.5-2b-base_lens-geometry-eq1fix` / `20261205-1645_…-eq1fix` |
| Decoder vs model, Exp 1 (test / val) | `20261130-1726_readoutalign_qwen3.5-2b-base_ridge-all-c8f273` / `20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8` |
| H4 rule readout | `20261130-1956_exp3readoutstats_qwen3.5-2b-base_h4-stats-aab5f0` |
| H5 J-space | `20261130-1937_exp3jspace_qwen3.5-2b-base_h5-9e7ef8` |
| Label readout (T-046) | `20261130-1937_exp1labelreadout_qwen3.5-2b-base_jlens-4f7757` |
| 9B, test behavior / analysis / P2 | `20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9` / `20261207-0229_exp1_qwen3.5-9b-base_analysis-9b` / `20261207-0243_exp1p2_qwen3.5-9b-base_p2` |
| 9B val, corrected Eq. 1 | `20261205-1801_exp1_qwen3.5-9b-base_analysis-9b-val-eq1fix` (replaces `…1939_…_exploratory-888cd3`) |
| Instruct 2B (val, before D-033) | `20261130-0728_exp1_qwen3.5-2b_exploratory-b6780d` |

**Exploratory**

| What | Canonical run |
|---|---|
| Gap split, 2B (test / val) | `20261205-1654_exp1gap_qwen3.5-2b-base_gap-test` / `20261205-1655_exp1gap_qwen3.5-2b-base_gap-val` |
| Gap split, 9B (test) | `20261207-0929_exp1gap_qwen3.5-9b-base_gap` |
| Prompt predictor, 2B / 9B | `20261205-1652_exp1promptpred_qwen3.5-2b-base_prompt-predictor` / `20261207-0256_exp1promptpred_qwen3.5-9b-base_prompt-predictor-9b` |
| 9B prompt level, order | `20261207-0246_exp1prompt_qwen3.5-9b-base_prompt-level`, `20261207-0252_exp1order_qwen3.5-9b-base_order` |
| 9B decoder vs model (val / test) | `20261207-0759_readoutalign_qwen3.5-9b-base_ridge-all-3966a7` / `20261207-1422_readoutalign_qwen3.5-9b-base_ridge-all-03588b` |
| Prior checks (D-036) | `20261205-1657_exp1priorchecks_qwen3.5-2b-base_prior-checks` |
| Steering (D-031), select / test | `20261207-0547_steering_qwen3.5-2b-base_select-311300` / `20261207-0614_steering_qwen3.5-2b-base_test-79fde9` |
| Patching analysis (test) | `20261207-0213_patchinganalysis_qwen3.5-2b-base_patching-analysis-test` |
| Kirsanov, Exp 1 / Exp 2 (test) | `20261207-0759_ctxgeom_qwen3.5-2b-base_context-geometry-c67b81` / `20261207-0604_ctxgeom_qwen3.5-2b-base_context-geometry-874c14` (inputs: fixed context `…0547_exp1_…_fixedctx-test-e5e99c`, `…0547_exp2_…_fixedctx-test-820b9d`, no-demo `…0547_nodemo_…_nodemo-test-7a54fb`) |
| Kirsanov, Exp 1 / Exp 2 (val reruns) | `20261207-0548_ctxgeom_qwen3.5-2b-base_context-geometry-6d2921` / `20261207-0658_ctxgeom_qwen3.5-2b-base_context-geometry-4a04db` |

**Observer (D-037)**

| What | Canonical run |
|---|---|
| Fits | 2B `20261205-1801_exp1observer_qwen3.5-2b-base_observer-fit-2b`, 9B `20261207-0036_exp1observer_qwen3.5-9b-base_observer-fit-9b` |
| Frozen spec | `configs/observer_frozen.yaml` (commit 8e30863) |
| Tests | 2B `20261207-0037_exp1observer_qwen3.5-2b-base_observer-test-2b`, fixed context `20261207-0105_exp1observer_qwen3.5-2b-base_observer-test-fixedctx`, 9B `20261207-0931_exp1observer_qwen3.5-9b-base_observer-test-9b` |
| 70-order falsification | behavior `20261207-0548_exp1_qwen3.5-2b-base_orders70-test-e54426`; scored `20261207-0104_exp1observer_qwen3.5-2b-base_observer-new-orders` |

**Lens tracking and order-bias size (D-038; freeze commit b3ee339)**

| What | Canonical run |
|---|---|
| Part A, val design | `20261209-0040_exp1lensobserver_qwen3.5-2b-base_lens-observer-val` (inputs: `20261130-0423_exp1labelreadout_*`) |
| Part A, test (once) | `20261209-0040_exp1lensobserver_qwen3.5-2b-base_lens-observer-test` (inputs: `20261130-1937_exp1labelreadout_*-4f7757` / `-4d3021`) |
| Part B, 70 orders, leave one out | `20261209-0041_exp1ordersize_qwen3.5-2b-base_order-size-loo` |

**Observer v2, order choice, sequence parameters (D-039; freeze commit 2f90449)**

| What | Canonical run |
|---|---|
| New 70-order set, behavior (Modal job 16) | `20261209-0638_exp1_qwen3.5-2b-base_orders70b-test-3cd0e2` |
| Part A, observer v2 test (once) | `20261209-0146_exp1observerv2_qwen3.5-2b-base_observer-v2-test` |
| Part B, new set, v2 / v1 | `20261209-0146_exp1orderchoice_qwen3.5-2b-base_order-choice-v2-new-set` / `…-v1-new-set` |
| Part B, first set, v1 | `20261209-0138_exp1orderchoice_qwen3.5-2b-base_order-choice-v1-first-set` |
| Part C, DBM parameters | `20261209-0150_exp1dbmparams_multiple_dbm-params` |

**Component ablation at the answer position (D-040; freeze commit b2071aa)**

| What | Canonical run |
|---|---|
| Val scan + push-ranking selection (Modal job 17) | `20261209-1927_ablation_qwen3.5-2b-base_select-314a78` |
| Val pure-ranking selection (job 18, exploratory) | `20261209-2018_ablation_qwen3.5-2b-base_select-pure-0609e5` |
| Val observer analysis + freeze | `20261209-1544_ablationobserver_qwen3.5-2b-base_val` |
| Test, pre-registered push set L23.mlp + extra sets (job 19) | `20261209-2046_ablation_qwen3.5-2b-base_test-1a50c7` |
| Test, pure set k = 16 (job 20, exploratory) | `20261209-2046_ablation_qwen3.5-2b-base_test-e42290` |
| Test evaluation, push / pure | `20261209-1625_ablationobserver_qwen3.5-2b-base_test-push` / `20261209-1624_ablationobserver_qwen3.5-2b-base_test-pure` |

The smoke run `20261209-1925_ablation_qwen3.5-2b-base_select-smoke-041390` (24 components) is a plumbing check, not a result.

**Observer v3, a stimulus-specific prior (D-041; freeze commit ff216a8)**

| What | Canonical run |
|---|---|
| Val comparison of candidate terms | `20261209-1940_exp1observerv3_qwen3.5-2b-base_observer-v3-explore` |
| Test (once), three held-out foo/bar sets | `20261209-1937_exp1observerv3_qwen3.5-2b-base_observer-v3-test` |
| Inputs | val fit: `20261130-0339_…_main-val` + `20261130-0338_nodemo_…_nodemo-val`; test leans: `20261207-0547_nodemo_…_nodemo-test-7a54fb` |

**Not results:**
- preempted attempts with status failed / no end: `20261207-0548_ctxgeom_…-4df7b2`, `0604_…-05d9fa`, `0643_…-0e2492`, `0744_…-a1bed7`, `0548/0744/0758_readoutalign_…` (33d77e, baf38a, 509b2f);
- the 2026-12-03 smoke tests (`20261203-*`);
- a duplicate io behavior run cancelled on 2026-12-07 (never pulled).

## History: main model, validation split (preliminary, EXPLORATORY; to 2026-11-29)

No test-split runs exist yet. Layers and windows were chosen and evaluated on the same split.

| What | Canonical run | Notes |
|---|---|---|
| Knowledge filter (T-013, D-020) | `20261110-1757_t013_qwen3.5-2b-base_knowledge` | table `data/items/knowledge_qwen3.5-2b-base.parquet`; summary `knowledge_check/REPORT_qwen3.5-2b-base.md` |
| Pilot behavior (T-016) | `20261110-0520_pilot_…_exp2_pilot_arrow`, `…0523_pilot_…_exp2_pilot_io`, `…0525_pilot_…_exp1_pilot_arrow`, `…0527_pilot_…_exp1_pilot_io` | summary `pilot/REPORT.md` (all four) |
| Neutral representations (T-021) | cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9` | sanity summary `neutral_reps/qwen3.5-2b-base/REPORT.md` |
| Theory vs simulation (T-023) | `20261110-1806_t023_qwen3.5-2b-base_theory-vs-mc` | recorded `dirty: true` (commit a4e98b2 plus local edits) |
| Exp 1 behavior | `20261110-1811_exp1_qwen3.5-2b-base_prelim-val` | 27,872 prompts, m = 2, 4; A10G |
| Exp 1 analysis (H1) | `20261110-1836_exp1_qwen3.5-2b-base_prelim-soft` | primary statistic D-016 |
| Exp 1, prompt level (T-025) | `20261110-2003_exp1prompt_qwen3.5-2b-base_prompt-level` | calibrated-margin variant: `…2003_exp1prompt_…_prompt-level-cal` |
| Exp 2 behavior + activations | `20261110-1822_exp2_qwen3.5-2b-base_main-val` | 8,448 prompts; cache `data/cache/qwen3.5-2b-base/28412d6c97ea`; A10G |
| Exp 2 H2 (T-032, D-021 windows) | `20261112-0048_exp2h2_qwen3.5-2b-base_h2` | `h2_windows.csv`; bootstrap CIs biased upward, claims rest on permutation p (T-036) |
| Exp 2 H2 label control | `20261112-0306_exp2h2label_qwen3.5-2b-base_label-control` | |
| J-lens readout (H4, T-041) | `20261110-1958_exp3readout_qwen3.5-2b-base_jlens`; logit-lens baseline `…1958_exp3readout_…_logitlens` | A10 |
| H4 intervals | `20261128-1607_exp3readoutstats_qwen3.5-2b-base_h4-stats` | laptop run (local time), reads the two readout runs; windows on the right states (T-041 log 2026-11-28) |
| Exp 1 demo-order effects and the gap (T-026) | `20261128-1605_exp1order_qwen3.5-2b-base_order` | laptop run, no model; reads the Exp 1 behavior, prompt-level and analysis runs above |

## History: main model, test split (confirmatory; to 2026-11-29)

None yet. Add the Exp 1 and Exp 2 test runs, H1/H2/H3 analyses here as they land.

## Method checks

| What | Run |
|---|---|
| Eq. 1 vs Monte Carlo, synthetic manifolds (T-022) | `20261026-0111_t022_synthetic_theory-vs-mc` |
| J-lens loads and reads out on 2B-Base (T-004) | `20261026-0112_t004_qwen3.5-2b-base_jlens-sanity` |
| Tokenization (T-012), item banks (T-011) | `tokenization/REPORT_qwen3.5-2b-base.md`, `item_bank_report.md` |

## Superseded or failed (kept, don't cite)

| Run | Why |
|---|---|
| `20261110-0510_t013_…_knowledge` | 200-question smoke run |
| `20261110-0511_t013_…_knowledge` | strict pass rule, replaced by D-020 (`…1757_t013_…`) |
| `20261110-1828_exp2h2_…_h2` | first per-layer H2, before the D-021 windows |
| `20261110-1841_exp1_…_prelim-cal` | Exp 1 ranked on calibrated soft error (ρ 0.30 at layer 10); sensitivity variant, not the D-016 primary |
| `20261110-1832_exp1_…_prelim-soft`, `…1835_exp1_…_prelim-soft` | interrupted (KeyboardInterrupt), no outputs |
| `20261110-1631_exp3readoutstats_…_h4-stats` | windows one state too deep (lens layer vs state index); its stated-rule numbers (+0.106 J-lens, +0.105 logit lens) were in the midterm. Superseded by `20261128-1607_…` |

Eleven interrupted or preempted H2 attempts from 2026-11-10 to 11-12 (config and metadata
only, no outputs) were deleted on 2026-11-27, locally and on the volume.

## Dev model and smoke runs

Every `*_qwen3.5-0.8b_*` run and every `*smoke*` run (2026-10-26 to 11-10) checks plumbing on
the 0.8B dev model. They are not results (D-014).

# Results index

Which run each reported number comes from. Cite the **canonical** run; the others are kept for
the record. Update this file whenever a run becomes canonical or is superseded.

- Run directories hold `config.yaml` and `metadata.json` (commit, dirty flag, device). Only
  their markdown reports are in git; the full outputs are on the `neuro240-results` Modal volume
  and pulled to `results/`. Activation caches are on the `neuro240-cache` volume.
- Run IDs are start times in the host's clock: **UTC on Modal** (`host: modal`), local time on
  the laptop. So IDs from the two hosts don't sort chronologically.
- Main model: Qwen/Qwen3.5-2B-Base, float32 (D-017), on A10G/A10 GPUs (D-017 update).

## Main model, validation split (preliminary, EXPLORATORY)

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

## Main model, test split (confirmatory)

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

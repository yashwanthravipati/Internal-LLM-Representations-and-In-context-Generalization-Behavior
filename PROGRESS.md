# Progress report

_Last updated 2026-11-29 (night). This page is the current state only. Run IDs: `results/INDEX.md`;
history: the tickets' work logs (`python3 scripts/tickets.py list`), `docs/DECISIONS.md` and git._

## Where things stand

The infrastructure for all three experiments is built, unit-tested and smoke-tested on the 0.8B
development model. On the main model (Qwen3.5-2B-Base), Exp 1, the Exp 2 representational test
(H2) and the J-lens readout (H4) have **preliminary results on the validation split only** (next
section). **No test-split data exists, so there is no confirmatory result yet.** H3 (shift
predicts accuracy) and H5 (J-space vs matched baselines) have only run as 0.8B smoke tests.

Following the midterm feedback, **the focus is explaining why the model errs far more than the
theory predicts (D-022).**

## Midterm feedback → work

| Feedback point | What answers it | Status (2026-11-29) |
|---|---|---|
| Read Kirsanov, Chou, Cho & Chung 2025 | Read in full (`docs/background/related_work.md`); its design taken over: no-demo baseline, fixed-context geometry, decoder vs model (T-027) | Code done; consistent with our Exp 2 null at the item |
| Is the 39% error that high even for easy tasks? | Demo-order analysis (T-026): yes, animate vs inanimate pairs too (63% at m = 2), driven by the demo-label sequence | **Answered on val**; order effect is primary test P2 |
| If so, try a larger model | Qwen3.5-9B-Base (T-051), plus the instruction-tuned 2B (D-025) | Code and configs ready; weights and lenses verified |
| Contextualized representations; nearest-neighbour and other learning rules | In-context learners: prototype, exemplar, GCM, recency (T-027) | Code done; runs on the fresh val run |
| Focus on the gap; find a better predictor of behavior | Order effects (T-026); method A, geometry of J-lens codes (T-047); method B, Sorscher theory + sequence prior (T-028); human THINGS geometry (T-029); causal patching (T-044); clustered logistic model (T-100) | Code done; the winner becomes primary test P6 |

## Main-model results so far (2026-11-10 to 11-28)

Everything below is Qwen3.5-2B-Base, float32, **validation split only**, and **exploratory**: layers were chosen and evaluated on the same split. Model runs used Modal A10G/A10 GPUs; the 2026-11-28 analyses ran on the laptop from saved outputs.

| What | Result | Source |
|---|---|---|
| Knowledge filter (D-020) | 85% of Exp 1 items pass (≥ 10 of 12 questions); Exp 2 cells keep 9–27 items | `results/knowledge_check/REPORT_qwen3.5-2b-base.md` |
| Pilot behavior | Exp 2 incongruent accuracy 0.68 vs 0.53 random-label control; Exp 1 accuracy 0.50 / 0.61 / 0.89 / 0.96 at m = 1 / 2 / 4 / 8 | `results/pilot/REPORT.md` |
| Neutral representations | 31 categories decodable at 0.94 from layer 3 on; top dimension ≤ 3.4% of variance | `results/neutral_reps/qwen3.5-2b-base/REPORT.md` |
| Theory vs simulation | Eq. 1 matches a simulated prototype learner on 2B-Base geometry, MAE 0.032 | `results/20261110-1806_t023_qwen3.5-2b-base_theory-vs-mc` |
| Exp 1, preliminary | Theory error vs LLM soft error within m: ρ = 0.25 [0.13, 0.36], ceiling 0.67, null 95th percentile 0.04 | `results/20261110-1836_exp1_qwen3.5-2b-base_prelim-soft` |
| Exp 1, prompt level (T-025) | The LLM's margin tracks a prototype learner run on the prompt's own demos: ρ = 0.13 [0.10, 0.16] within m, 0.09 within task; the whole-category centroid adds nothing beyond it | `results/20261110-2003_exp1prompt_qwen3.5-2b-base_prompt-level` |
| **Exp 1, demo order (T-026)** | At m = 2 with alternating demo labels: 99% correct when the answer continues the alternation, 5% when it breaks it. Order explains R² 0.35 of the LLM's per-prompt margin beyond geometry; geometry adds 0.02 beyond order. Removing order raises the reliability of task difficulty (ceiling 0.67 → 0.78) but the theory's ρ only from 0.25 to 0.27 | `results/20261128-1605_exp1order_qwen3.5-2b-base_order` |
| Exp 2, preliminary | Cue-specific geometry appears at the decision position (layers 15–19: cued ΔSNR +0.034, permutation p 0.005; cued − uncued +0.016, p 0.01), not at the query item in layers 5–14 (0.000, p 0.52) | `results/20261112-0048_exp2h2_qwen3.5-2b-base_h2` |
| J-lens readout (H4, T-041) | A stated rule is readable at the decision position, better with the J-lens than the logit lens (+0.092 [0.080, 0.103] vs +0.057 [0.048, 0.065]); an inferred rule is not (−0.001). **Corrected 2026-11-28:** the midterm's +0.11 came from windows one state too deep | `results/20261128-1607_exp3readoutstats_qwen3.5-2b-base_h4-stats` |

**What the results say, and their limits:**
- **Exp 1.** Geometry predicts which category pairs are harder, well above chance, but centroid distance alone does as well as the full theory, and the theory adds almost nothing over relatedness and frequency (R² gain 0.009 [−0.003, 0.023]). The model makes far more errors than the theory predicts (0.39 vs 0.10 at m = 2). Much of that gap at m = 2 is the model continuing the demo-label pattern instead of using the categories. A gap remains where order gives no simple cue (m = 4: LLM 0.88 correct, prototype learner 0.98, theory 0.96), and removing order leaves reliable task-level difficulty that the theory doesn't capture.
- **Exp 2.** The model follows the demonstrated grouping (0.65 vs 0.48 control). Relative to the random-label control, the query item's representation does not change in layers 5–14 (ΔSNR_cued +0.000 [−0.001, 0.001], permutation p 0.52). At the decision position in layers 15–19 the cued attribute gains (+0.034, p 0.005), and gains more than the uncued one (cued − uncued +0.016 [0.009, 0.021], p 0.01). Subtracting the mean state of prompts with the same predicted label leaves the cued gain (+0.037, p 0.005), so it is not just the label word, but it cannot be separated from the model's decision (`results/20261112-0306_exp2h2label_qwen3.5-2b-base_label-control`). That favours selection at the readout (H2b) over a representational shift (H2a), with the caveat that upper-layer decision states are close to the output. Kirsanov et al. 2025 found shuffled and real labels reshape item geometry alike, so our null at the query item is what they would predict.

**Known caveats (fixes need a run):**
- **H2 bootstrap intervals are biased upward.** Resampling query items with repeats shrinks within-class spread, which inflates SNR-type statistics. The H2 claims rest on the permutation tests. A bias-corrected interval is T-036, before the test-split H2 run.
- **Modal thread caps unverified.** `a52a764` should remove the 87-minute first layer profile in the last H2 run; the T-036 rerun is the check.

## Next steps: the run plan (D-022 to D-028; nothing runs without the student's go)

Signed off on 2026-11-29: D-010, D-021, D-023 (six primary tests, Holm), D-003, D-024 to D-028. On 2026-11-29 a pre-run code review (`docs/REVIEW_2026-11-29_pre-run.md`) found design and statistics problems; all are fixed in D-028 (crossed order design with 48 prompts per task, no val items in test, twin and category-relabelling nulls, guarded confirmatory runner, P6-B against order alone, clustered logistic model, patching and robustness fixes, streaming caches). Code for every step is tested end to end on a tiny model (`tests/test_pipeline_exp1.py`); a second review the same day found gaps in the confirmatory guards, fixed by a frozen-choices file (D-028). The full command sequence is `docs/RUNBOOK.md` §4b–§4c.

0. **Item check (T-017):** an agent reviews every item; you look at the flags. Before any main run. Then commit (test runs must record `dirty: false`).
1. **GPU preflight in the new Modal workspace `yravipati`** (under $1): neutral cache; 2,000 midterm Exp 1 prompts must reproduce the midterm run (now also writing streamed states); the Exp 2 val run against the midterm; the main val config on 64 prompts.
2. **2B val runs** (~1 h of A10G, ~$1–2): Exp 1 main val (83,616 prompts, with states, ~30 GB), fixed-context Exp 1 and Exp 2, no-demo, lens codes, the two patching designs.
3. **Val analyses** (CPU): Exp 1 statistic and layer, prompt level, P2, order effects, in-context learners, decoder vs model, context geometry, J-lens label readout, methods A and B, THINGS geometry, logistic model; the H2 rerun (T-036) as a submitted job, which times one evaluation and gives δ.
4. **Comparison models:** instruction-tuned 2B (~$1); 9B-Base (time 500 prompts on H100 and A100, then ~$3–8).
5. **Freeze D-023:** the layers and states, δ, the one P6 method, written into `configs/confirmatory.yaml` (`frozen: true`) and D-023; commit. The confirmatory runner checks every test input against that file as of the test runs' commit.
6. **Test split, once:** Exp 1 and Exp 2 on 2B-Base, P1–P6 with every choice from val, `run_confirmatory.py` (it refuses non-frozen inputs), then the secondary analyses with val-fixed layers and the io-template check (T-101).

## Decisions waiting on you

- **Go for the runs** (none started), and the T-017 agent review.
- **T-026 review:** fold any order statistic beyond P2 into D-023 when it is frozen.
- **T-006:** background reading notes (yours, open).

How to run anything: `docs/RUNBOOK.md` (model stages on Modal, §0b).

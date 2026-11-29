# Progress report

_Last updated 2026-11-29. This page is the current state only. Run IDs: `results/INDEX.md`;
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

| Feedback point | Where it is addressed | Status |
|---|---|---|
| Read Kirsanov, Chou, Cho & Chung 2025 (arXiv:2502.08009) | `docs/background/related_work.md` (Exp 1 #3, Exp 2 #1); in-context vs neutral comparison in T-027 | Read (partly, see the note); consistent with our Exp 2 null at the query item |
| Is the error (39% at m = 2) this high even for easy tasks like animate vs inanimate? | T-026 | **Answered on val:** yes (animate vs inanimate 63% correct at m = 2, 88% at m = 4), and demo order is a main cause |
| If so, try a larger model | T-051: Qwen3.5-9B-Base, same prompts | Code ready; runs wait for your go |
| Contextualized representations; nearest-neighbour and other learning rules | T-027 (in-context reps; prototype, exemplar, similarity- and recency-weighted learners) | Needs one GPU rerun of the Exp 1 val prompts with states saved |
| Focus on explaining the gap; find a better predictor of behavior | T-026 (done on val), T-027, T-046 (J-lens on order conflicts), T-047 (J-space geometry for Exp 1) | Order explains much of the m = 2 gap, not all of it |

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

## Next steps (D-022, most valuable first)

Signed off on 2026-11-29: D-010 (with balanced orders, 32 prompts per task, two label pairs), D-021, D-023 (the confirmatory plan: six primary tests, δ = 25% for the no-shift test, H4/H5 secondary), D-003, and D-025 (the instruction-tuned 2B as a comparison). **No runs until the student says go.**

1. **Item check (T-017):** an independent agent reviews every Exp 1 item and the factual Exp 2 attributes; the student looks only at the flags. Before any main run, since item changes would force reruns.
2. **Fresh val runs on 2B-Base** (RUNBOOK §4b): Exp 1 main val with the new design (with query, decision and demo states), the fixed-context sets, the no-demo baseline and the lens codes; about 1 hour of A10G, roughly $1–2. Then the analyses: order effects (T-026), learners in context (T-027), decoder vs model, in context vs no demos, J-lens label readout (T-046), methods A and B (D-024).
3. **Comparison models:** the instruction-tuned 2B (D-025, ~$1) and 9B-Base (T-051; time 500 prompts on H100 and A100 first, then ~$5–10).
4. **Freeze D-023:** fill in the *from val* values (layers, the chosen predictor for P6) and record the analysis commit; T-036 (bias-corrected H2 intervals) first.
5. **Test split, once:** Exp 1 and Exp 2 on 2B-Base, the six primary tests with Holm correction, everything else secondary.
6. Exp 2 order check (T-026); lower priority: H4 copying control, H5 on Exp 2, causal check (T-044).

## Decisions waiting on you

- **Go for the runs** (none started), and the T-017 agent review.
- **T-026 review:** fold any order statistic beyond P2 into D-023 when it is frozen.
- **T-034 note:** how the robustness script picks its H2 layer (see the ticket's 2026-11-27 log).
- **T-006:** background reading notes (yours, open).

How to run anything: `docs/RUNBOOK.md` (model stages on Modal, §0b).

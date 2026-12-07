---
id: T-102
title: Biased prototype observer: signal-detection split of Exp 1 behavior (D-037)
status: review
phase: 2
priority: P1
depends_on: [T-026, T-028]
owner: claude
estimate: L
tags: [analysis, exp1, feedback]
updated: 2026-12-07
---

# T-102 — Biased prototype observer: signal-detection split of Exp 1 behavior (D-037)

## Context
The midterm feedback asked for "an alternative better way to predict model behavior", and the student wants it to be their own method. D-036 found that the 2B model's errors are mostly a context-dependent bias (a batch estimate lifts val fixed-context accuracy from 0.716 to 0.81-0.84) plus a smaller loss of evidence at the readout, and that the theory predicts the model better once the bias is removed (rho 0.398 -> 0.449). Signal detection theory separates the two: sensitivity (how well the categories are told apart) and criterion (which way the subject leans with no evidence).

This ticket builds an observer model of the LLM in the style of ideal observer analysis (Geisler 2003). **Evidence** comes from representational geometry: a Bayesian prototype observer, Gaussian categories with uncertainty about each mean from the m demos, under the assumptions of Sorscher's theory. The **prior** comes from the demo-label sequence, through Yu & Cohen's (2008) Dynamic Belief Model of sequential expectations. They are **combined** by Bayes' rule with two weights:
- 1 and 1 is Bayes-optimal;
- the fitted weights measure **prior over-weighting** and **evidence efficiency**.

Everything the observer uses is external to the model, unlike the content-free prior of D-035/D-036, which is the model measured on itself. Plan: docs/DECISIONS.md D-037.

**Novelty**, per targeted literature searches:
- the individual tools are established;
- new are explaining the LLM's label-order bias with a model of sequential expectations, predicting the bias instead of measuring it, splitting the theory-behavior gap into prior over-weighting and evidence efficiency across scale, and testing additive integration against strategy switching.

Closest precedents: Bigelow et al. 2025 (additive prior + evidence fitted to an LLM's ICL from its own behavior); Xiong et al. 2026 (Sorscher geometry and ICL accuracy; a prototype learner matches trial-by-trial behavior).

## Tasks
- [ ] **1. Sensitivity and bias per task.** From the main runs' margins, per (category pair, m), on val and test:
  - a margin-based sensitivity (d' from the two query classes' margin distributions, and the bias-free AUROC);
  - the criterion (the mean offset toward the label set's first word).

  Does Eq. 1 (corrected, D-033) predict sensitivity better than raw error? Report Spearman within m, category-bootstrap CIs, and the noise ceiling for sensitivity.
- [ ] **2. The sequence prior.** Implement Yu & Cohen's Dynamic Belief Model over the demo labels: a belief about the repetition rate that drifts, alpha, plus its leaky-filter reduction. Simpler comparisons: a recency-weighted label count and an alternation/repetition tracker.
  - Fit 1-2 parameters on val to the measured bias: the content-free prior in the main runs, the batch estimate in the fixed-context runs.
  - Report variance explained on test, at m = 2 and m = 4, against the flexible linear sequence model (R^2 0.68) and the three pattern categories.
- [ ] **3. Headline: calibration with no extra model runs.** In the val fixed-context run (452 contexts), correct each prompt's margin by the sequence prior of task 2 (fitted on other contexts, or on the main val run). Compare the accuracy gained with:
  - content-free calibration ("N/A": 0.716 -> 0.715, one extra forward pass);
  - batch calibration (0.716 -> 0.812 label-free / 0.835 label-stratified, many queries per context);
  - the best threshold per context (0.911).

  The claim to test: the label sequence alone recovers a real share of batch calibration's gain, with no extra forward pass. Repeat on the test fixed-context run once it exists (docs/RUNLOG.md, job 6).
- [ ] **4. Freeze the observers.** The specification of every observer (terms, parameters, fitting on val, scores, comparisons, success criteria) goes into D-037 and is committed before any test evaluation. Observers:
  - (a) the Bayesian observer: geometric log-likelihood ratio + DBM log prior odds, with weights for each;
  - (b) the simpler biased prototype observer: prototype margin + prior, free gains;
  - (c) the rival strategy-switching observer: on each prompt it follows the sequence with a probability set by the prior's strength, else the category evidence;
  - (d) the ideal observer: weights 1 and 1, flat prior.

  References, not competitors: the order categories (current baseline), prototype + order (+0.009 nats/prompt, best external so far), theory + order, and the measured content-free prior (+0.059, model-measured).
- [ ] **5. Evaluate once on test.** Fit on val; evaluate on test from a clean commit:
  - log-likelihood gains with category-bootstrap CIs, per m;
  - adding (a) vs switching (c);
  - the fitted prior over-weighting and evidence efficiency, with CIs;
  - accuracy relative to the ideal observer.
- [ ] **6. Falsifiable predictions.**
  - (a) **No new data.** The m = 4 label orders that none of the current analyses distinguish: from the frozen DBM, predict the bias each order induces, and test the ranking on test prompts.
  - (b) **New stimuli (needs the student's go on compute).** A prompt set built after the freeze, covering label orders chosen to span the frozen observer's predicted prior: for example all 70 orders of 4 + 4 labels at m = 4, plus the strongest and weakest predicted orders at m = 2, on test items. The frozen observer predicts each order's bias and accuracy before the run; one short 2B behavior run (A10G, minutes) tests it.
- [ ] **7. Scale and readout efficiency.**
  - 2B vs 9B: fit the same observer to 9B (9B val; 9B test after job 3 of the batch). Does scale lower prior over-weighting, raise evidence efficiency, or both?
  - Readout efficiency: the model's sensitivity over that of a decoder of its own states (query item and decision positions, states fixed on val; cf. Stringer et al. 2021). 2B now, 9B after jobs 3, 13 and 14.
- [ ] **8. Figures:**
  - sensitivity vs bias (theory against each);
  - calibration without extra runs vs content-free and batch calibration;
  - the observer comparison and the two fitted weights for 2B and 9B;
  - the falsification test.

## Acceptance criteria
- [ ] Tasks 1-3 run on val and test (fixed-context test once available), with category-bootstrap CIs; numbers in DECISIONS and this log.
- [ ] D-037's frozen specification is committed before tasks 5-6 touch test or new data; each test evaluation happens once, from a clean commit.
- [ ] The observers are compared against every reference above, with log-likelihood gains and CIs per m; adding vs switching is decided by held-out likelihood.
- [ ] The prediction for the new-stimulus set (6b) is written down before that run.
- [ ] Unit tests with known answers for:
  - the sensitivity/criterion estimators;
  - the Dynamic Belief Model, against hand-computed posteriors;
  - the Bayesian log-likelihood ratio (recovering planted means and variances);
  - the observer fits, recovering planted weights;
  - the switching likelihood.
- [ ] Everything labelled exploratory (designed after the test results were seen); the frozen evaluations are described as pre-specified on val.

## Outputs
- `scripts/run_exp1_observer.py` (or similar), `src/icl_geometry/analysis/observer.py`, tests, results runs, figures; DECISIONS D-037; for 6b, a prompt config and a run config.

## Notes & pitfalls
- **The Bayesian evidence term cannot learn each category's spread from 2-4 demos in 2048 dimensions.** It borrows a within-category covariance from all items (shrinkage), like the theory does. State this as a modelling choice. Keep the prototype evidence (observer b) as the fallback if it is too rigid.
- **The sequence model may not beat the pattern categories at m = 2,** where those are fitted freely per category. Its advantages are parsimony, a principled form and m = 4, where every prompt is "no simple pattern" yet the label sequence explains 69% of the prior.
- **About a third of the prior depends on the specific demo items,** which a sequence model cannot capture. An optional item term (e.g. the demos' own prototype evidence) is an extension.
- **Per-task sensitivity from about 96 prompts is noisy.** Use the continuous margins and CIs.
- **Main runs have about 2 queries per demo context,** so the batch bias estimate exists only in the fixed-context runs (452 val contexts; test after job 6).
- **Compute:** run local jobs one at a time with limited threads (the laptop heats up). 6b and the 9B parts need the student's go on Modal.

## References
- Green & Swets 1966 (signal detection theory); Geisler 2003 (ideal observer analysis).
- Yu & Cohen 2008, NeurIPS (Dynamic Belief Model); Glaze et al. 2015 (prior + evidence in log-odds); Urai et al. 2019 (history biases evidence accumulation).
- Stringer et al. 2021 (decoders vs behavior).
- Bigelow et al. 2025 and Xiong et al. 2026 (closest precedents); Zhao et al. 2021 and Zhou et al. 2024 (contextual bias, calibration).

## Work log
- 2026-12-05 (claude): Created at the student's request ("lets add that to the plan"), after D-036. Plan in DECISIONS D-037 (proposed). Nothing built or run yet.
- 2026-12-05 (claude): Upgraded at the student's request: the Bayesian observer as the main model, with the simpler biased prototype observer as a baseline and the strategy-switching observer as the rival. Added the novelty-strengthening items:
  - calibration with no extra model runs as the headline test;
  - frozen specification before test;
  - falsifiable predictions on m = 4 orders and on a new-stimulus set (one short GPU run, needs the go);
  - 2B vs 9B prior over-weighting and evidence efficiency.
- 2026-12-05 (claude): Implemented at the student's request ("do all the implementation for it").
  - **Code:** `src/icl_geometry/analysis/observer.py`, `scripts/run_exp1_observer.py` (fit/freeze/test/test-new modes; test modes refuse unless `configs/observer_frozen.yaml` is committed unchanged and the tree is clean). Figures `observer_summary`, `observer_orders` in `scripts/make_figures.py` (manifest entries pending runs).
  - **Tests:** `tests/test_observer.py` (DBM against Laplace's rule, recency, sequence-fit recovery, LLR against a direct computation, the leak check, calibration, SDT recovery, logistic and switching recovery), `tests/test_observer_script.py`, figure fixtures. Commits 456f6aa, 65e38ca.
  - **6b prompt set:** `configs/prompts/exp1_orders70_test.yaml` (16,800 test prompts, hash f2d46ca24ffc; all 70 m = 4 orders x 240 prompts, label-balanced, 0 items shared with any val set) and `configs/runs/exp1_orders70_test_2b-base.yaml` (needs the go on compute).
  - **A leak found and fixed:** the first 2B fit whitened with a covariance pooled over all items, the prompt's own included. With fewer items than dimensions, the ideal observer was 100% correct on val at every shrinkage < 1. Stopped, not used. Sigma now comes from the other categories (leave-pair-out, Woodbury); D-037 updated.
  - **2B fit on val:** `results/20261205-1801_exp1observer_qwen3.5-2b-base_observer-fit-2b`.
    - Selection: state 7, lam = 1 (Euclidean). Whitening makes a more accurate ideal observer (0.98 vs 0.967) but predicts the model less well.
    - DBM: alpha_trans 1.0, alpha_label 0.05 (both at grid edges), R^2 0.572 vs flexible linear 0.679 and pattern categories 0.706.
    - OOF gain over order (nats/prompt): Bayesian +0.0122, simple +0.0112, prototype + order +0.0094, theory + order +0.0028, switching -0.039, measured prior + order +0.059.
    - Weights: prior/evidence SD m2 5.06 [3.91, 7.22], m4 0.81 [0.63, 1.07]; evidence weight m2 0.071 [0.052, 0.087], m4 0.200 [0.165, 0.234].
    - Calibration, no extra pass: fixed context 0.716 -> 0.752 (N/A 0.715; batch 0.812 / 0.835; best threshold 0.911); main val, known label sets: 0.748 -> 0.772.
    - SDT: theory vs d' 0.592 vs soft error 0.591 (no gain); criterion -0.10; task level with the predicted prior removed 0.382 vs raw 0.388 (no gain).
    - Readout efficiency: m2 0.24-0.30, m4 0.72-0.86.
  - **9B theory, corrected (D-033):** `results/20261205-1801_exp1_qwen3.5-9b-base_analysis-9b-val-eq1fix` (val, state 20, rho 0.351; the old 888cd3 gave 0.341).
- 2026-12-06 (claude): The student gave the go for the remaining local runs. Done (local, one at a time, 2 threads):
  - **9B fit:** `results/20261207-0036_exp1observer_qwen3.5-9b-base_observer-fit-9b` (state 17, lam 0.75, tied with Euclidean; DBM R^2 0.23).
  - **Freeze:** `configs/observer_frozen.yaml` + `docs/predictions/observer_exp1_orders70_test.csv`, commit 8e30863, before any test evaluation.
  - **2B test, evaluated once:** `results/20261207-0037_exp1observer_qwen3.5-2b-base_observer-test-2b`.
    - Bayesian over order +0.0110 [0.0063, 0.0151]; over switching +0.0519 [0.0446, 0.0575], so additive integration.
    - Not better than prototype + order (+0.0020 [−0.0008, 0.0041]).
    - Label-sequence calibration on main test 0.761 -> 0.783.
    - The frozen prior ranks the m = 2 orders (0.83 / 1.00) but not the m = 4 ones (0.31 / −0.03).
    - SDT and removing the prior: no gain.
    - Full list in DECISIONS D-037 "Results".
  - **Figures:** `figures/observer_summary.png`, `figures/observer_orders.png` (exploratory).
  - **Remaining, needs the go on compute:**
    - 6b (RUNLOG job 15, then `--mode test-new`);
    - fixed-context test calibration (after job 6);
    - 9B test and readout efficiency (after jobs 3, 13, 14).
  - Status -> review: the results need the student's reading, and the rest waits on compute.
- 2026-12-07 (claude): Compute done (Modal, 978dfa2):
  - **6b CONFIRMED:** frozen prior vs the 70 orders' measured prior Spearman 0.39 (p = 0.001); vs the model's log-odds 0.70 (p < 0.001). Predicted accuracy is compressed. `…0104_exp1observer_…_observer-new-orders`.
  - **Test fixed-context calibration from the label sequence:** 0.735 -> 0.779 (35% of batch's gain). `…0105_exp1observer_…_observer-test-fixedctx`.
  - **9B test, once:** Bayesian over order +0.0059 [0.0029, 0.0091], additive over switching +0.036, tie with prototype + order. `…0931_exp1observer_…-9b`.
  - Figures updated. Full numbers in D-037. Status stays review.

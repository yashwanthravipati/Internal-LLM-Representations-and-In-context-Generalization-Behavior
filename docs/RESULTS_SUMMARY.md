# Results summary (handoff for the report and presentation)

Status on 2026-12-07: **every planned analysis has run.** This page lists each headline result once, with:
- its status;
- its numbers and 95% CIs;
- the run it comes from (in `results/`);
- the figure that shows it (in `figures/`).

Details and reasoning are in `docs/DECISIONS.md` (decision numbers below). The canonical run behind each number is listed in `results/INDEX.md`.

**Status labels.** Keep them on the slides.
- **Pre-registered**: the analysis was frozen before the test split was touched, evaluated once, and Holm-corrected within its family.
- **Secondary**: pre-specified in D-023, with CIs but no multiplicity claim.
- **Exploratory**: designed after test results were seen. Choices were made on val, and some analyses were frozen before test (said where so).

## Setup in one paragraph
This is Neuro 240 Project 5. The question: does the geometry of an LLM's internal representations predict its few-shot in-context categorization?

The theory is Sorscher, Ganguli & Sompolinsky (2022). Its Eq. 1 gives the few-shot error of a prototype learner from the representation geometry. It was validated on macaque IT cortex and deep vision nets.

- **Main model:** Qwen3.5-2B-Base. **Comparison:** Qwen3.5-9B-Base.
- **Exp 1:** two categories with arbitrary labels (foo/bar, zip/zap), m = 2 or 4 demos per class, every category pair.
- **Exp 2:** items that can be grouped two ways (e.g. mammal/bird vs domestic/wild); the demos cue which grouping applies.
- **Exp 3:** Anthropic's Jacobian lens (Gurnee et al. 2026).

Test split: 89,280 Exp 1 prompts; items held out from every val set (D-009).

## 1. Pre-registered: D-023 primary family (test split, Holm over six)
Run: `results/20261130-1424_confirmatory_-_d023`. Figure: `confirmatory_summary`.

| Test | Result | Verdict |
|---|---|---|
| **P1:** Eq. 1 from neutral representations predicts the LLM's per-task error (Spearman within m) | ρ = 0.384 [0.221, 0.508] at the val-chosen state 9 (m = 2: 0.296, m = 4: 0.473); ceiling 0.874 | confirmed (Holm p 0.002) |
| **P2:** demo-order effect at m = 2 (accuracy when the answer continues the label pattern − breaks it) | +0.545 [0.522, 0.569] | confirmed |
| **P3 (Exp 2):** selectivity for the cued grouping at the answer position (states 15-19) | +0.0131 [0.0076, 0.0185] | confirmed |
| **P4 (Exp 2):** no representational shift at the query item (equivalence within ±0.0084) | −0.0015, 90% CI [−0.0029, −0.0001] | confirmed (equivalent) |
| **P5 (Exp 2):** the per-prompt shift score predicts held-out accuracy (AUROC gain) | +0.0009 [−0.0002, 0.0020], p 0.062 | **not confirmed** |
| **P6:** theory + order beats order alone (log-likelihood per prompt) | +0.0119 [0.0077, 0.0156] | confirmed |

**Corrections to keep visible** (D-033, D-032):
- **Eq. 1 bug.** It mishandled unequal category sizes and was fixed after the freeze. P1 stands as pre-registered.
  - Corrected: ρ = 0.419 at the frozen state 9.
  - Val would now pick state 13, where test ρ = 0.398 [0.236, 0.522] (`results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`).
  - Corrected P6: +0.0129 [0.0093, 0.0163].
- **P6 partly stands in for m.** P6's model has no per-m intercept, so part of its gain is SNR standing in for m. With an m term, theory + order still beats order, by +0.0028 [0.0011, 0.0048].

**Neuroscience reading:**
- P3 + P4 favor selection in the readout (Mante et al. 2013) over compression of the irrelevant dimension (Flesch et al. 2022).
- P2 is a strong sequential (choice-history) bias, as in two-choice tasks.

## 2. Pre-registered: D-030 patching family (test split, Holm over four)
Runs:
- `results/20261207-0547_patching_qwen3.5-2b-base_exp1-order-5f1811`;
- `results/20261207-0547_patching_qwen3.5-2b-base_exp2-4dd0ff`.

Evaluation: `results/20261207-0212_patchingconfirmatory_qwen3.5-2b-base_d030`. Figures: `patching`, `patching_summary_test`.

| Claim | Result | Verdict |
|---|---|---|
| **C1:** patching the answer-position state 17 restores > 50% of the order gap (Exp 1) | 0.996 [0.942, 1.050] | confirmed (Holm p 0.002) |
| **C2:** patching the query word (states 5-14) restores almost none (equivalence ±0.235) | 0.027 [0.013, 0.041] | confirmed |
| **C3:** the other cue's answer-position state shifts the answer vs a shuffled control (Exp 2) | −0.116 [−0.177, −0.056] | confirmed |
| **C4:** the same patch at the query word does nothing (equivalence ±0.029) | −0.002 [−0.013, 0.009] | confirmed |

**Reading:** in both experiments, what changes the answer is carried at the answer position, not in the query word's representation. This is the causal counterpart of P3/P4.

## 3. Secondary (pre-specified in D-023; CIs, no multiplicity claim)

| Analysis | Result | Run / figure |
|---|---|---|
| **Template robustness** (T-101; P1/P2 with an "Input:/Output:" template, 23,040 test prompts) | Holds. P1 corrected (D-033): ρ = 0.440 [0.188, 0.623], p 0.002, at the val-chosen state 13; 0.491 at the frozen state 9 (arrow: 0.398 and 0.419). P2 +0.649 [0.617, 0.680] (arrow +0.545). Before the correction, P1 at state 9 was 0.492 | `results/20261207-0939_exp1_qwen3.5-2b-base_analysis-io-eq1fix`, `…1706_exp1p2_…_p2-io-f97434` (behavior `…1652_…_main-test-io-538f8b`) |
| **Human geometry** (THINGS similarity judgments) in Eq. 1 vs the LLM's own (544 tasks) | human ρ 0.239 [−0.030, 0.444] vs LLM 0.445 [0.286, 0.578]; difference −0.206 [−0.384, −0.057] | `results/20261205-1645_exp1human_…_human-geometry-eq1fix` / `exp1_human_geometry` |
| **Logistic model** (category bootstrap) | SNR +0.245 log-odds per SD [0.165, 0.355], over order, m and label | `…1649_exp1logit_…-logit-eq1fix` / `exp1_logit` |
| **Demo order vs geometry** for the LLM's margin (out-of-fold R²) | order adds +0.189 [0.171, 0.209] over geometry; geometry adds +0.028 [0.021, 0.035] over order | `…1647_exp1order_…-order-eq1fix` / `exp1_order` |
| **Decoder of the model's own states vs its answers** (state 20, from val) | decoder 0.925 vs LLM 0.745; on m = 2 "breaks" prompts 0.866 vs 0.328 | `…1726_readoutalign_…-c8f273` / `readout_alignment` |
| **H4, rule readout** (J-lens, Exp 2) | a stated rule is readable: explicit − random label +0.096 [0.085, 0.107] (logit lens +0.057). An inferred rule is not: −0.0003 [−0.0018, 0.0011] | `…1956_exp3readoutstats_…-aab5f0` / `h4_readout` |
| **H5, J-space vs full states** (Exp 2 shift score) | test AUROC 0.47-0.50 (J-space) vs 0.54-0.56 (full): no advantage | `…1937_exp3jspace_…-h5-9e7ef8` / `h5_auroc` |
| **Method A** (Eq. 1 in J-lens code spaces, Exp 1) | none beats full states. J-space ρ 0.248 vs full 0.398 (difference CI [−0.320, 0.018]); concept codes 0.391 | `…1648_exp1lensgeom_…-eq1fix` / `exp1_lens_geometry` |
| **Label readout** (T-046) | on m = 2 "breaks" prompts the correct label leads in the lens up to lens layer 13, then the pattern takes over | `…1937_exp1labelreadout_…-4f7757` / `exp1_label_readout` |
| **9B replication** (test) | P1-equivalent ρ = 0.405 [0.260, 0.530] (state 20 from val); order effect +0.355 [0.326, 0.382]; accuracy 0.825 (2B 0.745) | `…0229_exp1_qwen3.5-9b-base_analysis-9b`, `…0243_exp1p2_…` |
| **Instruction-tuned 2B** (val only, before the Eq. 1 correction) | ρ 0.480 [0.332, 0.587] at state 14 | `…0728_exp1_qwen3.5-2b_exploratory-b6780d` |

## 4. Exploratory (designed after test results; choices on val)

**Where the theory-behavior gap comes from** (D-032; `results/20261205-1654_exp1gap_…_gap-test`, figure `exp1_gap`).
- At m = 2 the LLM errs 0.392 vs Eq. 1's 0.089.
- Prompts with no simple label pattern already carry most of the gap. The order shortcut mostly moves errors between "continues" and "breaks" prompts.
- This is an accounting split, not a causal one.

**The readout bottleneck, 2B and 9B** (D-035; figure `readout_bottleneck`).
- A decoder of the model's own states reaches theory-level accuracy (0.87-0.93), while the answers lag:
  - no-pattern prompts: 2B 0.62, 9B 0.69;
  - "breaks" prompts: 2B 0.33, 9B 0.51.
- An m-shot prototype on the model's own in-context states, using only the prompt's demos, also gets 87%, so the decoder isn't just learning the task (D-036).
- Neuro link: decoders vs behavior (Stringer et al. 2021).

**The content-free prior and calibration** (D-035, D-036; `…1657_exp1priorchecks_…`, figure `prior_checks`).
- The model's query-blind "N/A" margin predicts its answers far better than geometry: +0.059 nats/prompt over order. But it is a measurement on the model itself, not a theory.
- A batch estimate of each context's bias raises fixed-context accuracy from 0.716 to 0.812-0.835 (best threshold 0.911). "N/A" calibration does nothing (0.715).
- Most of the 2B's error in a context is an offset, not failed discrimination.
- With the prior removed, the theory tracks the model better: ρ 0.398 → 0.449.

**Causal steering** (D-031; `…0614_steering_…_test-79fde9`, figure `steering`).
- Removing the label-order direction at state 19 lowers the order effect by 0.093 [0.077, 0.110], which is 0.073 [0.043, 0.103] beyond variance-matched random directions.
- Accuracy is unchanged: it trades between pattern types and doesn't move the model toward the category evidence.

**In-context geometry, Kirsanov design** (D-035; jobs 11/12, figures `context_geometry_exp1`, `context_geometry_exp2`).
- Exp 1: a demo context sharpens the query items' category separation in middle states (+0.21 to +0.39).
- Exp 2: a small change, the same for the cued and the uncued grouping, and the same with random-label or swapped-cue demos. So it is not specific to the cued grouping, which agrees with P3/P4 and C3/C4.

**The student's own predictor: a Bayesian observer** (D-037; frozen before test; figures `observer_summary`, `observer_orders`).
- *The model.* Evidence = the log-likelihood ratio of the prompt's demos in the neutral representations. Prior = Yu & Cohen's (2008) Dynamic Belief Model of sequential expectations over the demo labels. The two are added with fitted weights.

| Result | 2B | 9B |
|---|---|---|
| Gain over the order baseline (nats/prompt) | +0.011 [0.006, 0.015] | +0.0059 [0.0029, 0.0091] |
| Adding prior and evidence vs switching between them | +0.052 [0.045, 0.058] | +0.036 [0.031, 0.042] |
| vs the best external predictor (prototype + order) | +0.002 [−0.001, 0.004], a tie | −0.0001, a tie |
| Prior over-weighting at m = 2 (val) | 5.1 [3.9, 7.2] | 3.5 [2.7, 5.1] |
| Prior over-weighting at m = 4 (val) | 0.81 [0.63, 1.07] | 0.81 [0.57, 1.28] |
| Evidence used, share of ideal (m = 2 / m = 4) | 7% / 20% | 7% / 29% |
| Readout efficiency (m = 2 / m = 4) | 0.25-0.31 / 0.71-0.86 | 0.36-0.48 / 0.83-0.98 |

- *Additive vs switching:* the model adds prior and evidence; it doesn't switch between them. Neuro link: choice-history biases (Urai et al. 2019).
- *2B vs 9B:* the CIs overlap, so no weight difference is shown.
- *Falsification on new stimuli: confirmed.*
  - The test: all 70 m = 4 label orders, 16,800 test prompts, built after the freeze.
  - The frozen prior ranks each order's measured bias (Spearman 0.39, p 0.001) and the model's log-odds (0.70, p < 0.001).
  - Its accuracy predictions are compressed: 0.85-0.91 predicted vs 0.54-0.97 observed.
- *Calibration from the label sequence alone, no extra model run:* test fixed-context accuracy 0.735 → 0.779, about 35% of batch calibration's gain.
- *Negatives:*
  - the model's evidence matches the Euclidean prototype (Sorscher's learner), not the Bayes-optimal whitened one;
  - separating sensitivity from bias doesn't improve the theory fit;
  - the sequence model explains the 9B's prior poorly (R² 0.23-0.25).

**Where the order overtakes the evidence, and how big each order's bias is** (D-038; frozen on val, test once; part B post hoc; figures `lens_observer`, `lens_observer_val`, `order_size`).
- *Part A, lens tracking.*
  - *Method.* At the answer position, every lens layer's margin for the correct label is regressed on the observer's two signals: the label-order prior and the category evidence. This is done for the J-lens and the logit lens. The method was checked against the official `jlens` code and the literature (`docs/background/lens_methods_check.md`).
  - *Test, Jacobian lens, m = 2:*
    - the evidence is readable from lens layer 11 (0.022 [0.009, 0.037] over layers 11-12);
    - the order overtakes it from layer 13 (pre-stated 13-15);
    - at layer 15 (state 16) both jump to most of their final size, the same state where patching restores half the order gap (D-030);
    - at the output, the order weighs about 6 times the evidence.
  - *Not confirmed:*
    - that the evidence is *ahead* of the order before the crossover (test: equal);
    - that the J-lens beats the logit lens at m = 2 (+0.012 [−0.005, 0.029]). It does at m = 4 (+0.019 [0.004, 0.035]).
  - *m = 4:* the evidence is ahead from layer 11, and the order never outweighs it.
- *Part B, size of each new order's bias* (70 m = 4 orders, each predicted from a fit on the other 69):

| Prediction | r | MAE | other |
|---|---|---|---|
| Model's lean (log-odds), from the label order alone | 0.85 [0.75, 0.91] | 0.27 logits | slope 1.00; the "N/A" prior: r 0.74, MAE 0.35 |
| Accuracy per order, frozen observer | 0.16 | 0.061 | predicted range 0.85-0.91 |
| Accuracy per order, prior weight refitted | 0.83 [0.68, 0.91] | 0.039 | slope 1.21 [0.97, 1.42]; predicted 0.61-0.92 vs observed 0.54-0.975; +0.059 nats/prompt [0.041, 0.081] |

- *Why the frozen observer compressed:* its m = 4 prior weights were estimated from six orders and had the recency part's sign wrong. Refitting the level alone does nothing (+0.001); refitting the prior weight fixes it.

**The refined observer confirmed on new prompts; choosing orders; the model's sequence memory vs humans'** (D-039; parts A and B frozen before a new GPU run; figures `observer_v2`, `order_choice`, `dbm_params`).
- *A. Observer v2 on new prompts.* The new set has 70 orders × 240 new base prompts. Its predictions were committed before the run, and all three criteria are met:

| Per label order | Observer v1 (D-037) | Observer v2 |
|---|---|---|
| Accuracy, predicted vs observed (r) | 0.24 | **0.77** [0.56, 0.87] (slope 1.05) |
| Size of the bias (model's lean, logits) | — | **r 0.83, MAE 0.30** (constant 0.47; difference [−0.28, −0.05]) |
| Per prompt | — | +0.049 nats over v1 [0.027, 0.068] |

- *B. The observer chooses the order* (new set, v2, out of sample; it never sees the answer):
  - the 10 orders it recommends give 90.2% accuracy, against 85.3% for the average order (+4.9 points [3.0, 6.7]);
  - the 10 it flags give 70.0% (−15.3);
  - first set (v1, seen data): +4.1 [2.4, 5.8].
  - Picking the order that leans toward the observer's own geometric guess gives 96.7% (the guess alone: 97.1%). The order effect is a lever strong enough to make the model adopt the observer's answer.
- *C. Sequence memory vs humans* (DBM persistence, 1 = never forgets):
  - The 2B continues the observed repeat/alternate pattern, as humans do, but never forgets transitions within the prompt: α_t = 1.00 [0.98-1.00] on both 70-order sets.
  - Humans' values are 0.51-0.77 on the same model (Yu & Cohen 2008; Wilder et al. 2009). At α = 0.77 the model's fit drops to 51-66% of its best.
  - Its "last label" component remembers about one label (poorly identified). That is shorter than human base-rate tracking (0.66-0.97) and matches LLM recency bias.
  - The 9B (12 orders only) looks more human-like, but weakly identified: α_t 0.88 [0.80, 0.94].
  - Caveat: one 4-8 label prompt vs hundreds of human trials, so the comparison is qualitative.

**Knocking out the components that carry the habit: an analogue of PPC inactivation** (D-040; every set chosen on val and frozen (b2071aa) before one test run on 44,640 m = 2 test prompts; figures `ablation`, `ablation_pure`).
- *The question.* Akrami et al. (2018) silenced rat posterior parietal cortex. That removed the bias from past trials, and performance rose where the bias had hurt and fell where it had helped. Here every head and MLP (360) is mean-ablated at the answer token, to find out whether the label-order habit can be switched off without removing the category evidence.
- *Val scan.* The strongest habit carriers also carry evidence: across components the two scores correlate at r = 0.75. The last MLP (L23) and late attention heads (L19, L15, L23) act as a shared gain on the readout. Knocking out the top k removes the habit (order effect 0.54 → 0.04) and the evidence with it (accuracy → 0.47). No k passed the damage check.
- *Pre-registered test: L23.mlp* (k = 1, the committed fallback):

| Criterion | Result | Verdict |
|---|---|---|
| A1, the habit drops (order effect, minus matched sets) | −0.150 [−0.191, −0.109] | met |
| A2, accuracy rises (minus matched sets) | −0.030 [−0.045, −0.015] | **not met**: accuracy falls |
| A3, pattern-breaking prompts improve | +0.057 [+0.032, +0.084] | met |
| B1, the observer's prior weight falls and its evidence weight holds | ρ_Q 0.66 [0.65, 0.67], ρ_E 0.63 [0.56, 0.70] | **not met**: both fall alike |
| B2, the observer's frozen prediction of the accuracy change | predicted −0.023; observed −0.021 [−0.030, −0.013] | met |

- *Exploratory: the 16 "pure" habit carriers* (habit carriers that individually spare the evidence; ranking designed after the val scan, set and criteria fixed on val). They are 12 mid-layer Gated DeltaNet heads (blocks 12-18), 2 full-attention heads of block 11, and the MLPs of blocks 19 and 22.

| Criterion | Result | Verdict |
|---|---|---|
| A1, the habit drops (minus matched) | −0.382 [−0.424, −0.342]; order effect 0.545 → 0.207 | met |
| A2, accuracy rises (minus matched) | +0.039 [+0.021, +0.057]; from unablated 0.608 → 0.647, +0.039 [+0.030, +0.048] | met |
| A3, pattern-breaking prompts improve | +0.245 [+0.215, +0.276] (continues −0.137) | met |
| A4, evidence spared (no-pattern accuracy, minus matched) | +0.009 [−0.018, +0.036] | met |
| B1, prior weight falls, evidence weight holds | ρ_Q 0.32 [0.30, 0.33], ρ_E 0.96 [0.85, 1.05] | met |
| B2, frozen observer prediction | predicted +0.016; observed +0.039 [+0.030, +0.048] | **not met**: the observer underestimates the gain |

  - This is Akrami's pattern: breaks prompts gain, continues prompts lose, and overall accuracy rises. The gain is two-thirds of the +0.06 ceiling from removing each order's mean lean (val).
  - The removed signal correlates 0.57 with the observer's prior and 0.01 with its evidence.
  - The geometry link is unchanged (Spearman with Eq. 1: 0.320 → 0.317).
- *Exploratory sets on a 6,000-prompt subset of the test:*
  - **Double dissociation.** The 8 strongest evidence carriers lower accuracy (−0.026) and no-pattern accuracy (−0.029) without lowering the habit (order effect +0.031; ρ_Q 1.00, ρ_E 0.87). They are the mirror image of the pure set.
  - **Evidence suppressors.** These are 8 components (mostly full-attention heads in blocks 11-23) whose knockout alone raised the correct-label margin most on val. Knocking all 8 out raises accuracy **0.603 → 0.756 (+0.153 [+0.133, +0.175])** and no-pattern accuracy +0.222. In the observer's terms the evidence weight rises ×4.7 [3.7, 6.5] and the prior weight ×1.7. So the readout bottleneck (D-035) is partly active damping of the evidence by specific heads. The six mid-layer MLPs that the val k = 32 random sets shared do nothing alone.
  - **All 71 pure carriers:** accuracy +0.047, ρ_Q 0.30, ρ_E 1.15.
  - **The habit's memory.** A DBM fit to what the pure set removes gives a transition persistence of 0.44 [0.26, 0.95] (R² 0.49). That is finite memory near the human values (0.51-0.77), unlike the model's overall prior (1.00). Exploratory, with a wide interval.
- *For the observer.*
  - Its prior term has a causal, separable counterpart: the pure set takes out two-thirds of the prior weight and none of the evidence weight.
  - It predicted the pre-registered intervention's accuracy change almost exactly.
  - Its evidence term is the weak link. When the prior is removed the model gains more than the observer predicts, and specific heads damp the evidence the model has. A better evidence term, or a readout-gain term for the suppressors, is where to improve it.

**Trying to improve the observer from outside the model** (D-041; candidates on val; observer v3 frozen (ff216a8) and tested once).
- **On val, none of these help:** leaky (recency-weighted) evidence, exemplar evidence, evidence × prior, a second prior timescale, extra layers, the Eq. 1 SNR.
  - The model weighs all demos equally (the best leak is none).
  - The prototype beats the exemplar rule, as Sorscher's learner assumes.
- **One term helped on val:** each item's own lean toward a label word, from a separate no-demo prompt (a stimulus-specific prior): +0.0082 nats/prompt [+0.0018, +0.0147].
- **It was not confirmed on held-out prompts** (foo/bar only):
  - main test +0.0028 [−0.0026, +0.0078];
  - the two 70-order sets +0.0001 and −0.0027.
  - The lean still correlates 0.28 with the model's margin on test, so it is real but adds too little beyond the observer.
- **Conclusion:** with outside quantities the observer is at its limit. What it misses is in the model's in-context processing (D-040's suppressor heads, D-035's in-context sharpening).

## 5. Null and negative results to report
- **P5:** the shift score doesn't predict held-out accuracy.
- **H5 and method A:** J-space geometry doesn't beat full states. J-space is worse.
- **Human geometry:** human (THINGS) geometry predicts the model worse than its own geometry does.
- **Inferred rules:** they are not readable in the J-lens (H4); only stated rules are.
- **Steering:** it reduces order-following without improving accuracy.
- **Observer:** it ties prototype + order rather than beating it. Signal-detection splitting adds nothing.
- **Lens tracking (D-038):**
  - "the evidence leads the order before the crossover" did not replicate on test;
  - the J-lens advantage over the logit lens holds at m = 4, not at m = 2.

- **Observer v3 (D-041):** the item-lean term was not confirmed on any of three held-out sets.
- **Ablation (D-040):**
  - the pre-registered L23.mlp knockout lowers accuracy (A2 and B1 not met), because the strongest habit carriers are shared-gain components that carry evidence too;
  - the observer under-predicts the pure set's gain (B2 not met);
  - no ablation improves the geometry link (Eq. 1 Spearman unchanged or lower).

## 6. Caveats for slides
- **P1:** report the pre-registered 0.384 as the confirmatory number. Report the corrected values (0.398 at the val-chosen state 13; 0.419 at state 9) as the D-033 correction.
- **P6:** its gain partly reflects SNR standing in for m (see §1).
- **Gap shares:** an accounting split, not causal.
- **Exploratory labels:** everything in §4 is exploratory. The D-037 test evaluations were frozen before test, and 6b was tested on stimuli built after the freeze.
- **D-038:**
  - part A's window and claims were fixed on val (commit b3ee339) before the single test run;
  - part B is post hoc on data seen in 6b, though every order is predicted out of sample;
  - the lens is observational, and the causal side is D-030's patching.
- **D-039:**
  - parts A and B on the new set were frozen (commit 2f90449) before its GPU run, so they are confirmations on new stimuli;
  - observer v2 itself was built post hoc (D-038 part B);
  - part C is descriptive.
- **D-040:**
  - only the L23.mlp test was pre-registered before any run;
  - the pure ranking, the evidence-suppressor set and the other extra sets were designed after the val scan, chosen on val only, and tested once;
  - the controls (5 matched sets on test; three of the L23.mlp controls are the same MLP) are a small sample, not a 200-set null;
  - mean ablation at the answer token only; self-repair is part of the measured effect.
- **Run IDs:** Modal runs use UTC, laptop runs local time, so IDs from the two hosts don't sort chronologically.

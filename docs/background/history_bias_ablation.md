# History-bias inactivation: neuroscience, LLM precedents, ablation methods, Qwen3.5 architecture

Literature notes for the proposed experiment: an LLM analogue of Akrami et al. (2018). The plan is to find the components that write the label-order (sequential) prior into the answer position, ablate them, and test two things: does the order effect fall, and does accuracy rise toward the decoder's level?

Compiled 2026-12-09. Read-status tags:

- **[FULL]**: full text read. "Targeted" means the full text was available and the relevant sections were read closely.
- **[ABSTRACT]**: abstract or arXiv/HF metadata only.
- **[SECONDARY]**: known only through another source.

Anything marked **[inference]** is ours, not the source's. Verbatim quotes are in quotation marks.

---

## 1. Akrami et al. (2018) and other perturbations of history bias

### 1.1 Akrami, Kopec, Diamond & Brody (2018), Nature 554:368–372

- **Published version:** "Posterior parietal cortex represents sensory history and mediates its effects on behaviour", doi:[10.1038/nature25510](https://www.nature.com/articles/nature25510). The Nature page redirects to a login, so **I could not read the published version**. Its abstract was read via [Europe PMC (PMID 29414944)](https://europepmc.org/article/MED/29414944) **[ABSTRACT]**.
- **Preprint read instead:** bioRxiv v4, "Posterior parietal cortex represents sensory stimulus history and is necessary for its effects on behavior", posted 25 Nov 2017, [doi:10.1101/182246](https://www.biorxiv.org/content/10.1101/182246v4.full.pdf) **[FULL, preprint v4, 42 pp. incl. Methods and Extended Data legends]**.
- **Caveat:** all numbers below come from the preprint. The published version may differ in numbers and wording. Note the title softened from "is necessary for" to "mediates".

**Task (auditory parametric working memory, PWM)**
- Rats compare two pink-noise stimuli, `sa` then `sb`, separated by a 2–12 s delay. They are rewarded for reporting which was louder: "rats were rewarded for correctly reporting which of the two was louder".
- Trials are generated independently, so stimulus history is uninformative: "in our laboratory task, in which each trial is generated independently, such biases, on average, produce suboptimal performance."
- **Contraction bias:** the memory of `sa` drifts toward the mean of past stimuli. This sets up two trial types:
  - **Bias+**: pairs where the drift moves `sa` away from the `sa = sb` diagonal, so the bias helps.
  - **Bias−**: pairs where the drift moves `sa` toward the diagonal, so the bias hurts.
- History effect, controlling for previous choice and reward: "slope = -3.06 percent per decibel ... p < 0.0001".
- Logistic regression on 468,165 trials from 25 rats: sensory-history weights are "significantly larger than those for correct side history (p<0.001)".

**What was inactivated, and when**
- **Method:** "We injected bilaterally an AAV virus that drives expression of the light-activated inhibitory opsin halorhodopsin eNpHR3.0, under the CaMKIIa promoter (center of injection, AP -3.8 mm and ML 2.5 mm from Bregma ...)". A 532 nm laser at 25 mW was used.
- **Trials:** "we inactivated PPC during a randomly chosen 20% of trials". The main experiment is full-trial inactivation (Fig. 3a).
- **Spread:** estimated inhibition radius "~750µm from the tip of the optic fiber".
- **Animals:** "4 for optogenetic inactivations" (Methods). One Extended Data panel averages "44 sessions from 3 animals". Sham control: "rats with optic fibers but no virus had no effect (n=2)".
- **Epoch-specific inactivation (Fig. 3h):** inactivating during `sa`, the delay, or `sb` separately. "Only inactivation of PPC during delay produces significant effect (permutation test, sa, 'laser off - on': p = 0.17; delay : p < 0.0001 ; sb, : p = 0.18 ; sa vs. delay: p = 0.03, sb vs. delay: p = 0.02)."

**Effect on the history (contraction) bias**
- "bias as a function of the previous trial's stimuli was markedly reduced". Figure 3e legend: "laser off: slope of -4.74, p = 0.0017; laser on: slope of -1.36 p = 0.42; laser on vs. off: p=0.044".
  - The main text gives the two p-values the other way round ("laser off: p=0.42; laser on: p=0.0017"). That looks like a transposition in the preprint; the legend is internally consistent.
- **Regression weights:** "PPC inactivation significantly reduced sensory history regression weights (Fig. 3f), and no other regression terms were significantly affected". A model with only the history weights reduced "was sufficient to reproduce the experimental data (Fig. 3g)".
- Authors' summary: "PPC silencing appeared to have no impact on working memory but specifically and substantially reduced sensory history effects. This reduction did not persist into future trials".

**Effect on performance, and the main caveat**
- Headline: "we were surprised to instead observe an improvement in psychometric performance in all animals tested (Fig. 3c)".
- **The improvement was not uniform across trial types.** "However, the effect was not simply an overall performance improvement: looking beyond the psychometric stimuli, while performance was indeed improved with respect to control on Bias- trials, PPC silencing instead impaired performance on Bias+ trials (Fig. 3d). Moreover, the difference between Bias+ and Bias- trials was eliminated, as was their difference from control average performance".
- Fig. 3d statistics: "'Bias +' - 'Bias -' significantly different from zero, laser off, p < 0.00001; laser on, p = 0.706; laser off vs on, p < 0.01; two-way ANOVA, interaction of laser on/off and 'Bias+'/'Bias-': p < 0.01".
- **The preprint text gives no single overall % correct change on the standard stimulus set.** The "improved performance" claim rests on:
  - the psychometric (near-threshold) curves (Fig. 3c);
  - the Bias− improvement;
  - a model showing that reducing history weights "is sufficient to improve psychometric performance".
- Per-pair % correct, laser on vs off, appears only as numbers in a figure panel (Extended Data Fig. 9b), not in the text.
- Published abstract (Europe PMC): "silencing the PPC significantly improved performance. Quantitative analyses of behaviour revealed that this improvement was due to the selective reduction of the effects of prior sensory stimuli."

**Electrophysiology (correlational)**
- 936 units from 5 rats; 361 analysed (firing rate ≥ 2 Hz).
- In the inter-trial interval (ITI), "a large fraction of PPC neurons carried significant information about the previous trial stimuli (22% of analyzed neurons)". Delay activity carried little information about the current `sa`.
- Across rats, the history information in PPC during the new trial tracked each rat's behavioural history bias: "Spearman's rank correlation r=1, p<0.01 during current trial; r=0.3, p=0.68 during ITI". This rests on n = 5 rats.

**Caveats to carry into our design**
1. **Trade-off between trial types.** Bias+ got worse and Bias− got better. The net gain appears where the prior hurts (Bias−) and on hard, near-threshold stimuli.
   - Our analogue: pattern-continuing prompts (prior helps) vs pattern-breaking prompts (prior hurts). Our 2026-12-07 steering result ("errors traded between pattern types") is the same signature.
2. **Small samples:** 4 opto rats (3 in some session-level panels), 2 sham, 5 recorded rats.
3. **Epoch specificity:** only delay-period inactivation mattered.
4. **History is uninformative by design here.** Contrast Hwang et al. (2017) below, where history could be adaptive and inactivation helped or hurt accordingly.
5. **Secondary support** from Akrami's later lab paper: PPC inactivation reduced contraction bias "without impacting non-sensory biases". Source: Boboeva, Pezzotta, Clopath & Akrami 2024, eLife, [PMC11042808](https://pmc.ncbi.nlm.nih.gov/articles/PMC11042808), quoted in `human_sequential_params.md` §3a **[SECONDARY]**.

### 1.2 Hwang, Dahlen, Mukundan & Komiyama (2017), Nat Commun 8:1242, "History-based action selection bias in posterior parietal cortex"

Source: [PMC5663966](https://pmc.ncbi.nlm.nih.gov/articles/PMC5663966), Europe PMC full-text XML **[FULL]**.

**Task**
- Head-fixed mice use a joystick in a visually instructed 2-alternative choice task with a 2 s memory period.
- Accuracy plateaus near 60%: "With the 2-s memory period, the discrimination performance rarely improved above 60%".
- Choice is modelled as stimulus plus choice-outcome history. History strategies were idiosyncratic: "53% of sessions showed significantly adaptive strategies, while 24% were significantly maladaptive".
- **Unlike Akrami, history could be adaptive here.** The stimulus rules repeated the stimulus after errors and switched it after three rewarded repeats.

**Inactivation**
- Method: "We injected Cre-dependent AAV encoding Channelrhodopsin-2 (ChR2) in PV-Cre mice ... (N = 8). ... blue light was applied bilaterally to inactivate PPC during the ITI of a small subset (~15%) of trials".
- Comparison conditions:
  - trial-period inactivation;
  - M1 inactivation;
  - light aimed at the head bar.

**Effect on bias**
- "PPC inactivation during the ITI weakened the dependency of subsequent action choice on choice-outcome history."
- Weight changes: "The weight magnitude for choice history, outcome-choice interaction history, and constant significantly decreased by PPC ITI inactivation (bootstrap, p < 0.001, p < 0.001, and p < 0.05 respectively)".
- Trial-period inactivation had no effect: "perturbation after stimulus onset did not cause a measurable effect on behavior".
- Head-bar light: "Such an effect was not observed in control sessions of the same mice in which the light was directed at the head bar".

**Effect on performance: two-directional, set by whether the history strategy was adaptive**
- "the change in behavioral performance induced by PPC ITI inactivation was negatively correlated with the degree of adaptiveness of the strategies".
- Mechanism in the authors' words: inactivation "improves performance in sessions with maladaptive strategies, whereas it deteriorates performance in sessions with adaptive strategies".
- Slope vs control: "significantly steeper in the inactivation sessions compared to control sessions (bootstrap; 56 inactivation vs. 106 control sessions; p < 0.005)".
- No mean accuracy change is reported.

### 1.3 Hwang et al. (2019), Neuron 104:1–15, "Corticostriatal flow of action selection bias"

Source: [doi:10.1016/j.neuron.2019.09.028](https://doi.org/10.1016/j.neuron.2019.09.028); PDF from the [Komiyama lab](https://komiyamalab.biosci.ucsd.edu/wp-content/uploads/2021/05/hwang_komiyama_Neuron2019.pdf) **[FULL, targeted: inactivation results and Fig. 5]**.

- This is a **projection-specific** version of the 2017 experiment, using halorhodopsin, ITI light on 15% of trials, and head-bar control sessions.
- Inactivating PPC neurons that project to the striatum (PPC-STR), at the soma (n = 7 mice) or at their striatal terminals (n = 7, vs 6 GFP controls), "selectively reduced history dependence".
- Inactivating PPC neurons that project to posterior M2 (PPC-pM2, n = 8) "did not reduce history dependence" and altered movement instead.
- The PPC-STR effect size was "similar to what we observed when we inactivated the entire PPC in our previous publication".
- **Relevance to us:** a model for a *matched wrong-pathway control*. Same area, same manipulation, a different output pathway, and a different behavioural effect (a double dissociation).

### 1.4 Human stimulation studies of serial or choice-history bias

**Bonaiuto, de Berker & Bestmann (2016), eLife 5:e20047**
- Source: [PMC5243027](https://pmc.ncbi.nlm.nih.gov/articles/PMC5243027) **[FULL, targeted: human tDCS results]**.
- Design: tDCS over left dlPFC (2 mA, 20 min) during random-dot motion discrimination, n = 24.
- **Bias moved in both directions:**
  - the choice-hysteresis shift was "amplified by depolarizing stimulation (W(23) = 78, p=0.04) ... and reduced by hyperpolarizing stimulation (W(23) = 59, p=0.009)";
  - the logistic ratio of previous-choice to coherence weight "was increased by depolarizing (W(23) = 56, p=0.007) ... and decreased by hyperpolarizing stimulation (W(23) = 78, p=0.04)".
- **Accuracy did not change:** "neither depolarizing nor hyperpolarizing stimulation had an effect on the accuracy threshold of human participants (depolarizing: W(23) = 145, p=0.886; hyperpolarizing: W(23) = 118, p=0.361)". Only response times changed.
- **Lesson:** a bias can be reduced without any measurable change in accuracy.

**Barbosa et al. (2020), Nat Neurosci 23:1016, "Interplay between persistent activity and activity-silent dynamics in prefrontal cortex underlies serial biases in working memory"**
- Source: [PMC7392810](https://pmc.ncbi.nlm.nih.gov/articles/PMC7392810) **[FULL, targeted: TMS experiment]**.
- Design: single-pulse TMS to right dlPFC vs vertex, just before stimulus onset. n = 20, including a pre-registered replication of n = 10 ([osf.io/rguzn](https://osf.io/rguzn/)).
- **The perturbation *enhanced* serial bias:** "single-pulse TMS applied to the human prefrontal cortex between successive trials enhanced serial biases". Interaction statistic: "prev-curr ✕ TMS intensity ✕ coil location, t18272=2.21, p=0.027".
- Effect size and replication:
  - the effect was non-linear in intensity;
  - it weakened over the session;
  - in the replication alone it was "not significantly" stronger at PFC than at vertex over the full session (p = 0.25).
- Precision was unaffected: "behavioral performance in our task as measured by the precision of the responses was not modulated by TMS intensity in dlPFC blocks ... p>0.5".
- **Lesson:** perturbing a history store can increase the bias. The sign of an intervention's effect on bias is not guaranteed.

**Not opened.** The search found a Berkeley TMS study where parietal TMS had no effect on serial dependence, at [escholarship qt1xg8683c](https://escholarship.org/uc/item/1xg8683c); the page returned empty. Treat this as unverified.

---

## 2. LLM work that ablates or masks components behind in-context label biases

Summary table. "Bias" is the bias the authors target; "Acc." is the change in task accuracy.

| Paper | Models | Unit and intervention | Selection | Control | Effect on bias | Effect on accuracy |
|---|---|---|---|---|---|---|
| UniBias, Zhou et al. 2024 (NeurIPS) | Llama-2 7B/13B; GPT-J, GPT2-XL (appendix) | Mask attention heads + reset FFN value-vector coefficients | 3 logit-lens criteria; thresholds grid-searched on a support set of 20/class to minimise label-logit imbalance | **No random-mask control**; FFN-only vs attention-only ablation | Balanced label logits (the selection objective) | **+3.39 pts** (7B, 12-dataset mean, 1-shot); **+2.97 pts** (13B) |
| Yu & Ananiadou 2024 (EMNLP) | Llama-7B, GPT-J | Zero ablation of 6 "foo" + 6 "bar" heads (diagnostic); bias fixes **re-weight attention / remove position term**, not ablation | Top-10 by causal tracing ∩ logit-increase score | None random | Majority-label bias −22%; recency bias −17% (averages of the two models) | Not reported as a mean gain; ablating one label's heads moves accuracy to that label's opposite |
| Halawi, Denain & Steinhardt 2024 (ICLR) | GPT-J (heads); GPT2-XL, NeoX, Pythia, Llama-2 (layers) | **Zero** 5 "false induction heads" | Prefix-matching score on a separate toy dataset (Unnatural) | **5 random heads** | Gap (correct vs incorrect demos) reduced 38.9% (vs 3.97% random) | Correct-demo accuracy −1.26 pts; accuracy under incorrect demos rises |
| Gao & Gao 2026 (arXiv preprint) | Qwen3-4B, SmolLM3-3B, Llama-3.2-3B (+Qwen3 0.6–8B) | **Mean-ablate** head sets | Chosen on one prompt draw, **confirmed on a fresh draw** | **Size-matched random heads from the same layers**; paired bootstrap | Removing 24 anti-recency "brakes" makes the model "prefer whichever label came last" | Margin **+1.39 nats** (vs +0.22 random), i.e. bias added while margin rose |
| Ali, Wolf & Titov 2024 (arXiv; listed as Findings of EACL 2026) | GPT-2, OPT, BLOOM, Llama-2/3, Mamba | Prune FFN neurons (copy bias) | Integrated gradients on a synthetic proxy task; layer and % chosen on proxy validation | Random pruning of the same % | Fewer copy errors | Accuracy improves on held-out ICL tasks; random pruning degrades |
| Wang et al. 2023 (EMNLP), Label words are anchors | GPT2-XL, GPT-J | Attention knockout to label words; learned anchor re-weighting | Hypothesis-driven | Random non-label-word isolation | — | Re-weighting: "16.7% average accuracy boost" (learned, not ablation) |
| Cho et al. 2025 (ICLR) | Llama 3 8B etc. | Disconnect attention edges for each circuit step | Hypothesis-driven | Random equivalent connections (mean ± std) | Explains frequency, positional and contextual biases; does not remove them | Ablation lowers accuracy (circuit is necessary) |
| Todd et al. 2024 (ICLR) | GPT-J, Llama-2 7/13/70B, NeoX | Mean-activation patching of heads into shuffled-label prompts | Average indirect effect (AIE) | — | — (task vectors, not bias) | FVs restore task accuracy |
| Olsson et al. 2022 | Small attention-only and MLP models | Knock out induction heads | Induction scores | Other heads | — | ICL score falls; ablating *other* heads can *raise* the ICL score (metric artefact) |
| Bajaj et al. 2026 (arXiv) | Llama-3.1-8B, Qwen2.5-7B, Mistral-7B, Gemma-2-9B | Zero or mean ablation of induction heads | Induction score | Random heads outside the top 300 | Serial-recall +1 lag bias reduced | Few-shot serial recall worse |

### 2.1 UniBias (Zhou, Feng, Zhu, Qian & Mao, NeurIPS 2024)

Source: [arXiv:2405.20612](https://arxiv.org/abs/2405.20612) **[FULL, targeted]**; [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/b956d55b4d15eb3f024c67f8415822e4-Paper-Conference.pdf).

**Bias types**
- Vanilla label bias, recency bias and selection bias.
- **Recency mechanism.** A head that "consistently assigns significantly larger attention weights to the final example, irrespective of the ground truth labels".
  - This head is **(layer 16, head 29) in Llama-2 7B**: "All experiments are conducted on Llama-2 7b model" for the mechanism analyses.
  - This closes the open item in `lens_methods_check.md`.

**Selection**
- Head outputs and FFN value vectors are projected through the logit lens. Three criteria select components:
  - **relatedness**: sum of label logits;
  - **bias**: deviation of per-label mean logits;
  - **low variance**: coefficient of variation across samples.
- Thresholds come from grid search on "a small subset of training data as a support set, with 20 samples for each class", choosing "the combination that results in the most balanced distribution of average label logits".
- The selection objective is label balance, not accuracy. Test sets are separate (e.g. "we randomly select 2000 samples for MMLU").

**Intervention**
- "we create masks for the attention heads in each attention layer and reset the coefficient of the biased FFN vector", via hooks.
- The replacement value is not stated. Zero is implied by "mask" but is unverified.
- Selection is per task or prompt setting. Table 2 also masks a fixed set of 8 "common" biased heads (Llama-2 7B, e.g. (19,10), (16,29), (18,1)): average 73.98 vs ICL 70.84 vs full UniBias 74.84.

**Accuracy (Table 1, 1-shot, 12 datasets)**
- Llama-2 7B: ICL 67.07 → UniBias 70.46 ("improves upon the standard ICL by a substantial margin of 3.39%").
- Llama-2 13B: 72.54 → 75.51 ("2.97%").
- Ablations (Table 3): FFN-only and attention-only each beat ICL. Example, SST-2: ICL 87.22, attention-only 94.22, UniBias 94.54.

**Controls:** no random-component control. The authors' own limitation: "our approach relies on grid searching with a small set of labeled training samples."

### 2.2 Yu & Ananiadou (EMNLP 2024), "Query and Key Matrices of In-Context Heads are Two Towers for Metric Learning"

Source: [arXiv:2402.02872](https://arxiv.org/abs/2402.02872) **[FULL]**; [ACL Anthology](https://aclanthology.org/2024.emnlp-main.192/).

**Setup**
- Models: Llama-7B (32 × 32 heads) and GPT-J (28 × 16 heads).
- Five sentence-classification datasets with labels "foo"/"bar". Prompt form: "S0 : bar S1 : bar S2 : foo S3 : foo S4 :" with correct label "foo".
- **[inference]** In every test prompt the correct label equals the most recent demo label (AA BB → B). Their in-context-head accuracy is therefore confounded with recency and label order, which is exactly the variable we study.

**Head identification and ablation**
- Heads were found by zero ablation ("setting the head's parameters to zero") combined with a log-probability-increase score; they kept the heads ranked top-10 under both.
- Headline: "intervening in only 1% heads ... affects ICL accuracy from 87.6% to 24.4%".
- Ablation is **label-specific**, not debiasing (Table 3, origin/intervened %):
  - Llama, correct = foo: knocking out fooheads takes accuracy from 86.0 to 0.01;
  - Llama, correct = bar: knocking out fooheads takes accuracy from 89.0 to 99.2.
  - Removing one label's heads simply creates a bias toward the other label.

**Bias fixes (not ablations)**
- **Majority bias:** amplify value-output vectors from the minority label positions. The accuracy change caused by imbalance "reduces 29.1% in Llama and 14.9% in GPT-J".
- **Recency bias:** remove the positional term in in-context heads. "the accuracy standard deviation reduces 23.4% in Llama and 10.6% in GPT-J".
- The abstract's "22% and 17%" are the two-model averages.
- **Mean accuracy gains are not reported.** The outcome is reduced sensitivity to imbalance or order. No random-head control.

### 2.3 Halawi, Denain & Steinhardt (ICLR 2024), "Overthinking the Truth"

Source: [arXiv:2307.09476](https://arxiv.org/abs/2307.09476) **[FULL, targeted]**. This is the closest precedent for "ablate the bias-carrying heads and see whether accuracy improves".

**Design**
- "We select the 5 heads from GPT-J with the highest PM [prefix-matching] scores, and ablate them by setting their values to zero."
- Selection used a separate toy dataset (Unnatural); evaluation used 14 datasets.
- Control: "As a control baseline, we also perform the same analysis for 5 heads selected at random."

**Results**
- "they reduce the gap between correct and incorrect prompts by an average of 38.9%, with only a small loss in accuracy for correct demonstrations".
- Table 2 averages, permuted labels:
  - top heads: ΔTP −1.26, ΔGap 38.98;
  - random heads: ΔTP 0.79, ΔGap 3.97.
- Effects vary a lot by dataset. Ethos half-permuted: −5.21% gap reduction for the top heads, i.e. the gap widened.

**Their own warning about zero ablation:** "if an attention head's outputs are on average far from zero, zeroing out that head takes the intermediate states off-distribution ... one promising future direction would be to replace head outputs by their average value".

### 2.4 Gao & Gao (2026), "A Circuit for In-Context Learning" (arXiv preprint, 3 Nov 2026)

Source: [arXiv:2611.05344](https://arxiv.org/abs/2611.05344) **[FULL, targeted: abstract, intro, methods, §8, App. E]**. Not peer-reviewed. **The most directly relevant and most recent prior work.**

**Setup**
- Arbitrary labels (foo/bar, invented words) with up to 12 demos.
- Models: Qwen3-4B, SmolLM3-3B and Llama-3.2-3B, plus the Qwen3 0.6B–8B family. All are standard transformers, not hybrids.

**Methods (essentially our proposed protocol)**
- "To knock out a head we mean-ablate it, replacing its output by its mean over the battery".
- "Every named head set is compared with random sets of the same size drawn from the same layers".
- "Every set selected on one draw of prompts is confirmed on a fresh draw".
- Effects use a paired bootstrap over prompts (4000 resamples), with the margin defined as log-prob(correct) − log-prob(other).

**Findings relevant to label order**
- Reader heads have a recency gradient "of 0.5–0.85 nats from the first slot to the last".
- **Anti-recency "brakes":** 24 heads in layers 22–34.
  - "Knocking them out on a fresh draw raises the margin by +1.39 [+0.88, +1.88], nearly tripling it, while twenty-four random heads give +0.22";
  - "with the brakes removed the model follows that gradient and prefers whichever label came last."
- **Read-out gate:** early duplicate-token heads "register whether any label has appeared twice", and this gates the readout.
  - **[inference]** This is a natural candidate for where repeat vs alternate label structure is computed in our task.
- **Implications for us [inference]:**
  - Ablation can *create* an order bias while *raising* the average margin.
  - The sign of a component's effect on order-following must therefore be part of selection. Pick components whose ablation *reduces* order-following; don't pick by |effect|.

### 2.5 Other relevant work

**Ali, Wolf & Titov, "Mitigating Copy Bias in In-Context Learning through Neuron Pruning"**
- Source: [arXiv:2410.01288](https://arxiv.org/abs/2410.01288) **[FULL, targeted]**. Listed in the ACL Anthology as [Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.13.pdf); seen in search results, PDF not opened.
- Neurons are found with integrated gradients on a synthetic vowel-counting proxy. The block and pruning rate (1–10%) are chosen on a proxy *validation* set, then applied to unseen tasks.
- "pruning these neurons consistently improves performance across a diverse set of ICL tasks", including Mamba.
- Random control: "we randomly prune the same percentage of neurons ... shows a degradation in ICL accuracy for some shot settings".

**Wang et al. (EMNLP 2023), "Label Words are Anchors"**
- Source: [arXiv:2305.14160](https://arxiv.org/abs/2305.14160) **[FULL, targeted]**.
- Isolating label words (attention knockout) in the first 5 layers changes outputs, while isolating "random non-label words" does not.
- Anchor re-weighting is a *learned* per-head attention rescaling, trained on 4 extra examples per class. It gives "a 16.7% average accuracy boost" (GPT2-XL). This is a fitted intervention, not a removal.

**Cho, Kato, Sakai & Inoue (ICLR 2025), "Revisiting In-context Learning Inference Circuit"**
- Source: [arXiv:2410.04468](https://arxiv.org/abs/2410.04468) **[FULL, targeted §5.1]**.
- Disconnecting each circuit step's attention edges lowers accuracy compared with "randomly ablating equivalent amounts of connections (mean ± std)" (Llama 3 8B).
- On biases: "the majority of attention heads almost randomly copy label token information to the query, causing the final prediction biased to the frequency of labels". They explain biases and do not remove them.

**Todd et al. (ICLR 2024), "Function Vectors"**
- Source: [arXiv:2310.15213](https://arxiv.org/abs/2310.15213) **[FULL, targeted]**.
- Heads are ranked by average indirect effect: patch a head's task-mean activation into shuffled-label prompts. They use 10 heads for GPT-J.
- Three of the top-10 AIE heads are also induction heads (prefix-matching 0.49, 0.56, 0.31). Not a bias paper, but the canonical mean-activation patching recipe for ICL heads.

**Olsson et al. (2022), "In-context Learning and Induction Heads"**
- Source: [Transformer Circuits Thread / arXiv:2209.11895](https://arxiv.org/abs/2209.11895) **[FULL, targeted]**.
- Knocking out induction heads in small attention-only models removes most of the ICL score. No ablations were run on full-scale models.
- Footnote 17 warns that "ablating most other attention heads appears to increase in-context learning", because damage to "normal prediction" raises a relative metric.
- **Lesson:** accuracy *gains* after ablation need random-component controls.

**Bajaj et al. (2026), "Temporal Dependencies in In-Context Learning: The Role of Induction Heads"**
- Source: [arXiv:2604.01094](https://arxiv.org/abs/2604.01094) **[FULL, targeted]**.
- Ablating high-induction-score heads cuts the "+1 lag" serial-recall bias; random heads outside the top 300 do not.
- Ablation method: attention scores set to −∞ (zero ablation) or to their mean.
- A cognitive-science-framed precedent: a free-recall paradigm, an ablation, and a random-head control.

**Borobia, Seguí-Mas & Tormo-Carbó (2026), "Component Ablation for Efficient Hybrid Language Model Architectures"**
- Source: [arXiv:2603.22473](https://arxiv.org/abs/2603.22473) **[ABSTRACT]**.
- Ablates whole component *types* (attention vs linear-attention pathway) in **Qwen3.5-0.8B** and Falcon-H1-0.5B, with random-removal controls. No head-level or ICL-bias analysis.

**Behavioural only** (no ablation): [Zhao et al. 2021](https://arxiv.org/abs/2102.09690) (majority and recency bias, calibration); [Lu et al. 2022](https://arxiv.org/abs/2104.08786) (order sensitivity); [Bigelow et al., arXiv:2310.17639](https://arxiv.org/abs/2310.17639) (ICL dynamics on random binary sequences, using human randomness-perception ideas) **[ABSTRACT]**.

### 2.6 Is the proposed experiment novel?

**Already done** (as of 2026-12-09 searches; arXiv moves fast, so not exhaustive):
- Ablating components that carry an ICL bias and measuring accuracy has been done for several biases:
  - vanilla label, recency and selection bias (UniBias, about +3 pts);
  - false-demonstration imitation (Halawi: −39% gap, random-head control);
  - copy bias (Ali et al.);
  - recency, with mean ablation, size-matched random sets and fresh-draw confirmation (Gao & Gao 2026).
- **Accuracy rose in UniBias, Halawi and Ali.** In Gao & Gao, removing the anti-recency brakes raised the margin but *created* recency bias. In Yu & Ananiadou, label-specific ablation just flipped which label was favoured.
- So "ablate bias components → accuracy improves" is **not novel as a generic claim**, and a held-out random-set protocol already exists (Gao & Gao).

**What our version adds** (not found in the searched literature):
1. **The target prior is sequential (transition-based).** It continues a repeat or alternate *pattern* of demo labels. Prior work targets the last label (recency), label frequency (majority), copying of an exact demo answer, or a fixed label preference.
2. **The ablation effect is read through a fitted Bayesian observer.** Does the prior weight (or the DBM transition component, α) fall while the evidence weight is unchanged or rises? This is a direct analogue of Akrami Fig. 3f, where history regression weights fell and other weights did not.
3. **A decoder ceiling.** Does accuracy move toward what is linearly decodable from the model's own states? This tests "decodable ≠ used" causally.
4. **Trial-type decomposition.** Analyse pattern-continuing vs pattern-breaking prompts separately (Akrami Bias+/Bias−; Hwang adaptive/maladaptive), and stratify by evidence strength (Akrami's psychometric stimuli).
5. **Architecture.** Per-head ablation of an ICL bias in a **hybrid Gated DeltaNet + gated-attention** model (Qwen3.5). We found only layer-type ablation in Qwen3.5-0.8B (Borobia et al.).
6. **Neuroscience framing plus a pre-registered single held-out test** with matched random-component controls and a double-dissociation positive control (see §3.5).

---

## 3. Ablation methodology

### 3.1 Zero vs mean vs resample (and optimal) ablation

**Heimersheim & Nanda (2024), "How to use and interpret activation patching"**
- Source: [arXiv:2404.15255](https://arxiv.org/abs/2404.15255) **[FULL, §2–3]**.
- Mean ablation: "overwrite targeted activations with their dataset mean value rather than zero. This is slightly more principled than zero ablating since there is no special meaning to activations being zero."
- They "recommend corrupted-prompt-based techniques, noising and denoising" (i.e. resample or interchange from a minimally different prompt), which "tend to bring the model less out-of-distribution than ablation techniques".
- **Noising vs denoising:**
  - noising (corrupt → clean) tests *necessity*;
  - denoising (clean → corrupt) tests *sufficiency*;
  - "these two directions can be very different". AND-circuits are found by noising; OR-circuits and backup components are found by denoising.
- **Design implication [inference]:** our existing answer-position recovery (0.996 at state 17) is a *denoising* result, i.e. sufficiency. Component selection for ablation should use *noising*, i.e. necessity.

**Zhang & Nanda (ICLR 2024), "Towards Best Practices of Activation Patching"**
- Source: [arXiv:2309.16042](https://arxiv.org/abs/2309.16042) **[FULL, §6]**.
- Corruption: "we recommend STR [symmetric token replacement] whenever possible", because Gaussian-noise corruption puts the model off-distribution. "this presents a challenge to any intervention techniques that introduce OOD inputs ... including ablations."
- Metric: "We generally recommend avoiding using probability as the metric ... We find logit difference a convincing metric".
- Patching granularity: patch single layers first; interpret sliding windows as joint effects.
- Different corrupted tokens trace different information.

**Li & Janson (2024), "Optimal ablation for interpretability"**
- Source: [arXiv:2409.09951](https://arxiv.org/abs/2409.09951) **[FULL, §2]**. The PDF footer reads "38th Conference on Neural Information Processing Systems (NeurIPS 2024)".
- Ablation damage combines **deletion** (losing input-specific information) and **spoofing** (the replacement value inserts misleading information).
- Optimal ablation replaces a component with the constant that minimises loss against the intact model: "optimal ablation is optimal in the sense that it yields the lowest ∆".
- "the excess ablation gap ∆−∆opt for ∆ measured with ablation methods that replace A(x) with a (random) value A is entirely caused by spoofing".

**Miller, Chughtai & Saunders (COLM 2024), "Transformer Circuit Faithfulness Metrics Are Not Robust"**
- Source: [arXiv:2407.08734](https://arxiv.org/abs/2407.08734) **[FULL, targeted]**.
- Results are "highly sensitive to seemingly insignificant changes in the ablation methodology". If a circuit is "specified with token positions then it should be tested with token-specific ablation".
- Zero vs mean ablation answer different questions: "The task cannot be separated from the ablation methodology."
- They urge reporting per-prompt variance and the worst case as well as the mean.

### 3.2 Activation and path patching vs attribution patching

**Kramár, Lieberum, Shah & Nanda (2024), "AtP\*"**
- Source: [arXiv:2403.00745](https://arxiv.org/abs/2403.00745) **[FULL, targeted: abstract, intro, §3.1]**.
- Attribution patching (AtP) is a gradient approximation to activation patching. It has "two classes of failure modes ... which lead to significant false negatives":
  - attention saturation ("gradients are a poor approximation to saturated" softmax);
  - cancellation, where direct and indirect effects cancel.
- AtP* adds a QK fix and GradDrop, and gives a way to bound remaining false negatives.
- **[inference]** Qwen3.5-2B has only about 360 candidate components (§4). Exhaustive real activation patching at one position is affordable, so AtP is at most a screening tool here.

**Path patching:** described in Heimersheim & Nanda §2. Useful afterwards to test whether the selected components write the order signal *directly* into the answer-position logits, or via later components.

### 3.3 Self-repair and the hydra effect: reading a null accuracy change

**McGrath et al. (2023), "The Hydra Effect"**
- Source: [arXiv:2307.15771](https://arxiv.org/abs/2307.15771) **[FULL, targeted]**.
- Ablating one attention layer makes later layers compensate. With resample ablation in Chinchilla 7B, "the Hydra effect and reduction in MLP effects collectively act to restore approximately 70% of the reduction in token logits".
- Compensation is incomplete: "a slope of less than one at all layers past layer 13".

**Rushing & Nanda (ICML 2024), "Explorations of Self-Repair"**
- Source: [arXiv:2402.15390](https://arxiv.org/abs/2402.15390) **[FULL, targeted]**.
- Head-level self-repair is "imperfect" and "noisy ... (sometimes overcorrecting beyond the original effect)".
- "possibly 30% - of the self-repairing of direct effects can be attributed to just the effect of ablations on the LayerNorm normalization factor".
- "Ablations fundamentally take the model off-distribution".

**Backup heads:** "backup behaviour seems to be lossy ... (the Hydra effect paper found 0.7*X)" (Heimersheim & Nanda §3.2).

**Implications for a null accuracy result [inference, drawing on the above and on §1]**

A null can arise in at least four ways. Each needs its own diagnostic.
1. **Self-repair.**
   - Diagnostic: compare the total effect with the *direct* effect, with downstream components frozen at their clean values.
   - Also recompute with the final RMSNorm scale frozen (Rushing & Nanda's LayerNorm channel).
2. **Trade between trial types** (Akrami Bias+/Bias−; Hwang adaptive/maladaptive; our steering result).
   - Diagnostic: report accuracy separately for pattern-continuing and pattern-breaking prompts, and the net change.
3. **The evidence is decodable but not used by the readout.**
   - Diagnostic: refit the Bayesian observer after ablation. Does the evidence weight rise, or only the prior weight fall?
   - Check whether decoder accuracy at state 17 is preserved, i.e. the ablation did not also delete evidence.
4. **Expected size of the gain.** Under the observer's additive model, P(correct) = F(e + s·π), with:
   - e = signed evidence,
   - s = prior strength,
   - π = ±1 for continuing vs breaking prompts,
   - F = a sigmoid.

   For a balanced design, mean accuracy over π is ½[F(e+s) + F(e−s)] ≈ F(e) + ½F″(e)s².
   - The order effect is first-order in s: F(e+s) − F(e−s) ≈ 2F′(e)s.
   - The accuracy cost is **second-order** in s.
   - It is negative only where e > 0, and the gain sits on prompts with intermediate evidence, the analogue of Akrami's psychometric stimuli.
   - A partial reduction of s should give a proportionally smaller accuracy gain. Stratify by evidence strength (e.g. decoder margin) to see it.

   This is our derivation, not from a source.

### 3.4 Fair random-component controls (precedents and recommendation)

**Precedents**
- Halawi: 5 random heads vs the top 5.
- Gao & Gao: "random sets of the same size drawn from the same layers", on a fresh draw.
- Cho: random equivalent connections (mean ± std).
- Ali: random neurons at the same pruning rate.
- Bajaj: random heads outside the top 300 by induction score.
- Wang: random non-label words.
- This project's own steering control (DECISIONS, 2026-12-07): random directions "matched to the order direction's projection variance".

**Recommendation [inference]**
- Draw many random sets, e.g. ≥ 200. Report where the selected set falls in that null distribution, not just one random draw.
- Match each random set on:
  - (a) size;
  - (b) component type and layer, sampled within the same layers and types: e.g. if the set has 3 full-attention heads in layer 15 and 5 GDN heads in layer 14, the random set does too;
  - (c) output scale: mean ‖output‖ or variance at the answer position, because large-output components perturb more whatever they carry.
- Use the same ablation method and reference mean as for the selected set.
- Add an **effect-matched control:** components with similar |total effect| on the label logit difference but low order-attribution. This separates "removing the order prior" from "perturbing the readout".

### 3.5 Recommended protocol [inference, built from the sources above]

1. **Unit and position**
   - Units: per-head output slices (§4.3) plus whole MLPs, ablated at the **answer (final) position only**. Our patching localises the order effect there, and Miller et al. say to test position-specific claims position-specifically.
   - Run all-positions ablation as a secondary, sensitivity analysis.
2. **Ablation value**
   - **Primary:** mean ablation, with the mean taken over an *order-balanced* reference set at the answer position (pattern types, label identities and label sets counterbalanced, val split). This deletes order information while keeping the component's average contribution.
   - **Sensitivity:**
     - resample ablation from *order twins* (same items, demos and query; only the label order differs), i.e. an STR-style interchange;
     - zero ablation (expected to be off-distribution).
   - Optimal ablation is optional.
3. **Selection (val only)**
   - Exhaustive single-component *noising* with order twins, at the answer position.
   - Rank by the **signed** reduction in the pattern-following logit difference (Gao & Gao show that sign matters).
   - Choose the set size k on val with a rule fixed in advance on the **order effect only**, e.g. the smallest k reaching ≥ 50% val order-effect reduction.
   - **Don't select on accuracy.** Accuracy then remains a genuine held-out prediction.
4. **Test once (frozen)**
   - Primary outcomes:
     - Δ order effect;
     - Δ accuracy;
     - Δ accuracy separately on pattern-continue and pattern-break prompts.
   - Secondary outcomes:
     - Δ observer prior weight and Δ evidence weight;
     - decoder accuracy at state 17 after ablation;
     - accuracy stratified by evidence strength.
   - Use the cluster bootstrap over category pairs (as in this project), with paired prompts.
5. **Controls**
   - Matched random sets (§3.4).
   - A **double-dissociation positive control:** the top-k *evidence* components, chosen with evidence twins (same order, other-category query). These should lower accuracy without reducing the order effect. Compare Hwang 2019's PPC-STR vs PPC-pM2, and Akrami's delay vs stimulus epochs.
   - A **position control:** the same set ablated at the query-word position only (cf. Akrami's delay-only effect and Hwang's ITI-only effect).
   - A sham hook (replace with the clean value) to confirm the hooks are exact.
6. **Self-repair diagnostics**
   - Total vs direct effect, and frozen final-norm recomputation (§3.3).
   - Cumulative ablation curves over k on val.

---

## 4. Qwen3.5-2B-Base architecture

### 4.1 Sources

- **`config.json`** from [huggingface.co/Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/main/config.json), downloaded 2026-12-09 **[FULL]**.
- **Model card** ([README](https://huggingface.co/Qwen/Qwen3.5-2B-Base)) **[FULL]**.
- **HF modelling code:** `modeling_qwen3_5.py`, read from the project's installed `transformers` 5.20.2 (`.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/`; upstream at [github.com/huggingface/transformers/.../qwen3_5/modeling_qwen3_5.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)) **[FULL for the text-model classes]**.
- **Not read:** the Qwen3.5 blog post ([qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5)), and any Qwen3.5 technical report (none found).

### 4.2 Facts (2B-Base text model)

**Overall structure**
- **Hybrid:** yes. Model card: "Hidden Layout: 6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))". Config: `"full_attention_interval": 4`.
- **Layers:** 24 (`num_hidden_layers`).
- **Layer types (0-indexed blocks):**
  - **full attention:** 3, 7, 11, 15, 19, 23;
  - **linear attention (Gated DeltaNet):** the other 18.
- **Mapping to this project's residual-state indices.** The project uses `states[0]` = embeddings and `states[l+1]` = output of block l (see `src/icl_geometry/behavior/scoring.py`). So:
  - full-attention blocks write states 4, 8, 12, 16, 20 and 24;
  - state 17 = output of block 16 (GDN);
  - state 19 = output of block 18 (GDN);
  - the blocks between states 12 and 17 are 12–16, of which **only block 15 is full attention**.
- **Hidden size and FFN:** hidden size 2048. Each block's FFN is a SwiGLU MLP (`gate_proj`, `up_proj`: 2048 → 6144; `down_proj`: 6144 → 2048; SiLU). `mlp_only_layers: []`.

**Full (gated) attention layers**
- Heads: `num_attention_heads` 8 (query), `num_key_value_heads` 2. GQA with 4 query heads per KV head: `repeat_kv` repeats each KV head consecutively, so query heads 0–3 use KV head 0 and heads 4–7 use KV head 1.
- `head_dim` 256.
- Partial RoPE: `partial_rotary_factor` 0.25, i.e. 64 rotary dims (card: "Rotary Position Embedding Dimension: 64"), with `rope_theta` 10,000,000.
- Per-head `q_norm` and `k_norm` (RMSNorm over head_dim).
- `attn_output_gate: true`:
  - `q_proj` outputs 8 × 256 × 2;
  - this is split per head into query and gate;
  - after scaled dot-product attention: `attn_output = attn_output * torch.sigmoid(gate)`, an elementwise, per-head, query-dependent gate;
  - then `o_proj` (2048 → 2048, no bias).
- This is the Qiu et al. gated-attention design, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708) **[ABSTRACT]**. The authors report the sigmoid gate after attention "mitigates 'attention sink'".

**Gated DeltaNet layers** ([Yang, Kautz & Hatamizadeh, ICLR 2025, arXiv:2412.06464](https://arxiv.org/abs/2412.06464) **[ABSTRACT]**)
- Heads: `linear_num_key_heads` 16 and `linear_num_value_heads` 16, with key and value head dims both 128. Card: "16 for V and 16 for QK".
- Input projections:
  - `in_proj_qkv`: 2048 → 2·2048 + 2048;
  - `in_proj_z`: output gate, 2048 → 2048;
  - `in_proj_b`: write strength β = sigmoid, per head;
  - `in_proj_a`: decay input, per head.
- Depthwise causal `conv1d` (kernel 4, SiLU) over the q, k and v channels.
- q and k are L2-normalised per head.
- Decay: `g = -exp(A_log) * softplus(a + dt_bias)`, so the per-head state is multiplied by exp(g) ≤ 1 each step.
- Gated delta-rule recurrence: state (per head) is 128 × 128, `S_t = S_{t-1}·exp(g_t)·(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ` (code comments in `torch_chunk_gated_delta_rule`).
- Output path:
  - `self.norm = Qwen3_5RMSNormGated(head_v_dim=128)`: RMSNorm over each head's 128 dims, with a learned weight shared across heads, then multiplication by `SiLU(z)`;
  - then `out_proj` (2048 → 2048, no bias).
- No RoPE inside GDN layers. Positional information there comes only from recurrence, decay and the short convolution.

**Other**
- Final norm: `Qwen3_5RMSNorm` uses `(1 + weight)` scaling (zero-centred weight); the same applies to the per-layer input and post-attention norms.
- `tie_word_embeddings: true`; vocab 248,320.
- An MTP head exists (`mtp_num_hidden_layers: 1`), but its weights are ignored at load (`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`), so it plays no part in our forward pass.
- **For 9B-Base** ([config.json](https://huggingface.co/Qwen/Qwen3.5-9B-Base/blob/main/config.json), downloaded) **[FULL]**:
  - 32 layers; full attention at 3, 7, …, 31; hidden size 4096; FFN 12,288;
  - attention: 16 Q / 4 KV heads × 256;
  - GDN: 16 QK heads and **32 V heads** × 128. `repeat_interleave` means value heads 2j and 2j+1 share QK head j.

### 4.3 How to ablate one head

**Full-attention head h (h = 0..7)**
- Replace the slice `[h·256 : (h+1)·256]` of the **input to `o_proj`**. This tensor is already gated: the gate multiplies before `o_proj`.
- Implement with a `forward_pre_hook` on `self_attn.o_proj`.
- The slice is exactly that head's additive contribution through `o_proj`.

**GDN head h (h = 0..15)**
- Replace the slice `[h·128 : (h+1)·128]` of the **input to `out_proj`**, i.e. after the per-head gated RMSNorm.
- Implement with a `forward_pre_hook` on `linear_attn.out_proj`.

**Why GDN heads behave differently [mostly inference, from the code]**
1. **Scale invariance before the norm.** Each head's core output is RMS-normalised before gating. Rescaling or partially attenuating the core output *before* the norm has almost no effect. Interventions must act after `norm(·, z)`, which is the `out_proj` input.
   - Mean-ablating the post-norm slice is well defined.
   - Zeroing the post-norm slice removes the head; zeroing *before* the norm also yields about zero, but only through the epsilon.
2. **Two places the head can be removed.** The head's output at the answer position is a read of its recurrent state with the current query. The state is never "written at" a position, so ablating the output at the final position does not change the head's state.
   - Removing what a head *stored* from specific demo tokens (the analogue of attention knockout to label words) requires intervening on the write. One candidate: set that head's β_t = 0, or its v_t to 0, at the label-token positions.
   - That would be a new intervention, needing its own checks.
3. **No attention matrix.** Attention-weight analyses (UniBias's position criterion, Yu & Ananiadou's attention scores, Gao & Gao's slot attention) do not apply directly.
   - By linearity, the output at T can be written as a decayed, delta-corrected sum over past tokens. This would let one compute per-source-token contributions, but the "weights" are not softmax-normalised.
4. **The output gate SiLU(z) is query-dependent and per channel.** It is a second place where a head can be switched off. Ablating z separately can test whether a head's order contribution is gated at the answer position.
5. **The short convolution** mixes q, k and v over the last 4 tokens (the arrow and the query-word tokens), so GDN heads are not purely "readers" of distant tokens.
6. **Recency without RoPE.** Each GDN head has its own learnable decay (A_log, dt_bias) and data-dependent β. Recency effects can therefore arise from decay as well as from the RoPE positional term that Yu & Ananiadou blame in standard transformers.
   - Whether head-wise decay rates relate to the observer's α (= 1, i.e. no forgetting in the transition prior) is an open, testable question.
7. **Full-attention specifics.**
   - GQA ties 4 query heads to one KV head. Ablating one query head's output leaves the others intact, but "KV-head" ablations would remove 4 heads at once.
   - The per-head sigmoid gate may implement the "null action" that Gao & Gao attribute to the attention sink at position 0. Gated attention reduces sinks (Qiu et al.). Treat sink-based reasoning from standard transformers with caution.

**Component count for an exhaustive sweep (2B)**
- 6 × 8 = **48** attention heads
- 18 × 16 = **288** GDN heads
- **24** MLPs
- Total **360** components.

---

## Not opened or unverified

- Akrami et al. 2018 **published** Nature text: login wall. The preprint v4 was read instead; the published numbers may differ.
- The Bitzidou, Bale & Maravall Neuron preview (search pointed to PMC5944836): no Europe PMC full text, not read.
- The Berkeley TMS serial-dependence study ([escholarship qt1xg8683c](https://escholarship.org/uc/item/1xg8683c)): page empty.
- UniBias's exact head-mask replacement value (zero assumed, not stated).
- Ali et al. venue: Findings of EACL 2026 per an ACL Anthology search hit; not opened.
- Li & Janson venue: NeurIPS 2024, from the PDF footer only.
- Gated DeltaNet and Gated Attention papers, Borobia et al. 2026, Bigelow et al.: abstracts only.
- The Qwen3.5 blog or technical report: not read. Architecture facts come from the config, the model card and the HF code.
- Our literature search for a *sequential/transition* label-order bias mechanism in LLMs found none. Given how fast arXiv moves, this is "not found", not "does not exist".

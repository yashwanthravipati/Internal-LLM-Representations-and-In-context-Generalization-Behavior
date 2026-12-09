# Human and animal sequential-expectation parameters vs our LLM DBM fit

Literature check, 2026-12-09. Everything below was read in the source named (full text unless marked
**abstract only** or **secondary**). Quotes are verbatim from the extracted text. Numbers marked
*(derived)* are my own arithmetic on reported values, not numbers the authors report.

Notation warning: papers use different symbols for the same idea.
- Yu & Cohen 2008, Ide et al. 2013: **α = probability the rate persists** (our convention).
- Zhang & Yu 2013: the same quantity is called **γ**.
- Wilder, Jones & Mozer 2009: **α = probability of a change** (= 1 − our α).
- Meyniel et al. 2016, Maheu et al. 2019: leaky integration with weight e^(−k/ω) for the k-th past
  item (**ω = time constant in items**), or a dynamic belief model with change probability **p_c**.

---

## 1. Yu & Cohen (2008), "Sequential effects: Superstition or rational behavior?", NIPS 21, 1873–1880

URL (read in full): https://proceedings.nips.cc/paper_files/paper/2008/file/5f2c22cb4a5380af7ca75622a6426917-Paper.pdf
(PMC author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC4580342; Ide et al. 2013 cite it as "Yu and Cohen, 2009".)

**Dataset.** Cho et al. (2002), not Soetens. Fig. 1 caption: "Median reaction time (RT) from Cho et al
(2002) ... subjects are required to discriminate a small "o" from a large "O" using button-presses."
Fig. 3a caption: "For each of the six subjects ...". Fig. 1d caption: "first half (red: 7 blocks of 120
trials each) and the second half (blue: 6 blocks of 120 trials each)". Soetens et al. (1985) is ref [4],
cited only for general points (sequential effects persist even when subjects are told the stimuli are
random, and different time scales; Discussion p. 8).

**What the DBM was run on.** Repetitions vs alternations (x_t = 1 for a repetition), i.e. transitions,
like our transition DBM. (Sec. 2, p. 2: "a fixed probability γ ... of encountering a repetition (xt = 1)").

**Best α and how it was obtained.** Not a direct likelihood fit. They regressed reward rate on past R/A
history, fitted an exponential to the coefficients (β = .57), and converted it with their approximation
β ≈ (2/3)α.
- Sec. 3, p. 5: "Notably, our calculations imply β ≈ 2/3 α, which makes intuitive sense, since slower
  changes should result in longer integration time window, whereas faster changes should result in
  shorter memory."
- Sec. 3, p. 5: "For the behavioral data in Figure 3a, β was found to be .57, which implies α = .77; the
  simulated data in Figure 3b are in fact obtained by assuming α = .77, hence the remarkably good fit
  between data and model."
- Discussion, p. 7: "Subjects appear to assume α=.77, or changing about once every four trials. This may
  have implications for understanding why working memory has the observed capacity of 4-7 items."
- Fig. 3e caption: "Bayesian predictive probabilities (red: α = .77, p0 = Beta(1.6, 1.3))". Fig. 1c
  caption also gives "α = .77".
- Caveat they state about the approximation (Sec. 3, p. 5): "this mean approximation is quite good for a
  large range of α (though it gets progressively worse when α≈1, probably because the equilibrium
  assumptions deviate farther from reality as changes become increasingly rare)." Fig. 3d caption: "For
  smaller values of α, the fit is even better; for larger α, the exponential approximation deteriorates".
- *(derived)* β = .57 gives a time constant of −1/ln(.57) ≈ 1.8 trials (half-life ≈ 1.2 trials), and
  α = .77 gives a mean of 1/(1−α) ≈ 4.3 trials between assumed changes.

**α < 1 (DBM) vs α = 1 (FBM), and the prior.**
- Sec. 2, p. 3 (model): "We call this the Dynamic Belief Model (DBM), in which γt has a Markovian
  dependence on γt−1, so that with probability α, γt = γt−1, and probability 1 −α, γt is redrawn from a
  fixed distribution p0(γt) (same Beta distribution as for the prior)."
- Sec. 2, p. 3 (FBM prior): "the prior distribution p(γ) is assumed to be a beta distribution:
  p(γ) = p0(γ) = Beta(a, b)." Fig. 2b caption: "we assume the prior p0 to be a Beta distribution."
- Sec. 2, p. 3 (FBM vs DBM): "we see that sequential effects significantly diminish in the FBM, but
  persist in the DBM. A re-analysis of the experimental data (Figure 1d) shows that sequential effects also
  persist in human behavior, confirming that Bayesian prediction based on a (Markovian) changeable world
  can account for behavioral data, while that based on a fixed world cannot."
- Sec. 2, p. 3 (prior skew): "It is also worth noting that in the behavioral data there is a slight over
  all preference (shorter RT) for repetition trials. This is easily captured by the DBM by assuming p0(γt)
  to be skewed toward repetitions (see Figure 1c inset). The same skewed prior cannot produce a bias in the
  FBM, however, because the prior only figures into Bayesian inference once at the outset, and is very
  quickly overwhelmed by the accumulating observations."
- Sec. 1, p. 2: "Our analyses imply that subjects assume statistical contingencies in the task to persist
  over several trials but non-stationary on a longer time-scale, as opposed to being unknown but fixed
  throughout the experiment."
- Sec. 4, p. 7: "For data that were generated from a fixed Bernoulli process with rate .5, an equivalently
  appropriate model is the DBM with α=0".

---

## 2. Follow-ups fitting the DBM or leaky/exponential models to human sequential effects

### 2a. Zhang & Yu (2013, not 2014), "Forgetful Bayes and myopic planning: Human learning and decision-making in a bandit setting", NIPS 26, 2607–2615
URL (read in full): https://proceedings.nips.cc/paper_files/paper/2013/file/6c14da109e294d1e8155be8aa4b1ce8e-Paper.pdf
- Paradigm: 451 subjects, 20 four-armed bandit games of 15 trials each. Reward rates were fixed and
  subjects were told so (Sec. 2). The DBM was run on reward outcomes per arm (base-rate-like), not
  transitions. Their γ is our α: Fig. 1c caption, "P(θt) = γδ(θt = θt−1)+(1−γ)P0(θt)".
- Sec. 4.2, p. 6: "The average posterior mean of γ across all tests is .81, with standard error .091. The
  average posterior means for α and β are .65 and 1.05 [Beta prior], with standard errors .074 and .122,
  respectively. A γ value of .81 implies that the subjects behave as if they think the world changes on
  average about every 5 steps (calculated as 1/(1−.81))."
- KG + DBM fit better than KG + FBM (Fig. 2b), even though the environment was stationary.

### 2b. Ide, Shenoy, Yu & Li (2013), "Bayesian prediction and evaluation in the anterior cingulate cortex", J Neurosci 33(5):2039–2047
URL (read in full, PMC HTML): https://pmc.ncbi.nlm.nih.gov/articles/PMC3711643/
- Stop-signal task. The DBM tracks the **rate of stop trials**, i.e. a base rate (label identity), not
  transitions. α was **fixed, not fitted**.
- Materials and Methods, "Across-trial Bayesian modeling of sequential effects": "We assume p0(r) to be a
  β distribution, β(3.5,7.5), and α = 0.8, kept constant across all subjects." "These parameters are chosen
  as representative of subjects' expectations in the task: the mean of the prior distribution is set to
  the empirical mean (0.25), and the rate of change is similar to the value estimated in previous work,
  0.77 (Yu and Cohen, 2009)." Robustness check: "Specifically, we tested the following parameter ranges:
  α ∈ [0.6, 0.95]." The model is "essentially equivalent to using a causal, exponential, linear filter to
  estimate the current rate of stop trials".

### 2c. Wilder, Jones & Mozer (2009), "Sequential effects reflect parallel learning of multiple environmental regularities", NIPS 22, 2053–2061
URL (read in full): https://papers.neurips.cc/paper_files/paper/2009/file/522a9ae9a99880d39e5daec35375e999-Paper.pdf
**This is the closest human analogue to our two-DBM model.** DBM2 combines a first-order (base-rate φ)
and a second-order (repetition-rate γ) belief with mixture weight w on the base rate. Note that their **α is
the change probability**: Sec. 2, "Ct is a Bernoulli random variable with success probability α. If the
environment does not change, γt = γt−1." DBM2 shares one α for both components and uses a uniform reset prior.
- Fig. 1a caption (plain DBM, transitions only, Cho et al. 2002 data): "This fit accounts for 95.8% of the
  variance in the data. (p0 = Beta(2.6155, 2.4547), α = 0.4899)". *(derived)* Persistence in our
  convention is 1 − 0.49 = 0.51. This is a direct RT fit to the same dataset Yu & Cohen used, where they got
  0.77 by another method.
- Fig. 1b caption (DBM2, Cho): "99.2% of the data variance is explained by this fit. (α = 0.3427,
  w = 0.4763)".
- Fig. 3 caption: Jentzsch & Sommer (2002) Exp. 1 "(α = 0.2828, w = 0.3950)"; Maloney et al. (2005)
  Exp. 1 "(α = 0.0283, w = 0.3591)". Fig. 4c caption: Maloney Exp. 2 "(α = 0.0283, w = 0)".
- Table 1, variance explained (DBM vs DBM2): Cho 95.8 vs 99.2; Jentzsch 95.5 vs 96.5; Maloney 96.1 vs 97.7.
- Weighting: w (base rate) = 0.36–0.48 across datasets, so the repetition-rate component gets
  1 − w = 0.52–0.64. That is roughly balanced, slightly favouring transitions. In Maloney Exp. 2, where
  subjects made no responses on the preceding trials, the best description was pure second-order (w = 0).
- Discussion, p. 8: "rather than learning statistics of the abstract trial sequence, individuals learn the
  baserates (i.e., marginal probabilities) of responses and the repetition rates (i.e., transition
  probabilities) of stimulus sequences."

### 2d. Jones, Curran, Mozer & Wilder (2013), "Sequential effects in response time reveal learning mechanisms and event representations", Psychol Rev 120(3):628–666, doi:10.1037/a0033180
**Abstract only.** Read via the Europe PMC API (PMID 23915086):
https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:23915086%20AND%20SRC:MED&resultType=core&format=json
- The full-text reprint (https://home.cs.colorado.edu/~mozer/Research/Selected%20Publications/reprints/JonesCurranMozerWilder2013.pdf)
  failed TLS verification (the server sends an incomplete certificate chain), so I could not open it.
  **I could not extract their fitted learning rates or decay values.**
- Abstract: "responses and response times depend on the detailed pattern of prior stimuli going back at
  least 5 trials. We show this pattern is well explained by simultaneous incremental learning of 2 simple
  statistics of the trial sequence: the base rate and the repetition rate." "learning of the base rate and
  repetition rate are dissociated into response and stimulus processing, respectively". "Thus, sequential
  effects in these tasks appear to be driven by learning the response base rate and the stimulus
  repetition rate."

### 2e. Meyniel, Maheu & Dehaene (2016), "Human inferences about sequences: a minimal transition probability model", PLoS Comput Biol 12(12):e1005260
URL (read in full): https://www.unicog.org/publications/MeynielMaheuDehaene_PCB_2016.pdf (also PMC5193331)
- Leak definition (Methods, p. 17): "an exponential decay ω on the previous observations, i.e. a weight
  e–k/ω for the k-th past stimulus."
- P300 (Squires et al. 1976), Results p. 7: "the only free parameter is the leak of the integration (ω)
  whose best fitting value was ω = 16 stimuli. This exponential decay factor means that the weight of a
  given observation is divided by two after a half-life of ω × ln(2) ≈ 11 new observations."
- Kolossa et al. (2013) EEG: the text (p. 9) says "almost the same best-fitting leak parameter (ω = 17
  instead of 16)", but **Table 1 lists 19** for the leaky transition model (Squires / Kolossa = 16 / 19).
  This is an internal inconsistency.
- Table 1 (p. 9), leaky models, best ω and R² (%) for Squires / Kolossa:
  - item frequency: ω 11 / 12, R² 66 / 81
  - alternation frequency: ω 16 / 10, R² 35 / 25
  - transition probabilities: ω 16 / 19, R² 77 / 89, ΔBIC = 0 (the best model)
- RT data, Results p. 12: "The best-fitting value for Huettel / Cho data was: ω = 8 / ω = 4 with a
  learning of stimulus frequency, ω = 6 / ω = 1 with alternation frequency, and ω = 6 / ω = 3 with
  transition probabilities." So on Cho et al. RTs, the alternation-only learner needed the shortest memory
  (ω = 1, half-life ≈ 0.7 items *(derived)*).
- Exact DBM change probability p_c: the text (p. 7) says "pc = 0.167" for transitions, and the Methods
  repeat "pc = 0.019 for the estimation of frequencies and pc = 0.167 for the estimation of transition
  probabilities". **Table 1 lists 0.0130** for the dynamic transition model on Squires. This is an
  internal inconsistency, so use ω, not p_c.
- Transitions vs item frequency: humans are best described as tracking **transition probabilities**,
  which contain both item frequency and alternation frequency (Fig. 1A). Among the simpler statistics,
  item frequency fits P300 much better than alternation frequency (R² 66 vs 35). But on Cho RTs, "a model
  that learns the frequency of items fails to reproduce many aspects of the data (see Fig 4F) since it is
  completely insensitive to repetition vs. alternation effects" (p. 12). Discussion p. 15: combining an
  item-frequency learner with an alternation learner "introduces a new free parameter ... the relative
  weight", and is "genuinely different" from learning transition probabilities. **That is our model's
  structure, so this paper is a direct critique of it.**
- Their asymmetry result (repetitions build stronger expectations than alternations) explains the
  alternation-biased perception of randomness (Fig. 5, Falk data).

### 2f. Maheu, Dehaene & Meyniel (2019), "Brain signatures of a multiscale process of sequence learning in humans", eLife 8:e41541
URL (read in full via Europe PMC XML of PMC6361584): https://pmc.ncbi.nlm.nih.gov/articles/PMC6361584 (the eLife PDF returned HTTP 406)
- MEG, passive auditory binary sequences of about 400 stimuli per block.
- Results, "Computational characterization of MEG signals": "the first window was best characterized by
  a global integration (ω = ∞), the second and third by much more local integration (ω = 13 and 6,
  respectively, maximum a posteriori values; that is a half-life of 9.01 and 4.16 observations,
  respectively)." Fig. 5D caption: "item frequency (IF) in an early time window, and transition
  probabilities (TP) in later time windows." The windows are about 70 ms, 250 ms and 500 ms peaks.
- So item frequency was tracked **globally (no forgetting)**, and transitions **locally (half-life ≈ 4–9
  items)**.

---

## 3. Animals and choice history

### 3a. Akrami, Kopec, Diamond & Brody (2018), "Posterior parietal cortex represents sensory history and mediates its effects on behaviour", Nature 554:368, doi:10.1038/nature25510
**Abstract only for the primary source.** Read via Europe PMC (PMID 29414944). The Nature page redirected to
a login, and the bioRxiv full text (10.1101/182246) returned 403.
- Abstract: rats in an auditory parametric working-memory task "displayed substantial and readily
  quantifiable behavioural effects of sensory-stimulus history, similar to those observed in humans and
  monkeys". Silencing PPC "significantly improved performance ... due to the selective reduction of the
  effects of prior sensory stimuli".
- **Secondary**, from Boboeva, Pezzotta, Clopath & Akrami (2024) eLife 12:RP86725 (Akrami's lab, PMC11042808,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11042808): "the comparison performance in a given trial depends
  on the stimuli shown in preceding trials (up to three trials back) (Akrami et al., 2018)". "These effects
  extend to two trials back and are consistent with the performance of humans and rats". "These history
  effects are attractive: the larger the previous trial stimulus pair, the higher the probability of
  classifying the first stimulus s1 as large".
- The effect is an **attraction toward previous stimuli**, not choice repetition or alternation. Boboeva et al.
  also say PPC inactivation reduced contraction bias "without impacting non-sensory biases".

### 3b. Urai, de Gee, Tsetsos & Donner (2019), "Choice history biases subsequent evidence accumulation", eLife 8:e46331
URL (read in full, Europe PMC XML of PMC6606080): https://pmc.ncbi.nlm.nih.gov/articles/PMC6606080
- Humans, 6 datasets (2AFC, 2IFC and yes/no; visual and auditory).
- Direction: idiosyncratic, mostly repeaters. Results ("... irrespective of previous choice outcome"):
  "most participants were predominantly biased by their previous choice (95 'stay', 30 'switch'), while a
  third was biased by a combination of the previous choice and its correctness (26 'win-stay lose-switch',
  42 'win-switch lose-stay'; Figure 2c)." Fig. 4–fig. suppl. 5c: "For those RTs < 600 ms, group-level
  behavior tended towards choice alternation."
- Time scale ("Accumulation bias correlates with several past choices", Fig. 6a): "Inclusion of further
  lags improved the model's ability to account for the data, up to a lag of 2–4". "the effect of choice
  history on drift bias decayed over approximately three past trials (Figure 6a)".

### 3c. Fründ, Wichmann & Macke (2014), "Quantifying the effect of intertrial dependence on perceptual decisions", J Vis 14(7):9, doi:10.1167/14.7.9
**Abstract only** (Europe PMC, PMID 24944238). The MPI PDF (https://is.mpg.de/uploads/publication_attachment/attachment/8/Fr__nd_etal_2014.pdf)
is behind a bot check, and the JOV site returned 403. **I could not extract their history length or the
repeat/alternate split.**
- Abstract: "even trained psychophysical observers suffer from strong history dependence. A substantial
  fraction of the decision variance on difficult stimuli was independent of the stimulus but dependent on
  experimental history."
- Urai et al. 2019 (secondary): "As found in previous work (Fründ et al., 2014; Abrahamyan et al., 2016;
  Urai et al., 2017), observers exhibited a wide range of idiosyncratic choice history biases".

### 3d. Abrahamyan, Silva, Dakin, Carandini & Gardner (2016), "Adaptable history biases in human perceptual decisions", PNAS 113(25):E3548
URL (read in full, PMC HTML): https://pmc.ncbi.nlm.nih.gov/articles/PMC4922170/
- Humans, 2AFC contrast detection, logistic model with the previous trial only (t − 1), split by success
  and failure (Methods, "Probabilistic choice model").
- Discussion: "These biases are typically limited to the preceding one trial".
- Direction: "subjects on average used a success-stay/fail-switch strategy" (Results, Fig. 2–3). In the
  control condition: "mean βFail = −0.55, mean βSuccess = 0.27" (Results, "Inducing Choice History
  Biases"). So **switching after an error dominates**, with weaker staying after a success.
- The biases adapt more readily toward this "natural" direction than against it (Fig. 6).

---

## 4. Gambler's fallacy and alternation bias in humans

**Falk & Konold (1997), "Making sense of randomness: Implicit encoding as a basis for judgment", Psychol Rev 104(2):301–318**
URL (read in full): https://srri.umass.edu/sites/srri/files/FalkKonold1997/index.pdf
- p. 302: "people identify randomness with an excess of alternations between symbol types (Bar-Hillel &
  Wagenaar, 1991; ...)". "This bias, often termed negative recency, is an expression of the gambler's
  fallacy." "A minority of participants usually exhibit a positive-recency bias".
- p. 303: in Falk (1975), "the maximum of the two subjective functions is at P(A) = .60 instead of at .50".
  "As can be seen, the preferred subjective P(A) of about .6 is stable over many studies and experimental
  variations."
- Table 1 (p. 304), mean P(A):
  - Generation: .56–.63. This includes **Kareev (1992), sequence length 10: .61**, the closest to our
    short sequences.
  - Perception (judged most random): .57–.65, and .7–.8 for Gilovich et al. (1985).
- Bar-Hillel & Wagenaar (1991, Adv Appl Math 12:428–454) and Nickerson (2002, Psychol Rev): **not
  opened**. They are cited here via Falk & Konold only.

---

## 5. LLMs: human-like sequence and randomness biases

1. **Van Koevering & Kleinberg**, arXiv:2406.00092. v1 was titled "How Random is Random? Evaluating the
   Randomness and Humaness of LLMs' Coin Flips". The current PDF (v2, dated 1 Oct 2026) is titled "Heads,
   Tails, and AI Fails: LLMs, Randomness, and Human Judgments". URL: https://arxiv.org/pdf/2406.00092
   - Abstract: "LLMs reproduce several canonical human randomness biases, including over-alternation,
     aversion to long runs, and first-flip biases, but often amplify them".
   - Sec. 3.2.3: "while humans alternate about 60% of the time, LLMs often exceed this, especially at low
     temperatures."
   - Sec. 3.2.4: "GPT-4 and Gemma show strong negative correlation with flip 7", i.e. with the previous flip.
   - Sec. 4.4: alternation persists across 8 framings and 6 models, "reaching 0.80 for Llama 3.1".
2. **Bigelow, Lubana, Dick, Tanaka & Ullman (ICLR 2024)**, "In-context learning dynamics with random
   binary sequences", arXiv:2310.17639. URL: https://arxiv.org/pdf/2310.17639
   - Fig. 7: "GPT-3.5 shows a Gambler's fallacy bias of avoiding long runs".
   - Appendix (Fig. 25): "text-davinci-003 shows a Gambler's Fallacy bias across p(Tails), of
     higher-than-chance alternation rates and shorter runs". "ChatGPT shows no clear Gambler's Fallacy
     bias, whereas GPT-4 does show this pattern, but is less pronounced" (Fig. 24).
   - Abstract: with longer contexts, outputs "transition sharply from seemingly random behaviors to
     deterministic repetition".
3. **Zhao, Wallace, Feng, Klein & Singh (ICML 2021)**, "Calibrate before use", arXiv:2102.09690.
   URL: https://arxiv.org/pdf/2102.09690
   - Sec. 4, "Recency Bias": "the tendency to repeat answers that appear towards the end of the prompt ...
     the recency bias can outweigh the majority label bias, e.g., the "P P P N" training set leads to
     nearly 90% of predictions being Negative, despite 3/4 of the training examples being Positive."
     (GPT-3 2.7B, 4-shot SST-2, Fig. 4.)
   - "Majority Label Bias": predictions follow the label that is more frequent in the prompt.
   - This mirrors our α_label = 0.05 (mostly the last label).

---

## Parameter table

Persistence is in our convention (α = P(no change)). "Memory" is a reported value unless marked *(derived)*.

| Study | Paradigm | Model / statistic | Parameter (as reported) | Persistence α (ours) | Effective memory | Location |
|---|---|---|---|---|---|---|
| Yu & Cohen 2008 | Cho 2002 2AFC RT, n=6 | DBM, transitions | α=.77 (via β=.57); p0=Beta(1.6,1.3) | .77 | "changing about once every four trials"; β=.57 → τ≈1.8 trials *(derived)* | Sec 3 p5; Discussion p7; Fig 3e |
| Wilder et al. 2009 | same Cho data, RT | DBM, transitions | change α=0.4899, p0=Beta(2.62,2.45) | 0.51 *(derived)* | ~2 trials between changes *(derived)* | Fig 1a caption |
| Wilder et al. 2009 | Cho / Jentzsch / Maloney-1 | DBM2 (base rate + repetition) | change α=.343 / .283 / .028; w(base)=.476 / .395 / .359 | .66 / .72 / .97 *(derived)* | 1−w on repetition = .52–.64 | Fig 1b, Fig 3 captions |
| Zhang & Yu 2013 | 4-arm bandit, n=451 | DBM on reward rate | γ=.81 (SE .091), prior Beta(.65,1.05) | .81 | "changes ... about every 5 steps" | Sec 4.2 |
| Ide et al. 2013 | stop-signal, fMRI | DBM on stop rate (base rate) | α=0.8 **fixed**, β(3.5,7.5); robust over 0.6–0.95 | .8 (assumed) | — | Methods |
| Meyniel et al. 2016 | P300 (Squires) / EEG (Kolossa) | leaky TP | ω=16 / 19 (text says 17) | n/a | half-life ≈11 obs | p7; Table 1 |
| Meyniel et al. 2016 | RT Huettel / Cho | leaky IF / AF / TP | ω = 8/4, 6/1, 6/3 | n/a | half-life 0.7–5.5 obs *(derived)* | p12 |
| Maheu et al. 2019 | MEG passive | IF early; TP mid/late | ω=∞; ω=13; ω=6 | n/a | ∞; 9.01; 4.16 obs | Results, Fig 5E |
| Jones et al. 2013 | 2AFC RT + ERP | base rate + repetition rate learners | not extracted | — | "at least 5 trials" | Abstract only |
| Urai et al. 2019 | human 2AFC/yes-no, 6 datasets | DDM history kernels | best lag 2–4 | — | decay ≈3 trials | Results, Fig 6a |
| Abrahamyan et al. 2016 | human 2AFC | logistic, t−1 | βFail=−.55, βSuccess=+.27 | — | ~1 trial | Results; Discussion |
| Akrami et al. 2018 | rat and human PWM | stimulus history (attractive) | — | — | up to 2–3 trials back (**secondary**) | Boboeva 2024 |
| Fründ et al. 2014 | human psychophysics | history regression | not extracted | — | — | Abstract only |
| **Ours** | LLM, 4–8 demo labels | DBM transitions / label | α_T=1.0 / α_L=0.05 (grid edges) | 1.0 / 0.05 | ∞ / ≈1 label (β≈.03) *(derived)* | — |

## How our α's compare

- **α_label = 0.05.** Memory is about one item. That is shorter than any human estimate:
  - DBM persistence of about .5–.8 across fits (time constant about 2 trials, changes every 2–5 trials);
  - Abrahamyan's choice-history effect, about 1 trial;
  - Urai's choice-history effect, about 3 trials.

  It matches the recency bias in LLM in-context learning (Zhao et al.: PPPN → ~90% N).
- **α_transitions = 1.0.** This is the FBM that Yu & Cohen argued is *not* how humans behave, because
  human sequential effects do not fade over the session. Human leaky estimates for transitions have
  half-lives of about 1–13 items.
- **The split is the opposite of Maheu et al.'s.** There, item frequency was integrated globally (ω = ∞)
  and transitions locally (half-lives 4–9). In Meyniel's fit to Cho RTs, the alternation learner had the
  shortest leak (ω = 1). Wilder's DBM2 shares one α across both components and weights them about equally.

## Caveats

1. **Different objects.** Human α's come from trial-by-trial RTs, P300 or choices over hundreds of
   trials. Ours describe a frozen model's bias over a single 4–8 label prompt. Our α is a descriptive fit,
   not an inferred belief about volatility.
2. **Grid edges.** Both of our α's sit at the edges of the grid (0.05 and 1.0), so the optimum may lie
   beyond them (α_L → 0), or at the hard limit of 1.
3. **Identifiability.** With 3–7 transitions, α = 0.9 and α = 1.0 predict very similarly. At α = 0.05,
   the DBM's output barely varies (the predictive mean is about 0.05 × the last-observation update plus
   0.95 × the prior mean), so the fitted linear weight carries the amplitude. α and the weight trade off.
4. **Short sequences.** The FBM prior is not "overwhelmed" in 4–8 items (cf. Yu & Cohen's remark), so
   our results depend on the Beta prior. Human fits used Beta(1.6,1.3), Beta(2.6,2.5), β(3.5,7.5), or a
   uniform prior.
5. **Method dependence.** On the same Cho dataset, persistence came out at 0.77 (Yu & Cohen, regression
   plus the 2/3 rule) and 0.51 (Wilder et al., direct RT fit). The 2/3 rule "deteriorates" near α ≈ 1.
6. **Model structure.** Meyniel et al. argue that a transition-probability learner beats separate
   item-frequency and alternation learners with a mixing weight, which is our structure.
7. **Direction of bias.** Humans expect alternation in explicit randomness tasks (P(A) ≈ .6), but show a
   slight repetition advantage in 2AFC RTs (Yu & Cohen's skewed prior) and mostly "stay" in perceptual
   choice history (Urai). Whether our transition term favours repeating or alternating should be stated
   before comparing.

## Not opened / unverified
- Jones et al. 2013 full text (TLS certificate error).
- Fründ et al. 2014 full text (bot check, 403).
- Akrami et al. 2018 full text (login redirect, bioRxiv 403).
- Bar-Hillel & Wagenaar 1991; Nickerson 2002.
- Meyniel 2016 S1–S5 supplementary figures.

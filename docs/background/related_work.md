# Related work and novelty check (2026-11-14)

This note checks how new the project is, and what extending it into a conference paper would take. It was written on 2026-11-14 from three literature searches (one per experiment) covering 2020 to Nov 2026. The sources were arXiv, OpenReview and conference pages, Semantic Scholar citation lists of Sorscher 2022 (139 papers) and Flesch 2022 (about 210), and LessWrong.

**How each paper was checked:**
- **✓✓:** I opened the abstract page myself.
- **✓:** the search agent opened the abstract page, but I did not re-check it.
- **(unverified):** seen only in a search snippet.

Overlap is rated against our design. Many 2026 papers are newer than anything in PLAN.md, so this list should feed the final report's related-work section.

## Bottom line

None of the three experiments has been done before as designed. But each sits next to recent work that a reviewer will treat as the main comparison:
- **Exp 1:** Xiong et al. 2026 (COLM) and Schrage, Irie & Sompolinsky 2024.
- **Exp 2:** Kirsanov et al. 2025 and Xiong et al. 2026.
- **Exp 3:** Hendel 2023, Todd 2024 and Yang et al. 2026, which find the opposite of our result.

The most distinctive contributions are:
1. An explicit Mante-vs-Flesch test with natural, cross-cutting attributes, incongruent queries and a shuffled-label control. No such test exists for transformers or LLMs.
2. The first Jacobian-lens study of in-context learning, and its dissociation between stated and inferred rules.

The Exp 1 results (weak correlation; the model does worse than a prototype classifier on its own representations) will read as consistent with prior work rather than surprising.

## Experiment 1: Sorscher geometry vs in-context error

| # | Paper | Check | Overlap | What they did / how it differs |
|---|---|---|---|---|
| 1 | Xiong, Ji-An, Wilson, Lee & Wei (2026). Large language models reorganize representational geometry during in-context learning. *COLM 2026*. [arXiv:2605.28854](https://arxiv.org/abs/2605.28854) | ✓✓ | **High** | Labels are axes of the model's own states. In-context accuracy tracks capacity, SNR, radius and dimension, and a prototype learner fits best. **Differences:** instruction-tuned models; final-layer geometry measured in context (closer to circular); no semantic categories, neutral representations or base models. **Contrast:** they find prototype beats exemplar; we find a tie. |
| 2 | Schrage, Irie & Sompolinsky (2024). Neural representational geometry of concepts in large language models. *NeurIPS 2024 NeurReps workshop*. [link](https://neurips.cc/virtual/2024/101472) | ✓✓ | **High** (theory part) | Applies Sorscher 2022 to concept categories in LLaMA-3-8B, layer by layer. As far as the abstract shows, it does not compare against the model's own in-context behavior. |
| 3 | Kirsanov, Chou, Cho & Chung (2025). The geometry of prompting. *Findings of NAACL 2025*. [arXiv:2502.08009](https://arxiv.org/abs/2502.08009) | ✓✓ (full text, see Exp 2) | Medium | Manifold capacity under instructions, demonstrations and soft prompts (Llama3.1-8B base, Gemma2-2B base). The paper attributes few-shot instability to readout misalignment: with 5 demos accuracy ranged from below 0.1 to about 0.6 while final-layer last-token capacity barely changed. They do not test prediction across tasks. Recommended by the midterm grader (Chung lab). |
| 4 | Cho, Sakai, Kato, Tanaka, Ishii & Inoue (2025). Token-based decision criteria are suboptimal in in-context learning. *NAACL 2025*. [arXiv:2406.16535](https://arxiv.org/abs/2406.16535) | ✓ | Medium | A nearest-centroid classifier on the hidden states beats the model's own label-token decisions. This anticipates our finding that the model is far worse than a prototype learner on its own representations. |
| 5 | Han, Song, Gore & Agrawal (2024–25). Emergence and effectiveness of task vectors in in-context learning: an encoder–decoder perspective. [arXiv:2412.12276](https://arxiv.org/abs/2412.12276) | ✓ | Medium | Task decodability predicts in-context accuracy. It measures the geometry of task identity, not of item categories, and uses no theory. |
| 6 | Yang, Cho, Zhong & Inoue (2025). Unifying attention heads and task vectors via hidden state geometry in in-context learning. *NeurIPS 2025*. [arXiv:2505.18752](https://arxiv.org/abs/2505.18752) | ✓ | Medium–low | Accuracy depends on separability, which forms early, and on alignment with the unembedding, which forms late. Same "separable but misread" story as ours. |
| 7 | Han, Wang, Zhao & Ji (2023; *TMLR* 2025). Understanding emergent in-context learning from a kernel regression perspective. [arXiv:2305.12766](https://arxiv.org/abs/2305.12766) | ✓ | Medium | Similarity-weighted (exemplar) account of in-context learning, tested prompt by prompt. |
| 8 | Avidan, Lee & Sompolinsky (2026). Sparse prototype code underlies classification and prediction across modalities. [arXiv:2608.15632](https://arxiv.org/abs/2608.15632) | ✓ | Low–medium | Successor theory with a correction for non-Gaussian statistics. A possible alternative predictor, and it may explain why the Gaussian theory terms add little. |
| 9 | Wang et al. (2023). Label words are anchors. *EMNLP 2023*. [arXiv:2305.14160](https://arxiv.org/abs/2305.14160) | ✓ | Low–medium | Distances between label anchors predict which pairs of categories get confused (in context; one dataset). |
| 10 | Mamou et al. (2020), *ICML*; Park, Choe, Jiang & Veitch (2025), *ICLR*; Wei et al. (2023) | ✓ | Low | Linguistic manifolds; geometry of WordNet categories; the source of the foo/bar paradigm. |

**No paper found** relates difficulty on arbitrary-label in-context tasks to how related the semantic categories are, or to their geometry.

**Demo-order effects (added 2026-11-28, T-026; cited from memory, not re-checked here):** at m = 2 our model mostly continues the demo-label pattern. Known in-context precedents: order sensitivity (Lu et al. 2022, *Fantastically ordered prompts*, ACL), recency and majority-label bias (Zhao et al. 2021, *Calibrate before use*, ICML). Neuroscience link: sequential effects in two-alternative choice, where humans and animals expect repetitions or alternations from recent history (Yu & Cohen 2009, NeurIPS). Check these before they go into a report.

**New in Exp 1:**
- Sorscher error computed from *neutral* (task-free) representations, tested against the model's in-context error across about 1,700 semantic-category tasks.
- A noise ceiling, plus centroid-distance and relatedness/frequency baselines.
- A prompt-level comparison of the shown-examples prototype against the whole-category centroid and against nearest-example, in a base model.

## Experiment 2: does context reshape items or select at the readout?

| # | Paper | Check | Overlap | What they did / how it differs |
|---|---|---|---|---|
| 1 | Kirsanov et al. (2025), above | ✓✓ (full text, HTML v1, 2026-11-28; figures only through captions) | **High** | Same design logic: the same 1,000 synthetic sentences carry three 5-way labelings (sentiment, topic, intent), and geometry (simulated manifold capacity, participation-ratio dimension, radius, correlation structure) is measured at the sentence tokens (mean-pooled) and at the last token, layer by layer, against a **raw-sentence baseline** ("Text: … Category:" with no demos). Each run uses **one fixed set of demos for all 500 test sentences** (3 seeds per demo count, 1–40 demos), so a manifold is many items under one context. Findings: demos, "but not abstract instruction, significantly reorganized intermediate representations at early-mid layers" (peak near layer 12 of 32), and gold, letter and *shuffled* labels gave similar sentence-level geometry, so item geometry follows the input examples, not the mapping. At the last token, demos for an undemonstrated ("incoherent") task raised capacity in early layers and lowered it in late layers, a trade-off they attribute to correlation structure, not individual manifold geometry. Accuracy differences across demo draws (below 0.1 to about 0.6 at 5 demos) came with nearly identical capacity profiles, so they attribute order and example sensitivity to **readout misalignment**. **Consistent with our Exp 2:** our control is a shuffled-label prompt with the same demos, so no main − control change at the query item is what they predict. **Differences:** meaningful label words; accuracy by argmax over the full vocabulary; no incongruent queries; no Mante/Flesch framing; no prediction across tasks. |
| 2 | Xiong et al. (2026), above | ✓✓ | **High; the closest contradiction** | Representations of the in-context examples become more separable along the task axis, and boosting that axis does not help. **Differences:** instruction-tuned models, mean-pooled final-layer states, no shuffled-label control, and the axes are not competing natural attributes. |
| 3 | Park, Lee, Lubana et al. (2025). ICLR: in-context learning of representations. *ICLR 2025*. [arXiv:2501.00070](https://arxiv.org/abs/2501.00070) | ✓ | Medium | Token representations reorganize to match a graph given in context, but only with very long contexts and structure carried by input statistics. Strong pretrained structure resists the reorganization. |
| 4 | Cho, Yang, Minegishi & Inoue (2026). Mechanism of task-oriented information removal in in-context learning. *ICLR 2026*. [arXiv:2509.21012](https://arxiv.org/abs/2509.21012) | ✓✓ | Medium | Demonstrations remove task-irrelevant information from the last-token state through "denoising heads". This is a compression account at the decision position. |
| 5 | Confavreux, Singh, Lee, Sabran & Saxe (2026). Comparing the learning dynamics of in-context learning and fine-tuning in language models. *ICLR 2026*. [poster](https://iclr.cc/virtual/2026/poster/10008523) | ✓✓ | Medium | "ICL preserves rich input representations", whereas fine-tuning filters out task-irrelevant features. This is the Saxe lab, the source of the rich/lazy theory behind Flesch 2022. Supports our item-position result. |
| 6 | Yang et al. (2025), above | ✓ | Medium | Separability at the final token is similar with and without demonstrations; in-context learning mainly improves alignment with the unembedding. A readout account. |
| 7 | Jiao, Wang & Hu (2026). Understanding the dynamics of demonstration conflict in in-context learning. [arXiv:2603.04464](https://arxiv.org/abs/2603.04464) | ✓ | Medium–low | With a corrupted demonstration, both rules are decodable in the middle layers, and the decision forms late. |
| 8 | David & Fomin (2026). Context is king: how in-context specification shapes the geometry of concepts. [arXiv:2607.24425](https://arxiv.org/abs/2607.24425) | ✓ | Low–medium | A *stated* relation reshapes the geometry of the same tokens, cleanly only at 27–31B. Bears on our stated-rule condition. |
| 9 | Si et al. (2023), *ACL*; Tamkin et al. (2023), *ICLR* | ✓ | Medium–low | Which feature in-context learning picks up when demonstrations are underspecified; behavioral only. |
| 10 | Geva, Bastings, Filippova & Globerson (2023). Dissecting recall of factual associations. *EMNLP 2023* | ✓ | Low | Subject tokens carry many attributes, and attention at the prediction position extracts the relevant one: Mante-like selection in factual recall. |
| 11 | Hu et al. (2026). Conflict and congruency effects in large language models. [arXiv:2608.11510](https://arxiv.org/abs/2608.11510) | ✓ | Low–medium | Stroop-style congruent and incongruent conditions in LLMs; attention only, no geometry. |

**No test of Mante vs Flesch** inside a transformer or LLM was found, checking the citing papers of Flesch 2022 and most of those of Mante 2013.

**What a reviewer will push on:**
- Do query-item states in the final layers reorganize, as Xiong found?
- Is the uncued attribute compressed at the decision token, as Kirsanov and Cho would predict? Our val data say no so far: uncued +0.008 against cued +0.029.
- Does the stated rule reshape item representations, as David & Fomin would predict?
- Would long contexts trigger the reorganization Park et al. found?

## Experiment 3: Jacobian-lens readout of the rule

| # | Paper | Check | Overlap | What they did / how it differs |
|---|---|---|---|---|
| 0 | Gurnee, Sofroniew, Pearce, …, Batson & Lindsey (2026). Verbalizable representations form a global workspace in language models. [arXiv:2607.15495](https://arxiv.org/abs/2607.15495) | ✓✓ | Source | No in-context or few-shot experiments. According to its abstract, J-space contents can be "passed as arguments to arbitrary downstream computations"; our null for the inferred rule bears on that claim. The search agent also reports that ablating the J-space spares "shallow classifications" (not checked in the full text), which gives the authors a ready reply. |
| 1 | Yang, Li, Piedrahita Velez, Todd, Bau, Littman, Bach & Pavlick (2026). Shared lexical task representations explain behavioral variability in LLMs. *ICML 2026*. [arXiv:2604.22027](https://arxiv.org/abs/2604.22027) | ✓✓ | **High; opposite finding** | Logit lens on individual attention heads finds "lexical task heads" that describe the task, also with demonstrations only, shared with instruction prompts. **Differences:** heads, not the residual stream; lexical tasks; base models have fewer such heads. |
| 2 | Hendel, Geva & Globerson (2023). In-context learning creates task vectors. *Findings of EMNLP 2023*. [arXiv:2310.15916](https://arxiv.org/abs/2310.15916) | ✓ | **High; opposite finding** | The task vector projects onto task words. Qualitative, with no control. |
| 3 | Todd et al. (2024). Function vectors in large language models. *ICLR 2024*. [arXiv:2310.15213](https://arxiv.org/abs/2310.15213) | ✓ | Medium; partly opposite | Function vectors decode mostly into the task's output space, plus some words related to the task. |
| 4 | Nadaf (2026). Steerable but not decodable: function vectors operate beyond the logit lens. [arXiv:2604.02608](https://arxiv.org/abs/2604.02608) | ✓✓ | Medium–high; **same dissociation** | Function vectors steer behavior without being decodable by the logit or tuned lens. |
| 5 | Davidson, Gureckis, Lake & Williams (2025). Do different prompting methods yield a common task representation in language models? *NeurIPS 2025*. [arXiv:2505.12075](https://arxiv.org/abs/2505.12075) | ✓ | Medium | Function vectors from instructions and from demonstrations differ, which supports our stated-vs-inferred split. Yang et al. 2026 disagree. |
| 6 | Sherburn, Chughtai & Evans (2024). Can language models explain their own classification behavior? [arXiv:2405.07436](https://arxiv.org/abs/2405.07436); Turpin et al. (2023), *NeurIPS* | ✓ | Medium | Behavioral analogue: models apply rules they cannot state. |
| 7 | Dehaene & Naccache (2026). Commentary on Gurnee et al. [PDF](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf) | ✓ | Medium | Proposes workspace tests and reports a preliminary result: J-ablation impairs in-context associations only across long gaps. |
| 8 | Gao & Gao (2026). A circuit for in-context learning. [arXiv:2611.05344](https://arxiv.org/abs/2611.05344) | ✓ | Low–medium | Arbitrary-label classification works as key–value memory at the label positions, so the rule need not be broadcast at the final position. |

**Lens critiques a reviewer will cite.** All checked by the agent (✓), none by me:
- Nanda's review (LessWrong, Jul 2026): noisy, many false positives.
- Ayonrinde & Lindsey, "J++ Lens" (LessWrong, Oct 2026): the plain lens has recall@10 of about 36% for intermediates, against 55% for J++.
- Flo (NeurIPS 2026 workshop): J-ablation is "anti-selective" in Qwen3, and 2 of 4 stock lenses fail the validity check.
- Panchal (LessWrong): a token-frequency offset; z-scoring helps.
- Ostrow, Qian, Liu & Fiete ([arXiv:2610.31955](https://arxiv.org/abs/2610.31955)): the lens favours features that are consistent across contexts.
- Donnelly et al. ([arXiv:2611.09945](https://arxiv.org/abs/2611.09945)): lenses and probes miss unverbalized evaluation awareness.
- jacobian-lens GitHub issue #5: a word that appears in the prompt reads at about rank 1. This is relevant to the copying caveat for our stated rule.

**New in Exp 3:**
- First Jacobian-lens study of in-context learning.
- A controlled stated-vs-inferred comparison with a shuffled-label control.
- A dissociation between behavior and readout on incongruent queries.
- A workspace reading: the inferred rule drives behavior without entering the J-space.

**What a reviewer will say:** a null from a lens with about 36% recall, on a 2B base model, is weak evidence unless the lens is shown to be sensitive in this setting (rerun with J++, z-scoring and head-level readouts).

## What an extension to a full paper would need

1. **Confirm on the test split** with windows fixed in advance (T-036 first, so the intervals are trustworthy).
2. **More models:**
   - Base and instruction-tuned versions, to address the Xiong contrast.
   - At least two families and scales (Qwen3.5 0.8B/2B and a larger model, plus Llama or Gemma), limited to checkpoints with pre-fitted lenses.
3. **A causal test that separates Mante from Flesch:**
   - Interchange query-item states between cue contexts, and separately patch decision-position states. If swapping item states leaves behavior unchanged while patching decision-position states flips it, the selection is at the readout.
   - Ablate or steer the cued direction at each position.
4. **Meet Xiong head-on:**
   - Measure in-context geometry of the demonstration items and query items at every layer, both mean-pooled and last-token.
   - Show where reorganization happens and where it doesn't.
5. **Make the lens result robust:**
   - J++ lens and z-scoring.
   - Head-level readout, as in Yang et al.
   - A positive control showing the attribute is present (the decision-position SNR gain already does this).
   - A copying control for the stated rule: put the same words in the control prompts.
6. **Framing.** Lead with Exp 2 and Exp 3 as one question: where does an in-context rule live? Keep Exp 1 as the "geometry constrains, readout dominates" setup.

## Venue notes (checked 2026-11-14; 2027 dates are estimates unless marked official)

- **ICLR 2027 has closed** (paper deadline Sep 25, 2026).
- **Spring 2027:**
  - ICML 2027: Jan 22, 2027 (official).
  - CCN 2027: 8-page proceedings ~Feb, or 2-page abstract ~Apr.
  - CogSci 2027: ~early Feb.
  - ICLR 2027 workshops: ~Feb, usually non-archival.
  - COLM 2027: ~Mar.
- **Later 2027:** NeurIPS 2027 ~mid-May; ICLR 2028 ~late Sep 2027; TMLR is rolling.
- **ICLR/ICML rules:**
  - A team with no author who has a previously accepted main-conference paper gets one submission per cycle.
  - An AI-use disclosure is required, covering AI help with implementing methods and interpreting results.
  - All submissions, including rejected ones, become public with author names.

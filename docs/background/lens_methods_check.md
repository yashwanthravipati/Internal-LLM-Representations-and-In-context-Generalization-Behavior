# Layer-wise lens readout: methods check (J-lens, logit lens, ICL precedents)

Compiled 2026-12-08. Everything below was read in the cited source. Quotes are verbatim. Anything marked **[inference]** is my own reasoning, not a claim from a source. Things I could not open are listed at the end.

---

## 1. Official jacobian-lens code

**Source.** github.com/anthropics/jacobian-lens. It has a single commit, `581d398613e5602a5af361e1c34d3a92ea82ba8e` ("Initial release", 2026-07-02). That is the same commit the project pins in `.venv/.../jlens-0.1.0.dist-info/direct_url.json`. I read the installed copy (`.venv/lib/python3.12/site-packages/jlens/`) and the README, `walkthrough.ipynb`, `data/evaluations/README.md` and `data/experiments/README.md` from GitHub at that commit.

Base URL for the files: https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/

### 1a. How J is estimated (`jlens/fitting.py`)

- **Estimator, in the module docstring (L11–17):** "inject a one-hot cotangent at *every valid target position at once* and backprop. The gradient at source position `p` is then `sum_{p' >= p} dh_final[p'] / dh_l[p]`, the sum over later target positions; we take the mean over source positions `p`. This is the reduction used in the paper. A per-position estimator (`dh_final[p] / dh_l[p]` averaged over `p`) gives a slightly different `J_l`; both work as a lens."
  - Targets are **summed** over t' ≥ t. Causality restricts the sum to t' ≥ t, and only valid positions count.
  - Sources are **averaged** over valid positions.
  - Prompts are **averaged**: running sum / n_done at L364–366 and L386.
  - The cotangent is set at L181–186. The mean over valid source positions is taken at L196–199 (`grad[:n, positions, :].float().mean(dim=1)`).
- **Valid positions (L40–42, L45–72):** `SKIP_FIRST_N_POSITIONS = 16`, because "early positions act as attention sinks and have atypical residual statistics". The mask is `mask[skip_first : seq_len - 1] = True`, which also drops "the final position [which] has no next-token target". The same mask is used for source and target positions.
- **Target layer (L79):** `target = n_layers - 1 if target_layer is None`. That is the output of the last decoder block, captured by a forward hook, so it is **before the final norm**. The docstring at L124–127 adds: "In some cases, targeting the penultimate layer can give a better-conditioned `J_l`." Source layers default to `range(target)`, i.e. every block below the target (L86–87).
- **README (L13–22):** "`lens_l(h) = unembed( J_l @ h ), J_l = E[∂h_final / ∂h_l]` … The expectation is over prompts, source positions, and all current-and-future target positions … (cotangents summed over target positions, then averaged over source positions)".

### 1b. What `apply` / `transport` compute (`jlens/lens.py`, `jlens/hf.py`)

- **`transport` (lens.py L135–143):** `return residual @ J_bar.T`, i.e. `J_l h`. There is **no bias and no centering.**
- **`apply` (lens.py L195–216):**
  - It records block outputs at the requested layers plus the final layer.
  - For each layer: `residual = self.transport(residual, layer)` if `use_jacobian`, then `lens_logits[layer] = model.unembed(residual)`.
  - It also returns `model_logits = model.unembed(select(final_layer))`.
  - `use_jacobian=False` "skip[s] the `J_l` transport (vanilla logit-lens baseline)" (L168–169).
- **`HFLensModel.unembed` (hf.py L166–174):** `self._lm_head(self._final_norm(residual))`, plus `final_logit_softcapping` only if the config defines it. The cached Qwen3.5-2B-Base `config.json` has `final_logit_softcapping: None`, 24 layers, d=2048 and tied embeddings.
- **So the official readout is exactly `lm_head(final_norm(J_l h))`.** The Neuronpedia lens README agrees: "The readout at layer ℓ for a residual `h` is `logits = unembed(h @ J[ℓ].T)`, where `unembed` is the model's final norm followed by its LM head" (https://huggingface.co/neuronpedia/jacobian-lens, README L128).

### 1c. Hooks (`jlens/hooks.py` L46–56)

A `register_forward_hook` on each block stores `output if torch.is_tensor(output) else output[0]`. **These are block outputs.** Lens layer l therefore reads the output of block l, and the lens holds layers 0..n_layers−2 (target = the last block). For a 24-block model that is lens layers 0..22.

### 1d. Guidance on layers, positions and normalisation

- **There is no explicit guidance on comparing logit magnitudes across layers or positions.** Everything they ship compares **ranks**:
  - `vis._ranks_of` computes full-vocab ranks, and the slice page shows top-1 and rank heatmaps (README L82–88).
  - `mask_display` restricts the *displayed* tokens to word-like ones, but "ranks stay full-vocab" (vis.py L213–215).
- The visualisation always adds the final layer "rendered with `J = I`, i.e. the model's actual output) so divergences from earlier lens rows are visible" (vis.py L168–171, L255–260; README: "The bottom row (`L = n_layers − 1`) is the model's actual output").
- **Evaluation conventions** (`data/evaluations/README.md`, `data/experiments/README.md`):
  - "Workspace band — the contiguous mid-network layer range where workspace content is read; **experiments report over this band, not individual layers**."
  - Hits mean rank 1 at any (layer, position) in the band. pass@k uses the "min-over-layers lens rank".
  - Readout positions include "the token immediately preceding `target`" and "the final prompt token". **Reading at the last prompt token is standard in their evaluations.**
- **Closest precedent for a two-token competition across layers**, the `ignition` experiment: "The readout at each layer is A's reciprocal-rank share, 1/rank(A) ÷ (1/rank(A) + 1/rank(B)) … A pair's threshold is the α where this share crosses 0.5". This is rank-based, not logit-difference-based.
- **Scale normalisation** (`verbal-introspection`): steering directions are "the unit-normalized transpose row for that token, scaled by the layer's mean residual norm times a strength scalar". They normalise by layer when writing.
- **Corpus size** (README L70–72): "The paper's lenses use 1000 sequences of 128 tokens … ~100 prompts is usable."
- **`force_bos`** (hf.py L199–203, L105–110): sets `add_bos_token=True` only if the tokenizer has a `bos_token_id`.

### 1e. The pre-fitted Qwen3.5-2B-Base lens actually used

- **File:** `qwen3.5-2b-pt/jlens/Salesforce-wikitext/Qwen3.5-2B-Base_jacobian_lens.pt`. The same path exists on the `main` and `qwen-n1000` branches. The config was read at https://huggingface.co/neuronpedia/jacobian-lens/blob/main/qwen3.5-2b-pt/jlens/Salesforce-wikitext/config.yaml.
- **How it was fitted:** `n_prompts: 1000` was requested, but with `stop_at_delta: 0.002` and `min_prompts: 100`. The result was `prompts_fitted: 335` and `final_identity_distance: 0.44175`. Other settings: `max_seq_len: 128`, `dtype: bfloat16`, `target_layer: null` (= final block), WikiText-103. The HF README table (L66) also lists **335 prompts** for this file.
- **Comparison:** the walkthrough uses `revision="qwen-n1000"` with 1000-prompt `_n1000.pt` files, but those exist only for Qwen3.5-4B and Qwen3.6-27B (README L68, L70).
- **Not a problem:** the paper says the J-lens beats the baselines "with as few as 10 prompts". It is still worth reporting that the lens used 335 prompts, not 1000.
- **J++:** the HF README (L77) says "J++ Lens is an improved, drop-in replacement for the Jacobian Lens. It is more coherent on earlier layers, where the Jacobian Lens is often unreliable." The J++ table lists `qwen3.5-2b/jpp` (the post-trained Qwen3.5-2B) but **no J++ lens for Qwen3.5-2B-Base**.

### 1f. Does the project match?

`src/icl_geometry/lens/jlens_wrapper.py` matches the official code on three points:
- it computes `lm_head(final_norm(J_l @ h))` via `lm.unembed(h @ J.T)`;
- the logit lens is J = I;
- lens layer l = output of block l = cache index l+1.

`src/icl_geometry/models/loading.py` and `src/icl_geometry/behavior/scoring.py` capture block outputs with forward hooks, so they avoid HF's post-norm last `hidden_states` entry. **No discrepancy with the official implementation found.**

---

## 2. Gurnee et al. 2026, "Verbalizable Representations Form a Global Workspace in Language Models"

- **Read in full HTML:** https://transformer-circuits.pub/2026/workspace/index.html (published July 6, 2026).
- **arXiv abstract page:** https://arxiv.org/abs/2607.15495 (citation_date 2026/07/16). It confirms the title and authors (Gurnee, Sofroniew, …, Lindsey) and links to https://arxiv.org/html/2607.15495v1. I read the transformer-circuits version, not the arXiv HTML.
- Section names below are those of the transformer-circuits page.

### 2a. Definition (§Methods › "The Jacobian Lens")

- "J_ℓ = E_{t, t' ≥ t, prompt}[∂h_{final,t'}/∂h_{ℓ,t}] … a corpus of one thousand prompts". Readout "lens(h_ℓ) = softmax(W_U norm(J_ℓ h_ℓ))".
- The pseudocode (Appendix › "Methodological Details and Ablations") does "G_ℓ = ∂(Σ_t z[t]) / ∂h_ℓ … J_ℓ^(p)[i, :] = mean over positions t of G_ℓ[t, :]". That is **sum over targets, mean over sources**, as in the code.
- **The paper's own default differs from the code default:** "The default lens on Sonnet 4.5 … computes ∂z_{t'}/∂h_{ℓ,t} with z taken at the **penultimate** layer". On the target layer: "including the last layer can sometimes increase the number of noisy artifacts in lens-readouts."
- **Variants:** "self-only, which restricts to t' = t … closer in spirit to the logit lens" and "future-only". Conclusion: "methods are fairly consistent among these design choices, though mean aggregation of penultimate is a small improvement in extracting intermediates, and applying stop-grads to QK can increase the causal effect."

### 2b. Which layers give coherent readouts (§"In which layers does the J-space act as a workspace?")

- **Sensory / workspace / motor regions:** "an early block encompassing roughly the first third of the model, a long middle block, and a small late block." The workspace is "beginning about a third of the way through (~L38) and ending shortly before the output (~L92)". Layers are reported on a 0–100 scale: "25 evenly spaced layers … reindexed to the range [0–100]".
- **Caveat:** "in some models the transition is more gradual, sometimes containing sub-blocks".
- **Early layers:** "in roughly the first third of the model, the readouts are noisy and largely uninterpretable" (§"Interpreting the J-lens").
- **Late layers:** "in these final layers, J-lens vectors function as 'motor' representations that drive the imminent output".
- **Limitation:** "sometimes the model's next-token predictions do appear in the J-space in the intermediate range we focus on" (§Limitations, "Distinguishing the workspace from motor representations").
- **[inference]** On a 24-block model, 38–92% of depth is roughly blocks 9–22. The paper's sub-bands are "Early workspace (layers ~38–58)" and "Late workspace (layers ~62–92)". By this proportional mapping, our lens layers 11–13 (~48–57% of depth) fall in the "early workspace" and 14–15 (~61–65%) at the start of the "late workspace". The paper did not validate this mapping for Qwen.

### 2c. Comparing lens outputs across layers

- There is no recipe for comparing logit magnitudes across layers. Their layer-wise statistics are rank- or distribution-based:
  - top-k next-token accuracy,
  - excess kurtosis of the readout,
  - autocorrelation of the top-1 token,
  - effective dimensionality (Fig. 28),
  - CKA between layers' lens-vector geometries (Fig. 27).
- Results are pooled over the band: "The list analyses … use each word's best J-lens readout rank over the workspace layer range (L38–92)" (Appendix "Loading in a single workspace layer").
- **Logits are only approximately a probe:** "the pre-softmax logits are determined (approximately, up to a data-dependent normalization factor) by the inner products ⟨v_t, h_ℓ⟩ with each J-lens vector v_t, the same machinery can be used as a per-token probe" (§"Technical details of J-lens use cases").

### 2d. Limitations, and J-lens vs logit lens

- **§"Comparison to Related Techniques":** "The logit lens … corresponds to setting J_ℓ = I … reasonable in late layers … degrades in earlier layers … the two lenses agree closely in the model's last several layers and diverge earlier … we find the logit lens to be quite useful in practice, and to capture much of the workspace-like structure identified by the J-lens, though with somewhat lower reliability (particularly in earlier layers)."
- **On the tuned lens:** "tends to 'skip ahead' to the output".
- **§Limitations:**
  - "single-token concepts";
  - "Inconsistent interpretability … at some positions and layers, the top lens tokens are ones we cannot make sense of";
  - "The role of early layers … whether this is a fact about the model or an artifact of the lens";
  - "the absence of meaningful J-lens-accessible content in the first third of the model could indicate that either (1) the J-lens is degenerate at these depths … or (2) the early-layer residual stream genuinely carries no linearly accessible and causally relevant verbalizable content."

### 2e. Validation metrics (Appendix "Quantitative Methodological Comparisons")

- **Recovering known intermediates:** pass@k AUC on six evaluation sets.
- **Causal effect:** KL from ablating lens directions, and the success rate of lens-coordinate swaps.
- **Next-token prediction:** "agreement with the model's own next-token distribution, measured as KL divergence, top-1 accuracy, and entropy at each layer (Figure 55). The tuned lens is, by construction, the best predictor of the model's output at every depth. **The J-lens is the worst, with higher KL than even the uncorrected logit lens through most of the network.** We regard this as a feature rather than a defect."
- **Inter-lens agreement by layer (Fig. 56):** cosine between lens vectors, symmetric KL and top-1 agreement. "Past the workspace ('motor' layers) … all three methods collapse together on every measure."
- **Causal check of layer localisation:**
  - Source: Appendix "Applying the J-lens to mechanistic interpretability › Mechanistic Localization".
  - Method: mean-difference patching at a single layer L.
  - Metric: "the y-axis is the logit of the answer v implies minus the logit of the true answer". That is a two-token output logit difference, measured on the model's actual output after patching.
  - Result: "the layer at which each intermediate is causally load-bearing matches the layer at which the J-lens first shows it entering the workspace."

### 2f. Precedents for tracking competing answers across layers

- **Ignition (§"Interpretation of ambiguous inputs solidifies at the workspace onset" + Appendix "Ignition Details"):**
  - Embeddings are mixed: (1−α)e_B + αe_A.
  - Per layer they record "the J-lens rank of whichever of the two concepts is ranked higher" and a projection share onto the two concepts' J-lens directions.
  - Sharp, bimodal commitment begins near workspace onset: "responses in middle and late layers are bimodal (preferring one concept or the other) across individual prompts".
- **Competition (Appendix "Competition in the workspace during concurrent covert tasks"):** co-occupancy of two task contents in the top-10, against a shuffled control.
- **The eventual answer:** the "Count to five" example, where the readout "flips to representing the predicted next token (the 'motor' regime)".

### 2g. Ayonrinde & Lindsey 2026, "J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses"

- **Source:** LessWrong, posted 2026-10-08, https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr. Read through the LessWrong GraphQL API because the page itself did not render.
- **Method:** three changes.
  - "(1) … down-weighting Jacobians from clusters of activations that give poor readouts";
  - "(2) computing Jacobians with an LRP backward pass, as in the R-Lens";
  - "(3) removing non-semantic tokens (e.g. punctuation and whitespace) from the readout".
- **Where the J-lens is coherent:** it "tends to give coherent readouts only in the latter half of layers". The early-layer J-lens has "noisy gradients". "With the standard backward pass the gradient norm explodes towards earlier layers".
- **Token offsets (Readout Filtering):** "a few tokens appear in the top readouts of many activations despite seeming unrelated to the context … the Jacobian transport is a homogeneous linear map rather than an affine map that can capture input-independent reweighting of the lens readouts."
- **Null results:** "Bias Addition … We may also consider z-scoring the lens readouts as another way to incorporate a static bias … We find these approaches to have a mixed influence on performance".
- **Global linearity:** "Expert Jacobians disagree in early layers but largely agree in later layers … the transport map becomes more globally linear in later layers."
- **Tracking across layers (Case study "Retrieve-then-Suppress"):**
  - They track a concept's hit rate and rank by layer under focus, suppress and neutral instructions.
  - They clamp the concept's lens vector at layers 16–28 and follow its rank over the next 16 layers.
  - They track the probability of an implied concept under naming vs avoiding prompts after ablations at early vs late layers.
  - This is the nearest J++ precedent for following a competing token across depth. None of it uses a binary label margin.
- **Model scale:** evaluated on Qwen3.6-27B and five other models from 9B to 284B, not on 2B models.

---

## 3. Halawi, Denain & Steinhardt, "Overthinking the Truth" (ICLR 2024)

- **Paper:** https://arxiv.org/abs/2307.09476 (v3, 12 Mar 2024; PDF header "Published as a conference paper at ICLR 2024").
- **Code:** https://github.com/dannyallover/overthinking_the_truth (read `dev/model.py` and `dev/metrics.py` at commit `7f9de62fe5328f179d4c2ba185af61593de41477`).

### 3a. Decoding method

- **Logit lens only** (§4): "[logit^ℓ_1, …] = W_U · LayerNorm(h^(n)_ℓ)". "we use the logit lens (Nostalgebraist, 2020), which does not require any extra training" (§2).
- **No tuned lens in this paper.** The tuned-lens replication is in Belrose et al. §5.2.
- **Restriction to label tokens (code: `dev/model.py` L283–293):**
  - `hidden = ln(hidden)`, then the einsum with the unembedding, then softmax over the **full vocabulary**;
  - `probs_ = intermediate_probs[..., lab_first_token_ids]` takes the probabilities of the **first token of each label**;
  - `norm_probs_` renormalises over the label set.
  - Hidden states are taken at the positions preceding each label (`tok_prec_label_indx`). They therefore decode at every demonstration's label slot, not only at the query.
- **Calibration** (§3 "Evaluation metrics"): "we measure the calibrated classification accuracy (Zhao et al., 2021). Concretely, for a 2-class classification task, we measure how often the correct label has a higher probability than its median probability over the dataset." Appendix A.2: "For k-way tasks … higher probability than the (k−1)/k-quantile of its probability over the dataset."
  - In code (`dev/metrics.py` L66–72, L118–119), the quantile is taken over inputs **separately for each prompt type (true/false), layer, demo position and label**. It is a per-layer, per-label threshold.
  - **[inference]** For two labels, the renormalised probability is sigmoid(margin). Their calibrated accuracy is therefore equivalent to comparing each prompt's margin with a per-layer, per-label median: **per-layer per-label centering of the logit difference.**
- **Other metrics:** Appendix A.4 and A.6 report uncalibrated accuracy, top-1 accuracy, permuted score and label-space probability mass. "although the uncalibrated accuracies at earlier layers are much noisier and occasionally indistinguishable from the baseline accuracy, we also find overthinking on a majority of datasets" (A.2).

### 3b. Critical layers

- §4: "for each model, the accuracies for correct and incorrect prompts diverge at the same layers across almost all datasets: we call these the critical layers."
- Footnote 2: "**We formalize this by measuring the layer at which the accuracy gap first reaches half of its final value.**"
- Examples: GPT-J layers 13–14, Pythia-6.9B layer 9, Llama-2-7B layers 13–17, GPT-NeoX-20B-Instruct layers 10–13.

### 3c. Findings

- "At early layers, both demonstrations induce similar model behavior, but the behavior diverges sharply at some 'critical layer', after which the accuracy given incorrect demonstrations progressively decreases" (abstract).
- "Given incorrect demonstrations, we observe 'overthinking': decoding from earlier layers performs better than decoding from the final layer … using p16 … achieves a better accuracy than the full model on all but one dataset" (GPT-J).
- **Mechanism:**
  - "ablating just the attention heads has a similar effect to ablating the entire layer, whereas ablating just MLPs has a much smaller effect" (Table 1).
  - "False induction heads" score high on prefix matching (label-attending and class-sensitive) from the critical layers on (Fig. 6).
  - Ablating the top 5 heads "reduce[s] the gap … by an average of 38.9%".
  - Through the per-head logit lens, those heads "increase the permuted label logit by 6.5 more than the correct label on average". That is a **logit difference between two label tokens**, applied to head outputs.
- **Discussion on lens vs probe:** "if a layer has a high logit lens accuracy, this shows that it encodes correct answers along a direction in the residual stream that the model subsequently decodes from … it implies a high probing accuracy, but the reverse is not necessarily true."
- **Arbitrary labels (relevant to foo/bar):** "for SST-2, we tried replacing the demonstration labels 'Positive' and 'Negative' by 'A' and 'B' … While we observe overthinking for related as well as unrelated labels, early-exiting achieves higher than random accuracy for SST-2, but not for its variant. This shows that the ground-truth of demonstration labels is an important factor in our results."
  - **[inference]** Their "correct" label is fixed by pretraining semantics. In our task the "correct" label is fixed by the in-context category mapping. The analogy to "overthinking" is therefore only partial.

---

## 4. Belrose et al. 2023, "Eliciting Latent Predictions from Transformers with the Tuned Lens"

Source: https://arxiv.org/abs/2303.08112 (read v6, 11 Nov 2025, PDF).

### 4a. Documented logit-lens problems (§2–3)

- **Unreliability:** "for BLOOM and OPT 125M, the top 1 prediction of the logit lens is often the input token, rather than any plausible continuation token, in more than half the layers".
- **Bias:** "it is a biased estimator of the model's final output: it systematically puts more probability mass on certain vocabulary items than the final layer does." They measure this as "KL divergence between the marginal distributions, D_KL(p || q_ℓ)", averaged over positions. In GPT-Neo-2.7B the bias is "around 4 to 5 bits for most layers" (Fig. 3: "systematically biased toward some vocabulary items over others until the very end of the network").
- **Missing residual mean (§3):** "if transformer layers learn to output residuals that are far from zero on average, the input to LogitLens may be out-of-distribution … the network might learn to rely on Σ E[F_ℓ'(h_ℓ')] as a bias term." This motivates a learned bias b_ℓ.
- **Representational drift:** "transformer hidden states often contain a small number of very high variance dimensions … 'rogue dimensions' … distributed unevenly across layers … we observe a strong tendency for the covariance matrices of hidden states at different layers to drift apart as the number of layers separating them increases."

### 4b. Recommended checks

- Perplexity / KL to the final output by layer (Fig. 4–5).
- Bias KL of the marginal distribution by layer (Fig. 3).
- Transfer penalties across layers (Fig. 7).
- Causal fidelity: causal basis extraction and "stimulus-response alignment" (§4).
- **Prediction depth** (§5.4): "the number of layers after which a model's top-1 prediction for x stops changing", validated against "iteration learned".
- §5.2 replicates Halawi with the tuned lens using "median-calibrated accuracy as used in Halawi et al." (Fig. 11).
- §5.3, footnote 6: "For binary tasks like SST-2 we take the difference between the log probabilities assigned to the two possible answers". The difference is used per layer as a feature, not compared across layers in raw form.
- §5.1 caveat: "the tuned lens outperforms at some layers and underperforms at other layers. Without 'peaking' at the ground truth labels, it is not really possible to determine which layer to use in advance."

### 4c. Implications for two-token logit differences across layers [inference, from the above]

- **Two-token differences are partly protected.** A logit difference equals a log-probability difference, so the softmax normaliser cancels.
- **Token-specific offsets are not removed.** A token-specific, layer-specific offset (Belrose's "bias"; J++'s "input-independent reweighting") enters the margin as `offset_ℓ(correct) − offset_ℓ(incorrect)`. That term cancels only if correct/incorrect label identities are balanced or modelled.
- **The scale changes by layer.** The final RMSNorm removes the overall norm, but the effective gain on the direction `g⊙(w_a − w_b)` still varies with how `J_ℓ h` (or `h_ℓ`) spreads across rogue dimensions. A margin of 1 logit at layer 8 is therefore not comparable to 1 logit at layer 20.

---

## 5. Other layer-wise ICL work (all confirmed to exist; arXiv pages read)

- **Wang et al. 2023, "Label Words are Anchors" (EMNLP 2023)**, https://arxiv.org/abs/2305.14160.
  - "label words gather information from demonstrations in shallow layers, which is then extracted in deep layers for final prediction" (saliency-based information flow; GPT2-XL and GPT-J).
  - "'deep layers' include those around the midpoint, e.g., layers 25-48 in a 48-layer GPT2-XL."
  - Per-layer AUCROC_l of attention from the target position to label words vs the model's prediction, with cumulative R_l: "shallow layers show negligible cumulative contributions (R_l), with a significant increase in middle and deep layers."
  - Isolating label words in the first 5 layers hurts much more than in the last 5 (Fig. 4).
- **Todd et al. 2024, "Function Vectors in Large Language Models" (ICLR 2024)**, https://arxiv.org/abs/2310.15213.
  - Causal mediation finds that "a small number attention heads transport a compact representation of the demonstrated task"; the heads are "clustered primarily in early-middle layers".
  - FVs have "strong causal effects … in middle layers", and are evaluated "at layers 9, 15, and 26 … (approximately |L|/3)" for GPT-J, GPT-NeoX and Llama 2 70B, including on shuffled-label prompts.
- **Hendel, Geva & Globerson 2023, "In-Context Learning Creates Task Vectors" (Findings of EMNLP 2023)**, https://arxiv.org/abs/2310.15916.
  - ICL is decomposed into computing a task vector θ(S) from the demos, then applying f(x; θ) by patching θ at layer L of the "→" position.
  - "all models exhibit a performance peak at a similar intermediate layer" (Fig. 3).
- **Sia, Mueller & Duh 2024, "Where does In-context Translation Happen in Large Language Models"**, https://arxiv.org/abs/2403.04510. The arXiv comment says "Under Review"; I did not verify the final venue.
  - Layer-wise context masking finds a "task recognition point where the translation task is encoded into the input representations and attention to context is no longer necessary" (Llama-7B: layer 14/32; "around the middle layers").
- **Yu & Ananiadou 2024, "How do Large Language Models Learn In-Context? Query and Key Matrices of In-Context Heads are Two Towers for Metric Learning" (EMNLP 2024)**, https://arxiv.org/abs/2402.02872.
  - Same label setup as ours ("foo"/"bar"). Intervening on ~1% of heads ("in-context heads") drops ICL accuracy from 87.6% to 24.4%.
  - "In deep layers' in-context heads, the value-output matrices extract the label features". QK computes the similarity between the last position and each label position.
  - Uses a two-label "logit minus" M = log p(foo|·) − log p(bar|·) on head value-output vectors.
  - Explains **majority label bias** as attention summed over more same-label positions, and **recency bias** as "the influence of positional embeddings on the attention score computation in both shallow layers and deep layers". The mitigations reduce these by 22% and 17%.
- **Cho, Kato, Sakai & Inoue 2025, "Revisiting In-context Learning Inference Circuit in Large Language Models" (ICLR 2025)**, https://arxiv.org/abs/2410.04468.
  - Three steps: input text encode → semantics merge (demo → label token) → feature retrieval and copy (query ← similar demos' label representations).
  - "LMs complete multi-task classification implicitly in early layers, and verbalize it by merging task-specific label semantics in later layers."
  - "the majority of attention heads almost randomly copy label token information to the query, causing the final prediction biased to the frequency of labels present in the demonstrations."
  - Appendix E: direct decoding with the LM head per layer emerges "from random to near 1 around layer 18" (Llama 3 8B, SST-2). "we infer that direct decoding from lower layers, where hidden states are not sufficiently processed, causes prediction bias."
- **Zhou et al. 2024, "UniBias" (NeurIPS 2024)**, https://arxiv.org/abs/2405.20612.
  - Identifies biased FFN vectors and attention heads behind vanilla label bias, recency bias and selection bias.
  - Example: "the biased attention head (layer 16, head 29) consistently assigns significantly larger attention weights to the final example, irrespective of the ground truth labels". I did not check which model that head index refers to.
- **Zhao et al. 2021, "Calibrate Before Use" (ICML 2021)**, https://arxiv.org/abs/2102.09690. Behavioural only. Bias "towards predicting certain answers, e.g., those that are placed near the end of the prompt or are common in the pre-training data", fixed by contextual calibration with a content-free input. This is the source of Halawi's calibration.
- **Fei et al. 2023, "Mitigating Label Biases for In-context Learning" (ACL 2023)**, https://arxiv.org/abs/2305.19148. Behavioural. A typology of vanilla-label, context-label and domain-label bias, plus domain-context calibration. **Not layer-wise.**
- **Ali, Wolf & Titov 2024, "Mitigating Copy Bias in In-Context Learning through Neuron Pruning"**, https://arxiv.org/abs/2410.01288. Integrated-gradients neurons that "prioritize copying over generalization"; pruning them improves ICL. The arXiv comments give no venue.
- **Wei et al. 2023, "Larger language models do in-context learning differently"**, https://arxiv.org/abs/2303.03846. Behavioural. Semantically-unrelated-label ICL ("foo/bar instead of negative/positive") "emerges primarily with scale".

---

## 6. Pitfalls for the planned per-layer regression, and fixes

Sources are given where a point rests on one. The rest is **[inference]**.

1. **The logit-difference scale changes across layers.**
   - Why: final RMSNorm, rogue dimensions and different `J_ℓ` spectra (Belrose §3; J++ "effective rank … 1,746 at layer 8 increasing to 4,765 at layer 56").
   - Fix: z-score the margin within each layer, or report rank- or probability-based versions (Gurnee and jlens use ranks; ignition uses reciprocal-rank share).
   - Note: the **ratio** of the two coefficients within a layer, and the layer where they cross, are already invariant to a per-layer rescaling of the margin. Standardising the predictors once, globally, is enough for the crossover test.
2. **Token-specific, layer-specific offsets.**
   - Why: logit-lens bias (Belrose §2 "Bias", Fig. 3); the J-lens has no bias term and over-represents some tokens (J++ "Readout Filtering"). With tied embeddings (Qwen3.5-2B-Base `tie_word_embeddings: True`), the logit lens may also favour the current input token (Belrose: "top 1 prediction of the logit lens is often the input token").
   - Fix: at each layer, include an intercept for which token is correct (foo vs bar) and for the label mapping, or counterbalance mappings and orders. This mirrors Halawi's per-layer, per-label median calibration (`dev/metrics.py` L66–72). Also check whether either label is systematically ahead in a content-free or random-label control prompt at each layer (Zhao 2021 style).
3. **Circularity at late layers.**
   - Why: the J-lens and logit lens converge to the output in the "motor" layers (Gurnee App. "Inter-lens similarity"). There, both coefficients just reproduce the behavioural regression.
   - Fix: treat the final-output regression (J = I at block 23) as the ceiling or reference row, as jlens vis does. Interpret only the layers before the motor band. Select layers on validation (D-009). Report how far each layer's coefficients are from the output-level coefficients, not just their size.
4. **Early-layer null ≠ absence of information.**
   - Why: Gurnee §Limitations "The role of early layers"; J++ shows early-layer J-lens readouts are noisy.
   - Fix: describe the result as the "depth at which the signal becomes *readable through the lens*". Pair it with a lens-free decodability measure: cross-validated ridge or logistic probe of each predictor from h_ℓ, with control tasks (Hewitt & Liang, as cited by Halawi §6).
5. **The lens is observational.**
   - Fix: confirm the localisation causally, for example with layer-wise activation patching between prompts that differ only in demo order vs only in items, measuring the output logit difference. This is Gurnee's "Mechanistic Localization" recipe and Hendel's per-layer patching. Lens-coordinate steering with `v_foo − v_bar` is another option.
6. **The J-lens measures a different quantity from the next-token readout.**
   - Why: `J` sums effects on present *and future* outputs (fitting.py L11–17). It is "the worst" lens at matching the model's next-token distribution (Gurnee Fig. 55).
   - Fix: report the logit lens alongside it (already planned). If "eventual answer" is the construct, also report a next-token-aligned readout. Do not call J-lens margins "the model's current answer".
7. **Correlated predictors.** With m = 2, pattern prior and category evidence may be correlated by design.
   - Fix: report their correlation and VIF. Use pattern-breaking prompts to decorrelate them, or test the effect of one predictor within strata of the other.
8. **Non-independent prompts.** Prompts share items and category pairs.
   - Fix: cluster-bootstrap over category pairs or items. Bootstrap the crossover layer itself and report a CI, not a point estimate.
9. **Multiple layers.**
   - Fix: test the crossover with one model that includes a layer × predictor interaction, or with a pre-specified band. Gurnee report over the band, not single layers.
10. **Out-of-distribution positions.**
    - Why: the lens was fitted on WikiText positions ≥ 16 (fitting.py L40–42).
    - Fix: check that the decision-position index is ≥ 16 in every prompt. Short m = 2 prompts may fall near or below it.
11. **Lens checkpoint and size.**
    - Facts: 335 prompts, not 1000 (config.yaml). There is no J++ lens for the Base model.
    - Fix: report both in the methods.

**Are per-layer standardised betas a reasonable way to find a crossover?**
- They are reasonable as a descriptive step, if pitfalls 1–3 and 7–8 are handled. The crossover layer is scale-free, but it is still observational and lens-dependent.
- More established alternatives in this literature:
  - Halawi-style per-layer **calibrated accuracy**, with a "critical layer" defined as the first layer where the gap reaches half its final value.
  - Belrose's **prediction depth**: the layer after which top-1 stops changing.
  - Gurnee's per-layer **agreement with the final output** (top-k / KL).
  - Per-layer **probes** with control tasks.
  - **Causal patching** by layer (Gurnee "Mechanistic Localization"; Hendel; Todd).
- The strongest version pairs the lens regression with layer-wise patching on order-only vs evidence-only contrasts.

---

## Could not open / not verified

- arXiv HTML of Gurnee et al. (https://arxiv.org/html/2607.15495v1). I read the transformer-circuits.pub version instead.
- The J++ code and lens repo (huggingface.co/koayon/jpp-lenses) and any J++ PDF or arXiv version. Only the LessWrong post was read.
- The final venue of Sia et al. 2024 and Ali et al. 2024.
- The exact layer locations of Yu & Ananiadou's in-context heads (not extracted).
- Which model UniBias's "layer 16, head 29" refers to.

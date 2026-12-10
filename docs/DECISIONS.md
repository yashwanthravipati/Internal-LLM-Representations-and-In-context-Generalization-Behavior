# Decision log

Lightweight decision records. Add an entry whenever a choice affects the science (what's measured, how, on what data) or the architecture. Never delete entries: mark them `superseded by D-NNN` instead.

**Statuses:** `proposed` (needs the user's sign-off or evidence from a ticket) · `accepted` · `superseded`.

Format:

```
## D-NNN — Title
- Date: YYYY-MM-DD · Status: proposed | accepted | superseded · Ticket: T-NNN
- Decision: …
- Why: …
- Alternatives considered: …
```

---

## D-001 — Project choice: Course Project 5 plus two extensions
- Date: 2026-10-25 · Status: **accepted** (user) · Ticket: —
- Decision: Pursue Project 5 ("Can the geometry of internal LLM representations predict in-context generalization behavior?"), extended with (a) context-dependent regrouping of the same items and (b) Anthropic's Jacobian lens.
- Why: The student's choice. Project 5 is pre-approved; the extensions deepen the neuroscience link (Mante/Flesch; global workspace).

## D-002 — File-based ticket system
- Date: 2026-10-25 · Status: **accepted** · Ticket: —
- Decision: Tickets are markdown files in `tickets/` with frontmatter, managed by `scripts/tickets.py` (stdlib only). `tickets/BOARD.md` is generated.
- Why: Works for both humans and agents, lives in the repo, needs no external service, and diffs cleanly in git.

## D-003 — Primary model family: small Qwen3.5 models with pre-fitted lenses
- Date: 2026-10-25, revised 2026-10-26 · Status: **accepted** (user, 2026-11-29, with D-010, which names 2B-Base as the main model; scaling candidates now per T-051 and D-025) · Ticket: T-004
- Decision (revised): **Main model: Qwen/Qwen3.5-2B-Base** with the plain Jacobian lens `qwen3.5-2b-pt/jlens/Salesforce-wikitext/Qwen3.5-2B-Base_jacobian_lens.pt` from `neuronpedia/jacobian-lens`. **Dev model: Qwen/Qwen3.5-0.8B** (post-trained; no base-model lens exists at this size) with `qwen3.5-0.8b/jlens/…/Qwen3.5-0.8B_jacobian_lens.pt`. **Scaling candidates (T-051):** Qwen3.5-4B (post-trained; jlens available) and Qwen3.5-9B-Base (`qwen3.5-9b-pt/jlens/…`), outside the sandbox on MPS or a GPU.
- Why:
  - The HF lens repo now also hosts **original J-lens fits** (Anthropic's `jlens` code, WikiText-103, 1000-prompt budget with early stopping), not only J++. Using them removes the "J++ ≠ J-lens" risk for our claims; J++ becomes an optional robustness check.
  - A **base** checkpoint suits raw few-shot completion, and its lens was fitted on exactly that checkpoint (config `hf_model_name: Qwen/Qwen3.5-2B-Base`).
  - Evidence: on the 4-shot toy prompt, 2B-Base puts 0.88 of its mass on the two labels (0.69 correct) vs 0.62 (0.33 correct) for 0.8B. Both lenses load, our residual convention matches `jlens` exactly, and the J-lens gives coherent mid-layer readouts where the logit lens is noise (`results/20261026-0112_t004_*`).
  - Fits the hardware: 2B-Base needs ~13 GB RAM in fp32 on CPU and runs ~2 prompts/s (`docs/COMPUTE.md`).
- Open: whether 2B-Base has enough dynamic range on Exp 2 (T-016). Qwen3.5 is a hybrid linear-attention architecture; note it in the write-up, since the J-lens paper's open-model demos were on standard transformers.

## D-004 — Three-experiment structure with Exp 1 as the MVP
- Date: 2026-10-25 · Status: **proposed** (confirm with user) · Ticket: —
- Decision: Exp 1 (neutral geometry → ICL, the core Project 5) must land before Exp 2 (regrouping) and Exp 3 (J-lens) get significant effort. P2 tickets wait until milestone M2.
- Why: It guarantees a complete, on-brief result even if the extensions fail. The extensions roughly raise the difficulty from 5 to 7.

## D-005 — Primary metrics locked before analysis (lightweight pre-registration)
- Date: 2026-10-25 · Status: **accepted** (user, 2026-11-09): **locked**, with the Exp 1 statistic as amended by D-016 · Ticket: T-024
- Decision: The primary metrics are those in PLAN §6.9. Anything else is exploratory.
- Why: Many layers × metrics × models create a big garden of forking paths.

## D-006 — Positions and stream
- Date: 2026-10-25 · Status: **proposed** · Ticket: T-020
- Decision: Read the residual stream after each block (plus embeddings) at two positions: `query_item` (the last subtoken of the query item) and `decision` (the final prompt token).
- Why: `query_item` tests whether the item's representation shifts (H2a); `decision` tests readout selection (H2b). Hook conventions must match `jlens` (T-004).

## D-009 — Held-out splits fixed before analysis
- Date: 2026-10-25, procedure specified 2026-10-26 · Status: **accepted** (user, 2026-11-06) · Ticket: T-014
- Decision: Items are split into **val (40%) / test (60%)** once, stratified by category (Exp 1) or crossed cell (Exp 2), by sorting each stratum's items on a salted SHA-256 hash of the item string (`icl_geometry.tasks.prompts.assign_splits`, salt `icl-geometry-split-v1`). The split is stable across machines and runs, and doesn't depend on row order. Every prompt set draws demos and queries from one split only, so val and test prompts share no items. Layer and hyperparameter selection use val; headline numbers use test. Pilot prompt sets use val only.
- Why: Avoids double dipping when choosing the "best layer", and keeps item identity from leaking across the split.
- Caveat: Exp 1 shares *categories* across splits (only items differ). If a category-level split is needed for task-level claims, it can be layered on top (pairs whose categories are both in a held-out category set).
- **Update 2026-11-29 (D-028, review A2):** the split is computed per bank after the confidence filter, so one string could be val in one bank or threshold and test in another (e.g. `chicken`, `gorilla`, `rhino`). Any item that is val in any bank under any threshold is now dropped from the test split everywhere (`prompts.val_items_anywhere`); val sets are unchanged, and no item appears in both a val and a test prompt set (tested).

## D-013 — Primary theory variant: full SNR expression
- Date: 2026-10-26 · Status: **accepted** (user, 2026-11-09) · Ticket: T-022
- Decision: The primary theory prediction uses Eq. 1 with the official code's normalization (signal / tr(C_a)), the subspace–subspace overlap term, and the SI 1/m² terms (`snr(..., full=True)`). The dominant-terms version is reported as a sensitivity check.
- Why: On synthetic manifolds the full version is closer to Monte Carlo at small m (high-D MAE 0.005 vs 0.016 at m = 1); the two converge for m ≥ 5. Our m grid starts at 1.
- Alternatives: dominant terms only (as in the paper's figures).

## D-007 — Task domains
- Date: 2026-10-26 · Status: **accepted** (user, 2026-11-09): all four Exp 2 domains kept; thin cells are a stated limitation and results are reported per domain · Ticket: T-010
- Decision:
  - **Exp 1:** 31 curated categories under 7 superordinates (animal, plant, food, artifact, body, person, nature); 970 items; 465 category pairs (95 within-superordinate = "hard" pairs, 370 across). Relatedness = shared superordinate. Items are lowercase singular common nouns, each in one category; polysemous or debatable items are marked `medium`/`low` and left out of main analyses.
  - **Exp 2 (4 domains):** **animals** (mammal/bird × domestic/wild), **countries** (Europe/Asia × coastal/landlocked), **numbers** (even/odd × < 50 / > 50, two-digit, knowledge-free control), **words** (animal/food × first letter b/p; surface vs semantic).
  - **Dropped: foods (fruit/vegetable × red/green).** Colour isn't objective for most produce (apples, grapes and peppers come in several colours), and red vegetables are scarce once tomato is excluded. The words domain covers the "food" semantics instead.
  - Label sets: foo/bar (default), dax/mip (was dax/wug; see D-008), zip/zap; plus a meaningful-label control (the attribute value names). Attribute words for the J-lens readout are in `configs/domains.yaml`.
- Why objective and independent: continent/coast, parity/magnitude and category/first-letter are factual and statistically independent by construction (cells filled from both values of each attribute). Class and domestication are independent (domestic and wild members in both classes), but domestication is the least objective attribute: only 6 domestic birds are unambiguous.
- Known weaknesses: domestic-bird cell (6 high-confidence items), Asia-landlocked (8). Countries are proper nouns, and some are multi-token. Source is project curation, not THINGS/McRae norms; a cross-check against THINGS or a second rater is still open (T-011).
- Alternatives considered: THINGS categories (licence/download from OSF not attempted from the sandbox); foods by colour (rejected above); animals by habitat (water/land) or diet (both fuzzier than domestication).

## D-008 — Tokenization policy
- Date: 2026-10-26 · Status: **accepted** (user, 2026-11-09) · Ticket: T-012
- Decision:
  - Multi-token items are allowed and represented by their **last subtoken** at the `query_item` position; `n_tokens` is stored per item and template and used as a covariate. A sensitivity analysis is rerun on the single-token subset.
  - Labels and J-lens attribute words must be single tokens with a leading space. Replacements: `dax/wug` → `dax/mip` (" wug" is 2 tokens); attribute words " mammal" and " landlocked" (2 tokens each) dropped in favour of " mammals"/" fur" and " inland"/" land"; meaningful labels per attribute are in `configs/domains.yaml`.
  - **Template matters:** items starting a line (`arrow` template) are single tokens only ~22% of the time; items after a space (`io` template: `Input: dog\nOutput: foo`) ~53% (countries 85%). Template choice is left to the pilot (D-010), with tokenization as one criterion.
  - Numbers are always 2 tokens (one per digit). The last subtoken is the units digit, which carries parity directly but not magnitude, a confound for `query_item` geometry in the numbers domain; noted for T-032.
- Why: Dropping multi-token items would remove most of the bank; last-subtoken representations are standard.
- Facts: Qwen3.5-0.8B and Qwen3.5-2B-Base share an identical vocabulary, so one token table serves both (tables are still written per model). No item changes the separator's tokenization.

## D-011 — Neutral-representation protocol
- Date: 2026-10-26 · Status: **accepted** (user, 2026-11-09) · Ticket: T-021
- Decision: Neutral representation = state at the item's last subtoken, averaged over 4 carriers (`icl_geometry.models.neutral.CARRIERS`): "The word is {item}", "Here is one example: {item}", "Item: {item}", "Next line:\n{item} ->". The item is never at position 0 (Qwen has no BOS; position 0 is an attention sink). The carriers mix the leading-space and line-initial tokenizations. Per-carrier states are cached for the sensitivity analysis (carriers as extra manifold samples).
- Evidence (0.8B): carriers agree well (mean pairwise cosine 0.81 at the embeddings, 0.87–0.93 at layers 3–24).

## D-012 — Outlier-dimension handling
- Date: 2026-10-26 · Status: **accepted** (user, 2026-11-09); re-checked on 2B-Base 2026-11-10: top-1 dimension ≤ 3.4% of variance at every layer (`results/neutral_reps/qwen3.5-2b-base/REPORT.md`) · Ticket: T-021
- Decision: **Primary: raw residual states (no standardization or whitening)**, because the theory's quantities are defined in the raw Euclidean space. Sensitivity analysis: drop the top-5 dimensions by mean |activation|, and per-dimension standardization.
- Why: At the item positions used here, no dimension dominates: the top-1 dimension holds ≤ 4% of the variance at every layer on 0.8B (`results/neutral_reps/qwen3.5-0.8b/`). Massive activations are a first-token / delimiter phenomenon and don't show up at item tokens. Re-check on 2B-Base before locking.

## D-014 — Figure pipeline: report figures only from run artifacts, smoke figures quarantined
- Date: 2026-10-27 · Status: **accepted** (infrastructure) · Ticket: T-060
- Decision: Every report figure is a function in `scripts/make_figures.py` that reads saved files in `results/<run_id>/` (never a model, never a notebook). `figures/manifest.yaml` maps each figure to its run directories and a status: `final`, `exploratory` (corner label) or `smoke` (diagonal "SMOKE TEST: NOT A RESULT" watermark, written to the gitignored `figures/smoke/`). Each figure gets a `.source.json` sidecar with source run IDs and git commits. Layers are always plotted as normalized depth (0 = embeddings, 100 = last block output); semantic roles (cued/uncued, conditions, representations, models) have fixed colors (`plotting.ROLE_COLORS`).
- Why: CLAUDE.md traceability and "placeholder figures never reach the report" guardrails, enforced by construction rather than by care.

## D-015 — Exp 2 robustness classification rules
- Date: 2026-10-27 · Status: **accepted** (user, 2026-11-09) · Ticket: T-034
- Decision: In `results/<run>/ROBUSTNESS.md` (`scripts/run_exp2_robustness.py`), each claim × variation cell is classified from a 95% bootstrap CI over query items: **holds** = CI excludes the null on the reference side; **fails** = CI excludes the null on the opposite side (a significant reversal); **weakens** = CI includes the null; **n/a** = fewer than 16 prompts, fewer than 20 valid bootstrap draws, or a non-finite estimate. Reference side = sign of the full-data estimate if its CI excludes the null, else the hypothesized direction. Claims: H2 ΔSNR_cued (null 0), H2 selectivity ΔSNR_cued − ΔSNR_uncued (null 0), H3 raw shift-score AUROC (null 0.5). Prompt-subset variations (label set, label map, order, template, m) restrict test rows only; analysis variations (D-011 single carriers, D-012 drop-top-5 / standardize) recompute representations and refit axes on val.
- Why: An earlier draft that called any opposite-sign point estimate "fails" turned near-zero noise into reversals. Layers are selected on val (H2: max ΔSNR_cued at `query_item`; H3: max val AUROC, as in `run_exp2_h3.py`) unless passed explicitly.
- **Amended 2026-11-29 (D-028, reviews C3 and second review):** the cell rules are unchanged; what they are applied to changed. H2 claims are computed over the D-021 windows (query-item ΔSNR_cued and selectivity; decision-window selectivity, P3's statistic, as a fourth claim) instead of one val-selected layer, with 95% grouped-jackknife CIs (20 random blocks of query items, SE as in D-027, t(19) quantile) instead of the item bootstrap; "n/a" for H2 means fewer than 16 prompts or a non-finite estimate or CI. H3 keeps the item bootstrap. Only the (domain, cue, m) groups that the val run has are evaluated, as for P3/P4 (`--all-test-groups` for all). Each D-012 transform is fitted on the val main-condition rows of the layer it is applied to.

## D-016 — Exp 1 primary statistic: Spearman ρ within m, on soft error, with a noise ceiling
- Date: 2026-10-28 (implemented), logged and accepted 2026-11-09 (user) · Status: **accepted** · Ticket: T-024
- Decision: This amends PLAN §6.9 item 1.
  - **Primary statistic:** Spearman ρ between theory error and LLM error across tasks (category pair × direction) *within* each m, averaged over m with weights = tasks per m (`analysis.exp1.spearman_within`). The layer is selected on val and the number is reported on test.
  - **LLM error for the rank statistic:** soft error = p(wrong label) / (p(correct) + p(wrong)), averaged over a task's prompts. The 0/1 error is reported alongside it and is used for absolute agreement (MAE, SNR gain α).
  - **Uncertainty:** 95% CI from a bootstrap over categories (tasks share categories); the null permutes LLM errors across tasks within m. **Amended 2026-11-29 (D-028, review B2):** the null relabels categories on the theory side (Mantel-style, `exp1.category_permutation_null`); the task permutation ignores the category structure and is too narrow (95th percentile 0.042 vs 0.105 on the midterm tasks).
  - **Noise ceiling:** split-half reliability of the task-level LLM error (even vs odd demo sets, Spearman–Brown corrected). The report gives ρ next to ρ_ceiling = √reliability.
  - **Prompts per task direction:** 8 instead of 4 (`n_demo_sets: 4` in `configs/prompts/exp1_main_{val,test}.yaml`).
  - The pooled ρ over all m is still reported, next to the ρ of m alone, as a reference only.
- Why: Theory error and LLM error both fall with m, so a ρ pooled over m mostly measures m. On the 0.8B pilot the pooled ρ was 0.67 while m alone gave 0.73. With 4 prompts per task the 0/1 error had split-half reliability 0.15 (ceiling ρ ≈ 0.39) and the soft error 0.29 (ceiling ≈ 0.54); doubling the prompts projects the soft-error reliability to about 0.45.
- **Timing (for the pre-registration record):** the change was made after seeing 0.8B dev-model pilot data on the val split (`results/pilot/REPORT.md`, `results/20261028-1528_exp1_qwen3.5-0.8b_smoke/`), and before any main-model (2B-Base) behavior or test-split data existed. The entry was written on 2026-11-09, twelve days after the code; until then the code cited a D-016 that wasn't in this log.
- Alternatives considered: pooled ρ as primary (PLAN §6.9 as first written; confounded by m); within-m ρ on the 0/1 error (closer to the theory's error, but about half the reliability); partial correlation controlling for m (equivalent in spirit, harder to bootstrap over categories).

## D-017 — Remote compute on Modal
- Date: 2026-11-06 · Status: **accepted** (user: Modal, float32) · Ticket: T-008
- Decision: Model stages run on Modal through `scripts/modal_app.py`, not on the student's laptop. The default GPU is an L4 (24 GB). **All model runs use float32**: `dtype: auto` now resolves to float32 on every device, and the main run configs say `float32` explicitly. The image is built from `uv.lock`, so it has the same package versions as local. `results/`, `data/cache/` and the HF cache live on Modal volumes, and results are pulled back after each run. Analyses that read activation caches run on Modal CPU containers next to the caches. **Consistency rule:** every run feeding one analysis shares the model checkpoint and dtype. `metadata.json` records the GPU and the launching checkout's commit and dirty flag.
- **Why float32:** in the T-008 smoke test on an L4, bf16 changed real-token states by up to 0.25 under right padding, while fp32 changed them by 2e-5. fp32 matches the CPU runs (p(" foo") 0.688 vs 0.69) and still runs at ~19 prompts/s (~75 min of L4 time for every current prompt set), so fp32 GPU runs and the earlier fp32 CPU runs are directly comparable.
- Why: The student doesn't want experiments on the laptop. The agent sandbox can't use MPS or SSH, and course compute is still unknown (T-001). Modal bills per second with no idle cost, has an HTTPS API, and builds from the lockfile. bf16 and fp32 give slightly different states and probabilities, which is fine within one analysis but adds noise across analyses.
- Update 2026-11-29: runs move to a new Modal workspace, `yravipati` (the student's new account); the Makefile pins `MODAL_PROFILE=yravipati`. The November volumes stay in `yashwanth-ravipati`. The new workspace starts empty: the 2B neutral cache and the Exp 2 val activations are recomputed there first and checked against the midterm runs (RUNBOOK §0b).
- Update 2026-11-27: the default GPU is now **A10G**, which every main-model run since 2026-11-10 used (L4 capacity was unavailable), so a test-split run can't land on a different GPU type by accident. Run metadata reports two chips: "NVIDIA A10G" (the Exp 1 and Exp 2 val runs, one pilot run) and "NVIDIA A10" (the knowledge filter, three pilot runs, the J-lens readouts). Both are 24 GB Ampere (GA102) parts; the consistency rule (checkpoint, dtype) holds across them.

## D-018 — H3 baseline includes neutral geometry
- Date: 2026-11-09 · Status: **accepted** (user) · Ticket: T-035
- Decision: The H3 incremental claim ("the shift predicts generalization beyond neutral geometry") is tested against a **full baseline** that uses no in-context activations: label bias (content-free margin), m, the query item's signed projection on the *neutral* cued axis at the selected layer and at layer 0 (`analysis.exp2.neutral_feature_from`; axis and midpoint from val items only), the query's Zipf frequency, and its token count. The headline incremental AUROC is the shift score's gain over this baseline; the gain over label bias + m alone is reported next to it. The primary H3 metric in PLAN §6.9 (held-out AUROC of the shift score) is unchanged.
- Why: The code's baseline was label bias + m only, so a shift score could look predictive just because it carries the item's neutral separability or frequency. PLAN §6.6 already listed these baselines.
- Timing: decided and implemented before any main-model Exp 2 data existed. The only run so far is a 64-prompt plumbing check on 0.8B (`results/20261109-2335_exp2h3_qwen3.5-0.8b_h3/`, not a result).
- **Update 2026-11-29 (D-028, review C5):** the val rows' features (shift score and neutral projections) are cross-fitted over query items, so the models train on out-of-sample features like the test rows they are scored on; P5's bootstrap uses 2,000 draws.
- Alternatives considered: softening the H3 wording to "beyond label bias and m" (weaker claim); adding task-level neutral SNR as a prompt-level feature (constant within domain × cued attribute, so it carries no within-task information).

## D-019 — PLAN aligned with the implemented analyses (decoder, H5 representations, mixed effects, Exp 2 m grid)
- Date: 2026-11-09 · Status: **accepted** (user: update PLAN to the code) · Ticket: T-031, T-033, T-043
- Decision: Four PLAN passages now describe what is implemented. No code changed and no pre-specified primary metric (PLAN §6.9) is affected.
  1. **Selection-index decoder:** nearest class mean with item-held-out cross-validation is the default; the logistic probe stays as a sensitivity option. Why: at 10–30 items per cell in ~2,000 dimensions a logistic probe overfits item identity, and the prototype readout is the theory's own learning rule.
  2. **H5 representations:** full states, J-space component, attribute-word span, logit-lens span, PCA and random subspaces. The sparse codes, supervised probe directions and the tuned lens are dropped. Why: the matched-dimension comparison H5 needs is covered by random, PCA and logit-lens baselines; a tuned lens would have to be trained, and probe directions are an upper reference, not a baseline.
  3. **Mixed effects:** `prediction.mixed_effects` exists but no reported analysis uses it; non-independence is handled by item-level (Exp 1: category-level) cluster bootstraps. Why: one consistent uncertainty method across all analyses.
  4. **Exp 2 m grid:** {2, 4, 8}. Why: m must be even so the demos balance on the uncued attribute (T-014); the old size estimate assumed 4 values.
- Timing: before any main-model data. If a dropped item is added back later, it is exploratory.

## D-020 — Zero-shot knowledge filter: pass rule
- Date: 2026-11-10 · Status: **accepted** (2026-11-10; the student delegated the choice: "do whatever makes sense") · Ticket: T-013
- **Decision: option (b).** Exp 1: an item passes with at least 10 of its 12 questions correct. Exp 2: an item × attribute passes if it is correct in both phrasings after each template's answer bias is subtracted (`knowledge.template_bias`, `knowledge.debias`); an item enters the bank only if both attributes pass. The broken coast question is rewritten ("Is {item} a coastal country or a landlocked country?") and the check rerun. Numbers are not filtered. The table's `pass` column carries the rule; `pass_strict` is kept for reference. Why (b) over (c): (c) passes 99% of Exp 1 items, so it would not remove the polysemous ones.
- Context: `run_knowledge.py` implements a strict rule (the true answer wins in every question: 12 per Exp 1 item, 2 per Exp 2 item × attribute). The first main-model run (`results/20261110-0511_t013_qwen3.5-2b-base_knowledge/`, Qwen3.5-2B-Base, A10G, float32, commit dc068df, clean) shows that strict does not isolate knowledge:
  - **Exp 1:** question accuracy is 0.91, but only 61% of items pass all 12 questions, and 18 of 31 categories keep fewer than 20 high-confidence items (footwear 5, container 6, device 6). Many failures are against unrelated foils ("hand": body part vs fish), i.e. answer-string priors (" a fruit" is favoured by about 1.2 nats, " a furniture" disfavoured by 1.9). Removing the estimated priors only raises strict pass to 65%. Under "≥ 10 of 12 correct" 85% pass, every category keeps ≥ 11 high-confidence items, and the items still failing are mostly polysemous ones (sole, level, tape, bay, monitor, date, pump), which is what the filter is for.
  - **Exp 2:** one question template is broken. "Does {item} have a sea coast, or is it landlocked?" is biased 6.2 nats toward " landlocked" (accuracy 0.30), so **0 of 59 coastal countries** pass strict. "Is {item} a food or an animal?" is biased 1.9 nats toward " food" (5 of 39 animal words pass). Subtracting each template's answer bias (the mean signed margin, balanced over the two true values) gives sensible cells: countries 14/29, 9/10, 21/30, 9/15; words 16/19, 15/20, 15/19, 17/20.
- Options: (a) keep strict as coded (countries and half of words become unusable; Exp 1 loses 18 categories below 20 items); (b) Exp 1: ≥ 10 of 12 correct; Exp 2: answer-bias-corrected margins, correct in both phrasings, and the coast question rewritten and rerun; (c) mean bias-corrected margin > 0 (most lenient: 99% of Exp 1 items pass, so it filters almost nothing).
- Timing: this choice is being made after seeing the knowledge-check data on the main model, but before any main-model few-shot behavior or geometry exists. The filter only decides which items enter the task bank.

## D-010 — Final task parameters (template, m grid, label sets, prompts per task)
- Date: 2026-11-10 · Status: **accepted** (user, 2026-11-29, with the 2026-11-28 update below) · Ticket: T-016
- Recommendation, from the 2B-Base pilot and the preliminary val runs:
  - **Template:** `arrow`. Exp 2 incongruent accuracy 0.68 vs 0.61 for `io`; Exp 1 about equal.
  - **Main model:** Qwen3.5-2B-Base (D-003). 0.8B is the dev model and a possible scaling comparison (T-051).
  - **Exp 1:** m ∈ {2, 4} and 16 prompts per task direction (as in `exp1_prelim_val`). At m = 1 the model is at chance and does not follow the format (label mass 0.26); at m = 8, 86% of pilot tasks have zero errors. 16 prompts raise the split-half reliability of the task-level soft error from 0.06 to 0.45 (noise ceiling ρ 0.24 → 0.67). Adding m = 3 or 6 is optional.
  - **Exp 2:** m ∈ {2, 4, 8}, label sets foo/bar and zip/zap, conditions main / random-label / explicit-rule, as in `exp2_main_*`.
  - **GPU:** A10G for every run (L4 capacity was unavailable); float32 (D-017).
- Not yet done: `exp1_main_{val,test}.yaml` still have m ∈ {1, 2, 4, 8} and 8 prompts per task. If this is accepted, they change to the `exp1_prelim_val` design, and the existing prelim run becomes the val run.
- Timing: these parameters were chosen after seeing val-split behavior only. No test-split data exists.
- **Update 2026-11-28 (the student asked for these three changes; accepted with the rest of D-010 on 2026-11-29):** Exp 1 now uses
  1. **balanced demo orders** (`order_design: balanced`, `tasks/prompts.py`): every pair follows the same complement-closed list of demo-label patterns, so every task and both split halves see the same label sequences (m = 2: 8 alternating, 12 blocked, 12 other per task; m = 4: 32 other). With random orders a task's m = 2 prompts held 1 to 12 alternating sequences, and T-026 showed the sequence drives much of the error;
  2. **32 prompts per task direction** (8 demo sets × 2 label sets × 2 label maps): Spearman–Brown from the prelim val run predicts reliability 0.45 → 0.62 (noise ceiling ρ 0.67 → 0.79);
  3. **two label pairs**, foo/bar and zip/zap, as in Exp 2.

  `configs/prompts/exp1_main_{val,test}.yaml` implement this (val 55,744 prompts, test 59,520), with run configs that save query, decision and demo-item states.

  **Update 2026-11-29 (D-028, review A1):** the balanced list was drawn per (label set, label map), so the demo pattern was tied to which label word was correct (e.g. alternating-continues: 50% foo, 0% bar). Now every label set and map uses the same list, which needs n_demo_sets × n_orders to be a multiple of 12: **48 prompts per task direction** (12 demo sets; the student's choice), so each label word meets each m = 2 sequence equally often in both split halves (val 83,616 prompts, test 89,280). Because the design changed, **the val split is rerun** with `exp1_main_val`, and that run, not `exp1_prelim_val`, selects layers and fixes the confirmatory analyses (D-023). The prelim run stays as the midterm's exploratory data. Exp 2's design is unchanged.

## D-021 — H2 layer windows fixed from the val run
- Date: 2026-11-10 · Status: **accepted** (user, 2026-11-29) · Ticket: T-032
- Decision: The H2 statistics are computed over two fixed windows of states (0 = embeddings, 24 = last block): `query_item` states 5–14 and `decision` states 15–19 (`run_exp2_h2.py --windows`, the default). For each window: mean over its layers and over groups of ΔSNR_cued and of ΔSNR_cued − ΔSNR_uncued against the random-label control, with a 95% bootstrap CI over query items and a one-sided permutation test (main / random-label labels shuffled within groups). **Amended 2026-11-29:** jackknife CIs (D-027); the permutation swaps each main prompt with its random-label twin (D-028, review B1).
- Why these windows: `query_item` 5–14 is the middle band, where categories are best decodable from neutral reps and where the primary predictive claims are supposed to rest (PLAN §5); it was not chosen for an effect (the val effect there is zero). `decision` 15–19 is where the val run shows the largest cued gain, so it **was** chosen after seeing val data: on val its numbers are exploratory, and the test run is the confirmation.
- Circularity: upper-layer `decision` states are close to the output (PLAN §5). A `decision` effect supports readout selection (H2b) only together with the absence of a `query_item` effect, and is reported with that caveat.
- Alternatives considered: one statistic per layer with a multiple-comparison correction (25 × 2 tests, low power); the single best layer chosen on val (noisier than a window).

## D-022 — After the midterm: explain the gap between theory and behavior
- Date: 2026-11-28 · Status: **accepted** (user, 2026-11-28) · Tickets: T-026, T-027, T-046, T-047, T-051
- Context: midterm feedback: focus on explaining why the model errs far more than the theory predicts, ideally with a better predictor of behavior (e.g. another learning rule); check whether easy contrasts fail too, and if so try a larger model; contextualized representations and nearest-neighbour learners make sense; read Kirsanov, Chou, Cho & Chung 2025. A val check the same day found strong demo-order effects at m = 2 (T-026).
- Decision: until the final report the main line is the gap, in this order:
  1. **Demo order (T-026):** the share of LLM error and of task-difficulty noise that comes from the order of the demo labels, and the theory comparison with it removed. No model run.
  2. **Larger model (T-051):** Qwen3.5-9B-Base (same family and vocabulary, base model, plain J-lens fit). It runs the same prompt sets as 2B (items filtered by 2B's knowledge check), so the stimuli are identical; its own knowledge filter is reported as a check. float32 on an 80 GB GPU (`make remote-large`). 4B-Base is optional (no lens).
  3. **In-context representations and learning rules (T-027):** prototype, exemplar, similarity-weighted and recency-weighted learners on the demos' and query's states inside the prompt. Needs one rerun of the Exp 1 val prompts with states saved (same prompts, model, dtype).
  4. **J-lens on order conflicts (T-046):** which label the model is poised to say, layer by layer, when the demo pattern and the category disagree.
  5. **J-space geometry as the Exp 1 predictor (T-047),** against full states and dimension-matched baselines.
  6. **Test split:** the pre-specified tests (D-016, D-021) are unchanged. Any new statistic to be confirmed is frozen in its own DECISIONS entry before the test-split runs.
- Lower priority: the H4 copying control (T-041), H5 on Exp 2 (T-042/T-043), the causal check (T-044).
- Why: the feedback, and the order finding: with alternating demo labels at m = 2 the model is right 99% of the time when the answer continues the alternation and 5% when it breaks it, which no order-blind learner can predict. The J-lens work continues where it can predict behavior (items 4 and 5), and the corrected H4 numbers show the J-lens reads a stated rule better than the logit lens (T-041 log, 2026-11-28).
- Held-out discipline: every new analysis is developed on val and labelled exploratory; GPU runs need the student's go.

## D-023 — Confirmatory analysis plan for the test split
- Date: 2026-11-28 · Status: **accepted** (user, 2026-11-29: the plan, δ = 25% for P4, and H4/H5 moved to secondary). The values marked *from val* are filled in from the new val runs before any test-split run · Tickets: T-024, T-026, T-032, T-033, T-036
- Scope: Qwen3.5-2B-Base; the test runs `exp1_main_test` (D-010 as updated 2026-11-28) and `exp2_main_test`, each analysed once with everything below fixed in advance. Choices are made on the val runs `exp1_main_val` and `exp2_main_val`.
- **Primary family** (six tests; Holm–Bonferroni at familywise α = 0.05; one-sided in the stated direction; every estimate with a 95% CI):
  1. **P1, H1 (D-016, PLAN §6.9 item 1):** Spearman ρ within m, averaged over m, between Eq. 1 theory error from neutral reps (at the layer with the highest within-m ρ on `exp1_main_val`, *from val*) and the LLM's soft error per task, with category manifolds from the items that pass 2B-Base's knowledge check, as the prompt sets (`--knowledge qwen3.5-2b-base`, as in the midterm analysis). H: ρ > 0. Permutation null within m; category-bootstrap CI; reported next to the split-half noise ceiling.
  2. **P2, demo-order effect (T-026):** at m = 2, accuracy when the correct answer continues an alternating or blocked label sequence minus when it breaks one. H: > 0. Within-task permutation p (`analysis.order.pattern_effect`); category-bootstrap CI. (On the prelim val run: +0.556, p at the floor.)
  3. **P3, H2b selectivity at the readout (D-021):** decision window, states 15–19: ΔSNR_cued − ΔSNR_uncued against the random-label control. H: > 0. Permutation test as in D-021; jackknife CI over query items (T-036, D-027). *Amended 2026-11-29 (D-028):* the permutation swaps main/random-label twins, 2,000 draws.
  4. **P4, no shift at the item, H2a (D-021):** query-item window, states 5–14: ΔSNR_cued against the random-label control lies within ±δ (equivalence: two one-sided z-tests with the jackknife SE, D-027; its p is the larger of the two, so the 90% jackknife CI must sit inside ±δ; `run_exp2_h2.py --equivalence-delta`). δ = 25% of the decision-window ΔSNR_cued on the val run (0.25 × 0.034 ≈ 0.0085 on `20261112-0048`; *from val*). A null at the item is only a finding if it is tested as an equivalence.
  5. **P5, H3 (PLAN §6.9 item 2, D-018):** held-out gain in AUROC of the per-prompt shift score over the full baseline, for incongruent-query correctness (layer *from val*). H: gain > 0. Bootstrap over query items; p = bootstrap share of gains ≤ 0.
  6. **P6, the new predictor of behavior (D-024):** the method frozen on val (A, B or A + B) against the theory baseline. For B or A + B: per-prompt log-likelihood gain of theory + order over **order alone** (*amended 2026-11-29, D-028/review B5; was: over theory_alpha, which mostly re-tests P2*) on test, with every parameter fitted on val (`run_exp1_sequence_theory.py --fit-behavior <val> --behavior <test>`). For A alone: the P1 statistic with the chosen representation minus with full states, at the layers chosen on val (paired category bootstrap). H: gain > 0; category-bootstrap CI and p. Which method, representation and layer: *from val*.
- **Secondary** (reported with CIs, no multiplicity claim): the hierarchical-model estimates of the SNR and order effects (T-100); P1 and P2 recomputed in the `io` template (T-101); Eq. 1 from human THINGS geometry vs the LLM's own, and model-human RSA (T-029); the causal patching results (T-044); the out-of-fold R² gain of demo order over geometry for the LLM margin (T-026); the best in-context learner against the neutral prototype (T-027; learner and state *from val*); decoder vs model on prompts whose answer breaks the pattern (Kirsanov's readout account; state window *from val*); the J-lens stated rule (explicit − random label) and J-lens − logit lens at the decision window, and the inferred rule (T-041); the label-readout crossover (T-046); the same primary statistics on other models (9B-Base, an instruction-tuned 2B), as replications.
- **Amendment to PLAN §6.9 (accepted 2026-11-29, before any test data):** H4 (rule-readout AUROC) and H5 (J-space vs matched baselines) move from primary to secondary, following D-022; the demo-order effect (P2), the equivalence form of H2a (P4) and the new predictor (P6) are added. PLAN §6.9 is updated.
- **Collected and corrected by** `scripts/run_confirmatory.py` (reads each run's saved statistics, applies Holm, lists any missing test).
- **Before the test runs:** T-036 (H2 intervals, done in code: D-027); the item spot-check (T-017); the analysis code committed and its commit recorded here, so the test runs record `dirty: false`; the *from val* values written into `configs/confirmatory.yaml` with `frozen: true` and committed (D-028), which `run_confirmatory.py` checks every input against.
- **Frozen 2026-11-30 (the student's sign-off), before any test-split run.** Recorded in `configs/confirmatory.yaml` (`frozen: true`; the runner reads it from the test runs' commits).
  - Val runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (Exp 1, the D-029 items) and `results/20261129-2358_exp2_qwen3.5-2b-base_main-val` (Exp 2).
  - P1: state 9. On val: ρ within m 0.348 [0.196, 0.474]; category-relabelling null 95th percentile 0.122, p 0.001; split-half 0.675; `results/20261130-0421_exp1_qwen3.5-2b-base_exploratory`.
  - P2: as specified. On val: +0.524 [0.500, 0.548] (`results/20261130-0421_exp1p2_qwen3.5-2b-base_p2`).
  - P4: δ = 0.00840137 = 0.25 × the val decision-window ΔSNR_cued 0.0336055 (`results/20261130-1645_exp2h2_qwen3.5-2b-base_h2-491ee6`, a point-estimate run on the T-036 code; the full rerun with resampling was cancelled for cost and is exploratory).
  - P6: method B (theory + order vs order alone), full states at state 9, chosen by the D-024 rule. Method A did not beat full states for any lens representation: J-space −0.217 [−0.360, −0.068] (`results/20261130-0422_exp1lensgeom_qwen3.5-2b-base_lens-geometry`). On val, out of fold, B's gain over order alone was +0.0106 nats/prompt [0.0081, 0.0131] (`…seqtheory-full-d0f711`), against +0.0031 for A + B (J-space).
  - P5: the H3 layer is selected on val inside the val → test run, as D-018 specifies.
  - Secondary analyses on test take their layer or state from these val runs: prompt level `results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level`, in-context `results/20261130-0442_exp1incontext_qwen3.5-2b-base_incontext-d43a26`, decoder vs model `results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8`.
- **Infrastructure repeat (2026-11-30), as these rules allow:** the first P3/P4 test run (`results/20261130-1657_exp2h2_qwen3.5-2b-base_h2-0d86b9`, commit 2208d11) finished the query-window jackknife, but no decision-window batch completed in about 2 h. Cause: joblib's `inner_max_num_threads=1` does not override BLAS thread variables the parent already set, so each of the 16 workers ran a 16-thread OpenBLAS pool on 16 cores. That made workers 30–100× slower than one evaluation in the main process, and the run would have missed or only just met the 6 h limit. Fixed in code only (workers start with 1 BLAS thread and run under `threadpool_limits(1)`; the statistic, nulls, seeds, δ and groups are unchanged). The run is repeated with identical arguments; the first run is abandoned and none of its outputs is used.
- **Rules:** items filtered by D-020 (2B-Base); no prompt exclusions; a test run is repeated only for an infrastructure failure, logged here. Every primary result is reported whatever its outcome. Anything not listed here is exploratory, and test results never feed back into val choices.

## D-024 — A better predictor of the model's behavior: methods A and B (midterm feedback)
- Date: 2026-11-28 · Status: **accepted** (user: pursue A and B; the frozen version enters D-023 as P6) · Tickets: T-028, T-047
- Context: the grader suggested finding a better way to predict the model's behavior than Sorscher's prototype learner on neutral representations, e.g. with another learning rule (D-022). Two methods, combinable:
  - **A, geometry of what the model can verbalize** (`lens/codes.py`, `make_lens_codes.py`, `run_exp1_lens_geometry.py`): each item's neutral state is replaced by its J-lens code, either the J-space component (gradient pursuit over the concept vocabulary, k = 25) or its lens scores over a concept vocabulary that includes the category names. Eq. 1 and the prompt-level learners are computed in that space. Hypothesis: in-context learning runs on the concepts the model can broadcast and verbalize (the global-workspace reading of Gurnee et al. 2026), so their geometry predicts in-context difficulty better than full-state geometry. Controls: the same codes under the logit lens, and PCA and random subspaces of the neutral states matched in dimension.
  - **B, Sorscher's theory with a sequence prior** (`analysis/sequence_theory.py`, `run_exp1_sequence_theory.py`): P(correct) = Φ(α·SNR + order terms + label intercepts) per prompt. In signal-detection terms the geometry sets discriminability and the demo-label sequence shifts the criterion, as in sequential effects in two-choice tasks (Yu & Cohen 2009). With α = 1 and nothing else it is Eq. 1 itself; theory_alpha (α and label intercepts) and order-only models are the baselines.
  - **A + B:** B with the SNR from A's chosen representation (`--theory <lens-geometry run> --representation ... --layer ...`).
- Selection on `exp1_main_val` (the fresh val run): A by the highest ρ within m against full states; B by out-of-fold log-likelihood; A + B if A's representation beats full. The choice and its parameters are frozen in D-023 before the test runs.
- Status of evidence: none yet. The code was checked end to end on a tiny random model and the probit fits on the existing prelim val data (in memory, not a recorded run).

## D-025 — Instruction-tuned comparison model: Qwen3.5-2B
- Date: 2026-11-29 · Status: **accepted** (user) · Tickets: T-051
- Decision: Qwen/Qwen3.5-2B, the post-trained version of the main model (same architecture and size; plain J-lens fit `qwen3.5-2b/jlens`), is added as a secondary comparison on Exp 1: the same prompt sets as 2B-Base (items filtered by 2B-Base's knowledge check), raw prompts without a chat template, float32 on the A10G. Reported as a replication (D-023 secondary), not in the primary family.
- Why: tests whether post-training reduces order-following and the gap between theory and behavior, and answers the comparison with Xiong et al. 2026, who used instruction-tuned models. Costs about $1 for its val runs.
- Configs: `configs/runs/exp1_main_val_2b-instruct.yaml`, `nodemo_val_2b-instruct.yaml`; it also needs `check_tokenization.py`, `run_neutral.py` and `make_lens_codes.py` for its own model id.

## D-026 — Four improvements: causal tests, human geometry, a hierarchical model, template robustness
- Date: 2026-11-29 · Status: **accepted** (user: "let's make these improvements") · Tickets: T-044, T-029, T-100, T-101
- Decision:
  1. **Causal tests by activation patching (T-044, promoted from stretch):** interchange interventions for Exp 2 (the query item's states from the shuffled-label twin or the other cue; the answer position's states from the other cue) and for the Exp 1 order effect (states from the same demos in a non-alternating order, one layer at a time). Exploratory on val; whether to confirm on test is decided after.
  2. **Human conceptual geometry (T-029):** Eq. 1 from the THINGS 66-dimensional similarity embedding on the THINGS-covered items, against the LLM's own geometry on the same items and tasks, plus model-human RSA by layer.
  3. **Hierarchical logistic model (T-100):** crossed random intercepts for item, categories and pair; SNR, order, m and label as fixed effects. *Replaced 2026-11-29 (D-028, review C4; the student's choice) by a logistic model with category-bootstrap and pair-clustered intervals.*
  4. **Template robustness (T-101):** P1 and P2 on an `io`-format subset of the test design.
  All four are secondary in D-023; the primary family is unchanged.
- Why: every result so far is correlational (1); the course asks for an explicit neuroscience link, and human data make it concrete (2); prompts share items and categories, which the bootstraps handle only indirectly (3); all prompts used one template (4).
- Notes: the THINGS files are CC BY / CC-BY-4.0 and stay out of git (`scripts/fetch_things.py`); the hierarchical model is fitted by variational Bayes from the posterior mode (see `analysis/glmm.py`).

## D-027 — H2 intervals: jackknife over query items, not the item bootstrap (T-036)
- Date: 2026-11-29 · Status: **accepted** (implements the T-036 requirement of D-023; method chosen on simulated data, before any test data) · Ticket: T-036
- Decision: the reported H2 window intervals are jackknife intervals over query items (leave one item out; estimate ± 1.96 SE). The equivalence test of P4 uses the same SE (two one-sided z-tests). The item-bootstrap percentile intervals stay in `h2_windows.csv` for comparison; the permutation tests (P3) are unchanged.
- Why: resampling items with replacement duplicates them and shrinks within-class spread, so SNR-type statistics are biased upward under the item bootstrap (on the val run a percentile interval missed its own estimate). In a simulated 20-dimensional SNR, 96–99% of bootstrap values sat above the estimate. BCa, the first candidate, returned degenerate intervals under that bias (e.g. [0.072, 0.073]). The jackknife never duplicates an item; for a difference of two SNRs on the same items (the H2 form) its SE was about 1.5× the true sampling SD: conservative, so intervals are wider and the equivalence test can miss an equivalence but not invent one (`analysis/intervals.py`, `tests/test_intervals.py`).
- Cost: one extra evaluation per query item, run in the same parallel pool as the bootstrap and permutations.

## D-028 — Fixes from the pre-run review (2026-11-29), before any new run
- Date: 2026-11-29 · Status: **accepted** (user: 48 prompts per task, P6 = theory + order vs order alone, val items dropped from test, clustered logistic model; the other fixes as recommended) · Source: `docs/REVIEW_2026-11-29_pre-run.md` · Tickets: T-026, T-027, T-034, T-036, T-044, T-100, T-008
- All made before any val or test run of the new design; none was chosen from results. Section letters follow the review.
- **Stimuli (A):**
  - A1 (amends D-010): one complement-closed pattern list for every label set and map; 12 demo sets, 48 prompts per task direction; each label word meets each m = 2 sequence equally often in both split halves (`tests/test_prompts.py`). At m = 4 every task shares the same 3 complement pairs of sequences.
  - A2 (amends D-009): items that are val anywhere leave the test split; `nodemo_val` and `exp2_fixedctx_val` get the animals confidence override of `exp2_main_*`.
  - A3: no-demo prompts read "Next line:\n{item} ->", the D-011 carrier, so the item is never token 0 (their states should equal the fourth carrier's neutral states). `demo_index.parquet` records each demo's token position; the in-context learner report splits prompts by whether the first demo sits at token 0.
- **Run hygiene (A, D):** the neutral cache is found by its item-list hash, never "the last one"; the dirty flag covers only what a run executes or reads (src, scripts, configs, pyproject, uv.lock, tracked data/items); the Modal image carries the git state of the code it runs, so `submit` records deploy-time state. States stream to the cache's memmaps during the forward pass (memory no longer grows with the prompt count); an existing cache is checked before the forward pass; logits are computed only at the scored position and each calibration prompt once per context (same values, ~35–40% less GPU time); non-finite states raise and fp16 overflow is counted; the HF commit of each loaded model is recorded; `compare_behavior.py` fails on NaN, partial overlap or a calibration mismatch.
- **Primary family (B; amends D-016 and D-023):**
  - B1: P3's permutation swaps each main prompt with its random-label twin (same items, demos and order), with probability 1/2; the within-group shuffle ignored that pairing and gave a null about five times too wide in simulation. 2,000 draws (p resolution 0.0005). The change follows from the paired design, not from the val p (0.0100), which motivated the review but would be the same argument with any p.
  - B2: P1's null relabels categories (above).
  - B3: `run_confirmatory.py` refuses inputs that are not the frozen test analysis (exploratory P1, val behavior, wrong windows, group null, < 2,000 draws, no equivalence margin, ...; `--dry-run` reports them marked NOT CONFIRMATORY). A missing test counts as p = 1, so Holm always runs over six; H0 is rejected at adjusted p ≤ α; bootstrap p-values are (1 + #{≤ 0}) / (1 + n); P2 gets its category-bootstrap CI; P4 is reported with the 90% CI its rule uses.
  - B4: method A's full-state baseline is evaluated at every state, so its selected layer is chosen as P1's.
  - B5: P6-B is the gain of theory + order over order alone.
  - B6: P3/P4 on test use the val run's (domain, cue, m) groups (`run_exp2_h2.py --groups-from`); δ is recomputed from the T-036 val rerun on the rebuilt cache, before the test run.
  - B7: every secondary analysis that picks a layer or state takes it from val on test (`--layer-from`, `--state-from`); P2 has its own script (`run_exp1_p2.py`) that needs only behavior; analyses refuse behavior that mixes splits.
- **Secondary analyses (C):** patching scores the source on the target's labels and takes the other-cue source from a new `swapped_cue` twin (the same demos in the same order, relabelled by the other attribute; C1, C2); the robustness table uses jackknife intervals, the D-021 windows and P3's statistic, and its legend matches D-015 (C3); the hierarchical model is replaced by a maximum-likelihood logistic model with category-bootstrap (primary) and pair-clustered intervals, because the VB posterior intervals were 1.5–3× too narrow and its starting fit did not converge (C4; amends D-026); H3's val features are cross-fitted over query items (C5; P5 now uses them, amends D-018's procedure); Exp 1 reports Eq. 1 with every category subsampled to the smallest one's size, since the dimension term tracks category size (C5).
- Design property noted, not changed: at m = 2 the random-label control is necessarily the XOR of the two attributes (one demo per cell).
- **Second review (same day), also fixed before any run:**
  - The frozen choices live in `configs/confirmatory.yaml` (a template with `frozen: false` until the freeze). `run_confirmatory.py` reads it from the git commit the test-split runs recorded and checks every input against it: P1's layer, error measure, knowledge filter, geometry items, model and val run; P2's m and resample counts; P3/P4's windows, null, δ and val groups; P5's val run; P6's single method, representation, layer and (method A) val lens run. So the choices cannot move after the test data exist, and running both P6 methods on test and keeping the better one is refused. Every test-split run must be clean, and every reported estimate, interval and p must be finite; a missing window row or an unpaired twin is refused rather than crashing or passing.
  - A probit fit counts as converged when its largest gradient is below 1e-6 per prompt; BFGS's own flag reported failure at converged fits (2 of 30 midterm refits), which would have refused a valid P6-B. Failed refits are dropped from the parameter CIs, fold fits are tracked, and an empty convergence record is refused.
  - Method A's default bootstrap is 2,000 draws, the documented command's requirement.
  - Robustness table: val groups only, per-layer transforms, a t(G − 1) quantile for the grouped jackknife (D-015 amended). One more NaN guard in the exemplar margin.
  - Before the val runs: the model's HF commit is resolved from the hub cache and pinned for weights and tokenizer (transformers 5 dropped `config._commit_hash`, so the recorded revision was always null), and recorded in run metadata and the neutral cache, with the lens file's commit; `compare_behavior.py` also fails when only one run has a score column or a value is ±inf; activation caches carry a `meta.json` (format, model revision, dtypes, saved demo states, fp16 overflow counts) that is checked before a cache is reused, reuse is refused after any fp16 overflow, the loaders warn about it, and `cache_dtype: float32` is the fallback; the streaming writer counts rows as written per batch, so a skipped batch cannot finalize.
  - A layer or state reused with `--layer-from`, `--state-from` or `--select-from` must come from a val run of the same model.
- Design consequences for the write-up (not changed): every m = 4 task, in val and test, uses the same three complement pairs of demo-label sequences; in the other-cue patching, the source's demo-label sequence always differs from the target's (the labels follow the other attribute), and so does the shuffled source's, so the contrast between the two sources holds that difference roughly constant but neither source is order-matched to the target.

## D-029 — Item check (T-017): 47 Exp 1 items leave the high-confidence bank
- Date: 2026-11-29 · Status: **accepted** (user: "Recommended set") · Ticket: T-017
- Decision: an independent model-based second rater checked every item of `categories.csv`, `animals.csv` and `countries.csv` (`results/item_check/T017_flags.md`): 2 wrong, 46 ambiguous and 56 minor in categories; 6 ambiguous domestic birds in animals; no factual errors in the animal classes or the country labels. Mouse pad and forest go to `low`. The other ambiguous Exp 1 items go to `medium`, so the main sets (`min_confidence: high`) exclude them: cross-category senses (jaguar, pike, axe, knife, keyboard, ...), main senses that are something else (saw, swallow, sake, bureau, ...), and bodies of water or vegetation under landform. Stiletto stays, because without it footwear has only 2 val items, too few for m = 2. Animals and countries are unchanged: the knowledge filter (D-020) already removes animal labels the model disagrees with (e.g. quail). Applied in `scripts/build_item_banks.py` (`DEBATABLE`).
- Effect: the main Exp 1 prompt counts are unchanged (val 83,616, test 89,280, io 23,040), and no category has fewer val items than before. The Exp 2 prompt sets are byte-identical (`exp2_main_val` is still 28412d6c97ea). The neutral cache covers every bank item whatever its confidence, so its hash is unchanged. `exp1_prelim_val` now regenerates differently, so the step-1 repro run was launched from the deployment made before this change, which still holds the midterm prompts.
- Limitation for the report: a second model-based rater, not a human one.

## D-030 — Pre-registered test of the patching results on the test split (T-044)
- Date: 2026-12-02 · Status: **accepted and frozen (student's sign-off, 2026-12-05; `frozen: true` in `configs/patching_confirmatory.yaml`); nothing run on test yet** · Ticket: T-044
- Context: the val patching runs (`results/20261130-0424_patching_qwen3.5-2b-base_exp1-order`, `..._exp2`; analysed by `scripts/analyze_patching.py`, `results/20261205-1644_patchinganalysis_qwen3.5-2b-base_patching-analysis`, regenerated from a clean commit on 2026-12-05) are exploratory. They show (1) the demo order taking over at the answer position: one-state patches from the same demos in a non-alternating order restore 0.94 [0.87, 1.01] of the accuracy gap at state 17, rising from state 12, while query-word patches restore at most 0.03; (2) in Exp 2, a decision-window patch from the other cue lowers accuracy 0.117 [0.080, 0.151] more than one from the shuffled twin, while the query-window contrast is +0.004 [-0.007, +0.015]. Both are the causal versions of the readout claims (P2, P3/P4).
- Proposal: a second, small family on new test prompt sets, frozen in `configs/patching_confirmatory.yaml` (`frozen: false` until sign-off) and evaluated by `scripts/run_patching_confirmatory.py`, which reads that file from the test runs' commit and refuses mismatches (as `run_confirmatory.py` does for D-023):
  - Prompt sets: `exp1_orderpairs_test` (1,920 pairs) and `exp2_fixedctx_test` (1,088 incongruent targets), the val configs with `split: test`; test items only (checked: no overlap with any val set).
  - **C1** (Exp 1, answer position): patching state 17 restores more than half the gap (recovery > 0.5). State 17 is the largest val recovery before the near-output states (20+), where recovery is expected by construction.
  - **C2** (Exp 1, query word): patching states 5-14 at once (`--exp1-windows query_item:5-14`, the D-021 query window) restores less than ±0.235 of the gap (equivalence).
  - **C3** (Exp 2, answer position, states 15-19): accuracy after the other-cue patch minus after the shuffled-twin patch < 0 (paired by target). The shuffled patch is the control: both sources differ from the target in their label sequence (D-028), so the contrast isolates the cue.
  - **C4** (Exp 2, query word, states 5-14): the same contrast lies within ±0.029 (equivalence).
  - Margins follow P4's rule: a quarter of the matching val effect (0.25 x 0.940; 0.25 x 0.117). Bootstrap with 2,000 draws over query items for Exp 1 (each target has its own demos) and over **demo contexts** for Exp 2 (about 17 targets share each set of demos, and the decision-patch effect depends on them; review 2026-12-02: on val, C3's CI widens from [-0.151, -0.080] over query items to [-0.171, -0.068] over contexts, and C1's barely changes by category pair). Equivalence by two one-sided tests (90% CI); Holm over the four at alpha = 0.05. No `--limit`; runs must be clean; the model revision must equal the val runs' (b1485b2…).
  - Refusals added in the 2026-12-02 review: the evaluator also refuses a non-finite estimate, CI or p, or under 99% finite bootstrap draws (recovery is undefined when resampled source and target accuracies tie), and a prompt file that no longer matches its frozen hash; `run_patching.py` refuses a full test-split run before the model loads unless the frozen file says `frozen: true`, names the prompt set's hash and the tree is clean and committed, so a premature launch cannot look at the test split. In the write-up: each test is decided by its Holm-adjusted p, so for C2/C4 an interval inside the margin can still leave H0 standing after Holm (as for P4).
- Alternatives: a fixed margin of 0.10 for C2 (stricter, but a joint window patch was never run on val, so its size is unknown); patching only single query states (no window). Either can replace the above before the freeze.
- Cost: about 25 min on an A10G for both runs (the val runs took 11 and 2 min on 1,000 and 720 targets; the review's estimate is 22 and 3 min).
- **Result (2026-12-07; confirmatory, all four claims confirmed).**
  - Runs on Modal from clean commit 978dfa2: job 1 `results/20261207-0547_patching_qwen3.5-2b-base_exp1-order-5f1811`, job 2 `results/20261207-0547_patching_qwen3.5-2b-base_exp2-4dd0ff`.
  - Evaluation: `results/20261207-0212_patchingconfirmatory_qwen3.5-2b-base_d030` ("every check passed"). Holm over four; each p = 0.0005, Holm p = 0.002.
  - **C1:** answer-position state 17 restores 0.996 [0.942, 1.050] of the gap (> 0.5).
  - **C2:** query-word window 5-14 restores 0.027 [0.013, 0.041] (inside ±0.235; equivalence).
  - **C3:** Exp 2, answer position (other cue − shuffled) −0.116 [−0.177, −0.056] (< 0).
  - **C4:** Exp 2, query word −0.002 [−0.013, 0.009] (inside ±0.029; equivalence).
  - In both experiments, what changes the answer is carried at the answer position, not in the query word's representation.
  - Figures: `patching` (final), `patching_summary_test` (from `results/20261207-0213_patchinganalysis_qwen3.5-2b-base_patching-analysis-test`).

## D-031 — Removing the order direction at the answer position (T-044 follow-up)
- Date: 2026-12-02 · Status: **approved by the student 2026-12-02; not yet run** (code tested on a tiny model) · Ticket: T-044
- Question: if the label-pattern signal at the answer position is removed, does the model answer more from the categories, so that its error moves toward the theory's?
- Method (`analysis/steering.py`, `models/steering.py`, `scripts/run_steering.py`): at m = 2, the order direction at a state is the mean answer-position state of prompts whose label pattern implies the first label word minus those implying the second, computed separately for each correct label and averaged. Averaging cancels the mean category difference but does not make the direction orthogonal to the correct-label direction (the same four cells contrasted the other way), and late states can nearly align the two (review 2026-12-02, on Exp 2 decision states as a proxy: cosine about 1 after correcting for reliability at states 16-19). Removing a direction that carries the category pushes answers toward chance, which also shrinks the order effect. So **the ablated direction is the order direction made orthogonal to the correct-label direction** (the raw cosine is reported per state). It is mean-ablated.
- Controls (all before anything ran): random directions at the same state, mean-ablated the same way, **matched to the order direction's projection variance** (`matched_random_directions`) and orthogonal to the order, correct-label and label-set directions. An isotropic random direction barely moves a residual state, and late on the label-set axis (foo/bar vs zip/zap) dominates the variance while the margin, a contrast within one label set, ignores it, so unconstrained matched directions would also do little. Isotropic directions are kept in the test run for reference. **Positive control:** ablating the correct-label direction itself (it should hurt). Every direction is ablated to its mean projection over the same reference prompts (the patterned prompts of the control subset).
- Selection on val only (`--mode select`, `exp1_main_val`): category pairs split in half; directions estimated on alternating/blocked prompts of one half at states 12-19 (where val patching recovery rises); the state is the one whose ablation most reduces the order effect (continues - breaks accuracy) beyond the mean of 3 variance-matched random directions, on the other half, **among states that pass a damage check**: the ablation lowers accuracy on prompts without a simple pattern (which imply no label) by at most 0.02 beyond the matched directions. Without the check, the rule would favour the state where the ablation does the most damage.
- Test, once (`--mode test`, `exp1_main_test`, all 44,640 m = 2 prompts; 3 matched and 3 isotropic random directions and the correct-label direction on 6,000): accuracy by pattern answer, the order effect, paired changes from unablated, and the **headline contrast: the ablation minus the mean of the matched controls on the same prompts** for the order effect and accuracy (all, continues, breaks, none), 95% CIs from the **category bootstrap** (prompts weighted count(a) x count(b), as for P2; a bootstrap over the 465 category pairs from 31 categories was 1.6-1.8x too narrow on this design, review 2026-12-02) (`beyond_matched.csv`); plus the theory link at m = 2 (mean soft error minus Eq. 1 error; rho with Eq. 1 error), checked before any GPU work. A full test run needs a clean tree. Exploratory: designed after the test results were seen, so no confirmatory claim. The CIs treat the 3 control directions as fixed; each is also reported separately.
- Reading it: removing a shortcut should raise accuracy where the answer breaks the pattern and lower it where it continues it, so overall accuracy may barely move. Success is the order effect falling and breaks accuracy rising beyond the matched controls. If patching the whole state works (D-030) but this does not, the order signal is in the state but not along one direction; that is reported as such.
- **Per label set (2026-12-02, from a real-model smoke test on val):** the order directions estimated separately for foo/bar and zip/zap are nearly orthogonal (cosine 0.06-0.09 at states 16-17, while the two correct-label cells of one set agree at 0.62), so a shared direction would remove only part of either. Directions, controls and reference means are therefore per label set, and each prompt is ablated along its own label set's direction. The same smoke test showed the raw order direction leaning on the correct-label direction (cosine 0.30-0.35), which the orthogonalisation removes. (Smoke-test numbers come from 400 + 300 val prompts and only informed the design.)
- Cost: select about 17-30 min (about 100k forward passes), test about 25-40 min (about 135k) on an A10G (estimates; the smoke test ran about 100 passes/s).
- **Result (2026-12-07; exploratory).**
  - Runs: select (val) `results/20261207-0547_steering_qwen3.5-2b-base_select-311300` (state 19); test `results/20261207-0614_steering_qwen3.5-2b-base_test-79fde9`. Both on Modal from 978dfa2.
  - **On 44,640 m = 2 test prompts:** removing each label set's order direction at state 19 lowers the order effect from 0.545 to 0.452 (−0.093 [−0.110, −0.077]).
  - **Against variance-matched random directions** (6,000 prompts): −0.073 [−0.103, −0.043].
  - **Accuracy:** "breaks" prompts +0.038 [0.018, 0.062], "continues" −0.034 [−0.052, −0.016], overall unchanged (+0.002 [−0.007, 0.012]). The gap to Eq. 1's error is unchanged (+0.349 -> +0.350).
  - **Reading:** the direction carries part (~17%) of the order effect. Removing it trades accuracy between pattern types rather than moving the model toward the category evidence.
  - **Positive control:** removing the correct-label direction lowers accuracy (0.56 vs 0.61).
  - Figure: `steering`.

## D-032 — Exploratory analyses after the test results (2026-12-02)
- Date: 2026-12-02 · Status: **done (exploratory)** · Tickets: T-026, T-028, T-044
- All designed after the D-023 test results were seen, so all exploratory; everything chosen on val. No model was run.
  - **Gap split** (`scripts/run_exp1_gap.py`; regenerated 2026-12-05 from a clean commit with the corrected Eq. 1, D-033: `results/20261205-1654_exp1gap_qwen3.5-2b-base_gap-test` on test, `results/20261205-1655_exp1gap_qwen3.5-2b-base_gap-val` on val): the m = 2 theory gap (LLM error 0.392 vs Eq. 1 0.089 at the corrected run's val-selected state 13) splits 4% [2, 6] / 64% [62, 67] / 32% [31, 33] over prompts whose answer continues the label pattern / breaks it / has no simple pattern (val: 5%, 63%, 32%). **This is an accounting split, not a causal one** (review 2026-12-02): prompts with no simple pattern already have a gap of 0.289 against the m-level 0.303, and the order effect mostly moves errors between the continues (gap 0.038) and breaks (0.583) prompts, adding about 0.02 net on the patterned ones. So most of the gap is there without any label pattern; the order shortcut decides *which* prompts fail more than *how many*. The split uses hard error (as Eq. 1's error is); with the soft error the shares differ. A linear decoder of the LLM's own answer-position state (decision state 20, the first near-output state; it is trained on the correct label, not the model's answer) errs 9-13% in every m = 2 cell and 3% at m = 4.
  - **Prompt-level predictor** (`scripts/run_exp1_prompt_predictor.py`; regenerated 2026-12-05 with the corrected Eq. 1: `results/20261205-1652_exp1promptpred_qwen3.5-2b-base_prompt-predictor`): the prototype learner's margin on each prompt's own demos (neutral reps, layer 7 from val; selected on val among 8 learners) plus the order beats theory + order on test by +0.0061 nats/prompt [0.0037, 0.0086]; task-level SNR adds nothing beyond it (+0.0004 [-0.0002, +0.0009]). Learners on in-context representations do not beat it.
  - **Design note:** these models include an intercept per m. P6's frozen model has none, so prompts with no simple pattern shared one baseline across m; with the m term, theory + order still beats order alone but by +0.0028 [0.0011, 0.0048] (corrected Eq. 1) instead of P6's +0.0119. P6 stands as pre-registered; the write-up should say that part of its gain reflects SNR standing in for m.
  - **Patching analysis** (`scripts/analyze_patching.py`): see D-030 for the numbers.

## D-033 — Eq. 1 with unequal category sizes: corrected overlap terms (2026-12-02)
- Date: 2026-12-02 · Status: **code fixed; affected analyses rerun 2026-12-05 from clean commits (67dcfbb, d0106a0)** · Tickets: T-022, T-024, T-028
- Found by the 2026-12-02 code review and checked by derivation and Monte Carlo. `geometry/sorscher.py` followed the official code, which writes the signal-noise overlap of b and the subspace overlap with R**2 (P x covariance eigenvalues): csb = sum (u_b . dx0_hat)**2 R_b**2 / sum R_a**2 and ss = sum cos**2 R_a**2 R_b**2 / (sum R_a**2)**2. The quantities in the derivation are dx0_hat' C_b dx0_hat / tr(C_a) and tr(C_a C_b) / tr(C_a)**2, the same only when both manifolds have the same number of samples P, as every manifold in the official code does. Exp 1 categories have 10-38 items, so for most tasks both terms were off by P_b / P_a (up to 3.8). The `full` 1/m**2 term had the radius ratio unsquared (the variance of the squared prototype-noise norm gives its square); the official k-way code has equal radii. The bias term already used covariance traces.
- Checks: the corrected theory matches Monte Carlo prototype learning with P_a != P_b within 0.02 where the old form was 0.04-0.17 off (`tests/test_sorscher.py::test_theory_matches_monte_carlo_with_unequal_sample_counts`); with equal P the two forms agree (`test_matches_official_code`). On the real neutral representations the theory now tracks the repo's own Monte Carlo prototype learner better (within-m rho at state 9: 0.868 -> 0.897).
- **P1 (pre-registered):** the frozen result stands as reported: rho = 0.384 [0.221, 0.508], computed with the code frozen at the time; it was confirmed and stays confirmed. **Corrected (a deviation, reported alongside):** at the frozen state 9, rho = 0.419 (scratch recomputation; the val selection with the corrected theory would pick state 13, essentially tied with state 9 on val, 0.388 vs 0.387, giving test rho 0.398). The distance-only predictor is unaffected (0.477 at state 9) and still beats the full theory.
- **P6:** its SNR comes from P1's run, so the corrected gain is a rerun (the review's recomputation: 0.0129 [0.0093, 0.0163] against the reported 0.0119); it stays confirmed either way.
- **Exp 2 (P3/P4):** unaffected in practice. Every Exp 2 partition has equal class counts (all groups of both splits), so only the 1/m**2 term changes: on val, decision-window delta-SNR 0.033605 -> 0.033600 and query-window 0.000062 -> 0.000070; the frozen delta (0.25 x 0.0336) is unchanged to its fourth digit.
- Affected outputs to regenerate as corrected, labelled versions (no model needed, all local): the Exp 1 analysis (P1 run; test and val), the sequence theory (P6), the T-023 theory-vs-MC check, the order run's theory link, the logit model, human geometry, lens geometry, the gap split and the prompt-level predictor; and the figures that read them. The confirmatory family run stays as the record of the pre-registered tests.

- **Reruns (2026-12-05, clean commits; the confirmatory family run stays the record of the pre-registered tests):**
  - Exp 1 analysis, P1's procedure: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`. Val now selects state 13 (0.388 vs 0.387 at state 9); test rho = 0.398 [0.236, 0.522] there (m = 2: 0.320, m = 4: 0.476), and 0.419 at the frozen state 9 (reported: 0.384). The theory tracks the Monte Carlo prototype learner at 0.931 (was 0.868).
  - P6 at its frozen settings (state 9): `results/20261205-1647_exp1seqtheory_qwen3.5-2b-base_seqtheory-full-eq1fix`, gain 0.0129 [0.0093, 0.0163] (reported 0.0119).
  - Human geometry (val -> test, LLM state 15 from val): `results/20261205-1644/1645_exp1human_…-eq1fix`; test rho_human 0.239, rho_LLM 0.445, difference -0.206 (was 0.198, 0.412, -0.213).
  - Lens geometry (val -> test, with the D-034 random-atom control): `results/20261205-1645/1648_exp1lensgeom_…-eq1fix`; test J-space 0.248 vs full 0.398 (difference CI [-0.320, +0.018], now including 0), the same pursuit over random atoms 0.378, over logit-lens atoms 0.351, concepts 0.391.
  - Logit model: `results/20261205-1649_exp1logit_qwen3.5-2b-base_logit-eq1fix`. Order runs (test, val): `results/20261205-1647_exp1order_…-eq1fix`, `…1651_exp1order_…-order-val-eq1fix`. Gap split, prompt predictor and prior checks: see D-032, D-035, D-036. T-023 check: `results/20261205-1644_t023_…-eq1fix` (mean absolute error 0.032, unchanged; the check pairs categories of similar size).
  - Patching analysis regenerated from the clean commit (no Eq. 1 involved): `results/20261205-1644_patchinganalysis_qwen3.5-2b-base_patching-analysis` (Exp 2 CIs now over demo contexts, D-030).

## D-034 — Other findings of the 2026-12-02 code review
- Date: 2026-12-02 · Status: **code fixed where marked; the rest are limitations for the write-up** · Tickets: T-026, T-027, T-033, T-043, T-044, T-046, T-047
- Seven independent reviews of all analysis and run code (patching and D-030, steering D-031, the exploratory analyses, the Modal and 9B setup, the Exp 1 confirmatory pipeline, the Exp 2/3 pipeline, the secondary Exp 1 analyses). Every confirmatory number (P1-P6, delta) and every val number in D-030/D-032 was recomputed from the saved inputs and matched; the confirmatory runner run again on the real D-023 inputs with the new checks reports no problems. Besides D-033:
  - **Fixed in code:** D-030 and D-031 changes (see those entries); Modal: `modal deploy` refuses a dirty tree and records the deployed commit, `submit` refuses when local HEAD differs from it; `run_confirmatory.py` now also requires P6's val-fit theory run to be the P1 run, P2 and P6 to read P1's test behavior, P5 to read the H2 source run and to have no `--layer` override; run paths recorded inside Modal (`/repo/...`) resolve locally (`io.repo_path`).
  - **Label readout (T-046), fixed:** the "crossover" was the last layer with a positive mean margin, without uncertainty; the mean is a small leftover of label priors (about +/-1.8 logits) that cancel over counterbalanced labels. With category-bootstrap CIs, the last layer where the correct label reliably leads on breaks prompts is **lens layer 12** (+0.026 [0.012, 0.040]; both label sets agree), not 13. `run_exp1_label_readout.py --from-run` recomputes it without the model.
  - **Lens geometry (T-047), fixed:** the dimension-matched baselines for J-space were degenerate: the 25-atom codes jointly span the item space (rank = items - 1 = 724), so `pca_724` equalled `full`. Replaced by `jspace_random`, the same pursuit over random atoms (same k and dictionary size). The existing sparsity-matched control, `jspace_logit` (rho 0.336 vs J-space 0.193 vs full 0.384), already supports the conclusion. Limitation: the concept vocabulary is the lowest token ids passing the word filter, mostly code keywords and fragments ('return', 'int', 'class') plus the 47 category names.
  - **H3 circular reference (T-033), fixed:** the last-layer decision projection was fit on the cued-value axis across label maps and sets, where the label signal cancels, so it sat at chance by construction (test AUROC 0.505); it is now fit within each label mapping (the label axis; 0.674 in-sample on val in the review). P5 is unaffected.
  - **Figures, fixed:** `exp1_incontext` was empty (one fixed state drew one-point lines; now bars); `exp1_label_readout` had its legend on the wrong panel; `exp1_prompt_predictor` showed P6's model against the wrong baseline (dropped from the bars) and mismatched colours; `exp1_gap` now names each learner's state; the prompt-level within-m null is labelled as too narrow (prompts share categories; the category-bootstrap CIs are the inference).
  - **Context geometry, fixed (no outputs yet):** CIs resample clusters of contexts sharing query items, not contexts.
  - **Limitations for the write-up:** (1) H3's layer was selected on in-sample shift features while the models use cross-fitted ones; with cross-fitted features val would pick state 24 (0.550), and state 7 is 0.530 there; P5 followed the frozen procedure. (2) The neutral rep for shift scores averages carriers whose query token follows a space, while prompts put it after a newline (different last subtoken for 41% of items); with carrier 3 alone H3's AUROC is 0.540 vs 0.551. (3) H5: the J-space representation has no sparsity-matched baseline (the r = 40 baselines match the attribute span), its shift features are not cross-fitted, and its test delta-SNR averages 24 groups vs P3/P4's 22. (4) The in-context comparison in `run_exp1_incontext.py` fits all in-context margins against all neutral ones, not D-023's "best in-context learner (selected on val) against the neutral prototype"; the latter is the prompt-predictor comparison (D-032). (5) With P around 10 items, the estimated centroid distance is inflated by tr(C_a)/(P_a - 1) + tr(C_b)/(P_b - 1), 5-28% of tr(C_a) at state 9; the equal-P sensitivity check covers this only in part. (6) P4's 90% interval lies inside +/- delta but excludes 0 (slightly negative). (7) P5's test set includes the countries x m = 8 groups that val lacks.

## D-035 — Answering the midterm feedback: the model's prior, the readout bottleneck, scale and Kirsanov held out (2026-12-02)
- Date: 2026-12-02 · Status: **accepted (student, 2026-12-02: "let's work on the implementation for that stuff"); code ready, runs pending** · Tickets: T-026, T-027, T-028, T-051, T-060
- Context: the midterm feedback asked us to explain the gap between predicted and actual performance, ideally with a better predictor of behavior (e.g. another learning rule), to check easy contrasts and a larger model, and to read Kirsanov et al. 2025 (does in-context information reshape representations or readouts?). All of the below is exploratory: designed after the test results were seen, with every choice made on val.
- **1. The model's query-blind prior (the better predictor).** Every behavior run also scored each prompt with its query replaced by "N/A" (content-free calibration): `cf_margin`, the model's answer from the demos alone. As a per-prompt measurement of its sequence prior it predicts the model's answers far better than the three pattern categories. On val, out of fold over category pairs (log-likelihood per prompt over order alone): prior +0.034, prior + order +0.059, prototype + prior + order +0.070, against prototype + order +0.009 and theory + order +0.003; AUROC 0.84 -> 0.90, and on m = 2 prompts with no simple pattern 0.70 -> 0.79, where the pattern categories say nothing. On test (`results/20261205-1652_exp1promptpred_qwen3.5-2b-base_prompt-predictor`, clean commit, corrected Eq. 1): prior + order +0.059 [0.053, 0.066] over order; the prototype adds +0.010 [0.007, 0.014] beyond the prior, the theory +0.004 [0.002, 0.006]; prior removal with w = 0.6 from val takes test m = 2 accuracy from 0.608 to 0.640. D-036 then found "N/A" to be a rough estimate of the prior (below). Reading: the model's answer is mostly its prior from the demos plus a modest category-evidence term, as in a Bayesian observer with choice-history bias (Yu & Cohen 2008; Urai et al. 2019). Caveat for the write-up: the prior is measured on the model itself (the same prompt without its query), so it is a decomposition of the model's behavior, not an external theory; the geometric terms are the external part, and they still add beyond it. `run_exp1_prompt_predictor.py` now fits prior, prior + order, learner + prior + order and theory + prior + order, and the in-context inputs are optional (9B has no demo states on test).
- **Prior removal:** subtracting w x the prior from the margin, w chosen on val (0.6 for 2B): test m = 2 accuracy 0.608 -> 0.640 in the scratch run. On 9B val the same move takes m = 2 from 0.696 to 0.80 (w = 1): the bigger model's evidence is there and the prior masks it; 2B's output carries little evidence (point 2).
- **2. The readout bottleneck.** On m = 2 prompts with no simple pattern, the prototype learner on the prompt's own demos is right on 96%, the theory 92%, a linear decoder of the model's own states 87% (query item, state 16) and 88% (answer position, state 20), and the model's answers 62%; on 31% of them the decoder is right and the model wrong. The information reaches the model's states but not its output. Calibration does not explain it (calibrated accuracy 0.60). Figure `readout_bottleneck` (2B now, `readout_bottleneck_2b`).
- **3. Scale (the larger model).** On val, 9B is right on 70% of m = 2 prompts (2B 61%), 53% where the answer breaks the pattern (34%), 96% at m = 4 (88%); the instruction-tuned 2B is similar to 9B. To ask whether scale improves the readout or the representation, the 9B test run (`configs/runs/exp1_main_test_9b-base.yaml`) now caches query-item and decision states (~48 GB), and `run_readout_alignment.py` runs on 9B val (states) and test (`--state-from`); then the 9B order, gap and prompt-predictor analyses (no model) and P1/P2 as planned.
- **4. Kirsanov held out.** The val context-geometry runs (`results/20261130-0422/0423_ctxgeom…`) show the demos raising the query items' category separability in the middle layers in Exp 1 (leave-one-out accuracy 0.99 vs 0.94-0.96 with no demos), and in Exp 2 the same rise for the cued and uncued attributes and for main, random-label and swapped-cue demos: the demo items reshape representations generically, and what is specific to the demonstrated grouping happens at the readout (P3/P4). Test versions: `exp1_fixedctx_test` (10,836 prompts, d55533f1eece), `exp2_fixedctx_test` (the D-030 set, 63235b590218; its behavior run comes after D-030's freeze) and `nodemo_test` (601 prompts, 7f4f3e90ab38), all test items only (checked: no overlap with any val set); behavior runs with query-item states, then `run_context_geometry.py` (with the clustered CIs of D-034) on val again and on test.
- Workspace: `yravipati` (its December credit has reset). It holds the 2B, 2B-instruct and 9B weights, the lens, the 9B val cache and the 2B val caches (fixed-context, no-demo), so the whole next batch runs there. Commands: docs/RUNLOG.md.
- Not done, on purpose: more J-lens work and a P5 re-analysis (honest nulls; the readout account explains them), more learning rules (nearest-neighbour, exemplar, similarity-weighted and recency are done), m = 8 (too few test items per category).
- **Kirsanov held out on test: result (2026-12-07; exploratory).**
  - **Runs:** job 11 `results/20261207-0759_ctxgeom_qwen3.5-2b-base_context-geometry-c67b81` (Exp 1, 420 contexts) and job 12 `results/20261207-0604_ctxgeom_qwen3.5-2b-base_context-geometry-874c14` (Exp 2, 192 contexts). The no-demo baseline is job 8. Val reruns with clustered CIs: jobs 9 `…0548_ctxgeom_…-6d2921` and 10 `…0658_ctxgeom_…-4a04db`.
  - **Exp 1:** one demo context increases the query items' normalized category-centroid distance in the middle states: +0.21 to +0.39 at states 4-14 (state 10: +0.39 [0.36, 0.42]). It falls back to about 0 or slightly below at 18-22. Nearest-centroid accuracy is 0.98-0.995 in context vs 0.95-0.97 without demos.
  - **Exp 2:** the same mid-state increase, but small (+0.03 to +0.06 at states 6-14) and the same for the cued and the uncued attribute. It is also the same under random-label and swapped-cue demos. Late states (18-22) show a decrease for both.
  - **Reading:** in-context geometry changes are not specific to the demonstrated grouping. This agrees with D-030 C3/C4 (the cue acts at the answer position, not on the query word), i.e. selection in the readout (Mante 2013) rather than compression of the irrelevant dimension (Flesch 2022).
  - **Figures:** `context_geometry_exp1`, `context_geometry_exp2`.

## D-036 — Checks of the content-free prior (2026-12-05)
- Date: 2026-12-05 · Status: **accepted (student, 2026-12-05); design fixed before the runs; run 2026-12-05 (`results/20261205-1657_exp1priorchecks_qwen3.5-2b-base_prior-checks`, clean commit b6815e0)** · Tickets: T-026, T-028
- Context: the D-035 "prior" is the content-free estimate of contextual calibration (Zhao et al. 2021), the weakest of about a dozen bias estimators ("N/A" is not neutral), and a measurement on the model itself, so it must not be presented as a rival theory. Five checks follow, all from existing data (`scripts/run_exp1_prior_checks.py`, exploratory, choices on val):
  1. "N/A" vs a batch estimate of each context's bias (the label-stratified, leave-one-out mean over the other queries under the same demos; Zhou et al. 2024; Reif & Schwartz 2024) in the val fixed-context run; per-context AUROC and accuracy raw, after each calibration and at the best threshold (offset errors vs discrimination errors, Jiang et al. 2023); the accuracy-optimal weight on each estimate.
  2. What generates the prior: the prior per m = 2 label order, split into the part that flips with the labels (the order effect) and a standing lean toward one label word, against candidate rules (recency, anti-recency, bigram successor, alternation, period-4 cycle); a linear model of the prior from the label sequence alone (val -> test, shuffled-sequence null); the correctness model with the sequence-predicted prior in place of the measured one.
  3. The theory against the LLM's soft error with the prior removed (P1's statistic; w = 1 and w from val).
  4. Additivity: margin = item term + sign x context bias in the fixed-context run (items crossed with contexts); the evidence slope against the bias (drift-like); a prior x prototype interaction in the correctness model.
  5. The fair comparator: an m-shot prototype on the model's own in-context states (the prompt's own demos) next to the decoder trained across prompts, by stratum.
- Wording for the write-up (from the review): the measure is the "content-free prior" or "contextual label bias", a query-independent offset measured on a zero-evidence (zero-contrast) input; the claims are what generates it and whether geometry predicts what is left.

- **Results (val choices; test where stated):**
  1. **"N/A" is a rough, biased estimate of the context's bias.** In the val fixed-context run (452 contexts, 6,030 prompts) the batch estimate on "N/A" has slope 1.10 and R^2 0.64, and "N/A" leans 0.58 log-odds toward the first label word relative to it. Accuracy: raw 0.716, after "N/A" calibration 0.715, after batch calibration 0.812 (plain mean, as published) or 0.835 (label-stratified; uses the categories of the other queries, never the scored one's), at the best threshold per context 0.911; within-context AUROC 0.886. At m = 2: raw 0.599, batch 0.754, best threshold 0.860. The accuracy-optimal weight is 1.05 on the batch estimate but 0.55 on "N/A": the bias is additive and "N/A" is noisy. So the offset is larger than D-035's "N/A" numbers showed, and most of the 2B's error in a context is offset, not failed discrimination.
  2. **What generates the prior (test).** The label sequence alone explains 68% of the "N/A" prior on test (shuffled sequences: 0.7%). Split into the part that flips with the labels and a standing lean (-0.39 log-odds, toward the second label word), the order part continues an alternation (FSFS -> F, SFSF -> S) and otherwise follows the last label (FFSS -> S, FSSF -> F): alternation matches 2 of 2 orders where it applies, recency 4 of 6. But the sequence-predicted prior keeps only 3% of the measured prior's gain over the order terms, which already code the sequence: what the prior adds beyond order comes from the specific demos (items), as Jang et al. 2024 report for demonstration-specific priors.
  3. **The theory predicts the evidence better once the prior is removed (test, state 13).** Theory error vs the LLM's soft error, Spearman within m: raw 0.398 [0.236, 0.522], prior removed 0.447 [0.292, 0.569] (w = 0.6 from val) or 0.449 [0.297, 0.576] (w = 1); at m = 2, 0.320 -> 0.410.
  4. **Additivity (val fixed context).** margin = item term + sign x context bias explains 70% of the variance (items alone 7%, context bias alone 41%); the fitted context bias correlates 0.94 with the batch estimate and 0.76 with "N/A". The evidence slope varies across contexts and weakly decreases with the size of the bias (r = -0.21), a small drift-like effect; a prior x prototype term adds +0.001 nats/prompt on test.
  5. **Fair comparator (test).** An m-shot prototype on the model's own in-context states, from the prompt's own demos, is right on 87% of m = 2 no-pattern prompts (decoder across prompts 87-88%, model 62%), 79% where the answer breaks the pattern (model 33%) and 90% at m = 4 (model 88%). The readout bottleneck does not come from the decoder learning the task.
- Reading: the 2B's errors are mostly a context-dependent offset (removable with a good estimate: about +10 points) plus a smaller loss of evidence at the readout; the offset follows the label sequence plus the specific demos; and the geometry theory predicts the model better once the offset is removed.

## D-037 — An observer model of the Exp 1 behavior: sensitivity, bias and a sequence prior (2026-12-05)
- Date: 2026-12-05 · Status: **proposed and added to the plan (student, 2026-12-05); nothing built yet; every observer's exact specification will be frozen here before it touches test or new data** · Ticket: T-102
- Why: the midterm feedback asked for "an alternative better way to predict model behavior", and the student wants it to be their own method. D-036 showed the 2B's errors are mostly a context-dependent bias plus a smaller readout loss, and that the theory tracks the model better once the bias is removed. Signal detection theory separates sensitivity (how well the categories are told apart) from criterion (which way the subject leans with no evidence).
- The main model is a **Bayesian observer** in the style of ideal observer analysis (Geisler 2003):
  - **evidence:** the log-likelihood ratio from the demos' representations under the assumptions of Sorscher's theory (Gaussian categories, uncertainty about each mean from m demos, a within-category covariance borrowed from all items);
  - **prior:** the log prior odds of Yu & Cohen's (2008) Dynamic Belief Model over the demo labels;
  - **combination:** Bayes' rule with a weight on each. Weights of 1 and 1 are Bayes-optimal; the fitted weights measure **prior over-weighting** and **evidence efficiency**. Weights of 1 and 1 with a flat prior give the ideal observer.
- The baseline is the simpler biased prototype observer (prototype margin + prior, free gains). The rival is a **strategy-switching** observer: on each prompt it follows the sequence or the category, instead of adding them. Everything is external to the model, unlike the content-free prior of D-035/D-036.
- Plan (T-102):
  1. **Sensitivity and criterion per (pair, m).** Does Eq. 1 predict sensitivity better than raw error?
  2. **The sequence prior,** with 1-2 parameters fitted on val, against the flexible sequence model (R^2 0.68) and the pattern categories, at m = 2 and m = 4.
  3. **Headline: calibration with no extra model runs.** Correct the fixed-context margins with the predicted sequence prior. Compare with content-free calibration (0.716 -> 0.715), batch calibration (-> 0.812 label-free / 0.835 by label) and the best threshold (0.911): how much of batch calibration's gain does the label sequence alone recover?
  4. **Freeze** every observer's specification here, committed before any test evaluation.
  5. **Evaluate once on test:** gains with CIs per m; adding vs switching; the two fitted weights; efficiency against the ideal observer.
  6. **Falsifiable predictions:**
     - (a) the bias the frozen model predicts for each m = 4 label order (existing test prompts);
     - (b) a new prompt set, built after the freeze, spanning the predicted prior (e.g. all 70 orders of 4 + 4 labels at m = 4, plus the strongest and weakest predicted m = 2 orders, on test items). Predictions are written down before one short 2B behavior run, which needs the student's go.
  7. **2B vs 9B:** the two fitted weights and readout efficiency (the model's sensitivity over its own decoder's).
- **Novelty,** per targeted literature searches: the tools are established. New are:
  - explaining an LLM's label-order bias with a model of sequential expectations;
  - predicting the bias rather than measuring it;
  - splitting the theory-behavior gap into prior over-weighting and evidence efficiency across scale;
  - testing additive integration against strategy switching;
  - correcting the bias from the label sequence alone.

  Closest precedents: Bigelow et al. 2025 (additive prior + evidence fitted to an LLM's ICL from its own behavior) and Xiong et al. 2026 (Sorscher geometry and ICL accuracy).
- Status of the claims: exploratory (designed after the test results were seen); steps 5-6 are pre-specified on val and evaluated once, and 6b tests predictions on stimuli made after the freeze.
- **Frozen specification (2026-12-05, written before any test evaluation).** Code: `src/icl_geometry/analysis/observer.py`, `scripts/run_exp1_observer.py` (commit 456f6aa and later). The fitted numbers are in `configs/observer_frozen.yaml`, written by `--mode freeze` from the val fit runs and committed before `--mode test`. `--mode test` and `--mode test-new` refuse to run unless that file is committed unchanged and the tree is clean.
  - **Data.**
    - Fit on val only. 2B: main val behavior `20261130-0339…main-val`, theory from the corrected Exp 1 analysis (`20261205-1644…analysis-eq1fix`, at its selected state), fixed-context val `20261130-0339…fixedctx-val`, readout alignment val `…e730d8`.
    - 9B: main val behavior `…9a8c8c`, theory from a corrected (D-033) 9B val analysis.
    - Neutral representations: each model's own neutral cache. The items' knowledge filter is qwen3.5-2b-base.
  - **Sequence prior (DBM).** Two Yu & Cohen (2008) Dynamic Belief Models over the demo labels: one on transitions (repeat/alternate), one on label identity. A uniform prior on the rate is redrawn with probability 1 − α. Each gives log-odds that the next label is the label set's first word. α_trans and α_label are chosen on a 0.05-1.00 grid, with OLS weights and label-set intercepts, to fit the content-free first-label margin of the val main run.
  - **Evidence.**
    - The Bayesian log-likelihood ratio of the prompt's own demos is LLR = (x̄_a − x̄_b)ᵀ[Σ(1 + 1/m)]⁻¹(x − mid). Σ is the pooled within-category covariance of the **other** categories' items (the prompt's two categories left out), shrunk toward its mean variance by λ (λ = 1 is Sorscher's Euclidean prototype learner).
    - Why "left out": the first fit pooled Σ over all items, the prompt's own items included. With ~1,000 items in 2048 dimensions, such a Σ has directions in which every item sits exactly on its category mean, and the whitened observer scored 100% on val at every λ < 1. That fit was stopped and not used, and the leave-pair-out estimator replaced it (tests: `test_covariance_with_the_prompt_items_leaks_and_pair_out_does_not`, `test_pair_out_llr_matches_a_direct_computation`).
    - The LLR is calibrated by one factor k, which maximizes the ideal observer's log-likelihood of the true category on val.
    - The state ℓ and λ are chosen over ℓ ∈ {5, 7, 9, 11, 13} × λ ∈ {0.25, 0.5, 0.75, 1}, by the Bayesian observer's out-of-fold log-likelihood (5 folds over category pairs) on val.
  - **Observers.** All are logistic models of P(correct) per prompt, with features signed toward the correct label.
    - (a) **Bayesian:** Σ_m [w_t,m T + w_l,m L + w_e,m E] 1{m} + b s + b_z s 1{zip_zap} + a_m.
    - (b) **Simple:** the same with the prototype margin in place of E.
    - (c) **Switching:** with probability σ(c0 + c1|P|), follow the combined DBM prior P (σ(κP)); otherwise use the evidence branch (per-m E, label and baseline terms).
    - (d) **Ideal:** σ(E).
    - **References** (probit, order categories with m and label intercepts): order; theory + order; prototype + order; the model's own measured content-free prior + order (model-measured, so a ceiling-style reference, not a competitor).
    - **Derived quantities per m:**
      - prior over-weighting = SD(prior part of the logit) / SD(evidence part); the ideal observer's is 0;
      - evidence efficiency = w_e,m (1 = the calibrated ideal);
      - category-bootstrap 95% CIs (200 resamples).
  - **Scores on test.** Mean log-likelihood per prompt and AUROC per model, overall and per m. Gains in log-likelihood with category-bootstrap 95% CIs (200 resamples) for:
    - each model over order;
    - Bayesian over switching, over prototype + order, and over simple;
    - measured prior + order over Bayesian.
  - **Pre-specified criteria** (each decided once, on test):
    1. The Bayesian observer predicts the model better than the order baseline: gain CI above 0.
    2. **Adding vs switching:** Bayesian − switching gain with CI above 0 means additive integration; CI below 0 means switching; otherwise undecided.
    3. Better than the best external reference (prototype + order): only if the gain CI is above 0. Otherwise report "no better" or "worse" as it falls.
    4. **Weights** (val fits, CIs):
       - prior over-weighting above 1 means the prior outweighs the evidence;
       - evidence weight below 1 (CI below 1) means inefficient use of the evidence;
       - 2B vs 9B by non-overlapping CIs; overlap = no difference shown.
    5. **Calibration from the label sequence alone.** The frozen DBM is fitted to the batch bias of the val fixed-context run. Removing its predicted bias must raise accuracy over raw:
       - in the main test run (prompts of label sets it knows);
       - in the test fixed-context run once job 6 exists, where the share of batch calibration's gain (by label) it recovers is reported.
    6. **Label orders.**
       - Existing test prompts: Spearman between the frozen DBM prior and the measured content-free prior per order, per m. With 6 orders per m this is reported descriptively.
       - **The 70-order set (6b, primary falsification test):** Spearman over the 70 m = 4 orders between the frozen predicted prior and (i) the measured content-free prior and (ii) the model's mean first-label log-odds. Each must be above 0 at p < 0.05 for the prediction to count as confirmed. Also reported: the frozen Bayesian observer's predicted accuracy per order vs observed (Spearman).
  - The 70-order prompt set (`configs/prompts/exp1_orders70_test.yaml`, 16,800 test prompts, hash f2d46ca24ffc) was built after this specification was written. Its per-order predictions are written to `docs/predictions/observer_exp1_orders70_test.csv` by `--mode freeze` and committed before its behavior run (which needs the student's go).
- **Results (2026-12-06; exploratory, frozen spec evaluated once on test).**
  - **Runs:**
    - fits `results/20261205-1801_exp1observer_qwen3.5-2b-base_observer-fit-2b` and `results/20261207-0036_exp1observer_qwen3.5-9b-base_observer-fit-9b`;
    - frozen spec commit 8e30863;
    - 2B test `results/20261207-0037_exp1observer_qwen3.5-2b-base_observer-test-2b`;
    - figures `observer_summary`, `observer_orders`.
  - **Selection (val).**
    - 2B: state 7, lam = 1, the Euclidean prototype. Whitening (lam = 0.75) gives a more accurate ideal observer (0.98 vs 0.967) but predicts the model less well.
    - 9B: state 17, lam = 0.75, tied with state 7, lam = 1 (0.00005 nats/prompt).
    - The model's evidence looks like Sorscher's Euclidean learner, not the Bayes-optimal whitened one.
  - **Criteria on test (2B):**
    1. **Bayesian over order: met.** +0.0110 [0.0063, 0.0151] nats/prompt (m = 2 +0.0027, m = 4 +0.0192).
    2. **Additive integration: met.** Bayesian − switching +0.0519 [0.0446, 0.0575]. Switching is worse than order (−0.041).
    3. **Better than prototype + order: not met.** +0.0020 [−0.0008, 0.0041]. Bayesian vs simple: +0.0002 [−0.0019, 0.0020] (lam = 1, so their evidence terms nearly coincide). The model's own measured prior + order still beats the Bayesian observer by +0.048 [0.039, 0.056], almost all of it at m = 2 (+0.095; m = 4 +0.001).
    4. **Weights (val):**
       - **Prior over-weighting:** 2B m = 2 5.06 [3.91, 7.22], m = 4 0.81 [0.63, 1.07]; 9B 3.53 [2.67, 5.12], 0.81 [0.57, 1.28].
       - **Evidence weight:** 2B 0.071 [0.052, 0.087], 0.200 [0.165, 0.234]; 9B 0.067 [0.044, 0.088], 0.287 [0.209, 0.380].
       - So: the prior outweighs the evidence at m = 2, not at m = 4, and the evidence is used at 7-29% of the calibrated ideal's strength. The 9B leans toward less over-weighting and more evidence, but the CIs overlap, so no 2B/9B difference is shown.
    5. **Calibration from the label sequence: met on main test.** Prompts of the label set the batch model knows: 0.761 -> 0.783. Content-free calibration on all main test: 0.745 -> 0.743. Val fixed context (out of fold): 0.716 -> 0.752, 30% of batch-by-label calibration's gain (0.835) and 38% of plain batch (0.812), with no extra forward pass. The test fixed-context number waits for job 6.
    6. **Label orders, existing test prompts (descriptive, 6 per m).**
       - m = 2: Spearman 0.83 (p 0.04) with the "N/A" prior, 1.00 with the model's log-odds.
       - m = 4: 0.31 (p 0.54) and −0.03 (p 0.96). The frozen DBM does not rank the m = 4 orders, a warning for 6b.
  - **Other results:**
    - **Sequence prior (test R^2 of the content-free margin):** DBM 0.565 (m = 2 0.607, m = 4 0.503) vs flexible linear 0.684 and pattern categories 0.694. Its alphas sit at the grid edges (alpha_trans 1.0, alpha_label 0.05).
    - **9B sequence prior:** the DBM explains only 0.23 of the 9B's prior on val (pattern categories 0.64), so the DBM is not a good account of the 9B's bias.
    - **Signal detection (negative):** theory vs pair sensitivity d' 0.560 vs soft error 0.566; criterion −0.07; task level with the predicted prior removed 0.398, the same as raw. Separating sensitivity, or removing the predicted prior, does not make the theory fit better.
    - **Readout efficiency (test):** m = 2 0.25-0.27 (all), 0.31 (no simple pattern); m = 4 0.71 (decision), 0.86 (query item).
    - **Ideal observer accuracy:** 0.968 on test; the model 0.745.
  - **6b, the 70-order set: CONFIRMED** (2026-12-07; 2B run `results/20261207-0548_exp1_qwen3.5-2b-base_orders70-test-e54426` on Modal from 978dfa2; scored by `results/20261207-0104_exp1observer_qwen3.5-2b-base_observer-new-orders` against the predictions committed in 8e30863).
    - Over the 70 m = 4 orders, the frozen DBM prior predicts:
      - the measured content-free prior: Spearman 0.393 (p = 0.001), Pearson 0.54;
      - the model's mean first-label log-odds: 0.703 (p < 0.001), Pearson 0.86.

      Both pre-specified criteria are met.
    - The frozen Bayesian observer's predicted accuracy per order vs observed: Spearman 0.386 (p = 0.001), but Pearson 0.16. It ranks the orders but compresses their range badly (predicted 0.85-0.91, observed 0.54-0.97; e.g. FFFFSSSS predicted 0.91, observed 0.54).
    - The six m = 4 orders in the main test set (rho ≈ 0) were too few to show this.
  - **Calibration on the test fixed-context run: met** (job 6 `results/20261207-0547_exp1_qwen3.5-2b-base_fixedctx-test-e5e99c`; frozen batch-fitted DBM; `results/20261207-0105_exp1observer_qwen3.5-2b-base_observer-test-fixedctx`, a separate frozen test-mode evaluation run only for this row).
    - Accuracy: raw 0.735; "N/A" 0.731; label sequence alone 0.779; batch plain 0.837; batch by label 0.861; best threshold 0.917.
    - With no extra forward pass, the label sequence recovers 35% of batch-by-label calibration's gain and 43% of plain batch's (val: 30% / 38%).
  - **9B test, evaluated once from the frozen spec** (2026-12-07; `results/20261207-0931_exp1observer_qwen3.5-9b-base_observer-test-9b`; behavior job 3, theory `results/20261207-0229_exp1_qwen3.5-9b-base_analysis-9b`, decoder job 14).
    - **Criteria:**
      - Bayesian over order +0.0059 [0.0029, 0.0091] (met; m = 2 −0.003, m = 4 +0.015);
      - additive over switching +0.036 [0.031, 0.042] (met);
      - vs prototype + order −0.0001 [−0.0020, 0.0015] (tie, not better).
    - **Measured prior:** the model's own measured prior + order beats the Bayesian observer by +0.047 (m = 2 +0.115).
    - **Calibration:** "N/A" calibration helps the 9B (0.825 -> 0.888), unlike the 2B (0.745 -> 0.743). No batch-fitted sequence model exists for the 9B (no 9B fixed-context run).
    - **Sequence prior:** DBM R^2 0.246 on test (pattern categories 0.629). The frozen 9B prior ranks the m = 2 orders' log-odds (Spearman 0.94, p = 0.005), not the m = 4 ones (6 orders).
    - **Signal detection:** theory vs pair d' 0.49 [0.36, 0.63] vs soft error 0.47; with the predicted prior removed 0.413 vs raw 0.405 (no meaningful gain).
    - **Readout efficiency** (model d' / own-decoder d'): m = 2 0.36-0.48, m = 4 0.83-0.98, all above the 2B's (0.25-0.31, 0.71-0.86). The 9B reads out more of what its states hold, but at m = 2 still less than half.
    - **Ideal observer accuracy:** 0.959; the model 0.825.
  - **Compute:** all done; the Modal app was stopped after the last pull (2026-12-07).

## D-038 — Where the order prior and the category evidence enter the lens readout; the size of each order's bias (2026-12-08)
- Date: 2026-12-08 · Status: **accepted** (student, 2026-12-08: "use Anthropic's Jacobian lens to track both signals across layers and test where label order begins to outweigh category evidence", "refining its predictions of how large that bias will be") · Ticket: T-048 · **Exploratory.**
- **Why:** the observer of D-037 describes the behavior with two external signals. The label readout (T-046) and patching (D-030) place the order effect at the answer position, in late layers. This entry asks two things:
  - where each of the observer's two signals becomes readable in what the model is poised to say;
  - how to fix the observer's compressed size prediction for new orders (6b).
- **Method check (2026-12-08; official `jlens` code at commit 581d398, Gurnee et al. 2026, Halawi et al. 2024, Belrose et al. 2023):**
  - **Our readout is the official one:** lm_head(final_norm(J_l h)) on block outputs, with no bias or centering term (`jlens` `transport` / `unembed`). The logit lens is J = I.
  - **J itself:** it sums the effects on present and future positions and averages over source positions from token 16 on. Every decision position in our prompts is at token 17 or later (the shortest m = 2 prompt), so all are inside the fitting range.
  - **Limitations:**
    - the Qwen3.5-2B-Base lens was fitted on 335 prompts;
    - J includes future positions, so the readout is not the next-token prediction;
    - the paper finds the J-lens matches the next-token output worse than the logit lens. That is why fidelity to the output is reported per layer.
  - **Halawi et al.:** they decode label tokens layer by layer with the logit lens and centre per layer and label ("calibrated accuracy"). Here the same role is played by label-word intercepts per layer and m.
  - **Late layers:** they are close to the output (circularity). The model's output is the end point, and the claims rest on the middle layers.
  - **The lens is observational.** The causal counterpart is D-030's patching.
- **Part A design** (`scripts/run_exp1_lens_observer.py`, `analysis/lens_profile.py`):
  - **Data:** the T-046 readout margins (lens logit of the correct label minus the incorrect one, at the decision position, lens layers 0-22, J-lens and logit lens).
  - **Predictors (frozen D-037 2B spec, nothing refitted):**
    - Q = the DBM sequence part of the frozen sequence prior (the transition and label-identity log-odds weighted as in the content-free fit, without its label-set intercepts);
    - E = the frozen calibrated evidence k·LLR.
    - Both are signed toward the correct label; corr(Q, E) = 0.002 / −0.003 at m = 2 / 4 (val).
  - **Model:** per m and column, y = c_label + β_Q Q + β_E E + noise, with one intercept per label word. The columns are every lens layer of both lenses plus the model's output log-odds.
  - **Reported:**
    - standardised effects e = β · SD(signal~) / SD(y~), with ~ = deviation from the label word's mean;
    - D = e_Q − e_E (> 0: the order outweighs the evidence);
    - r²;
    - fidelity = corr(y~, output~).
  - **Uncertainty:** 1,000-draw category bootstrap, exactly the project's (task (a, b) weighted count(a)·count(b)), computed from per-task Gram matrices. The lenses and the output share the draws, so lens differences are paired.
  - **Summaries:**
    - onsets, in two forms:
      - first: the first layer whose interval is above 0, which can be an early blip that later vanishes;
      - sustained: the first layer from which the interval stays above 0;
    - crossover, in two forms:
      - interval-based (claim A4): the first layer from which D's interval stays above 0 through layer 22;
      - point: the same with D's estimate, plus its per-draw distribution;
    - half-rise layer: where an effect first reaches half its output value, Halawi's "critical layer".
  - **Caveats from the code review (2026-12-09):**
    - **Q is the content-free fit's DBM combination.** At m = 4, the frozen Bayesian observer's own sequence weights point the other way: its label weight is −15.3 against +4.87, fitted in-sample on val's six m = 4 orders. The 70-order test supports the content-free direction (6b, part B). So every m = 4 statement here is about this Q.
    - **Order sampling:** at m = 2 the six orders are all the arrangements of FFSS. At m = 4 they are 6 of 70, and the category bootstrap holds them fixed, so the m = 4 e_Q intervals leave out order-sampling variance.
- **Val design run:** `results/20261209-0026_exp1lensobserver_qwen3.5-2b-base_lens-observer-val` (with `--window 11,12`; the code was not yet committed, and the run is repeated from the commit).
  - **J-lens, m = 2:**
    - The evidence is readable from lens layer 11: e_E 0.032 [0.015, 0.047]. The prior is readable from layer 12.
    - The evidence is ahead at layer 11: D −0.026 [−0.048, −0.003].
    - The prior stays ahead from layer 14 on the interval-based crossover: D 0.058 [0.034, 0.082]. On the point estimate it is ahead from layer 13 (D 0.019 [−0.010, 0.046]); the per-draw median is 13 [12, 14].
    - Both effects jump at layer 15 (state 16; the half-rise layer of both). That is where patching restores half of the order gap (D-030).
    - Output: e_Q 0.595 vs e_E 0.116.
  - **Logit lens, m = 2:** the evidence is not reliably readable before layer 15. In the window it is 0.010 [−0.004, 0.024].
  - **m = 4:** the evidence is readable from layer 11. The prior never outweighs it (output e_Q −0.037, e_E 0.295).
  - **Fidelity in the middle layers:** the J-lens is above the logit lens (m = 2, layers 11-13: 0.10-0.15 vs 0.04-0.12).
- **Frozen test claims** (fixed on val before any test computation; WINDOW = lens layers (11, 12) in the script):
  - **The window rule:** from the J-lens evidence onset at m = 2 to the last layer where the evidence's point estimate exceeds the prior's.
  - **Evaluation:** once on test, from a clean commit, J-lens at m = 2 unless stated:
    - **A1:** the window mean of e_E > 0 (interval above 0). Val: 0.032 [0.017, 0.047].
    - **A2:** the window mean of D < 0 (interval below 0; the evidence leads the order). Val: −0.018 [−0.040, 0.004]. This was not met on val, so it is a weak prediction.
    - **A3:** J-lens minus logit lens, window mean of e_E > 0 (interval above 0). Val: +0.022 [0.008, 0.038].
    - **A4:** the crossover lies in lens layers 13-15. Val: 14.
  - Intervals are pointwise, with no multiplicity correction.
  - **Caveat:** the test split's T-046 readout by pattern category (continues/breaks/none) was seen before this design. The regression on Q and E was not computed on test.
- **Part B design** (`scripts/run_exp1_order_size.py`; post hoc, since the 70-order data were seen in 6b):
  - **Rule:** each of the 70 m = 4 orders is predicted only from fits on the other 69 (leave one order out).
  - **Bias in the model's units:** per order, the model's mean log-odds toward the first label word, from a linear map of:
    - the frozen DBM prior;
    - or, as a reference, the measured "N/A" prior, which needs extra model runs.
  - **Accuracy:**
    - **frozen:** no refit;
    - **frozen + level:** one intercept;
    - **prior weight** (primary, fixed in code before the first run): the frozen evidence and label-word terms as an offset, plus a refitted weight on Q and an intercept;
    - **all m = 4 weights.**
  - **Metrics:**
    - per order: Pearson, Spearman, calibration slope (1 = right size), MAE, R², with 95% intervals from resampling orders;
    - per prompt: out-of-fold log-likelihood gain over the frozen observer, with a category bootstrap.
  - **Reading the per-order metrics:** an intercept refitted without the held-out order moves against that order's own accuracy (code review: in a simulation with no true change, Spearman fell from 0.40 to 0.30). Every refitted model's per-order metrics are therefore conservative, and `frozen + level` changes only through this effect. The prompt-level gain is the fair comparison between models.
- **Results (2026-12-09; freeze commit b3ee339, all runs from that clean tree):**
  - **Val design, rerun from the commit:** `results/20261209-0040_exp1lensobserver_qwen3.5-2b-base_lens-observer-val`. Identical to the numbers above.
  - **Part A on test, evaluated once:** `results/20261209-0040_exp1lensobserver_qwen3.5-2b-base_lens-observer-test` (frozen: true). Figure `lens_observer`.
    - **A1 met:** the window mean e_E is 0.022 [0.009, 0.037]. The category evidence is readable in the J-lens at lens layers 11-12 (0.025 at 11, 0.020 at 12).
    - **A2 not met:** the window mean D is +0.001 [−0.024, 0.025]. On test the prior is as strong as the evidence there (e_Q 0.023 [0.008, 0.038]), so "the evidence leads the order" is not supported.
    - **A3 not met at m = 2:** J − logit e_E is +0.012 [−0.005, 0.029]. It holds at m = 4 (+0.019 [0.004, 0.035]; secondary), and the logit lens reads no evidence before layer 15 at either m.
    - **A4 met:** the crossover is at lens layer 13 (D 0.052 [0.027, 0.077]). The point crossover is 12, and the per-draw median 12 [4, 13].
  - **Shape on test, J-lens, m = 2:**
    - the evidence is readable at 11-12, fades at 13-14 (0.009, interval includes 0), and returns at 15;
    - the prior rises steadily from 12 (0.031 → 0.061 → 0.091);
    - at lens layer 15 (state 16) both jump to most of their output size, the half-rise layer of both. That is the state where patching the answer position restores half of the order gap (D-030);
    - output: e_Q 0.610 vs e_E 0.100, so the order dominates about 6:1.
  - **m = 4:** the evidence is readable from layer 11 and ahead of the prior at 11-13 (D −0.034 to −0.032, intervals below 0). The prior never outweighs it (output e_Q −0.022, e_E 0.299).
  - **Fidelity to the output:** in the middle layers the J-lens is above the logit lens (layer 12: 0.17 vs 0.09).
  - **Summary:** the label order overtakes the category evidence in the readout from about lens layer 13 of 22 (≈ 58% depth), and both signals reach the readout in force only at state 16. That fits the patching result: the order is written into the answer position in the same late band. Whether the evidence comes first is not established.
  - **Part B:** `results/20261209-0041_exp1ordersize_qwen3.5-2b-base_order-size-loo` (frozen: true; post hoc). Figure `order_size`.
    - **Bias, in the model's own log-odds per order:**
      - from the frozen DBM prior rescaled leave-one-order-out: r 0.85 [0.75, 0.91], MAE 0.27 logits [0.22, 0.33], R² 0.73, calibration slope 1.00 [0.79, 1.15];
      - from the measured "N/A" prior: r 0.74, MAE 0.35, R² 0.54.
      - So the label order alone predicts each order's bias better than the content-free measurement, which needs extra model runs.
    - **Accuracy per order:**
      - with the prior weight refitted: r 0.83 [0.68, 0.91] vs the frozen observer's 0.16; calibration slope 1.21 [0.97, 1.42]; MAE 0.039 vs 0.061; predicted range 0.61-0.92 vs observed 0.54-0.975;
      - per prompt: +0.059 nats [0.041, 0.081] over the frozen observer;
      - refitting only the level: +0.001 [−0.006, 0.010];
      - refitting all m = 4 weights: +0.061, no better than the prior weight alone.
    - **Why the frozen observer compressed:**
      - Its m = 4 sequence weights, fitted on val's six m = 4 orders, put −15.3 on the label-identity (recency) part, where the content-free fit puts +4.87.
      - Refitted on 70 orders, the prior gets weight 3.67 in the same direction as the content-free fit.
      - The evidence weight barely moves (0.200 → 0.196).
      - The fault was the prior's size at m = 4, estimated from too few orders.

## D-039 — Observer v2 on new prompts, observer-chosen orders, and the model's sequence parameters vs humans' (2026-12-09)
- Date: 2026-12-09 · Status: **accepted** (student, 2026-12-09: "ok lets do these three and collect results"; this includes the GPU run) · Ticket: T-049 · **Exploratory.** Parts A and B are pre-specified here before the new prompt set's behavior run.
- **Why:** D-038 part B fixed the observer's size predictions post hoc. Three follow-ups:
  - confirm the refined observer on prompts it has never seen;
  - show that the observer is useful, by choosing demo orders;
  - compare the model's sequence-expectation parameters with humans', for the neuroscience link.
- **Part A, observer v2 confirmation** (`scripts/run_exp1_observer_v2.py`):
  - **v2:** the frozen D-037 2B observer with its m = 4 prior part as in D-038 part B, the primary "prior weight" model. Its parameters, all fitted on all 70 orders of the first set (`results/20261207-0548_…_orders70-test-e54426`):
    - w_Q = 3.675 and intercept 1.285, with the frozen evidence and label terms as offset;
    - bias map: model log-odds = 1.686 · DBM prior − 0.885;
    - constant baseline: the first set's mean bias, −0.463.
  - **Frozen** in `configs/observer_v2_frozen.yaml`, with the predictions per order in `docs/predictions/observer_v2_exp1_orders70b_test.csv`. Both are committed before the run.
  - **New prompt set** `exp1_orders70b_test` (`configs/prompts/exp1_orders70b_test.yaml`, hash 92a880e3d929):
    - the first set's design with seed 71: all 70 orders of 4 + 4 labels at m = 4, the same demos and queries across orders, both maps, foo_bar, test split, 16,800 prompts;
    - 29 of 30 category pairs are new, and none of the 240 base prompts is shared (items come from the same test pool, 266 of 339 also used before).
  - **Run:** one 2B behavior run on Modal (`configs/runs/exp1_orders70b_test_2b-base.yaml`).
  - **Criteria, evaluated once:**
    - **C1:** per-order Pearson r of v2's predicted vs observed accuracy, with the interval (resampling orders) above 0 and the paired interval of r_v2 − r_v1 above 0;
    - **C2:** per-prompt log-likelihood of v2 over v1, with the category-bootstrap interval above 0;
    - **C3:** v2's predicted bias per order (the model's mean first-label log-odds) has a smaller MAE than the constant baseline, with the paired interval of the difference below 0.
    - Calibration slopes are reported.
- **Part B, observer-chosen orders** (`scripts/run_exp1_order_choice.py`):
  - **Setup:** every base prompt of a 70-order set appears in all 70 orders. The observer predicts each order's lean from the label sequence alone (v1: the frozen DBM prior; v2: its bias map) and never sees the answer.
  - **Primary:** the model's accuracy on the K = 10 orders with the smallest predicted |lean|, minus its mean over all 70 orders, with a category-bootstrap interval. On the new set the observer is v2 (out of sample), with v1 as secondary.
  - **Secondary:**
    - the 10 most biased orders;
    - the single most neutral order;
    - the evidence-aligned order: per base prompt, the observer's guess from the sign of the between-class LLR (no answer needed), then the order whose predicted lean most favours the guess. This uses the order effect as a lever, and the guess's own accuracy is reported next to it.
  - **First set (exploratory, data seen; v1 only, because v2 was fitted there):** `results/20261209-0136_exp1orderchoice_qwen3.5-2b-base_order-choice-v1-first-set`.
    - 10 most neutral orders 0.909 vs all 0.868, +0.041 [0.024, 0.058]; 10 most biased 0.782 (−0.086 [−0.129, −0.043]); the single most neutral order 0.804 (−0.064);
    - evidence-aligned 0.988 (+0.120 [0.077, 0.171]), against the guess's own accuracy of 0.983. The order can make the model adopt the observer's answer.
    - v1's lean is on the content-free scale: the model is most accurate near v1 lean +0.45, where v2's map gives a model lean near 0. Hence v2 as the primary chooser on new data.
- **Part C, sequence parameters vs humans** (descriptive): the DBM's fitted α's and weights, with a category-bootstrap profile, set against published human and animal values (the literature check is in `docs/background/`). The results go in this entry.
- **Results (2026-12-09).** Freeze commit 2f90449, deployed to Modal `yravipati` from that commit; the app was stopped afterwards.
  - **New set's behavior:** `results/20261209-0638_exp1_qwen3.5-2b-base_orders70b-test-3cd0e2` (job 16; status ok, clean 2f90449, 16,800 prompts, accuracy 0.853).
  - **Part A, evaluated once** (`results/20261209-0146_exp1observerv2_qwen3.5-2b-base_observer-v2-test`, frozen: true; figure `observer_v2`). **All three criteria met:**
    - **C1:** per-order r of predicted vs observed accuracy, v2 0.773 [0.559, 0.867] vs v1 0.239; r_v2 − r_v1 interval [0.134, 0.819]. The calibration slope is 1.05, so the size is right.
    - **C2:** v2 over v1, +0.049 nats/prompt [0.027, 0.068].
    - **C3:** v2's predicted bias has MAE 0.302 logits vs 0.465 for the constant; the difference interval is [−0.281, −0.047]. Bias r 0.83, slope 0.97, R² 0.69.
    - The model's measured "N/A" prior, taken as is: r 0.75, MAE 0.70.
  - **Part B** (figures `order_choice`, `order_choice_v1_first_set`):
    - **New set, observer v2 (primary, out of sample; `…0146_exp1orderchoice_…_order-choice-v2-new-set`).** Met.
      - the 10 most neutral orders 0.902 vs all 0.853: +0.049 [0.030, 0.067];
      - the 10 most biased 0.700 (−0.153 [−0.182, −0.126]);
      - the single most neutral order 0.904 (+0.051 [0.013, 0.077]).
    - **v1 (secondary, `…v1-new-set`):** most neutral +0.058 [0.039, 0.080]; most biased 0.771 (−0.082); its single most neutral order 0.808 (n.s.). v2 picks out the harmful orders more sharply.
    - **Evidence-aligned order:** 0.967 (+0.114 [0.046, 0.201]), against the guess's own 0.971. Through the order, the model adopts the observer's answer.
    - **First set** (seen; v1; `…0138_…v1-first-set`, from clean 2f90449): +0.041 [0.024, 0.058].
  - **Part C** (`results/20261209-0150_exp1dbmparams_multiple_dbm-params`, clean 9ba40fd; figure `dbm_params`; human values in `docs/background/human_sequential_values.csv`, sources in `docs/background/human_sequential_params.md`). DBM persistence, best on a grid 0.02-1.00 with 200-draw category-bootstrap intervals:
    - **2B, transitions:** α_t = 1.00, no forgetting within the prompt.
      - It is well identified only by the 70-order sets: [0.98, 1.00] and [1.00, 1.00] on sets 1 and 2 (model's lean), and [1.00, 1.00] on set 1 (N/A prior). Val's 12 orders give a flat profile.
      - At the human value of 0.77, the 70-order fits fall to 0.51-0.66 of their best R².
      - Transitions carry 83-99% of the fitted prior's variance. The weight is positive: the model expects the demo labels' observed repeat/alternate rate to continue.
    - **2B, label identity:** best α_l at the grid floor (0.02): only the last label, with an effective memory of about 1 label. It is poorly identified: the profile is flat, and the interval reaches 0.92-0.96 in two of the three 70-order fits. It carries only 1-17% of the variance.
    - **9B (val, 12 orders only):** α_t 0.88 [0.80, 0.94] (memory about 8 labels) and α_l 0.98 (long memory), with label identity carrying 77% of the variance. This is a different mixture, but weakly identified.
    - **Humans** (DBM fits, persistence convention):
      - transitions: 0.77 (Yu & Cohen 2008, Cho et al. 2002 data, derived) and 0.51 (Wilder et al. 2009, the same data fitted directly);
      - base rate with repetition (DBM2, shared α): 0.66 / 0.72 / 0.97 across three datasets;
      - other paradigms: about 0.8 (Zhang & Yu 2013; Ide et al. 2013, fixed);
      - leaky-integration windows of about 4-19 items for transitions (Meyniel et al. 2016; Maheu et al. 2019), with item frequency tracked globally in Maheu.
      - Yu & Cohen argue that α = 1 (the fixed belief model) is not how humans behave.
    - **Reading:**
      - The 2B model's expectation over the demo labels has the same structure as human sequential effects: it continues the observed repeat/alternate pattern.
      - But it never discounts older transitions within the prompt, where humans forget within a few trials.
      - Its "which label came last" component is shorter-lived than humans' base-rate tracking, and matches the recency bias reported for LLMs (Zhao et al. 2021).
      - **Caveats:**
        - our α's describe a frozen model's bias over one 4-8 label prompt, while human α's come from trial-by-trial behaviour over hundreds of trials;
        - with 3-7 transitions, α of 0.9 and 1.0 are close;
        - α_l is poorly identified;
        - the same human data gave 0.77 or 0.51 depending on the fitting method.

## D-040 — Knocking out the components that carry the label-order habit (2026-12-09)
- Date: 2026-12-09 · Status: **approved by the student 2026-12-09 ("let's do number 1 after looking deeper into it, checking if it makes sense"); design and test criteria fixed here before any run** · Ticket: T-103
- **Question.** Akrami et al. (2018) silenced rat posterior parietal cortex: the bias from past stimuli dropped and performance improved. The LLM version: if the components that write the label-order habit into the answer position are knocked out, does the habit drop and accuracy rise toward what the model's own states support (decoder 0.87-0.93, D-035)? And does the observer (D-037) predict the effect, with the prior weight falling and the evidence weight unchanged?
- **Why it makes sense** (feasibility, val, no new runs):
  - Removing the observer's predicted sequence prior from the model's margins post hoc raises val accuracy 0.734 → 0.772.
  - Removing each context's whole offset (batch calibration) raises fixed-context accuracy 0.716 → 0.81-0.83 (D-036, D-037).
  - So a clean removal of the habit should gain about +0.04 to +0.10.
  - D-031's direction removal took out ~17% of the order effect. That predicts at most about +0.01, which is inside its observed +0.002 [−0.007, 0.012]: that null was underpowered, not a refutation.
  - If the habit and the evidence share components (e.g. heads that copy demo labels), knocking out habit carriers also removes evidence and accuracy will not rise. That outcome is informative too: it would explain D-031 mechanistically.
  - **Refined bound for m = 2** (added 2026-12-09, before the select run finished; the earlier range mixed m = 2 and m = 4):
    - On val, removing each label order's mean lean (leave-one-out, per label set) from the margins raises m = 2 accuracy 0.608 → 0.668 (+0.060). Continues and breaks prompts both end near 0.675. At m = 4 the same removal gives +0.041.
    - The frozen observer predicts less for a complete removal of its prior at m = 2: +0.022 on the test prompts. Its evidence term, geometry from the neutral representations, is a weaker proxy than what the model's states hold (D-035).
    - So B2 tests whether the observer's evidence captures what the model uses once the habit is gone.
- **Components** (`models/ablation.py`): every attention head and MLP of Qwen3.5-2B-Base, 360 in all:
  - 6 full-attention layers (blocks 3, 7, 11, 15, 19, 23) × 8 heads;
  - 18 Gated DeltaNet (linear-attention) layers × 16 heads;
  - 24 MLPs.
- **Intervention: mean ablation at the answer token only.** A head's write is its slice of the input to its output projection (after the output gate or the gated norm); an MLP's is its output. Each is replaced by its mean over reference prompts of the same label set. Only the answer token is touched, because D-030 puts the habit there (patching the query word restores ~0).
- **Scores per component** (`analysis/ablation.py`), from the change δ in the margin toward the correct label:
  - order push = (mean δ | continues − mean δ | breaks) / 2;
  - evidence = (mean δ | continues + mean δ | breaks) / 2;
  - continues and breaks prompts are balanced within each label set.
  - Habit carriers: order push < 0, ranked by it.
- **Select** (val, `scripts/run_ablation.py --mode select`, `exp1_main_val`, m = 2):
  - Category pairs split in half.
  - **Scan half** (480 prompts, stratified by label set × pattern answer): every component ablated alone, giving the scores and each component's write size.
  - **Selection half** (2,400 prompts): the top k ablated jointly, for k ∈ {1, 2, 4, 8, 16, 32}.
  - **Controls:** 3 random sets per k with the same kinds and similar write sizes, drawn from outside the ranked top 32.
  - **k is chosen as in D-031:** the largest order-effect reduction beyond the matched sets, among the k whose accuracy drop on prompts with no simple pattern, beyond them, is at most 0.02.
  - Five control sets for the test are drawn here, so they are fixed before it runs.
- **Freeze** (local, val; `configs/ablation_frozen.yaml`, committed before the test run):
  - The observer regression of D-038 (margin ~ label-word intercepts + β_Q Q + β_E E) is fitted on the selection half, unablated and with the selected set. This gives ρ_Q = β_Q,ablated / β_Q,unablated, and ρ_E likewise.
  - **The prediction:** the frozen D-037 observer with its m = 2 prior weights × ρ_Q and its evidence weight × ρ_E. Its mean P(correct) minus the unablated one, over the test m = 2 prompts, is the predicted accuracy change.
- **Test, once** (`--mode test`, all 44,640 m = 2 test prompts; controls on 6,000; reference means from that subset): reported as D-031, with 95% category-bootstrap CIs. Criteria, fixed now (exploratory labels):
  - **A1, the habit is removed:** order effect, ablation − matched mean, CI below 0.
  - **A2, the Akrami analogue:** accuracy, ablation − matched mean, CI above 0.
  - **A3, answers move toward the evidence:** accuracy on "breaks" prompts, ablation − matched mean, CI above 0.
  - **B1, the observer's two terms are separable in the model:** on test, the β_Q ratio's CI is below 1 and the β_E ratio's CI lower bound is ≥ 0.8.
  - **B2, the observer predicts the intervention:** the frozen predicted accuracy change lies inside the 95% CI of the observed change from unablated.
- **Secondary** (descriptive): the gap to Eq. 1's error, and the Spearman ρ of task soft error with Eq. 1 error, unablated vs ablated, with a category-bootstrap CI of the ρ change. Does removing the habit let the geometry predict the model better?
- **Exploratory** (can the ablation improve the observer?): the removed signal (unablated − ablated margin, toward the first label word) against the observer's sequence prior: their correlation, and DBM persistences fitted to it (as D-039 part C) vs the content-free fit.
- **Cost:** about 1 h of A10G (select ~30-45 min, test ~20-30 min), ~$1-2 of the free credit. A smoke run on a few components checks the real-model plumbing first.
- **Literature check** (2026-12-09, before any val result was seen; `docs/background/history_bias_ablation.md`):
  - **Akrami et al. 2018** (full bioRxiv preprint read; the published Nature text is paywalled). Silencing PPC in the delay cut the previous-trial weight from −4.74 to −1.36. Performance did **not** rise across the board: it rose where the bias hurt and fell where it helped, and no overall % correct change is reported. Hwang et al. 2017 is similar.
  - **So the faithful analogue is A1** (the habit's weight drops) **with A3** (breaks up), alongside continues down. A2, an overall accuracy gain, is a stronger claim than Akrami's.
  - **Prior LLM work.** Ablating bias-carrying heads or neurons has raised ICL accuracy before: UniBias (Zhou et al. 2024, about +3 points, no random control), Halawi et al. 2023, Ali et al. 2024.
  - **The closest protocol** is Gao & Gao (arXiv 2611.05344, 3 Nov 2026, not peer-reviewed): mean ablation, size-matched random heads, confirmation on a fresh draw, on Qwen3-4B and others. Removing anti-recency heads there *created* a last-label bias.
  - **What this adds:** a repeat/alternate transition prior, a held-out test against a pre-registered observer prediction (its prior and evidence weights, the analogue of Akrami's history weights), the decoder ceiling, the continues/breaks split, and the hybrid linear-attention architecture.
  - **Added control (exploratory, fixed now): a double dissociation.** The **evidence set** is the k* components with the most negative evidence score in the val scan, among those that are not habit carriers (order push ≥ 0). It is ablated on the test control subset (`--evidence-set`, written to the frozen file). Expected: it lowers accuracy (most on no-pattern prompts) without lowering the order effect, the mirror image of the habit set. Reported descriptively, not as a criterion.
  - **Limits noted.** Controls are 3 (val) and 5 (test) matched sets, not a 200-set null, so each set's own effect is reported to show where the habit set falls. Matching is on component kind and write size, not on layer.
- **Val result (2026-12-09, job 17, `results/20261209-1927_ablation_qwen3.5-2b-base_select-314a78`, clean cae1003, 47 min):**
  - **201 of 360 components carry some of the habit** (order push < 0).
  - **The strongest also carry evidence.** In order: L23.mlp (the last MLP), L19.attn5, L12.linear7, L15.attn0, L11.attn2. Across all 360 components, order push and evidence correlate at **r = 0.75**.
  - **Ablating the top k together removes the habit and the evidence alike.** The order effect falls 0.544 → 0.04 (k = 32), but accuracy falls 0.604 → 0.466 and no-pattern accuracy 0.625 → 0.44. **No k passes the damage check.** The committed rule's fallback (`choose_k`: the smallest no-pattern drop) selects **k = 1, L23.mlp**. That is the pre-registered test set.
  - **The observer regression on the selection half** (`run_ablation_observer.py --mode val`): L23.mlp scales the prior weight by ρ_Q = 0.64 [0.59, 0.70] and the evidence weight by ρ_E = 0.54 [0.28, 0.80]. Both fall about equally, which is a shared gain, not a habit module. The top k shrink both further.
  - **The frozen observer prediction for test** (prior × 0.64, evidence × 0.54): an accuracy change of −0.023 (band −0.045 to −0.001).
  - **The removed signal** (unablated − ablated margin) correlates 0.40 with the observer's prior and 0.11 with its evidence.
  - **Matched random sets at large k raised accuracy** (k = 32: 0.715-0.728; no-pattern 0.80). In the regression they scale the evidence weight ×3.6-3.9 and the prior ×1.3-1.8. They are drawn from outside the habit list, so they are rich in components whose ablation *raises* the correct-label margin. Examples: L23.attn3 (+0.24 alone), L15.attn3, L19.attn4, plus the six mid-layer MLPs L12-L17, which all three k = 32 sets share. The pool was not neutral, so the "beyond matched" contrast is reported alongside the change from unablated.
  - **Reading:** at the component level, unlike PPC, the habit is not stored apart from the evidence. The same components carry both, with one gain. That is the mechanistic counterpart of D-031's null and of the observer's finding that prior and evidence are added in one readout.
- **Exploratory follow-ups (designed after the val scan above; every choice on val; each evaluated once on test):**
  - **The pure ranking** (`--ranking pure`, `analysis.ablation.rank_pure`, job 18 reusing job 17's scan): habit carriers whose ablation alone does not lower the evidence score (71 of 201). k is chosen by the same rule. Question: do individually evidence-sparing carriers also spare it jointly?
  - **Extra sets on the test control subset** (`extra_sets` in `configs/ablation_frozen.yaml`, `--extra-sets`):
    - evidence (k*) and evidence8, the double dissociation;
    - the push top-k curve (k = 2-32);
    - matched32_0, the val random set that raised accuracy;
    - mlp12_17, its six shared MLPs alone;
    - suppress8, the 8 strongest evidence suppressors of the scan (L23.attn3, L15.attn3, L19.attn4, L19.attn6, L15.attn4, L11.attn6, L15.mlp, L13.linear8);
    - all 71 pure carriers.
  - **For every set:** the two observer weights on the control subset (ρ_Q against ρ_E, with the N/A calibration as a reference removal of the measured prior).
  - The pre-registered criteria A1-A3 and B1-B2 apply to the k = 1 set only.
- **The pure ranking on val** (job 18, `results/20261209-2018_ablation_qwen3.5-2b-base_select-pure-0609e5`, clean 46f6849):
  - **The 16 strongest pure carriers** (k by the same rule; the damage check passes at every k): L12.linear7, L11.attn2, L19.mlp, L14.linear6, L14.linear7, L22.mlp, L16.linear7, L18.linear15, L13.linear9, L13.linear12, L11.attn1, L13.linear8, L12.linear9, L14.linear5, L17.linear12, L14.linear8. They are mostly mid-layer Gated DeltaNet heads.
  - **Ablated together they reproduce Akrami's pattern:**
    - the order effect falls 0.544 → 0.198 (0.34 beyond matched);
    - accuracy rises 0.604 → 0.647 (+0.040 beyond matched);
    - breaks rise 0.32 → 0.56, continues fall 0.87 → 0.75;
    - no-pattern accuracy is unchanged.
  - **Observer regression** (`results/20261209-1544_ablationobserver_qwen3.5-2b-base_val`): ρ_Q = 0.34 [0.26, 0.41], ρ_E = 0.96 [0.67, 1.43]. The removed signal correlates 0.55 with the observer's prior and 0.03 with its evidence. These components carry the observer's prior term and little else.
  - **Frozen prediction for test:** +0.016 (band −0.009 to +0.053).
- **Freeze** (`configs/ablation_frozen.yaml`, committed before either test run). Two tests, each with its own pre-drawn matched controls:
  - **push:** k = 1, L23.mlp. Pre-registered; criteria A1-A3, B1, B2. The exploratory extra sets run on its control subset.
  - **pure:** k = 16. **Exploratory**: the ranking was designed after the val scan, but the set, controls and criteria were fixed on val. Criteria A1-A3, **A4** (no-pattern accuracy beyond matched, CI lower bound above −0.02, i.e. the evidence is spared), B1 and B2. It runs as its own test (`--select-from` the pure run) on all 44,640 m = 2 test prompts.
- **Test results (2026-12-09, once; jobs 19 and 20 on Modal from b2071aa; evaluated from clean fb33b61):**
  - **Pre-registered: L23.mlp** (`results/20261209-2046_ablation_qwen3.5-2b-base_test-1a50c7`, `…1625_ablationobserver_…_test-push`):
    - **A1 met:** order effect −0.150 [−0.191, −0.109] beyond matched.
    - **A2 not met:** accuracy −0.030 [−0.045, −0.015] beyond matched, −0.021 from unablated.
    - **A3 met:** breaks +0.057.
    - **B1 not met:** ρ_Q 0.66 [0.65, 0.67], ρ_E 0.63 [0.56, 0.70]; the prior and the evidence fall alike.
    - **B2 met:** predicted −0.023, observed −0.021 [−0.030, −0.013].
    - The no-pattern accuracy drop (−0.055 beyond matched) and the theory link (Spearman 0.320 → 0.215) confirm it removes evidence too.
  - **Exploratory: the pure set, k = 16** (`…test-e42290`, `…1624_ablationobserver_…_test-pure`):
    - **A1 met:** −0.382 [−0.424, −0.342]; order effect 0.545 → 0.207.
    - **A2 met:** +0.039 [+0.021, +0.057] beyond matched; 0.608 → 0.647 on all 44,640, +0.039 [+0.030, +0.048].
    - **A3 met:** breaks +0.245 (continues −0.137).
    - **A4 met:** no-pattern +0.009 [−0.018, +0.036].
    - **B1 met:** ρ_Q 0.32 [0.30, 0.33], ρ_E 0.96 [0.85, 1.05].
    - **B2 not met:** predicted +0.016 vs +0.039.
    - The removed signal correlates 0.57 with the observer's prior and 0.01 with its evidence. Its DBM fit is α_t 0.44 [0.26, 0.95], α_l 0.60, R² 0.49. The theory link is unchanged.
  - **Extra sets** (6,000-prompt subset):
    - **The top-k curve** removes habit and evidence together (k = 16: accuracy 0.468, ρ_Q 0.08, ρ_E −0.12).
    - **evidence8** lowers accuracy (−0.026) and no-pattern accuracy (−0.029), with the order effect +0.031 and ρ_Q 1.00, ρ_E 0.87: the double dissociation with the pure set.
    - **suppress8 raises accuracy 0.603 → 0.756** (+0.153 [+0.133, +0.175]; no-pattern +0.222), with the evidence weight ×4.7 [3.7, 6.5] and the prior weight ×1.7.
    - **mlp12_17** does nothing (−0.005). The val k = 32 random sets' gain came from suppressor heads in them.
    - **pure_all:** +0.047.
  - **Reading:**
    - The habit has components of its own: mid-layer Gated DeltaNet heads plus two late MLPs. Knocking them out reproduces Akrami's pattern on held-out prompts, with the habit down, breaks up, continues down, overall up and the evidence intact.
    - The strongest carriers, though, are a shared late gain on habit and evidence.
    - A few attention heads damp the evidence the model has. This is a mechanism for the readout bottleneck (D-035) and for the observer's low evidence efficiency.
    - For the observer, its prior term has a separable causal counterpart (B1). It predicts an intervention when the measured weight changes are given (B2 for L23.mlp). Its evidence term under-represents what the model can use (B2 for the pure set, and the suppressors).

## D-041 — Observer v3: a stimulus-specific prior (2026-12-09)
- Date: 2026-12-09 · Status: **the student asked to improve the observer (2026-12-09); candidates compared on val, v3 frozen before its test** · Ticket: T-104 · EXPLORATORY
- **Why.** D-040 found the observer's prior term causally sound (ρ_E 0.96 when the pure habit carriers are knocked out), but its evidence term under-predicts. On test the model gains +0.039 when the habit is removed, while the observer predicted +0.016. The observer's two signals explain under 40% of the variance in the model's margin.
- **Candidates on val** (`results/20261209-1940_exp1observerv3_qwen3.5-2b-base_observer-v3-explore`, `--mode explore`; `exp1_main_val`, the D-037 Bayesian design refit with each candidate; mean per-prompt log-likelihood out of fold over category pairs, 5 folds; gain over the same design without the candidate):
  - **Leaky evidence** (each demo's prototype weight λ^(distance from the query), λ 0.25-1.5): best at λ = 1, i.e. no leak (−0.0077 at λ = 0.25, −0.0026 at λ = 1.5). **The model weighs every demo equally**; there is no recency or primacy in its evidence.
  - **Exemplar evidence** (summed similarity, β 0.5-8): −0.003 to −0.004. **The prototype fits better**, as Sorscher's learner assumes (D-037).
  - **Evidence × |prior|** (less evidence use when the prior is strong): −0.00003.
  - **A second DBM timescale for the prior** (D-040's finite-memory hint): +0.0006, the same for every timescale tried, so it carries no timescale structure.
  - **Extra layers of neutral evidence** (5, 9, 11, 13): +0.0005 together. **The Eq. 1 SNR:** 0.
  - **The items' own label leans** (from the val no-demo run, which has foo/bar only, so the comparison is on the 41,808 foo/bar prompts):
    - the query item's log-odds of " foo" over " bar" with no demos, signed toward the correct label: **+0.0073** (it correlates 0.30 with the model's margin);
    - plus the demo items' summed lean: **+0.0082**;
    - other variants (centred, the demos' leans signed by their labels, × |E|, × |prior|): +0.0068 to +0.0078.
- **Observer v3** (`scripts/run_exp1_observer_v3.py`): the D-037 Bayesian design plus w_q,m · s · lean(query) and w_d,m · s · Σ_demos lean(item) for each m. Fitted on the val foo/bar prompts.
  - **Its baseline, v1-refit,** is the same design without the lean terms, fitted on the same prompts. The two lean terms are the difference.
  - **The lean is a stimulus-specific prior** measured in a separate no-demo prompt, like a stimulus's baseline response bias measured before training. It is not the content-free prior of the same prompt (D-035), which was a measurement of the behaviour itself.
- **Test, once** (`--mode test`, refuses unless the frozen file is committed; test items' leans from the test no-demo run `20261207-0547_nodemo_qwen3.5-2b-base_nodemo-test-7a54fb`, foo/bar only). Three held-out behavior runs, foo/bar prompts:
  - the main test split (`20261130-1652_…_main-test-8faa7d`);
  - the first 70-order set (`20261207-0548_…_orders70-test-e54426`);
  - the second (`20261209-0638_…_orders70b-test-3cd0e2`).
- **Criterion per run:** v3's mean per-prompt log-likelihood minus v1-refit's, with a 95% category-bootstrap CI above 0. Secondary: the gain per m; AUROC for which prompts the model gets wrong.
- **Limits.** foo/bar only: zip/zap would need a no-demo run with that label set, a few cents of GPU, which was not run without the student's go. The lean is measured on the model, but in another prompt, so the observer still uses no output from the prompt it predicts.
- **Freeze:** `configs/observer_v3_frozen.yaml`, committed ff216a8.
  - Val lean weights: query 0.21 (m = 2) and 0.33 (m = 4); demos 0.04 and 0.03.
  - Val out-of-fold gain +0.0082 [+0.0018, +0.0147].
- **Test result (2026-12-09, once, from clean ff216a8; `results/20261209-1937_exp1observerv3_qwen3.5-2b-base_observer-v3-test`): not confirmed on any set.**
  - Main test split, foo/bar (44,640 prompts): +0.0028 [−0.0026, +0.0078].
  - First 70-order set (16,800): +0.0001 [−0.0147, +0.0165].
  - Second 70-order set (16,800): −0.0027 [−0.0184, +0.0131].
  - The AUROC for the model's errors is unchanged (main test 0.864 → 0.865).
- **Post hoc diagnostic** (not part of the criterion). The lean still relates to the model's answers on test items:
  - the correlation with the margin is 0.28 (val 0.30), and 0.38 at the item level (val 0.43);
  - test-refitted lean weights are positive but smaller (0.15, 0.20 vs 0.21, 0.33).
  - **So the stimulus prior is real but weak.** Its incremental predictive value over the observer is too small, and too unevenly spread over categories, to clear the category bootstrap.
- **Reading:**
  - Every candidate that uses only quantities from outside the model's prompt (the label sequence, neutral geometry, item leans) is now exhausted at the observer's current level. The evidence term's *form* (an equal-weight prototype) is right.
  - What the observer misses is evidence that lives in the model's in-context processing. Examples are the suppressor heads of D-040 and the in-context sharpening of categories (D-035), which representations measured without the prompt cannot see.

<!-- Reserved numbers for decisions the tickets will make:
D-007 domains (T-010) · D-008 tokenization policy (T-012) · D-010 final template/labels/m grid (T-016)
D-011 neutral-template aggregation (T-021) · D-012 outlier-dimension handling (T-021) -->

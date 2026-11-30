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

<!-- Reserved numbers for decisions the tickets will make:
D-007 domains (T-010) · D-008 tokenization policy (T-012) · D-010 final template/labels/m grid (T-016)
D-011 neutral-template aggregation (T-021) · D-012 outlier-dimension handling (T-021) -->

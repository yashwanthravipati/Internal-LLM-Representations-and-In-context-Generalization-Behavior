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
- Date: 2026-10-25, revised 2026-10-26 · Status: **proposed** (evidence from T-003/T-004; accept after the T-016 pilot) · Ticket: T-004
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

## D-016 — Exp 1 primary statistic: Spearman ρ within m, on soft error, with a noise ceiling
- Date: 2026-10-28 (implemented), logged and accepted 2026-11-09 (user) · Status: **accepted** · Ticket: T-024
- Decision: This amends PLAN §6.9 item 1.
  - **Primary statistic:** Spearman ρ between theory error and LLM error across tasks (category pair × direction) *within* each m, averaged over m with weights = tasks per m (`analysis.exp1.spearman_within`). The layer is selected on val and the number is reported on test.
  - **LLM error for the rank statistic:** soft error = p(wrong label) / (p(correct) + p(wrong)), averaged over a task's prompts. The 0/1 error is reported alongside it and is used for absolute agreement (MAE, SNR gain α).
  - **Uncertainty:** 95% CI from a bootstrap over categories (tasks share categories); the null permutes LLM errors across tasks within m.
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

## D-018 — H3 baseline includes neutral geometry
- Date: 2026-11-09 · Status: **accepted** (user) · Ticket: T-035
- Decision: The H3 incremental claim ("the shift predicts generalization beyond neutral geometry") is tested against a **full baseline** that uses no in-context activations: label bias (content-free margin), m, the query item's signed projection on the *neutral* cued axis at the selected layer and at layer 0 (`analysis.exp2.neutral_feature_from`; axis and midpoint from val items only), the query's Zipf frequency, and its token count. The headline incremental AUROC is the shift score's gain over this baseline; the gain over label bias + m alone is reported next to it. The primary H3 metric in PLAN §6.9 (held-out AUROC of the shift score) is unchanged.
- Why: The code's baseline was label bias + m only, so a shift score could look predictive just because it carries the item's neutral separability or frequency. PLAN §6.6 already listed these baselines.
- Timing: decided and implemented before any main-model Exp 2 data existed. The only run so far is a 64-prompt plumbing check on 0.8B (`results/20261109-2335_exp2h3_qwen3.5-0.8b_h3/`, not a result).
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
- Date: 2026-11-10 · Status: **proposed** (the student confirms before the test-split runs) · Ticket: T-016
- Recommendation, from the 2B-Base pilot and the preliminary val runs:
  - **Template:** `arrow`. Exp 2 incongruent accuracy 0.68 vs 0.61 for `io`; Exp 1 about equal.
  - **Main model:** Qwen3.5-2B-Base (D-003). 0.8B is the dev model and a possible scaling comparison (T-051).
  - **Exp 1:** m ∈ {2, 4} and 16 prompts per task direction (as in `exp1_prelim_val`). At m = 1 the model is at chance and does not follow the format (label mass 0.26); at m = 8, 86% of pilot tasks have zero errors. 16 prompts raise the split-half reliability of the task-level soft error from 0.06 to 0.45 (noise ceiling ρ 0.24 → 0.67). Adding m = 3 or 6 is optional.
  - **Exp 2:** m ∈ {2, 4, 8}, label sets foo/bar and zip/zap, conditions main / random-label / explicit-rule, as in `exp2_main_*`.
  - **GPU:** A10G for every run (L4 capacity was unavailable); float32 (D-017).
- Not yet done: `exp1_main_{val,test}.yaml` still have m ∈ {1, 2, 4, 8} and 8 prompts per task. If this is accepted, they change to the `exp1_prelim_val` design, and the existing prelim run becomes the val run.
- Timing: these parameters were chosen after seeing val-split behavior only. No test-split data exists.

## D-021 — H2 layer windows fixed from the val run
- Date: 2026-11-10 · Status: **proposed** (the student confirms with D-010, before the test-split run) · Ticket: T-032
- Decision: The H2 statistics are computed over two fixed windows of states (0 = embeddings, 24 = last block): `query_item` states 5–14 and `decision` states 15–19 (`run_exp2_h2.py --windows`, the default). For each window: mean over its layers and over groups of ΔSNR_cued and of ΔSNR_cued − ΔSNR_uncued against the random-label control, with a 95% bootstrap CI over query items and a one-sided permutation test (main / random-label labels shuffled within groups).
- Why these windows: `query_item` 5–14 is the middle band, where categories are best decodable from neutral reps and where the primary predictive claims are supposed to rest (PLAN §5); it was not chosen for an effect (the val effect there is zero). `decision` 15–19 is where the val run shows the largest cued gain, so it **was** chosen after seeing val data: on val its numbers are exploratory, and the test run is the confirmation.
- Circularity: upper-layer `decision` states are close to the output (PLAN §5). A `decision` effect supports readout selection (H2b) only together with the absence of a `query_item` effect, and is reported with that caveat.
- Alternatives considered: one statistic per layer with a multiple-comparison correction (25 × 2 tests, low power); the single best layer chosen on val (noisier than a window).

<!-- Reserved numbers for decisions the tickets will make:
D-007 domains (T-010) · D-008 tokenization policy (T-012) · D-010 final template/labels/m grid (T-016)
D-011 neutral-template aggregation (T-021) · D-012 outlier-dimension handling (T-021) -->

# Run log: the D-023 run plan (started 2026-11-29) and the next batch

The live state of RUNBOOK §4b–§4c. Jobs are **submitted** to the deployed Modal app
(`neuro240-icl-geometry`, workspace `juicy0785` since 2026-11-30; the Makefile and the active
profile in ~/.modal.toml point there), so they run with the laptop off. At each handoff:
1. Open the laptop and start Claude in this folder.
2. Say "continue the run plan".
3. The agent reads this file, pulls results (`make remote-pull`), checks them, submits the next
   batch, and updates this file.

Job status without the laptop: modal.com → workspace `juicy0785` → apps → neuro240-icl-geometry.

**Conventions:**
- **Submit:** `MODAL_PROFILE=juicy0785 uv run --group remote modal run scripts/modal_app.py::submit [--cpu|--large] --cmd "scripts/<script>.py <args>"`.
  The command needs the `scripts/` prefix, and every argument written out (shell variables
  are not kept between the agent's calls). Never `make remote*` while the laptop will be off:
  a dropped connection cancels the job (`make remote DETACH=1` too).
- **Deploy:** from a clean, committed tree only (`modal deploy` now refuses a dirty tree and
  records the deployed commit in `results/.modal_deploy.json`; `submit` refuses when local HEAD
  differs from it, 2026-12-02):
  `MODAL_PROFILE=juicy0785 uv run --group remote modal deploy scripts/modal_app.py`.
  The jobs record the deploy-time commit. Redeploy after any code change, and after a freeze.
  Deploy from this working copy: `data/prompts/` is git-ignored and uploaded from disk.
- **Preempted jobs** restart with a new run-dir suffix; the killed attempt leaves a dir without
  `status`. Use the dir with `status: ok`.
- **Commits:** need the user's OK in each new context (the 2026-11-29 authorisation covered the
  D-023 plan). Never push.

## D-040 (2026-12-09): knocking out the components that carry the label-order habit
- **The student's go:** given 2026-12-09, including the GPU runs. Workspace `yravipati`, deployed from cae1003.
- **Smoke** (24 components, 60 + 60 prompts): `results/20261209-1925_ablation_qwen3.5-2b-base_select-smoke-041390`. The plumbing works on the real model at ~85 prompt passes/s (A10G, batch 32). It is a plumbing check, not a result.
- **Job 17, val select:** `fc-01M9E4BZ6EVPW6SJ2WTX33F6PM`, ~230k passes, est. 30-45 min:
  `MODAL_PROFILE=yravipati uv run --group remote modal run scripts/modal_app.py::submit --cmd "scripts/run_ablation.py --mode select --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_val.jsonl"`
- **Job 17 done:** `results/20261209-1927_ablation_qwen3.5-2b-base_select-314a78` (clean cae1003, 47 min). No k passed the damage check; the fallback chose L23.mlp.
- **Job 18, val, pure ranking** (exploratory; reuses job 17's scan; deployed 46f6849): `fc-01M9E7A7ZP2F3DFY29VDYQ4P9B`, done, `results/20261209-2018_ablation_qwen3.5-2b-base_select-pure-0609e5` (~15 min). It selected k = 16 (damage check passed).
- **Val observer analysis and freeze:** `results/20261209-1544_ablationobserver_qwen3.5-2b-base_val`; `configs/ablation_frozen.yaml` committed in b2071aa and deployed.
- **Test runs (once), submitted from b2071aa:**
  - Job 19, the push set + extra sets: `fc-01M9E8WPNNZS3E014MGTBQZT2E`:
    `scripts/run_ablation.py --mode test --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_test.jsonl --select-from results/20261209-1927_ablation_qwen3.5-2b-base_select-314a78 --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix --extra-sets configs/ablation_frozen.yaml`
  - Job 20, the pure set: `fc-01M9E8WT93R0PVZW6JWKH7H901`:
    `scripts/run_ablation.py --mode test --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_test.jsonl --select-from results/20261209-2018_ablation_qwen3.5-2b-base_select-pure-0609e5 --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`
- **Status (2026-12-09): DONE.** Jobs 19 (`…2046_ablation_…_test-1a50c7`) and 20 (`…test-e42290`) are ok and clean (b2071aa). Pulled; the yravipati app was stopped. Evaluated locally from fb33b61 (`…1625_…_test-push`, `…1624_…_test-pure`). Results are in D-040 and RESULTS_SUMMARY §4.
- **Original plan (kept for reference):**
  1. Pull. Locally: `scripts/run_ablation_observer.py --mode val --select results/<job 17> --behavior results/20261130-0339_exp1_qwen3.5-2b-base_main-val --freeze`.
  2. Commit the freeze, redeploy, and submit job 18 (test, once):
     `scripts/run_ablation.py --mode test --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_test.jsonl --select-from results/<job 17> --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix --evidence-set <from configs/ablation_frozen.yaml>`
  3. Pull and stop the app. Locally, once per test (`--which push` for job 19, `--which pure` for job 20): `scripts/run_ablation_observer.py --mode test --which <push|pure> --test-run results/<job> --behavior results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`.

## D-039 (2026-12-09): observer v2 on new prompts; observer-chosen orders; sequence parameters vs humans
- **The student's go:** given 2026-12-09, including the GPU run.
- **Modal job 16:** in workspace `yravipati`, deployed from the freeze commit:
  `MODAL_PROFILE=yravipati uv run --group remote modal run scripts/modal_app.py::submit --cmd "scripts/run_behavior.py --config configs/runs/exp1_orders70b_test_2b-base.yaml"`
  - A10G, ~5-10 min (16,800 prompts, no states).
  - The prompt set `data/prompts/exp1_orders70b_test.jsonl` (hash 92a880e3d929) is git-ignored and uploaded at deploy.
- **Status (2026-12-09):** DONE.
  - Job 16: `results/20261209-0638_exp1_qwen3.5-2b-base_orders70b-test-3cd0e2` (ok, clean 2f90449). Pulled; the yravipati app was stopped.
  - Results are in D-039 and RESULTS_SUMMARY §4.
- **Then, locally:**
  1. `scripts/run_exp1_observer_v2.py --mode test --behavior results/<job 16>`;
  2. `scripts/run_exp1_order_choice.py --behavior results/<job 16> --observer v2`, then `--observer v1`;
  3. stop the app (`modal app stop --yes neuro240-icl-geometry`).

## D-038 (2026-12-09): lens tracking of the observer's signals and the size of each order's bias. Local only; no Modal.
- **Inputs:** existing runs only, nothing new on the GPU:
  - the T-046 label readouts: val `…20261130-0423_exp1labelreadout_*`, test `…20261130-1937_exp1labelreadout_*`;
  - the frozen D-037 observer;
  - the 70-order behavior run.
- **Part A:** `scripts/run_exp1_lens_observer.py`.
  - Val design: `results/20261209-0026_exp1lensobserver_qwen3.5-2b-base_lens-observer-val`.
  - The window is fixed in the script and in DECISIONS D-038.
  - Test: once, from a clean commit.
- **Part B:** `scripts/run_exp1_order_size.py`, from a clean commit.
- **Status (2026-12-09):** done. Results are in D-038 and RESULTS_SUMMARY §4.
  - Freeze: commit b3ee339.
  - Part A val `results/20261209-0040_…_lens-observer-val`, test `results/20261209-0040_…_lens-observer-test` (once).
  - Part B `results/20261209-0041_…_order-size-loo`.

## HANDOFF STATE (2026-12-07): all planned analyses done; nothing on Modal
- **Read first:** `docs/RESULTS_SUMMARY.md` (headline results with status) and `results/INDEX.md` (canonical run per number).
- **T-101 (template robustness)** was already done on 2026-11-30.
  - Today its P1 was rerun locally with the corrected Eq. 1: `results/20261207-0939_exp1_qwen3.5-2b-base_analysis-io-eq1fix`, rho 0.440 [0.188, 0.623].
  - A duplicate io behavior run was deployed and cancelled after ~2 min by mistake. Not pulled; not a result.
- **Modal:** the yravipati app is stopped, with no containers. A new batch needs `modal deploy` first.
- **Not done, by choice:**
  - Exp 2 on 9B;
  - J-lens-based steering;
  - T-024's term-decomposition and asymmetry figures;
  - instruct-2B test runs (val only).

## NEXT COMPUTE BATCH (prepared 2026-12-02; nothing launched)
Everything below is code-ready and tested locally (tiny model, a tiny Qwen3.5-architecture model
with the real tokenizer and prompt files, synthetic data) and smoke-tested on the real model
(below); the review's fixes are in (D-030, D-031, D-033, D-034) and the additions of D-035.

**Workspace: `yravipati`** for the whole batch (D-035). It holds the 2B, 2B-instruct and 9B
weights and the lens (`neuro240-hf`), the 9B val cache and the 2B val caches, fixed-context and
no-demo ones included (`neuro240-cache`). December's credit has reset (check with
`MODAL_PROFILE=yravipati uv run --group remote modal billing summary`). `juicy0785` keeps the
D-023 test caches; nothing below needs them. Prefix every command with `MODAL_PROFILE=yravipati`.

**LAUNCHED 2026-12-06 (the student's go: "ok go ahead and start the GPU runs").**
- **Setup:** corrected theory run uploaded to `neuro240-results`; app deployed from clean commit 978dfa2 (yravipati).
- **Submitted** (function calls):
  - 1 (ID not captured; track by its results);
  - 2 `fc-01M97GP3NPR7J203X40D747BGR`, 3 `fc-01M97GP60MBQKNBAH56JNZ3ERE`, 4 `fc-01M97GP8D2W5J6W6M71E5K6WTX`, 6 `fc-01M97GPAGT88FY4VT1K0XXF4WY`, 7 `fc-01M97GPCKM9A48TSRSDXJ44VGR`, 8 `fc-01M97GPEXZ2DG78NNJFK45WQ4T`, 15 `fc-01M97GPH8F4DQRXN58FC7EJP6Q`;
  - CPU 9 `fc-01M97GPT4ZAS4G641DW5SKTCG6`, 10 `fc-01M97GPWGG7HPSE29HK91S01BH`, 13 `fc-01M97GPYTP5JN29VB7AD9EQZK9`.
- **2026-12-07:**
  - done: 2, 4, 6 (`…0547_exp1_qwen3.5-2b-base_fixedctx-test-e5e99c`), 7 (`…0547_exp2_…_fixedctx-test-820b9d`), 8 (`…0547_nodemo_…_nodemo-test-7a54fb`), 15 (`…0548_exp1_…_orders70-test-e54426`);
  - submitted: 11 `fc-01M97HM5SVK2XXDP11BRNMN4VS`, 12 `fc-01M97HM8881S42VK1HBNHTDTGC`, 5 `fc-01M97J6XEA0SJQ1V6S1ZB45MZE` (direction from `…0547_steering_…_select-311300`).
- **Later on 2026-12-07:**
  - **done:**
    - 1 `…0547_patching_…_exp1-order-5f1811`;
    - 3 `…0547_exp1_qwen3.5-9b-base_main-test-db54d9` (acc 0.825; calibrated 0.888);
    - 5 `…0614_steering_…_test-79fde9`;
    - 9 `…0548_ctxgeom_…-6d2921`.
  - **Job 11's first attempt was preempted** (`…0604_ctxgeom_…-05d9fa`, status failed, KeyboardInterrupt). Modal restarted it as `…0643_ctxgeom_…-0e2492`; the failed dir is not a result.
  - **Local (clean, 978dfa2):**
    - D-030 confirmatory `results/20261207-0212_patchingconfirmatory_qwen3.5-2b-base_d030` (C1-C4 all confirmed);
    - `results/20261207-0213_patchinganalysis_qwen3.5-2b-base_patching-analysis-test`.
  - **Figures made:** `patching`, `patching_summary_test`, `steering`.
- **Preemptions (~07:58 UTC):** the preemptible CPU jobs were restarting from scratch (13 three times, 11 twice, 10 once). 11 and 13 were cancelled and resubmitted on the non-preemptible `--cpu --long`: 13 `fc-01M97R6S8R6QM8DAMRVJ6TGWVX`, 11 `fc-01M97R6VFF28XQCAV08NN0S2BA`. 10's retry (`…0658_ctxgeom_…-4a04db`) was left running. Run dirs with status failed / no end from preempted attempts are not results.
- **Local 9B chain (clean, 978dfa2):**
  - step 1 `results/20261207-0229_exp1_qwen3.5-9b-base_analysis-9b` (test rho 0.405 [0.260, 0.530], state 20);
  - step 2 `results/20261207-0243_exp1p2_qwen3.5-9b-base_p2` (order effect +0.355 [0.326, 0.382]);
  - step 3 `results/20261207-0246_exp1prompt_qwen3.5-9b-base_prompt-level`;
  - step 4 `results/20261207-0252_exp1order_qwen3.5-9b-base_order`;
  - step 6 `results/20261207-0256_exp1promptpred_qwen3.5-9b-base_prompt-predictor-9b`;
  - step 5 waits for 14.
- **BATCH COMPLETE (2026-12-07):**
  - **Jobs 10-14:** 10 `…0658_ctxgeom_…-4a04db`, 11 `…0759_ctxgeom_…-c67b81` (long), 12 `…0604_ctxgeom_…-874c14`, 13 `…0759_readoutalign_qwen3.5-9b-base_ridge-all-3966a7` (long), 14 `…1422_readoutalign_qwen3.5-9b-base_ridge-all-03588b` (long, `fc-01M98E4R9W54A9FR252PV9NEEH`).
  - All results pulled. The Modal app was stopped (`modal app stop`, the student's request): no containers left.
  - **Local:**
    - 9B chain step 5 `results/20261207-0929_exp1gap_qwen3.5-9b-base_gap`;
    - 9B observer test `results/20261207-0931_exp1observer_qwen3.5-9b-base_observer-test-9b`.
  - **Figures:** `readout_bottleneck` (both models), `context_geometry_exp1/exp2`.
  - The stash was popped and everything committed. Results are in DECISIONS D-030, D-031, D-035, D-037.
  - **Next deploy:** a new `modal deploy` is needed, because the app is stopped.
- **Uncommitted on purpose:** a figure-code change is in `git stash` ("observer figure: test fixed-context calibration"). Committing moves HEAD off the deployed 978dfa2, and `submit` would then refuse job 14. Pop the stash and commit once 14 is submitted.

**Before anything runs:**
1. ~~Commit~~ done 2026-12-05 (`0bddca9`).
2. ~~D-030 sign-off~~ done 2026-12-05: `frozen: true`, committed. (D-031 approved
   2026-12-02.) No deployment until the student says so (2026-12-05).
3. ~~D-033 reruns~~ done 2026-12-05 (below). Before job 5, upload the corrected theory run to
   the results volume: `MODAL_PROFILE=yravipati uv run --group remote modal volume put neuro240-results results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix /20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`.
4. **Deploy** from the clean, committed tree:
   `MODAL_PROFILE=yravipati uv run --group remote modal deploy scripts/modal_app.py`.

**GPU jobs** (each `MODAL_PROFILE=yravipati uv run --group remote modal run scripts/modal_app.py::submit [--large] --cmd "<command>"`):

| # | What | Command | GPU, rough time |
|---|---|---|---|
| 1 | D-030 Exp 1 (C1, C2) | `scripts/run_patching.py --design exp1-order --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_orderpairs_test.jsonl --exp1-windows query_item:5-14` | A10G, ~22-25 min |
| 2 | D-030 Exp 2 (C3, C4) | `scripts/run_patching.py --design exp2 --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp2_fixedctx_test.jsonl` | A10G, ~3-5 min |
| 3 | 9B on test with states (P1/P2 replication; D-035 readout) | `scripts/run_behavior.py --config configs/runs/exp1_main_test_9b-base.yaml` | `--large` (A100-80GB), ~90-100 min |
| 4 | D-031 select (val) | `scripts/run_steering.py --mode select --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_val.jsonl` | A10G, ~17-30 min |
| 5 | D-031 test (after 4 and the upload in step 3 above) | `scripts/run_steering.py --mode test --model Qwen/Qwen3.5-2B-Base --prompt-set data/prompts/exp1_main_test.jsonl --direction-from results/<run 4> --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` | A10G, ~25-40 min |
| 6 | D-035 Kirsanov, Exp 1 fixed context on test | `scripts/run_behavior.py --config configs/runs/exp1_fixedctx_test_2b-base.yaml` | A10G, ~5 min |
| 7 | D-035 Kirsanov, Exp 2 fixed context on test (after D-030's freeze) | `scripts/run_behavior.py --config configs/runs/exp2_fixedctx_test_2b-base.yaml` | A10G, ~4 min |
| 8 | D-035 no-demo baseline on test | `scripts/run_behavior.py --config configs/runs/nodemo_test_2b-base.yaml` | A10G, ~1 min |

**CPU jobs on Modal** (`::submit --cpu --cmd "<command>"`; they read caches on the volume):

| # | What | Command |
|---|---|---|
| 9 | Kirsanov val rerun, Exp 1 (clustered CIs) | `scripts/run_context_geometry.py --run results/20261130-0339_exp1_qwen3.5-2b-base_fixedctx-val --nodemo results/20261130-0338_nodemo_qwen3.5-2b-base_nodemo-val` |
| 10 | Kirsanov val rerun, Exp 2 | `scripts/run_context_geometry.py --run results/20261130-0340_exp2_qwen3.5-2b-base_fixedctx-val --nodemo results/20261130-0338_nodemo_qwen3.5-2b-base_nodemo-val` |
| 11 | Kirsanov test, Exp 1 (after 6, 8) | `scripts/run_context_geometry.py --run results/<run 6> --nodemo results/<run 8>` |
| 12 | Kirsanov test, Exp 2 (after 7, 8) | `scripts/run_context_geometry.py --run results/<run 7> --nodemo results/<run 8>` |
| 13 | 9B decoder vs model, val (states) | `scripts/run_readout_alignment.py --run results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c` |
| 14 | 9B decoder vs model, test (after 3, 13) | `scripts/run_readout_alignment.py --run results/<run 3> --state-from results/<run 13>` |

**After the pull (local, no Modal):**
- D-030: `uv run python scripts/run_patching_confirmatory.py --exp1 results/<run 1> --exp2 results/<run 2>`;
  `uv run python scripts/analyze_patching.py --exp1 results/<run 1> --exp2 results/<run 2> --desc patching-analysis-test`;
  fill the `patching` manifest entry.
- D-031: read `REPORT.md` of runs 4 and 5; fill the `steering` manifest entry (select = 4, test = 5).
- 9B chain (the 9B neutral cache is local; K = `--knowledge qwen3.5-2b-base`):
  1. `uv run python scripts/run_exp1_analysis.py --model Qwen/Qwen3.5-9B-Base --behavior results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c results/<run 3> --select-split val --eval-split test --knowledge qwen3.5-2b-base`
  2. `uv run python scripts/run_exp1_p2.py --behavior results/<run 3>`
  3. `uv run python scripts/run_exp1_prompt_level.py --model Qwen/Qwen3.5-9B-Base --behavior results/<run 3> --knowledge qwen3.5-2b-base --layer-from results/20261130-1939_exp1prompt_qwen3.5-9b-base_prompt-level-ea899d`
  4. `uv run python scripts/run_exp1_order.py --behavior results/<run 3> --prompt-level results/<step 3> --exp1 results/<step 1>`
  5. `uv run python scripts/run_exp1_gap.py --order results/<step 4> --align results/<run 14>`
  6. `uv run python scripts/run_exp1_prompt_predictor.py --fit-behavior results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c --behavior results/<run 3> --theory results/<step 1> --fit-prompt-level results/20261130-1939_exp1prompt_qwen3.5-9b-base_prompt-level-ea899d --prompt-level results/<step 3> --desc prompt-predictor-9b`
     (no in-context inputs: 9B test has no demo states).
- Figures: fill `readout_bottleneck` (9B keys: align_b = run 13, align_test_b = run 14,
  gap_b = step 5), `context_geometry_exp1/exp2` (runs 11, 12), then
  `uv run python scripts/make_figures.py`.

**Smoke tests on the real model (2026-12-03 ~04:53-04:58 UTC, `modal run` from the dirty review
tree, val prompts only, juicy0785; plumbing checks, not results):**
- `results/20261203-0453_patching_qwen3.5-2b-base_exp1-order-535b9e`: `--exp1-windows
  query_item:5-14 --limit 12 --state-step 8`; the window condition runs (8 s).
- `results/20261203-0454_steering_qwen3.5-2b-base_select-79015d`: select with one shared
  direction (superseded); showed the two label sets' order directions nearly orthogonal (D-031).
- `results/20261203-0458_steering_qwen3.5-2b-base_select-274a39`: select with per-label-set
  directions, states 16-17, 800 + 300 prompts; runs end to end (37 s), damage check works.
- A Modal check that `run_patching.py` refuses a full test run before the freeze was not run
  (the permission was declined); the refusal is covered locally by
  `tests/test_patching_confirmatory.py::test_patching_runner_refuses_a_full_test_run_before_the_freeze`.

## D-037 / T-102 OBSERVER (2026-12-05; local, no Modal)
Code: `scripts/run_exp1_observer.py`, `src/icl_geometry/analysis/observer.py` (commits 456f6aa,
65e38ca). The frozen specification and criteria are in DECISIONS D-037. Local jobs run one at a
time with 2 threads (the laptop heats up).
- A first 2B fit (in-sample covariance) was stopped: leak, see D-037. Not used; it wrote no run.
- **Done 2026-12-06 (all `ok`, from clean commits):**
  - corrected 9B val analysis `results/20261205-1801_exp1_qwen3.5-9b-base_analysis-9b-val-eq1fix`;
  - fits `results/20261205-1801_exp1observer_qwen3.5-2b-base_observer-fit-2b` and `results/20261207-0036_exp1observer_qwen3.5-9b-base_observer-fit-9b`;
  - freeze, commit 8e30863;
  - 2B test, once: `results/20261207-0037_exp1observer_qwen3.5-2b-base_observer-test-2b`.

  Steps 1-5 below are done; results are in D-037.
- Local steps (status in the T-102 work log):
  1. 2B fit on val: `--mode fit --model Qwen/Qwen3.5-2B-Base --behavior results/20261130-0339_exp1_qwen3.5-2b-base_main-val --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix --fixedctx results/20261130-0339_exp1_qwen3.5-2b-base_fixedctx-val --align results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8`.
  2. 9B val analysis, corrected Eq. 1 (the old 888cd3 predates D-033): `scripts/run_exp1_analysis.py --model Qwen/Qwen3.5-9B-Base --behavior results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c --select-split val --eval-split val --knowledge qwen3.5-2b-base --desc analysis-9b-val-eq1fix`.
  3. 9B fit on val: `--mode fit --model Qwen/Qwen3.5-9B-Base --behavior results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c --theory results/<step 2>`.
  4. Freeze: `--mode freeze --fit-runs results/<step 1> results/<step 3> --new-prompts data/prompts/exp1_orders70_test.jsonl`, then commit `configs/observer_frozen.yaml` and `docs/predictions/observer_exp1_orders70_test.csv`.
  5. 2B test, once: `--mode test --model Qwen/Qwen3.5-2B-Base --behavior results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d --theory results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix --align results/20261130-1726_readoutalign_qwen3.5-2b-base_ridge-all-c8f273`.

**Needs the go on compute (add to the batch above when it is approved):**

| # | What | Command | GPU, rough time |
|---|---|---|---|
| 15 | D-037 6b: 2B on the 70-order set (built after the freeze; predictions committed) | `scripts/run_behavior.py --config configs/runs/exp1_orders70_test_2b-base.yaml` | A10G, ~5-10 min (16,800 short prompts, no states) |

Then, locally:
- **After 15:** `uv run python scripts/run_exp1_observer.py --mode test-new --model Qwen/Qwen3.5-2B-Base --behavior results/<run 15>`, then fill `observer_new` in the `observer_orders` manifest entry.
- **After job 6** (test fixed context): the calibration on test needs a test-mode rerun with `--fixedctx results/<run 6>`. The test mode is one-shot per spec, so run it as a separate, labelled evaluation: `--mode test ... --fixedctx results/<run 6> --desc observer-test-fixedctx`, and report only its calibration rows.
- **After jobs 3, 13, 14** (9B test): `--mode test --model Qwen/Qwen3.5-9B-Base --behavior results/<run 3> --theory results/<9B chain step 1> --align results/<run 14>`.

## D-033 RERUNS AND D-036 CHECKS: DONE (2026-12-05, local, clean commits 67dcfbb / d0106a0 / b6815e0)
No deployment (the student: "dont launch any deployment yet"). All runs `ok`, clean:
- Exp 1 analysis, corrected: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (state 13;
  test rho 0.398 [0.236, 0.522]; 0.419 at the frozen state 9).
- P6 settings, corrected: `results/20261205-1647_exp1seqtheory_qwen3.5-2b-base_seqtheory-full-eq1fix`
  (0.0129 [0.0093, 0.0163]).
- Order: `…1647_exp1order_…-order-eq1fix` (test), `…1651_exp1order_…-order-val-eq1fix` (val).
- Logit: `…1649_exp1logit_…-logit-eq1fix`. Human geometry: `…1644/1645_exp1human_…-eq1fix`.
  Lens geometry: `…1645/1648_exp1lensgeom_…-eq1fix`. T-023: `…1644_t023_…-eq1fix`.
- Gap: `…1654_exp1gap_…-gap-test`, `…1655_exp1gap_…-gap-val`. Prompt predictor:
  `…1652_exp1promptpred_…-prompt-predictor`. Patching analysis: `…1644_patchinganalysis_…`.
- D-036 prior checks: `…1657_exp1priorchecks_qwen3.5-2b-base_prior-checks`.
- Removed: the superseded dirty runs `20261202-1419/1428/1429/1439` and the first prior-checks run
  (`20261205-1653`, replaced after adding the label-free batch estimate).
- Figures regenerated (29 made, 5 pending on the compute batch).

## Deployments
| When (UTC) | Commit | What it holds |
|---|---|---|
| 2026-11-29 23:4x | 2426a09 | pre-T-017 banks and the midterm prompts; used only for the preflight |
| 2026-11-30 03:3x | 1e61636 | T-017 item changes (D-029), new prompt sets |
| 2026-11-30 04:5x | 7c347ee | + unique run dirs per Modal job (`ICL_RUN_SUFFIX`) |
| 2026-11-30 07:3x | be03934 | + H2 workers per reserved core, in-memory arrays; **current** |

## Done
- **Step 0:**
  - prompt sets regenerated after T-017 (main Exp 1 counts unchanged; Exp 2 identical);
  - THINGS fetched;
  - T-017 done (D-029).
- **Step 1, preflight (all passed):**
  - Neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9` (1,194 items, 71 s).
  - `results/20261129-2357_exp1_qwen3.5-2b-base_repro`: equals the midterm `20261110-1811` on
    2,000 prompts (answers 100%, max margin diff 7e-5). `fp16_overflow` is {} with demo states,
    and revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` is recorded.
  - `results/20261129-2358_exp2_qwen3.5-2b-base_main-val`: equals the midterm `20261110-1822`
    on all 8,448 prompts (max diff 9e-5). **This is V2**, the Exp 2 val run for everything below;
    its prompts are identical after T-017.
  - `results/20261129-2358_exp1_qwen3.5-2b-base_main-val-limit64`: smoke test of the main val
    config, ok.
- **Step 2 (done; all `ok`, clean 1e61636, `fp16_overflow` {}):**
  - **ND** = `results/20261130-0338_nodemo_qwen3.5-2b-base_nodemo-val` (408 prompts).
  - **V1** = `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (83,616 prompts, 1,778 s).
    Accuracy 0.608 at m = 2 and 0.879 at m = 4 (midterm 0.61 / 0.89).
  - **FX1** = `results/20261130-0339_exp1_qwen3.5-2b-base_fixedctx-val` (6,030 prompts).
  - **FX2** = `results/20261130-0340_exp2_qwen3.5-2b-base_fixedctx-val` (4,416 prompts).
  - Lens codes: `results/20261130-0340_lenscodes_qwen3.5-2b-base_neutral`.
  - Instruct neutral cache: `qwen3.5-2b/neutral_bafed9d107e9`. 9B weights are on the hf volume.

## Running (handoff 2, submitted 2026-11-30 ~04:30 UTC from 1e61636)
- **Step 3, layer A:** every command in the list below was submitted once (two needed a
  retry after a client error before the spawn).
- **H2 val rerun:** `run_exp2_h2.py --run $V2 --n-perm 2000`. Long.
- **Instruct 2B:** check_tokenization, make_lens_codes, the exp1_main_val_2b-instruct and
  nodemo_val_2b-instruct behavior runs.
- **9B:**
  - check_tokenization;
  - the timing run (500 prompts, A100-80GB);
  - run_knowledge and run_neutral (`--large`).
- At the next pull, check for duplicate run folders; there should be none.

## SECONDARY AND REPLICATION RUNS (2026-11-30 19:36–19:58 UTC, 94a75e3, all `ok`)
- **H4 rule readout, Exp 2 test.**
  Runs: `…1936_exp3readout…-jlens-c183ba`, `…-logitlens-af6863`; statistics
  `…1956_exp3readoutstats…-h4-stats-aab5f0`.
  - Decision window, explicit − random label: J-lens +0.096 [0.085, 0.107], logit lens +0.057
    [0.050, 0.063].
  - Inferred rule (main − random): J-lens −0.0003 [−0.0018, 0.0011].
  - This repeats the val pattern: a stated rule is readable, an inferred one is not.
- **H5 J-space, Exp 2 val → test:** `…1937_exp3jspace…-h5-9e7ef8`. Test AUROC of the shift
  score: J-space 0.47–0.50 against full states 0.54–0.56 (lens layers 8, 11, 13), so J-space
  doesn't beat full states.
- **Exp 1 lens geometry on test** (layers from val): `…1940_exp1lensgeom…-8650c9`. J-space ρ 0.193
  vs full 0.384, difference CI [−0.358, −0.027]. Concepts and logit variants are not different
  from full.
- **Label readout (T-046), Exp 1 test:** `…1937_exp1labelreadout…-jlens-4f7757`, `…-logitlens-4d3021`.
  On m = 2 prompts whose answer breaks the pattern, the correct label leads in the lens up to
  lens layer 13.
- **Exp 2 decoder vs model, test:** `…1937_readoutalign…-77576f`.
- **Exp 1 decoder vs model, test** (`…1726_readoutalign…-c8f273`, state 20): decoder 0.925 vs
  LLM 0.745. On m = 2 "breaks" prompts, decoder 0.866 vs LLM 0.328.
- **Order R² on test** (`…1746_exp1order…-60dc78`): order adds +0.189 [0.171, 0.209] over
  geometry; geometry adds +0.028 [0.021, 0.035] over order.
- **THINGS on test** (`…1727_exp1human…-c65074`): human geometry ρ 0.198 [−0.089, 0.431] vs the
  LLM's 0.412 [0.219, 0.563], difference −0.213 [−0.383, −0.055].
- **Template robustness (io):** P1 ρ 0.492 [0.289, 0.629]; P2 +0.649 [0.617, 0.680].
- **Val H2 with intervals** (`…1937_exp2h2…-f91cd1`):
  - query ΔSNR_cued +0.0001 [−0.0015, 0.0016], p 0.46;
  - decision selectivity +0.0161 [0.0107, 0.0214], p 0.0005.
- **Comparison models, Exp 1 val, exploratory:**
  - 9B ρ 0.341 [0.173, 0.494] at state 20 (`…1939_exp1_qwen3.5-9b-base_exploratory-888cd3`);
  - instruct 2B ρ 0.480 [0.332, 0.587] at state 14 (`…0728_exp1_qwen3.5-2b_exploratory-b6780d`);
  - prompt level for both (`…1939_exp1prompt_qwen3.5-9b-base…-ea899d`,
    `…1940_exp1prompt_qwen3.5-2b…-df2f23`).
- **Cost:** juicy0785 metered $18.91 of $30 at the end.

## CONFIRMATORY FAMILY DONE (2026-11-30 19:24 UTC): `results/20261130-1424_confirmatory_-_d023`
All checks passed (`confirmatory: true`, no problems, none missing; 7 test-split runs, all
clean, with the frozen file identical at their commits). Holm–Bonferroni over six tests,
α = 0.05:

| Test | Estimate | CI | p | Holm p | H0 rejected |
|---|---|---|---|---|---|
| P1 ρ within m | 0.384 | [0.221, 0.508] | 0.001 | 0.002 | yes |
| P2 continues − breaks (m = 2) | +0.545 | [0.522, 0.569] | 0.0001 | 0.0005 | yes |
| P3 decision selectivity | +0.0131 | [0.0076, 0.0185] | 0.0005 | 0.002 | yes |
| P4 query ΔSNR_cued, equivalence within ±0.0084 | −0.0015 | 90% [−0.0029, −0.0001] | 4e-17 | ~0 | yes |
| P5 H3 AUROC gain | +0.0009 | [−0.0002, 0.0020] | 0.062 | 0.062 | no |
| P6-B theory + order vs order | +0.0119 nats/prompt | [0.0077, 0.0156] | 0.0005 | 0.002 | yes |

**Notes:**
- **P1:** ρ by m is 0.296 at m = 2 and 0.473 at m = 4. Null 95th percentile 0.122; split-half
  0.618; ρ ceiling 0.874; 1,860 tasks.
- **P3/P4** are from the repeated run `results/20261130-1916_exp2h2_qwen3.5-2b-base_h2-95e231`
  (94a75e3; logged in D-023 as an infrastructure repeat). The first run, `…1657_exp2h2…-0d86b9`,
  was abandoned and its outputs aren't used.
- **P4's 90% CI** lies inside ±δ, but just below 0.
- **P5** used the H3 layer selected on val (7).

**Still open:**
- the 9B and instruct-2B analyses (their caches are in yravipati; run after its credit renews);
- the optional full val H2 rerun with CIs;
- the PROGRESS and report write-up.

juicy0785 metered $15.41 of its $30 credit by 19:24 UTC.

## TEST PHASE (juicy0785, 2026-11-30 16:45 UTC onwards)
- **Freeze:** δ point-estimate run `results/20261130-1645_exp2h2_qwen3.5-2b-base_h2-491ee6`;
  decision ΔSNR_cued 0.0336055, so δ = 0.00840137. Frozen in commit **2208d11**
  (`configs/confirmatory.yaml`, D-023). Later commits (f42996b: volume reload) keep the frozen
  file byte-identical.
- **Test behavior** (2208d11, clean, all `ok`, `fp16_overflow` {}):
  - **T1** `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (89,280 prompts)
  - **T2** `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae` (9,216 prompts)
  - **IO** `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b` (23,040 prompts)
- **Primary family:**
  - P1 `results/20261130-1726_exp1_qwen3.5-2b-base_analysis-c2be3d` (state 9 selected on val, as
    frozen)
  - P2 `results/20261130-1726_exp1p2_qwen3.5-2b-base_p2-1a8a17`
  - P3/P4: H2 test `results/20261130-1657_exp2h2_qwen3.5-2b-base_h2-0d86b9` (`--long`; running)
  - P5 `results/20261130-1658_exp2h3_qwen3.5-2b-base_h3-f49b0b`
  - P6-B: the first try (1731, `…seqtheory-full-ab0f8c`) failed on a stale volume view (P1's
    tasks.parquet not visible). It was resubmitted from f42996b (running).
- **Secondary:**
  - io P1 `…1706_exp1_qwen3.5-2b-base_analysis-io-fffcb5`
  - io P2 `…1706_exp1p2_qwen3.5-2b-base_p2-io-f97434`
  - prompt level `…1726_exp1prompt…-cfc547`
  - decoder vs model `…1726_readoutalign…-c8f273`
  - THINGS `…1727_exp1human…-c65074` (layer 15 from val)
  - logistic model `…1731_exp1logit…-7db3bb`
  - in-context `…1746_exp1incontext…-060837`
  - order `…1746_exp1order…-60dc78` (running)
  - robustness `…1748_exp2robust…-dc35ee` (preempted; Modal restarts it, under a new dir)
- **Integrity:** `check_integrity.py --run T2` was submitted.
- **Last step:** pull, then locally:
  `uv run python scripts/run_confirmatory.py --p1 <P1> --p2 <P2> --h2 <H2 test> --p5 <P5> --p6 <P6-B>`

## WORKSPACE SWITCH (2026-11-30 ~16:40 UTC): runs continue in `juicy0785`
- **Why:** the `yravipati` credit ran out. This month it metered $40.59 against a $30 credit
  ($10.05 billable), mostly CPU and memory: the stuck H2 job and the 3× non-preemptible CPU
  jobs. `yashwanth-ravipati` is also past its $30 this month.
- **Code (94aebf3):**
  - `--cpu` jobs run preemptible on 8 cores;
  - `--cpu --long` (16 cores, non-preemptible) is only for the H2 runs;
  - the deploy needs no environment variables any more.
- **juicy0785 holds:**
  - the deployment of 94aebf3 (clean);
  - neuro240-cache: `qwen3.5-2b-base/neutral_bafed9d107e9` and `qwen3.5-2b-base/28412d6c97ea`
    (V2 states), copied from yravipati;
  - neuro240-results: all 35 finished val runs (status ok), uploaded from the laptop;
  - neuro240-hf: empty. The 2B weights download on first use; run `download_model.py` first
    so parallel jobs don't each download.
- **Not copied:** the V1 states (`1bb706860b9d`, ~30 GB; no remaining step reads them), and the
  9B and instruct caches. Their analyses (secondary) can run in yravipati after its credit
  renews.
- **Commands:** use `MODAL_PROFILE=juicy0785` (the Makefile default now).
- **δ:** comes from a point-estimate run on V2 (`--n-boot 0 --n-perm 0 --no-jackknife`). It
  matches the full rerun's point estimate exactly. The full val rerun with CIs and the twin
  null is exploratory and optional (~2.5 h on `--long`, ~$8).

## MODAL PAUSED (user, 2026-11-30 07:39 UTC): nothing running, app stopped
The deployed app was stopped (`modal app stop`), which cancelled every running job. Nothing
runs or bills until the next deploy.

**Cancelled; their run dirs on the volume have no status, so ignore them:**
- the H2 val rerun `20261130-0728_exp2h2…-708cf8` (~10 min in);
- the H2 timing run `20261130-0723_exp2h2…-e97ea5`;
- the 9B `exp1_analysis` (`…0728_exp1_qwen3.5-9b-base_exploratory-580f88`);
- the 9B prompt level (`…-59791e`);
- the instruct prompt level (`…0729_exp1prompt_qwen3.5-2b_prompt-level-ab5506`).

Finished before the pause: the instruct `exp1_analysis`
`results/20261130-0728_exp1_qwen3.5-2b_exploratory-b6780d` (ok).

**To resume:**
1. Deploy from a clean tree (HEAD dd78bd8 or later):
   `NEURO240_CPU=16 NEURO240_NONPREEMPTIBLE=1 uv run --group remote modal deploy scripts/modal_app.py`.
2. Resubmit with `submit`:
   - `--cpu`: `run_exp2_h2.py --run results/20261129-2358_exp2_qwen3.5-2b-base_main-val --n-perm 2000`
     (~2.5 h; it gives δ);
   - the 9B `run_exp1_analysis.py` and `run_exp1_prompt_level.py`
     (`--model Qwen/Qwen3.5-9B-Base --behavior results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c --knowledge qwen3.5-2b-base`,
     the analysis with `--select-split val --eval-split val`);
   - the instruct `run_exp1_prompt_level.py`
     (`--model Qwen/Qwen3.5-2B --behavior results/20261130-0425_exp1_qwen3.5-2b_main-val --knowledge qwen3.5-2b-base`).
3. Then follow "FREEZE APPROVED" below.

## FREEZE APPROVED (student, 2026-11-30 ~07:40 UTC); waiting only for δ
**Approved choices** (exactly the freeze proposal above):
- P1 state 9.
- P6 method B, representation full, layer 9 (`select_from` null).
- δ = 0.25 × the decision-window `h2_delta_snr_cued` of the H2 val rerun
  `results/20261130-0728_exp2h2_qwen3.5-2b-base_h2-708cf8` (from be03934; ETA ~10:00 UTC).
- Also committed: dd78bd8, the confirmatory-runner fixes. Resample minimums now apply to the
  draws requested, and P6-B's theory run must be the P1 run.
- The dead H2 dirs `20261130-0421_exp2h2…`, `20261130-0712_exp2h2…-bc6057` (cancelled) and the
  timing run `20261130-0723_exp2h2…-e97ea5` are not the val rerun.

**When H2 val is done:**
1. Pull. Check `status: ok`, `n_unpaired` 0 and `n_perm` 2000 at the decision window.
2. δ = 0.25 × the decision `h2_delta_snr_cued` estimate, written with 6 significant digits.
3. Edit `configs/confirmatory.yaml`:
   - `frozen: true`;
   - `val_runs.exp1` = `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`;
   - `val_runs.exp2` = `results/20261129-2358_exp2_qwen3.5-2b-base_main-val`;
   - `p1.layer: 9`, `h2.delta: <δ>`;
   - `p6: {method: B, representation: full, layer: 9, select_from: null}`.
4. Write the freeze into D-023, with the values and the val run IDs.
5. Commit (clean tree), redeploy, and check that `GIT_ENV` shows the freeze commit with dirty 0.
6. Submit the test GPU runs: `exp1_main_test_2b-base`, `exp2_main_test_2b-base` and
   `exp1_main_test_io_2b-base` (configs/runs).

**After those, RUNBOOK §4c with `submit`**, with T1, T2 and IO the test runs:
- P1: `run_exp1_analysis.py $M --behavior $V1 $T1 --select-split val --eval-split test $K`
- P2: `run_exp1_p2.py --behavior $T1`
- P3/P4: `--cpu run_exp2_h2.py --run $T2 --n-perm 2000 --perm-positions decision --n-boot 0
  --equivalence-delta <δ> --groups-from $V2` (~1 h)
- P5: `run_exp2_h3.py --val-run $V2 --test-run $T2`
- Integrity check: `check_integrity.py --run $T2`
- **Then**, because it needs the P1 test run:
  - P6-B: `run_exp1_sequence_theory.py --fit-behavior $V1 --behavior $T1 --theory <P1 test run>`
  - secondaries with `--layer-from` / `--state-from` the val runs listed above
  - the io P1/P2
- **Finally:** pull, then locally `run_confirmatory.py --p1 … --p2 … --h2 … --p5 … --p6 …`.

## RESUMED 2026-11-30 07:07 UTC
**Everything from before the pause finished `ok`, except the first H2 val rerun.** That run was
stuck: 32 workers on 16 reserved cores reading memmapped arrays under gVisor, and no batch
finished in 2.7 h. It was cancelled with `modal app stop` (user OK), and be03934 fixed it. A
timing run on V2 (decision perms 200, jackknife) shows ~0.36 evaluations/s on the 10-layer
window, so the full val rerun takes ~2.5–3 h and the test configuration ~1 h.

**New val runs (from 7c347ee):**
- order `results/20261130-0441_exp1order_qwen3.5-2b-base_order-68e0fd`
- V1 readout `results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8`
- in-context `results/20261130-0442_exp1incontext_qwen3.5-2b-base_incontext-d43a26`
- logistic model `results/20261130-0442_exp1logit_qwen3.5-2b-base_logit-04929c`
- method B `results/20261130-0442_exp1seqtheory_qwen3.5-2b-base_seqtheory-full-d0f711`
- A + B `results/20261130-0442_exp1seqtheory_qwen3.5-2b-base_seqtheory-jspace-673947`
- 9B val `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c` (4,308 s, overflow {})
- 9B no-demo `results/20261130-0443_nodemo_qwen3.5-9b-base_nodemo-val-91286e`
- Instruct val `results/20261130-0425_exp1_qwen3.5-2b_main-val`
- 9B neutral cache `qwen3.5-9b-base/neutral_bafed9d107e9`

**Running (from be03934):**
- the H2 val rerun `run_exp2_h2.py --run $V2 --n-perm 2000` (~2.5–3 h);
- the H2 timing run (n_perm 200);
- the 9B and instruct `run_exp1_analysis` (val → val) and `run_exp1_prompt_level`.

**Freeze proposal (val, exploratory; needs the student's OK):**
- **P1:** state 9. Val ρ 0.348 [0.196, 0.474]; category-relabelling null 95th percentile 0.122;
  p 0.001; split-half 0.675, ρ ceiling 0.898.
- **P2:** val +0.524 [0.500, 0.548].
- **P6:** method **B**, representation full, layer 9. Method A loses to full states: jspace
  −0.217 [−0.360, −0.068], and no lens representation beats full. Out of fold, B's gain over
  order alone is +0.0106 nats/prompt [0.0081, 0.0131]; A + B (jspace) gives +0.0031.
- **δ:** 0.25 × the decision-window ΔSNR_cued of the H2 val rerun (pending).

## PAUSED (user, 2026-11-30 ~05:00 UTC): state at the pause
Nothing new is submitted until the user resumes. The jobs below were already on Modal and keep
running without the laptop.

**Step 3, layer A (finished, `ok`, commit 1e61636; pulled locally):**
- E1 = `results/20261130-0421_exp1_qwen3.5-2b-base_exploratory`: Exp 1 val → val, the P1
  layer choice.
- PL = `results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level`
- P2 val = `results/20261130-0421_exp1p2_qwen3.5-2b-base_p2`
- LG = `results/20261130-0422_exp1lensgeom_qwen3.5-2b-base_lens-geometry` (method A)
- `results/20261130-0422_exp1human_qwen3.5-2b-base_human-geometry` (THINGS, T-029)
- `results/20261130-0422_readoutalign_qwen3.5-2b-base_ridge-other` (V1, train on other)
- `results/20261130-0422_readoutalign_qwen3.5-2b-base_ridge-all`: **this is the V2 (Exp 2)
  run.** The V1 ridge-all run collided with it in the same minute and was lost; it was rerun
  from 7c347ee.
- Label readout: `results/20261130-0423_exp1labelreadout_qwen3.5-2b-base_jlens` and `_logitlens`.
- Patching: `results/20261130-0424_patching_qwen3.5-2b-base_exp2` and `_exp1-order`.
- Instruct 2B: `results/20261130-0425_nodemo_qwen3.5-2b_nodemo-val`,
  `results/20261130-0426_lenscodes_qwen3.5-2b_neutral`, and the tokenization reports.
- 9B:
  - timing `results/20261130-0425_timing_qwen3.5-9b-base_timing-500`: 500 prompts in 40 s on an
    A100-80GB, so the full val run takes ~2 h;
  - knowledge `results/20261130-0426_t013_qwen3.5-9b-base_knowledge` (ok);
  - tokenization report.

**Still running at the pause** (check at the next pull):
- From 1e61636:
  - **H2 val rerun** `results/20261130-0421_exp2h2_qwen3.5-2b-base_h2`: long; gives δ.
  - Two context-geometry runs (`20261130-0422_ctxgeom…`, `20261130-0423_ctxgeom…`).
  - The instruct val run `20261130-0425_exp1_qwen3.5-2b_main-val`.
  - 9B `run_neutral`.
- From 7c347ee (run dirs end in a 6-hex suffix):
  - the V1 readout-alignment rerun;
  - `run_exp1_order` (PL + E1);
  - `run_exp1_incontext` (PL);
  - `run_exp1_sequence_theory` on E1 (method B), and on LG with `--representation jspace`
    (A + B);
  - `run_exp1_logit` (E1);
  - the 9B val runs: exp1_main_val_9b-base (~2 h, A100) and nodemo_val_9b-base.

**When resuming:**
1. Pull and check every run above for `status: ok` and no duplicates. A run dir without a
   status after its job ended means the job failed; look at its logs on modal.com.
2. Then the 9B analyses: `run_exp1_analysis.py --model Qwen/Qwen3.5-9B-Base --behavior <9B val>
   --select-split val --eval-split val --knowledge qwen3.5-2b-base`, and prompt level.
3. Do the same for the instruct run with `--model Qwen/Qwen3.5-2B`.
4. Then **handoff 4: the student reviews val and freezes D-023** (P1 layer from E1, δ from the
   H2 val rerun, the P6 method from LG vs the sequence-theory runs).

## Handoff 2 commands, as submitted (step 3, layer A)
- **Check first:** every step-2 run has `status: ok` and `fp16_overflow: {}`, and V1 has
  83,616 prompts.
- **Fill in:** V1, FX1 (exp1 fixed-context run), FX2 (exp2 fixed-context run), ND (the no-demo
  run above).
- **Exp 1 analyses** (`--cpu`):
  - `run_exp1_analysis.py $M --behavior $V1 --select-split val --eval-split val $K`
  - `run_exp1_prompt_level.py $M --behavior $V1 $K`
  - `run_exp1_p2.py --behavior $V1`
  - `run_exp1_lens_geometry.py $M --behavior $V1 $K`: method A, needs the lens codes.
  - `run_exp1_human_geometry.py $M --behavior $V1 $K`: T-029.
- **Readout and context geometry** (`--cpu`):
  - `run_readout_alignment.py --run $V1`
  - `run_readout_alignment.py --run $V1 --train-on other`
  - `run_readout_alignment.py --run $V2`
  - `run_context_geometry.py --run $FX1 --nodemo $ND`, and the same with `$FX2`.
- **GPU:**
  - `run_exp1_label_readout.py --run $V1`
  - `run_exp1_label_readout.py --run $V1 --logit-lens`
  - `run_patching.py --design exp2 $M --prompt-set data/prompts/exp2_fixedctx_val.jsonl`
  - `run_patching.py --design exp1-order $M --prompt-set data/prompts/exp1_orderpairs_val.jsonl --limit 1000`
- **H2 val rerun** (T-036, long; `--cpu`, 16 non-preemptible cores):
  `run_exp2_h2.py --run $V2 --n-perm 2000`. It gives δ = 0.25 × its decision-window
  ΔSNR_cued, and times one evaluation.
- **Instruct 2B:**
  - `check_tokenization.py --model Qwen/Qwen3.5-2B` (`--cpu`)
  - `make_lens_codes.py --model Qwen/Qwen3.5-2B`
  - `run_behavior.py --config configs/runs/exp1_main_val_2b-instruct.yaml`
  - `run_behavior.py --config configs/runs/nodemo_val_2b-instruct.yaml`
- **9B:**
  - `check_tokenization.py --model Qwen/Qwen3.5-9B-Base` (`--cpu`)
  - the timing config on `--large` (H100 and A100-80GB, via `NEURO240_GPU_LARGE` at **deploy**
    time)
  - then `run_knowledge.py` and `run_neutral.py` with `--model Qwen/Qwen3.5-9B-Base` (`--large`)

## Then
- **Handoff 3 (layer B):**
  - `run_exp1_order.py --behavior $V1 --prompt-level <PL> --exp1 <E1>`
  - `run_exp1_incontext.py --run $V1 --neutral-prompt-level <PL>`
  - `run_exp1_sequence_theory.py --behavior $V1 --theory <E1>` (method B)
  - the same with `--theory <lens-geometry run> --representation jspace` (A + B)
  - `run_exp1_logit.py --behavior $V1 --theory <E1>`
  - the 9B behavior runs
- **Handoff 4 (the student):**
  1. Review val.
  2. **Freeze:** fill `configs/confirmatory.yaml`, set `frozen: true`, write D-023.
  3. Commit and redeploy.
  4. Submit the test behavior runs (exp1 test, exp2 test, io).
- **Handoffs 5–7:** RUNBOOK §4c with `submit`; then `run_confirmatory.py` locally after a pull.

## Notes
- `exp1_prelim_val` regenerates differently after T-017, so the repro check only holds for
  deployment 2426a09.
- **Throughput:** 2,000 prompts with states took 46 s on an A10G, and Exp 2 val took 167 s
  (midterm: 288 s).
- **Cost note:** the CPU functions are non-preemptible, billed at 3× the CPU rate (about
  $3/h at 16 cores). Short analyses cost cents; each H2 run is a few hours.

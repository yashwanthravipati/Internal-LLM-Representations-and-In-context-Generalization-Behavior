# Runbook: running the experiments

Everything below is runnable now. Each stage writes a `results/<run_id>/` directory with its
resolved `config.yaml` and `metadata.json` (git commit, package versions, device, timings).
Run the stages in order. A stage marked **decision** needs the student's sign-off before
moving on.

## 0. Environment

```bash
uv sync                      # Python >= 3.11; torch, transformers, jlens @ 581d398
uv run pytest -m "not slow"  # fast unit tests (no model weights needed)
uv run pytest                # all tests, incl. model/lens tests (downloads ~2 GB on first use)
```

**Device.** Run outside the Claude Code sandbox to use the Apple GPU (`device: auto` picks MPS,
`dtype: auto` = float32 everywhere, D-017). Check speed first:

```bash
uv run python scripts/smoke_test.py --model Qwen/Qwen3.5-2B-Base --device mps
```

On CPU, Qwen3.5 forward passes rely on the exact conv patch in
`src/icl_geometry/models/fast_kernels.py` (applied automatically). Expected CPU throughput is
~2 prompts/s for 2B-Base (`docs/COMPUTE.md`).

## 0b. Running on Modal (the default for model stages; T-008, D-017)

Model stages run on a Modal cloud GPU, not the laptop. The laptop only launches the job and
receives its outputs.

**One-time setup** (in your own terminal, not the agent sandbox; it opens a browser):

```bash
uv sync --group remote
uv run --group remote modal token new
```

**Workspace.** Runs go to the Modal workspace `yravipati` (since 2026-11-29; the Makefile pins
`MODAL_PROFILE=yravipati`, and it is also the active profile). The earlier workspace
`yashwanth-ravipati` keeps the November volumes; switch with
`uv run --group remote modal profile activate <name>`. A new workspace starts with empty
volumes, so the first launches rebuild what the plan reads (the 2B neutral cache and the Exp 2
val activations, each checked against the midterm): §4b, step 1.

**Run a stage.** Use the same script and arguments as below, prefixed with `make remote`:

```bash
make remote CMD="scripts/smoke_test.py --model Qwen/Qwen3.5-2B-Base --device cuda"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_main_val_2b-base.yaml"
make remote-cpu CMD="scripts/run_exp2_h2.py --run results/<exp2 test run>"   # cache analysis
make remote DETACH=1 CMD="..."   # survives closing the laptop, not a dropped connection
make remote-large CMD="..."      # Qwen3.5-9B-Base in float32: A100-80GB (NEURO240_GPU_LARGE)
```

**Long jobs** (hours, e.g. H2 on a full cache): a `modal run` client that loses its connection
gets the job cancelled, even with `DETACH=1`. Deploy once, then submit; the job runs with no
client attached, and `make remote-pull` fetches its outputs later. Redeploy after changing code.

```bash
uv run --group remote modal deploy scripts/modal_app.py
uv run --group remote modal run scripts/modal_app.py::submit --cpu --cmd "scripts/<x>.py ..."
uv run --group remote modal run scripts/modal_app.py::submit --cpu --long --cmd "scripts/run_exp2_h2.py ..."
```

`--cpu` runs on 8 preemptible cores (a preempted short analysis just reruns). `--cpu --long`
runs on 16 non-preemptible cores, which Modal bills at 3× for CPU and memory, so use it only for
jobs of hours (the H2 runs). Modal also bills CPU used above the reservation, so a job must not
start more workers than its cores (`ICL_N_CPUS`; 2026-11-30: an H2 run with 32 workers on 16
cores cost ~$15 and finished nothing).

| Stage | Where |
|---|---|
| `make_prompts.py`, `make_figures.py`, `validate_theory_synthetic.py`, tests | local (seconds, no model) |
| `check_tokenization.py` | `remote-cpu` (tokenizer only) |
| `run_knowledge.py`, `run_behavior.py`, `run_neutral.py`, `smoke_test.py`, `jlens_sanity.py`, `run_exp3_readout.py`, `run_exp3_jspace.py`, `run_exp1_label_readout.py`, `make_lens_codes.py`, `run_patching.py` | `remote` (GPU); `remote-large` for 9B-Base |
| `neutral_sanity.py`, `validate_theory_neutral.py`, `analyze_pilot.py`, `check_integrity.py`, `run_exp1_analysis.py`, `run_exp1_prompt_level.py`, `run_exp1_incontext.py`, `run_readout_alignment.py`, `run_context_geometry.py`, `run_exp1_lens_geometry.py`, `run_exp1_sequence_theory.py`, `run_exp1_human_geometry.py`, `run_exp1_logit.py`, `run_exp1_p2.py`, `run_exp2_*.py`, `run_exp3_readout_stats.py`, `download_model.py` | `remote-cpu` (they read caches or runs on the volumes) |

- **What gets uploaded:** each launch uploads `src/`, `scripts/`, `configs/`, `data/items/`,
  `data/prompts/` and `data/external/` from your working tree. Make prompt sets (and fetch the
  THINGS files) locally first.
- **What comes back:** after the run, new files in `results/` are pulled back. So are files the
  run wrote elsewhere, such as `data/items/knowledge_<model>.parquet`. Activation caches
  (`data/cache/`) stay on the `neuro240-cache` volume; fetch one with
  `uv run --group remote modal volume get neuro240-cache <path> data/cache/`.
- **Runs on the volume:** runs made only on the laptop aren't on the volume, so remote analysis
  can't see them.
- **GPU and cost:** the GPU is an A10G by default, the GPU of every main-model run so far; set
  `NEURO240_GPU` to change it (not for runs that feed an analysis with existing runs). Billing
  is per second while a container runs, and the timeout is 6 h per launch.
- **Traceability:** `metadata.json` records the GPU and your checkout's git commit and dirty flag.
  Commit before main runs, so the recorded commit is the code that ran.
- **Don't mix devices:** keep all runs that feed one analysis on the same device and dtype
  (D-017). Everything runs in float32.

## 1. Items, tokenization, knowledge filter (Phase 1)

```bash
uv run python scripts/build_item_banks.py          # data/items/*.csv (already built)
uv run python scripts/validate_items.py            # results/item_bank_report.md
uv run python scripts/check_tokenization.py --model Qwen/Qwen3.5-2B-Base
uv run python scripts/run_knowledge.py --model Qwen/Qwen3.5-2B-Base   # T-013 (~25k short seqs)
```

**Decision (T-010/T-011):** domains (D-007) and an item spot-check.

## 2. Pilot (T-016, validation split only)

```bash
for p in exp2_pilot_arrow exp2_pilot_io exp1_pilot_arrow exp1_pilot_io; do
  uv run python scripts/make_prompts.py --config configs/prompts/$p.yaml
  uv run python scripts/run_behavior.py --config configs/runs/pilot_${p}_2b-base.yaml
done
uv run python scripts/analyze_pilot.py             # results/pilot/REPORT.md
```

**Decision (D-010):** template (`arrow` vs `io`), m grid, label sets, domains, main model.
Update `configs/prompts/exp{1,2}_main_*.yaml` to match.

## 3. Neutral representations (T-021)

```bash
uv run python scripts/run_neutral.py --model Qwen/Qwen3.5-2B-Base
uv run python scripts/neutral_sanity.py --model Qwen/Qwen3.5-2B-Base   # results/neutral_reps/
```

**Decision (D-011, D-012):** carrier averaging and outlier handling (re-check the top-1
variance share on 2B-Base).

Theory check on the real geometry (T-023; reads the cache only, ~30 s):

```bash
uv run python scripts/validate_theory_neutral.py --model Qwen/Qwen3.5-2B-Base
```

## 4. Experiment 1 (T-024, the MVP)

Lock the primary metrics first (D-005 → accepted).

```bash
for sp in val test; do
  uv run python scripts/make_prompts.py --config configs/prompts/exp1_main_$sp.yaml
  uv run python scripts/run_behavior.py --config configs/runs/exp1_main_${sp}_2b-base.yaml
done
uv run python scripts/run_exp1_analysis.py --model Qwen/Qwen3.5-2B-Base \
    --behavior results/<exp1 val run> results/<exp1 test run> \
    --select-split val --eval-split test --knowledge qwen3.5-2b-base   # as the prompt sets
```

Exploratory variant on validation behavior only: `--select-split val --eval-split val` (the
report is labelled EXPLORATORY).

Prompt-level test (T-025, exploratory): a prototype learner on each prompt's own demos.

```bash
uv run python scripts/run_exp1_prompt_level.py --model Qwen/Qwen3.5-2B-Base \
    --behavior results/<exp1 behavior run> --knowledge qwen3.5-2b-base
```

Demo-order effects and the gap (T-026, exploratory; no model, runs locally from the saved
outputs of the three runs it names):

```bash
uv run python scripts/run_exp1_order.py --behavior results/<exp1 behavior run> \
    --prompt-level results/<T-025 run on it> --exp1 results/<Exp 1 analysis run on it>
```

The D-023 P2 statistic alone, from behavior only (nothing chosen on the data):
`run_exp1_p2.py --behavior results/<exp1 behavior run>`. The full sequence for the current
design, with what runs where, is §4b.

## 4b. The run plan: val, then test (D-022 to D-028)

Order matters. The Modal workspace `yravipati` started empty, and remote analyses see only runs
on its results volume (local `results/` is never uploaded), so each step reads only what an
earlier step wrote there. Ask before every paid step (all but step 0).

**Step 0, local, no model.** Make the prompt sets and fetch THINGS, then commit: the dirty flag
covers `src`, `scripts`, `configs`, `pyproject.toml`, `uv.lock` and tracked `data/items`, and a
test run must record `dirty: false` (D-023).

```bash
for c in exp1_main_val exp1_main_test exp1_main_test_io exp1_fixedctx_val exp1_orderpairs_val \
         exp2_main_val exp2_main_test exp2_fixedctx_val nodemo_val; do
  uv run python scripts/make_prompts.py --config configs/prompts/$c.yaml
done
uv run python scripts/fetch_things.py        # T-029; uploaded with data/external on each launch
```

**Step 1, preflight** (minutes, under $1). Each comparison must print `OK`. The repro run also
writes about 1 GB of streamed states, the first test of the cache writer on a Modal volume and
the first run to store demo states at token 0 (the attention sink): its `metadata.json` must show
`"fp16_overflow": {}` and a non-null `model_revisions` entry before the main val run. If
anything overflowed, set `cache_dtype: float32` in the states configs (double the cache size).

```bash
make remote CMD="scripts/run_neutral.py --model Qwen/Qwen3.5-2B-Base"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_repro_2b-base.yaml"
uv run python scripts/compare_behavior.py results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val \
    results/<repro run>
make remote CMD="scripts/run_behavior.py --config configs/runs/exp2_main_val_2b-base.yaml"
uv run python scripts/compare_behavior.py results/20261110-1822_exp2_qwen3.5-2b-base_main-val \
    results/<new exp2 val run>
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_main_val_2b-base.yaml --limit 64"
```

**Step 2, 2B val runs** (about 1 h of A10G). The main val run (83,616 prompts; query, decision
and demo-item states, ~30 GB on the cache volume) feeds every Exp 1 analysis.

```bash
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_main_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_fixedctx_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp2_fixedctx_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/nodemo_val_2b-base.yaml"
make remote CMD="scripts/make_lens_codes.py --model Qwen/Qwen3.5-2B-Base"
```

**Step 3, val analyses** (Modal CPU next to the caches; exploratory). They fix every layer,
state and method that D-023 freezes. With `V1=results/<exp1 main val run>` and
`V2=results/<exp2 main val run>`:

```bash
K="--knowledge qwen3.5-2b-base"; M="--model Qwen/Qwen3.5-2B-Base"
make remote-cpu CMD="scripts/run_exp1_analysis.py $M --behavior $V1 --select-split val --eval-split val $K"
make remote-cpu CMD="scripts/run_exp1_prompt_level.py $M --behavior $V1 $K"
make remote-cpu CMD="scripts/run_exp1_p2.py --behavior $V1"
make remote-cpu CMD="scripts/run_exp1_order.py --behavior $V1 --prompt-level results/<prompt level> \
    --exp1 results/<Exp 1 analysis>"
make remote-cpu CMD="scripts/run_exp1_incontext.py --run $V1 --neutral-prompt-level results/<prompt level>"
make remote-cpu CMD="scripts/run_readout_alignment.py --run $V1"
make remote-cpu CMD="scripts/run_readout_alignment.py --run $V1 --train-on other"
make remote-cpu CMD="scripts/run_readout_alignment.py --run $V2"
make remote-cpu CMD="scripts/run_context_geometry.py --run results/<fixed-context run> \
    --nodemo results/<no-demo run>"
make remote-cpu CMD="scripts/run_exp1_lens_geometry.py $M --behavior $V1 $K"         # method A
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --behavior $V1 --theory results/<Exp 1 analysis>"  # B
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --behavior $V1 \
    --theory results/<lens-geometry run> --representation jspace"                     # A + B
make remote-cpu CMD="scripts/run_exp1_human_geometry.py $M --behavior $V1 $K"         # T-029
make remote-cpu CMD="scripts/run_exp1_logit.py --behavior $V1 --theory results/<Exp 1 analysis>"  # T-100
make remote CMD="scripts/run_exp1_label_readout.py --run $V1"                         # J-lens
make remote CMD="scripts/run_exp1_label_readout.py --run $V1 --logit-lens"
make remote CMD="scripts/run_patching.py --design exp2 $M \
    --prompt-set data/prompts/exp2_fixedctx_val.jsonl"                                # T-044
make remote CMD="scripts/run_patching.py --design exp1-order $M \
    --prompt-set data/prompts/exp1_orderpairs_val.jsonl --limit 1000"                # ~20 min
```

Then the T-036 val rerun of H2 on the rebuilt cache, as a submitted job (long; see §0b). It
prints the time of one evaluation, which sizes the test run, and gives P4's margin:
δ = 0.25 × its decision-window ΔSNR_cued.

```bash
uv run --group remote modal deploy scripts/modal_app.py
uv run --group remote modal run scripts/modal_app.py::submit --cpu --long \
    --cmd "scripts/run_exp2_h2.py --run $V2 --n-perm 2000"
```

**Freeze** (no model): fill in every `null` of `configs/confirmatory.yaml` from the val runs
(the val behavior runs, P1's layer, δ, P6's one method with its representation and layer, and
for method A the val lens-geometry run), set `frozen: true`, write the same choices and the
commit into D-023, and commit. Every test run must start from a clean tree at or after that
commit: `run_confirmatory.py` reads the frozen file from the commit the test runs recorded and
refuses anything that differs from it.

**Comparison models** (secondary replications, D-025, T-051). Instruction-tuned 2B (A10G):
`check_tokenization.py`, `run_neutral.py` and `make_lens_codes.py` with `--model Qwen/Qwen3.5-2B`,
then `run_behavior.py` with `configs/runs/exp1_main_val_2b-instruct.yaml` and
`nodemo_val_2b-instruct.yaml`. 9B-Base (`make remote-large`, float32 on an 80 GB GPU): download
the weights on a CPU container, time 500 prompts on each GPU type, then run:

```bash
make remote-cpu CMD="scripts/download_model.py --model Qwen/Qwen3.5-9B-Base"
NEURO240_GPU_LARGE=H100 make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_timing_9b-base.yaml"
NEURO240_GPU_LARGE=A100-80GB make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_timing_9b-base.yaml"
make remote-cpu CMD="scripts/check_tokenization.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_knowledge.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_neutral.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_main_val_9b-base.yaml"
make remote-large CMD="scripts/run_behavior.py --config configs/runs/nodemo_val_9b-base.yaml"
```

Then the Exp 1 analyses (`run_exp1_analysis.py`, `run_exp1_prompt_level.py`, with
`--knowledge qwen3.5-2b-base` because the prompt sets are 2B-filtered) and the gap analyses
above on the 9B runs. Cache sizes, states streamed to the cache volume during the forward pass:
2B val ~30 GB, 2B test ~33 GB, 9B val ~80 GB (demo states every 2nd layer).

## 4c. Test runs and the confirmatory family (D-023, D-028)

Only after the freeze. With `T1=results/<exp1 main test run>`, `T2=results/<exp2 main test run>`:

```bash
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_main_test_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp2_main_test_2b-base.yaml"
make remote-cpu CMD="scripts/check_integrity.py --run $T2"
make remote-cpu CMD="scripts/run_exp1_analysis.py $M --behavior $V1 $T1 \
    --select-split val --eval-split test $K"                                         # P1
make remote-cpu CMD="scripts/run_exp1_p2.py --behavior $T1"                          # P2
uv run --group remote modal run scripts/modal_app.py::submit --cpu --long \
    --cmd "scripts/run_exp2_h2.py --run $T2 --n-perm 2000 --perm-positions decision --n-boot 0 \
           --equivalence-delta <δ from val> --groups-from $V2"                       # P3, P4
make remote-cpu CMD="scripts/run_exp2_h3.py --val-run $V2 --test-run $T2"           # P5
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --fit-behavior $V1 --behavior $T1 \
    --theory results/<P1 run>"                                                       # P6-B
make remote-pull
uv run python scripts/run_confirmatory.py --p1 results/<P1 run> --p2 results/<P2 run> \
    --h2 results/<H2 test run> --p5 results/<H3 run> --p6 results/<P6 run>
```

If the frozen P6 method is A instead: `run_exp1_lens_geometry.py $M --behavior $T1 $K
--select-from <val lens-geometry run>`, then `--p6 <that run>` (the representation comes from
the frozen file). Run only the frozen method on test. `run_confirmatory.py` refuses inputs that
are not the frozen test analysis and says why; `--dry-run` reports anyway, marked NOT
CONFIRMATORY (`--frozen <file>` supplies the choices for a dry run before the freeze). A
missing test counts as p = 1 (Holm over all six).

**Secondary analyses on test**, with every layer and state from val (D-023):

```bash
make remote-cpu CMD="scripts/run_exp1_prompt_level.py $M --behavior $T1 $K --layer-from results/<val prompt level>"
make remote-cpu CMD="scripts/run_exp1_incontext.py --run $T1 --state-from results/<val incontext> \
    --neutral-prompt-level results/<test prompt level>"
make remote-cpu CMD="scripts/run_readout_alignment.py --run $T1 --state-from results/<val readout>"
make remote-cpu CMD="scripts/run_exp1_logit.py --behavior $T1 --theory results/<P1 run>"
make remote-cpu CMD="scripts/run_exp2_robustness.py --val-run $V2 --test-run $T2 --window-step 2"
```

Template robustness (T-101): `run_behavior.py` with `configs/runs/exp1_main_test_io_2b-base.yaml`
(~6 min), then P1 (`--behavior $V1 <io run>`, with `--select-split val --eval-split test`) and
P2 (`run_exp1_p2.py --behavior <io run>`).

## 5. Experiment 2 (T-030, T-032, T-033)

The model stages run on Modal; the analyses run next to the caches (`remote-cpu`, or a
submitted job for H2, whose permutations and jackknife take hours). The val run is part of
§4b step 1; the test run comes after the freeze (§4c).

```bash
make remote CMD="scripts/run_behavior.py --config configs/runs/exp2_main_test_2b-base.yaml"
make remote-cpu CMD="scripts/check_integrity.py --run results/<exp2 test run>"
uv run --group remote modal run scripts/modal_app.py::submit --cpu --long \
    --cmd "scripts/run_exp2_h2.py --run results/<exp2 test run> --n-perm 2000 \
           --perm-positions decision --n-boot 0 --equivalence-delta <δ from val> \
           --groups-from results/<exp2 val run>"                                    # P3, P4
make remote-cpu CMD="scripts/run_exp2_h2_label_control.py --run results/<exp2 test run>"  # H2 minus label
make remote-cpu CMD="scripts/run_exp2_h3.py --val-run results/<val> --test-run results/<test>"  # H3, P5
make remote-cpu CMD="scripts/run_exp2_robustness.py --val-run results/<val> \
    --test-run results/<test> --window-step 2"                                      # T-034
```

The robustness table (`ROBUSTNESS.md`) classifies each claim × variation as holds / weakens /
fails / n/a (D-015), with jackknife intervals for the H2 claims over the D-021 windows (D-028).
A second model size needs its own Exp 2 runs.

Activation caches: ~2 GB per Exp 2 split for 2B-Base (on the `neuro240-cache` volume).

## 6. Experiment 3: Jacobian lens (T-041, T-042, T-043)

```bash
uv run python scripts/run_exp3_readout.py --run results/<exp2 test run>               # H4
uv run python scripts/run_exp3_readout.py --run results/<exp2 test run> --logit-lens  # baseline
uv run python scripts/run_exp3_readout_stats.py --runs results/<J-lens run> results/<logit run>  # CIs
uv run python scripts/run_exp3_jspace.py --val-run results/<val> --test-run results/<test>  # H5
```

`run_exp3_jspace.py` runs gradient pursuit (k = 25) over an 8k-word concept vocabulary at 3
middle layers by default. This is GPU-sized work; on CPU, use `--max-prompts` and
`--vocab-size` to subsample.

## 7. Figures (T-060, no model)

Fill in the run paths in `figures/manifest.yaml`, then:

```bash
uv run python scripts/make_figures.py     # figures/<name>.png + .pdf + .source.json
```

`make help` lists Makefile shortcuts for every stage.

## Smoke test of the whole pipeline (minutes, dev model)

```bash
for sp in val test; do
  uv run python scripts/make_prompts.py --config configs/prompts/smoke_exp2_$sp.yaml
  uv run python scripts/run_behavior.py --config configs/runs/smoke_exp2_$sp.yaml
done
V=results/<smoke val run>; T=results/<smoke test run>
uv run python scripts/check_integrity.py --run $V
uv run python scripts/run_exp2_h2.py --run $V --layer-step 4
uv run python scripts/run_exp2_h3.py --val-run $V --test-run $T --n-boot 100
uv run python scripts/run_exp3_readout.py --run $V --limit 40 --layer-step 4
uv run python scripts/run_exp3_jspace.py --val-run $V --test-run $T --max-prompts 150 \
    --vocab-size 2000 --n-random 2 --n-boot 50 --layers 10
```

Smoke outputs check the plumbing only. They are not results.

## Script index

| Stage | Script | Ticket |
|---|---|---|
| Model check | `scripts/smoke_test.py` | T-003 |
| Lens check | `scripts/jlens_sanity.py` | T-004 |
| Theory validation | `scripts/validate_theory_synthetic.py` | T-022/T-023 |
| Item banks | `scripts/build_item_banks.py`, `scripts/validate_items.py` | T-011 |
| Tokenization | `scripts/check_tokenization.py` | T-012 |
| Knowledge filter | `scripts/run_knowledge.py` | T-013 |
| Prompts | `scripts/make_prompts.py` | T-014 |
| Behavior + activations | `scripts/run_behavior.py`, `scripts/check_integrity.py` | T-015/T-020/T-030 |
| Pilot report | `scripts/analyze_pilot.py` | T-016 |
| Neutral reps | `scripts/run_neutral.py`, `scripts/neutral_sanity.py` | T-021 |
| Exp 1 | `scripts/run_exp1_analysis.py`, `scripts/run_exp1_prompt_level.py`, `scripts/run_exp1_order.py` | T-024/T-025/T-026 |
| Exp 1 gap: in-context learners, decoder vs model, context geometry, label readout | `scripts/run_exp1_incontext.py`, `scripts/run_readout_alignment.py`, `scripts/run_context_geometry.py`, `scripts/run_exp1_label_readout.py` | T-027/T-046 |
| Better predictors: lens geometry (A), sequence prior (B) | `scripts/make_lens_codes.py`, `scripts/run_exp1_lens_geometry.py`, `scripts/run_exp1_sequence_theory.py` | T-047/T-028 |
| Causal patching | `scripts/run_patching.py` | T-044 |
| Human geometry (THINGS), clustered logistic model | `scripts/fetch_things.py`, `scripts/run_exp1_human_geometry.py`, `scripts/run_exp1_logit.py` | T-029/T-100 |
| P2 alone, confirmatory family | `scripts/run_exp1_p2.py`, `scripts/run_confirmatory.py` | T-026/D-023 |
| Behavior comparison (preflight) | `scripts/compare_behavior.py` | D-026/D-028 |
| Exp 2 | `scripts/run_exp2_h2.py`, `scripts/run_exp2_h2_label_control.py`, `scripts/run_exp2_h3.py` | T-032/T-033 |
| Exp 3 | `scripts/run_exp3_readout.py`, `scripts/run_exp3_readout_stats.py`, `scripts/run_exp3_jspace.py` | T-041/T-042/T-043 |
| Remote runs | `scripts/modal_app.py`, `scripts/download_model.py` | T-008/T-051 |
| Theory on neutral reps | `scripts/validate_theory_neutral.py` | T-023 |
| Exp 2 robustness | `scripts/run_exp2_robustness.py` | T-034 |
| Report figures | `scripts/make_figures.py` (+ `figures/manifest.yaml`) | T-060 |

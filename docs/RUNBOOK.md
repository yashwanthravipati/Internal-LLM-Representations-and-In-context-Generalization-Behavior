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
NEURO240_CPU=16 NEURO240_NONPREEMPTIBLE=1 uv run --group remote modal deploy scripts/modal_app.py
uv run --group remote modal run scripts/modal_app.py::submit --cpu --cmd "scripts/<x>.py ..."
```

| Stage | Where |
|---|---|
| `make_prompts.py`, `make_figures.py`, `validate_theory_synthetic.py`, tests | local (seconds, no model) |
| `check_tokenization.py` | `remote-cpu` (tokenizer only) |
| `run_knowledge.py`, `run_behavior.py`, `run_neutral.py`, `smoke_test.py`, `jlens_sanity.py`, `run_exp3_readout.py`, `run_exp3_jspace.py`, `run_exp1_label_readout.py`, `make_lens_codes.py` | `remote` (GPU); `remote-large` for 9B-Base |
| `neutral_sanity.py`, `validate_theory_neutral.py`, `analyze_pilot.py`, `check_integrity.py`, `run_exp1_analysis.py`, `run_exp1_prompt_level.py`, `run_exp1_incontext.py`, `run_readout_alignment.py`, `run_context_geometry.py`, `run_exp1_lens_geometry.py`, `run_exp1_sequence_theory.py`, `run_exp2_*.py`, `run_exp3_readout_stats.py`, `download_model.py` | `remote-cpu` (they read caches or runs on the volumes) |

- **What gets uploaded:** each launch uploads `src/`, `scripts/`, `configs/`, `data/items/` and
  `data/prompts/` from your working tree. Make prompt sets locally first.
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
    --select-split val --eval-split test
```

Exploratory variant on validation behavior only: `--select-split val --eval-split val` (the
report is labelled EXPLORATORY).

Prompt-level test (T-025, exploratory): a prototype learner on each prompt's own demos.

```bash
uv run python scripts/run_exp1_prompt_level.py --model Qwen/Qwen3.5-2B-Base \
    --behavior results/<exp1 behavior run>
```

Demo-order effects and the gap (T-026, exploratory; no model, runs locally from the saved
outputs of the three runs it names):

```bash
uv run python scripts/run_exp1_order.py --behavior results/<exp1 behavior run> \
    --prompt-level results/<T-025 run on it> --exp1 results/<Exp 1 analysis run on it>
```

## 4b. Explaining the Exp 1 gap (D-022; T-026, T-027, T-046, T-051; exploratory, val)

No model: the demo-order analysis (`run_exp1_order.py`, above).

**Prompt sets** (local, no model):

```bash
for c in exp1_fixedctx_val exp2_fixedctx_val nodemo_val; do
  uv run python scripts/make_prompts.py --config configs/prompts/$c.yaml
done
```

**2B runs** (Modal GPU; ask first). The states run repeats the midterm's Exp 1 val prompts
and must reproduce `20261110-1811`'s behavior:

```bash
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_states_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp1_fixedctx_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/exp2_fixedctx_val_2b-base.yaml"
make remote CMD="scripts/run_behavior.py --config configs/runs/nodemo_val_2b-base.yaml"
```

**Analyses** (Modal CPU next to the caches, except the label readout, which needs the model):

```bash
make remote-cpu CMD="scripts/run_exp1_incontext.py --run results/<states run> \
    --neutral-prompt-level results/<T-025 run>"                      # learners in context
make remote-cpu CMD="scripts/run_readout_alignment.py --run results/<states run>"  # decoder vs model
make remote-cpu CMD="scripts/run_readout_alignment.py --run results/<states run> --train-on other"
make remote-cpu CMD="scripts/run_readout_alignment.py --run results/<exp2 main-val run>"
make remote-cpu CMD="scripts/run_context_geometry.py --run results/<fixed-context run> \
    --nodemo results/<no-demo run>"                                  # in context vs no demos
make remote CMD="scripts/run_exp1_label_readout.py --run results/<states run>"   # J-lens
make remote CMD="scripts/run_exp1_label_readout.py --run results/<states run> --logit-lens"
```

**Better predictors of behavior** (D-024; develop on the fresh `exp1_main_val` run, freeze in
D-023 P6, confirm on test):

```bash
make remote CMD="scripts/make_lens_codes.py --model Qwen/Qwen3.5-2B-Base"        # A, step 1 (model)
make remote-cpu CMD="scripts/run_exp1_lens_geometry.py --model Qwen/Qwen3.5-2B-Base \
    --behavior results/<exp1 main val run> --knowledge qwen3.5-2b-base"          # A, step 2
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --behavior results/<exp1 main val run> \
    --theory results/<Exp 1 analysis run>"                                       # B
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --behavior results/<exp1 main val run> \
    --theory results/<lens-geometry run> --representation jspace"                # A + B
# confirmatory (after D-023 is frozen): fit on val, evaluate on test
make remote-cpu CMD="scripts/run_exp1_sequence_theory.py --fit-behavior results/<val run> \
    --behavior results/<test run> --theory results/<Exp 1 analysis run, val -> test>"
```

**Instruction-tuned 2B** (D-025; A10G): `check_tokenization.py`, `run_neutral.py` and
`make_lens_codes.py` with `--model Qwen/Qwen3.5-2B`, then `run_behavior.py` with
`configs/runs/exp1_main_val_2b-instruct.yaml` and `nodemo_val_2b-instruct.yaml`.

**9B-Base** (T-051; `make remote-large`, float32 on an 80 GB GPU). Download the weights on a CPU
container, time 500 prompts on each GPU type, then run:

```bash
make remote-cpu CMD="scripts/download_model.py --model Qwen/Qwen3.5-9B-Base"
NEURO240_GPU_LARGE=H100 make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_timing_9b-base.yaml"
NEURO240_GPU_LARGE=A100-80GB make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_timing_9b-base.yaml"
make remote-cpu CMD="scripts/check_tokenization.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_knowledge.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_neutral.py --model Qwen/Qwen3.5-9B-Base"
make remote-large CMD="scripts/run_behavior.py --config configs/runs/exp1_states_val_9b-base.yaml"
make remote-large CMD="scripts/run_behavior.py --config configs/runs/nodemo_val_9b-base.yaml"
```

Then the Exp 1 analyses (`run_exp1_analysis.py`, `run_exp1_prompt_level.py`, with
`--knowledge qwen3.5-2b-base` because the prompt sets are 2B-filtered) and the gap analyses
above on the 9B runs. Cache sizes: 2B states run ~14 GB, 9B ~27 GB (demo states every 2nd layer).

## 5. Experiment 2 (T-030, T-032, T-033)

```bash
for sp in val test; do
  uv run python scripts/make_prompts.py --config configs/prompts/exp2_main_$sp.yaml
  uv run python scripts/run_behavior.py --config configs/runs/exp2_main_${sp}_2b-base.yaml
  uv run python scripts/check_integrity.py --run results/<that run>
done
uv run python scripts/run_exp2_h2.py --run results/<exp2 test run>          # H2 (T-032)
uv run python scripts/run_exp2_h2_label_control.py --run results/<exp2 test run>  # H2 minus label
uv run python scripts/run_exp2_h3.py --val-run results/<val> --test-run results/<test>  # H3
uv run python scripts/run_exp2_robustness.py --val-run results/<val> --test-run results/<test>  # T-034
```

The robustness table (`ROBUSTNESS.md`) classifies each claim × variation as holds / weakens /
fails / n/a (D-015). A second model size needs its own Exp 2 runs.

Activation caches: ~2 GB per split for 2B-Base (`data/cache/`, gitignored).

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
| Exp 2 | `scripts/run_exp2_h2.py`, `scripts/run_exp2_h2_label_control.py`, `scripts/run_exp2_h3.py` | T-032/T-033 |
| Exp 3 | `scripts/run_exp3_readout.py`, `scripts/run_exp3_readout_stats.py`, `scripts/run_exp3_jspace.py` | T-041/T-042/T-043 |
| Remote runs | `scripts/modal_app.py`, `scripts/download_model.py` | T-008/T-051 |
| Theory on neutral reps | `scripts/validate_theory_neutral.py` | T-023 |
| Exp 2 robustness | `scripts/run_exp2_robustness.py` | T-034 |
| Report figures | `scripts/make_figures.py` (+ `figures/manifest.yaml`) | T-060 |

# Does representational geometry predict in-context learning in LLMs?

Final project for **NEURO240: Biological and Artificial Intelligence** (Fall 2026), course
Project 5, by Yashwanth Ravipati.

Language models can learn a categorization from a few labelled examples in the prompt:

```
banjo -> bar
forehead -> foo
cymbal -> bar
cheek -> foo
clarinet -> ?
```

A theory from neuroscience (Sorscher, Ganguli & Sompolinsky 2022, *PNAS*), validated on macaque
IT cortex and deep vision networks, predicts the few-shot error of a simple prototype learner from
the geometry of its representations. This project tests whether that theory, and
representational geometry more broadly, predicts in-context learning in a language model, and
connects each result to a neuroscience account.

## Experiments

- **Exp 1 (core).** Two categories with arbitrary labels (foo/bar, zip/zap), 2 or 4 examples per
  category, over every category pair. The theory's predicted error, computed from the model's
  representations of the items on their own, is compared with the model's error.
- **Exp 2.** Items that can be grouped two ways (mammal/bird vs domestic/wild), with the examples
  deciding which grouping applies. Do the representations shift toward the demonstrated grouping
  (Flesch et al. 2022), or does the readout select it (Mante et al. 2013)?
- **Exp 3.** Anthropic's Jacobian lens (Gurnee et al. 2026) reads out which concepts the model is
  poised to say, and tests whether geometry in the lens's "J-space" predicts better than the full
  hidden states.
- **Follow-ups.** The label-order effect, a Habit–Evidence Observer that combines a label habit
  with category evidence, state swaps (activation patching), and knockouts of model components.

The main model is **Qwen3.5-2B-Base**, with **Qwen3.5-9B-Base** for comparison. Items in the test
split are held out from every validation set, and layers and settings were chosen on validation
data only.

## Main results

Every number below, with its 95% confidence interval, run and figure, is in
[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md). Each result has one of three labels:
**pre-specified** (frozen in this repository before the test split was analysed, evaluated once,
Holm-corrected within its family), **secondary** (specified in advance, with confidence intervals
but no multiplicity correction) or **exploratory**.

- **Geometry ranks task difficulty (pre-specified).** The theory's predicted error correlates with
  the model's error per task, Spearman ρ = 0.38 [0.22, 0.51]. A bug in the formula was found and
  fixed after the freeze. With the fix, ρ = 0.40 at the layer validation now selects.
- **The label pattern drives the errors (pre-specified).** With two examples per category,
  accuracy is 54.5 points higher when the answer continues the alternating label pattern than when
  it breaks it.
- **The answer is in the hidden states (secondary).** A decoder trained on the model's own states
  is right 92.5% of the time, the model 74.5%. On prompts with two examples per category where the
  label pattern points to the wrong answer, the decoder gets 86.6% and the model 32.8%.
- **The effect lives at the readout (pre-specified).** Swapping in the answer-position state from
  a reordered prompt carries over the whole order effect (fraction 1.00), and swapping the query
  word's state carries over almost none (0.03). In Exp 2 the answer position selects the
  demonstrated grouping while the query word's representation stays put, which favours readout
  selection (Mante et al. 2013) over compression of the irrelevant dimension (Flesch et al. 2022).
  The per-prompt shift score did not predict held-out accuracy (not confirmed).
- **Jacobian lens (secondary).** A rule stated in the prompt is readable in the lens, a rule the
  model has to infer is not, and J-space geometry did not beat the full hidden states.
- **Habit–Evidence Observer (exploratory).** Adding a label habit to the category evidence
  predicts the model's accuracy per label order, r = 0.77 on new prompts with the same 70 label
  orders the observer was refit on.
- **Knockouts (pre-specified, then exploratory).** The pre-specified single component (the last
  MLP block) also carries category evidence, and knocking it out lowered accuracy. Knocking out 16
  components that carry the label habit, chosen on validation data, cut the order effect from
  0.545 to 0.207 and raised accuracy from 60.8% to 64.7%, the pattern seen when rat posterior
  parietal cortex is silenced (Akrami et al. 2018).
- **Larger model (secondary).** Qwen3.5-9B-Base shows the same link (ρ = 0.41), a smaller order
  effect (0.355) and higher accuracy (82.5% vs 74.5%).

## Software, models and data

### Language models

| Model | Role | Source |
|---|---|---|
| [Qwen/Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | main model, every experiment | Hugging Face Hub (open weights, Qwen team) |
| [Qwen/Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base) | comparison model (Exp 1 and the order analyses) | Hugging Face Hub |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | small model for development and smoke tests | Hugging Face Hub |

Models run in float32, and each run records the exact Hugging Face commit of the weights and
tokenizer. Weights download to the Hugging Face cache (`HF_HOME`) and are never committed.

### Jacobian lens

- **`jlens`**, Anthropic's Jacobian-lens code
  ([github.com/anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)), installed
  from git and pinned to commit `581d398` in `pyproject.toml`, because the package is no longer
  maintained. Our wrapper is `src/icl_geometry/lens/jlens_wrapper.py`.
- **Pre-fitted lenses** from the Hugging Face repo
  [`neuronpedia/jacobian-lens`](https://huggingface.co/neuronpedia/jacobian-lens). We use the
  plain J-lens fits (fitted on WikiText-103), not the J++ variants, for example
  `qwen3.5-2b-pt/jlens/` for Qwen3.5-2B-Base. A lens is valid only for the exact checkpoint it was
  fitted on.

### Data

- **Item banks** (`data/items/*.csv`). Category, animal, country, number and word lists, built for
  this project with an AI agent (see [AI assistance](#ai-assistance)) and checked item by item by
  an independent model-based rater (decision D-029 in [`docs/DECISIONS.md`](docs/DECISIONS.md)).
  A zero-shot knowledge filter keeps only items the model itself knows
  (`data/items/knowledge_*.parquet`).
- **THINGS human similarity data** (Hebart et al. 2019, *PLoS ONE*; Hebart et al. 2023, *eLife*).
  The 66-dimensional embedding of 1,854 concepts, learned from 4.7 million human odd-one-out
  judgements, downloaded from OSF (CC BY) by `scripts/fetch_things.py` into `data/external/`. It
  is not committed.
- **wordfreq** supplies English word frequencies (Zipf scale), used as a covariate.
- Prompt sets (`data/prompts/`) and activation caches (`data/cache/`) are generated by the
  scripts and are not committed.

### Python packages

Python ≥ 3.11 (CI uses 3.12). Versions are those locked in `uv.lock`.

| Package | Version | Used for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | any recent | environment, lockfile and running every command |
| [PyTorch](https://pytorch.org/) | 2.14.1 | running the models, forward hooks for activations, state swaps, knockouts and steering |
| [Transformers](https://huggingface.co/docs/transformers) | 5.20.2 | loading Qwen3.5 and its tokenizer |
| Accelerate, safetensors, huggingface-hub | 1.15.0, 0.8.0, 2.3.0 | weight loading and downloads of models and lenses |
| [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) | 2.5.4, 1.18.1 | the geometry (Sorscher theory, prototypes, subspaces), statistics and bootstraps |
| [pandas](https://pandas.pydata.org/), PyArrow | 3.1.0, 26.0.0 | result tables and Parquet files |
| [scikit-learn](https://scikit-learn.org/) | 1.9.1 | decoders (logistic regression), cross-validation, AUROC |
| [statsmodels](https://www.statsmodels.org/) | 0.15.0 | logistic and probit regressions, including the clustered logit |
| [Matplotlib](https://matplotlib.org/) | 3.11.2 | every figure in `figures/` |
| jlens | 0.1.0 (commit `581d398`) | the Jacobian lens |
| wordfreq | 3.1.1 | word frequencies |
| PyYAML, tqdm, tabulate | 6.0.3, 4.70.1, 0.10.0 | configs, progress bars, Markdown tables |
| [pytest](https://pytest.org/), [Ruff](https://docs.astral.sh/ruff/), ipykernel | 9.1.1, 0.17.2, 7.4.0 | tests, linting, notebooks (dev group) |
| [Modal](https://modal.com/) client | 1.6.3 | launching runs on cloud GPUs (`remote` group) |

`scripts/tickets.py`, the ticket tool, uses the Python standard library only.

### Compute

- **[Modal](https://modal.com/)** runs every model stage on cloud GPUs (decision D-017,
  [`docs/RUNBOOK.md`](docs/RUNBOOK.md) §0b). The main-model runs used NVIDIA A10G GPUs, the 9B
  model ran on A100-80GB GPUs, and long analyses ran in CPU containers. Results, activation caches
  and model weights live on Modal volumes. `scripts/modal_app.py` builds the image from `uv.lock`
  and records the git commit each run used.
- **Development** happened on an Apple Silicon MacBook (CPU, or the Apple GPU through PyTorch
  MPS). Hardware notes are in [`docs/COMPUTE.md`](docs/COMPUTE.md).
- **GitHub Actions** ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs Ruff,
  the fast tests and the ticket check on every push.

### AI assistance

[Claude Code](https://www.anthropic.com/claude-code) (Anthropic), an AI coding agent, was used
throughout the project. It wrote and tested most of the code, built the item banks, launched and
logged the runs on Modal, and kept the tickets and decision log (tickets owned by `claude`). A
separate agent instance did the item check. The research design and every scientific decision
were approved by the author, and each is recorded with its reasoning in
[`docs/DECISIONS.md`](docs/DECISIONS.md). [`CLAUDE.md`](CLAUDE.md) holds the instructions the
agent worked under, including the rules against fabricating or tuning results.

## Getting started

```bash
uv sync                                   # create .venv from pyproject.toml and uv.lock
make test                                 # fast tests, no model weights needed
make check                                # lint, fast tests and the ticket check
uv run python scripts/fetch_things.py     # THINGS data, for the human-geometry analysis
```

Model stages need a [Modal](https://modal.com/) account. The Makefile reads the Modal profile from
`MODAL_PROFILE`, so set it to your own (`make remote MODAL_PROFILE=<profile> CMD=...`). Then run
a stage remotely:

```bash
make remote CMD="scripts/run_neutral.py --model Qwen/Qwen3.5-2B-Base"
make remote-pull                          # fetch outputs of detached runs
```

The full pipeline, stage by stage, is in [`docs/RUNBOOK.md`](docs/RUNBOOK.md). `make help` lists
every shortcut. `make figures` rebuilds the figures from saved runs without a model.

Every run writes `results/<YYYYMMDD-HHMM>_<exp>_<model>_<desc>/` with its config, seed, git
commit and metadata, so every number traces back to the run that produced it.
[`results/INDEX.md`](results/INDEX.md) lists the canonical run behind each result.

## Repository guide

| Path | What |
|---|---|
| [`src/icl_geometry/`](src/icl_geometry/) | The package: `tasks/` (items, templates, prompts), `models/` (loading, activations, state swaps, knockouts, steering), `behavior/` (scoring), `geometry/` (Sorscher theory, prototypes, shift metrics), `lens/` (Jacobian lens), `analysis/` (each experiment's statistics), `plotting.py`, `io.py` (run directories) |
| [`scripts/`](scripts/) | Command-line entry points for every stage (`run_*.py`, `make_figures.py`, `modal_app.py`, `tickets.py`) |
| [`configs/`](configs/) | Run configs and the frozen pre-specified analysis plans (`confirmatory.yaml`, `patching_confirmatory.yaml`, `ablation_frozen.yaml`, `observer_*_frozen.yaml`) |
| [`data/items/`](data/items/) | Item banks, knowledge filters, token tables |
| [`results/`](results/) | Run outputs (small files only), indexed in [`results/INDEX.md`](results/INDEX.md) |
| [`figures/`](figures/) | Figures generated from the runs by `scripts/make_figures.py` |
| [`tests/`](tests/) | Unit tests, including the geometry checked against Monte Carlo on synthetic data |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Every headline result with its status, numbers, run and figure |
| [`docs/PLAN.md`](docs/PLAN.md) | The research and engineering plan |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Decision log: every design choice and why |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md), [`docs/RUNLOG.md`](docs/RUNLOG.md) | How to run each stage, and the compute log |
| [`docs/background/`](docs/background/) | Notes on the Sorscher theory, the Jacobian lens and the neuroscience connections |
| [`docs/course/`](docs/course/) | Course context and the original Project 5 brief |
| [`tickets/`](tickets/) | Ticket system ([how it works](tickets/README.md), [board](tickets/BOARD.md)) |
| [`CLAUDE.md`](CLAUDE.md), [`AGENTS.md`](AGENTS.md) | Instructions for AI agents working in the repo, and a good overview for people |

### Tickets

```bash
python3 scripts/tickets.py ready      # tickets whose dependencies are done
python3 scripts/tickets.py show T-024 # read a ticket
python3 scripts/tickets.py board      # regenerate tickets/BOARD.md
python3 scripts/tickets.py check      # validate ids, dependencies and cycles
```

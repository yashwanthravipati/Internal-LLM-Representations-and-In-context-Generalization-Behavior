# Shortcuts for docs/RUNBOOK.md. Stages that need a model say so; everything else runs on
# cached artifacts. Override MODEL / runs on the command line, e.g.
#   make exp1 VAL=results/<exp1 val run> TEST=results/<exp1 test run>
# Model stages run on Modal instead of this laptop (T-008, D-017), e.g.
#   make remote CMD="scripts/run_neutral.py --model Qwen/Qwen3.5-2B-Base"
#   make remote DETACH=1 CMD="..."   # still cancelled if the client disconnects: for long jobs,
#   deploy and submit instead (scripts/modal_app.py, docs/RUNLOG.md)

MODEL ?= Qwen/Qwen3.5-2B-Base
MANIFEST ?= figures/manifest.yaml
# the knowledge filter the prompt sets were made with (D-020)
KNOWLEDGE ?= qwen3.5-2b-base
PY := uv run python
# Modal workspace for this project's runs (D-017 update 2026-11-29; juicy0785 since 2026-11-30, when the yravipati credit ran out); override on the command line
export MODAL_PROFILE ?= juicy0785
REMOTE = uv run --group remote modal run $(if $(DETACH),--detach) scripts/modal_app.py

.PHONY: help setup test test-all lint check figures figures-smoke theory-synthetic \
        theory-neutral neutral exp1 exp2-h2 exp2-h3 exp2-robustness exp3-readout exp3-jspace \
        remote remote-large remote-cpu remote-pull

help:  ## list targets
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup:  ## install the environment (uv.lock)
	uv sync

test:  ## fast tests (no model weights)
	uv run pytest -m "not slow" -q

test-all:  ## all tests incl. model/lens tests (downloads weights)
	uv run pytest -q

lint:  ## ruff
	uv run ruff check src scripts tests

check: lint test  ## lint + fast tests + ticket consistency
	python3 scripts/tickets.py check

figures:  ## report figures from MANIFEST (default figures/manifest.yaml; no model)
	$(PY) scripts/make_figures.py --manifest $(MANIFEST)

figures-smoke:  ## plumbing check on the smoke runs -> figures/smoke/
	$(PY) scripts/make_figures.py --manifest figures/manifest_smoke.yaml

theory-synthetic:  ## T-022: theory vs Monte Carlo on synthetic manifolds (no model)
	$(PY) scripts/validate_theory_synthetic.py

theory-neutral:  ## T-023: theory vs Monte Carlo on cached neutral reps (no model)
	$(PY) scripts/validate_theory_neutral.py --model $(MODEL)

neutral:  ## T-021: neutral representations (MODEL RUN)
	$(PY) scripts/run_neutral.py --model $(MODEL)
	$(PY) scripts/neutral_sanity.py --model $(MODEL)

exp1:  ## T-024: Exp 1 analysis (needs VAL, TEST behavior runs + neutral cache)
	$(PY) scripts/run_exp1_analysis.py --model $(MODEL) --behavior $(VAL) $(TEST) \
	    --select-split val --eval-split test --knowledge $(KNOWLEDGE)

exp2-h2:  ## T-032: H2 on an Exp 2 run with cached activations (RUN=...)
	$(PY) scripts/run_exp2_h2.py --run $(RUN)

exp2-h3:  ## T-033: H3 (VAL=..., TEST=...)
	$(PY) scripts/run_exp2_h3.py --val-run $(VAL) --test-run $(TEST)

exp2-robustness:  ## T-034: robustness table (VAL=..., TEST=...)
	$(PY) scripts/run_exp2_robustness.py --val-run $(VAL) --test-run $(TEST)

exp3-readout:  ## T-041: H4 J-lens + logit-lens readout (RUN=...; MODEL RUN)
	$(PY) scripts/run_exp3_readout.py --run $(RUN)
	$(PY) scripts/run_exp3_readout.py --run $(RUN) --logit-lens

exp3-jspace:  ## T-042/T-043: H5 (VAL=..., TEST=...; MODEL RUN)
	$(PY) scripts/run_exp3_jspace.py --val-run $(VAL) --test-run $(TEST)

remote:  ## run CMD="scripts/<x>.py ..." on a Modal GPU (NEURO240_GPU=A10G default)
	$(REMOTE)::main --cmd "$(CMD)"

remote-large:  ## run CMD on a large Modal GPU (NEURO240_GPU_LARGE=A100-80GB; 9B-Base)
	$(REMOTE)::main --large --cmd "$(CMD)"

remote-cpu:  ## run CMD on a Modal CPU container (analysis on remote activation caches)
	$(REMOTE)::main --cpu --cmd "$(CMD)"

remote-pull:  ## download new outputs from Modal (after DETACH=1 runs)
	$(REMOTE)::pull

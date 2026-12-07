---
id: T-101
title: Template robustness of the Exp 1 primary results (io format)
status: review
phase: 2
priority: P1
depends_on: [T-024]
owner: claude
estimate: S
tags: [analysis, exp1, robustness]
updated: 2026-12-07
---

# T-101 — Template robustness of the Exp 1 primary results (io format)

## Context
D-026: every result so far uses the `arrow` template. A subset of the test design in the `io` format ("Input: …\nOutput: …") checks that P1 (at the layer frozen on val) and P2 do not depend on it. The theory side uses neutral representations, which do not depend on the prompt template.

## Tasks
- [x] `configs/prompts/exp1_main_test_io.yaml` (120 pairs, otherwise the exp1_main_test design: 15,360 prompts) and `configs/runs/exp1_main_test_io_2b-base.yaml` (behavior only, ~6 min of A10G).
- [ ] After the main test run: run it, then `run_exp1_analysis.py --behavior <arrow val run> <io test run> --select-split val --eval-split test` (P1 at the arrow-selected layer), `run_exp1_prompt_level.py` and `run_exp1_order.py` on the io run (P2).
- [ ] Report holds / weakens / fails against the arrow results (as in D-015).

## References
- D-015, D-023, D-026.

## Work log
- 2026-11-29 (claude): Configs written; no runs.
- 2026-12-07 (claude): Already run on 2026-11-30 (juicy0785), but this log was never updated:
  - behavior `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b` (23,040 prompts);
  - P1 `…1706_exp1_…_analysis-io-fffcb5` (0.492 at state 9, before D-033);
  - P2 `…1706_exp1p2_…_p2-io-f97434` (+0.649 [0.617, 0.680]).

  Today P1 was rerun locally with the corrected Eq. 1: `results/20261207-0939_exp1_qwen3.5-2b-base_analysis-io-eq1fix`, rho = 0.440 [0.188, 0.623], p 0.002, at the val-chosen state 13; 0.491 at state 9 (arrow: 0.398, 0.419). **Holds.**

  A duplicate io behavior run was started by mistake (relying on this stale log) and cancelled after ~2 min; it was never pulled.

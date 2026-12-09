---
id: T-049
title: Observer v2 on new prompts, observer-chosen orders, sequence parameters vs humans (D-039)
status: in-progress
phase: 4
priority: P2
depends_on: [T-048]
owner: claude
estimate: M
tags: [exploratory, observer]
updated: 2026-12-09
---

# T-049 — Observer v2 on new prompts, observer-chosen orders, sequence parameters vs humans (D-039)

## Context
These build on D-038 part B. The student's go came on 2026-12-09, including one GPU run. The three parts:
- **A:** confirm the refined observer (v2) on new prompts it has never seen;
- **B:** show the observer is useful by letting it choose demo orders;
- **C:** compare the model's fitted sequence-expectation parameters (Yu & Cohen's DBM) with human and animal values.

The design and criteria are in DECISIONS D-039.

## Tasks
- [x] New prompt set `exp1_orders70b_test` (seed 71) and run config
- [x] `scripts/run_exp1_observer_v2.py` (freeze / test); `scripts/run_exp1_order_choice.py`; figure `order_choice`; tests
- [x] Freeze v2 and its predictions (`configs/observer_v2_frozen.yaml`, `docs/predictions/observer_v2_exp1_orders70b_test.csv`)
- [ ] Commit; deploy to Modal (yravipati); one 2B behavior run on the new set; pull; stop the app
- [ ] Part A test once; part B on the new set (v2 primary, v1 secondary)
- [ ] Part C: DBM parameter profile, and a literature table of human/animal values
- [ ] Results into D-039, RESULTS_SUMMARY, results/INDEX, RUNLOG

## Acceptance criteria
- [ ] Predictions committed before the behavior run; the test is evaluated once from a clean tree
- [ ] Every human or animal value is cited from a source that was read

## Outputs
- `results/*_exp1observerv2_*`, `results/*_exp1orderchoice_*`
- `figures/order_choice.*`

## Notes & pitfalls
- Part B's evidence-aligned rule makes the model adopt the observer's own answer through the order effect. Report it as a lever, not as the model "getting better".
- The DBM α's of part C were fitted to an LLM's bias over 4-8 demo labels. Human values come from trial-by-trial behaviour, so the comparison is qualitative.

## References
- Yu & Cohen 2008
- DECISIONS D-037, D-038, D-039

## Work log
- 2026-12-09 (claude): code, the new prompt set, and the v2 freeze.
  - Part B on the first set (v1 only, data seen): `results/20261209-0136_exp1orderchoice_qwen3.5-2b-base_order-choice-v1-first-set`. The 10 most neutral orders gave +0.041 [0.024, 0.058] over all orders.

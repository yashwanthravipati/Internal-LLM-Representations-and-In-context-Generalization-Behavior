---
id: T-104
title: "Observer v3: stimulus-specific prior (D-041)"
status: review
phase: 4
priority: P2
depends_on: [T-103]
owner: claude
estimate: S
tags: [exploratory, observer]
updated: 2026-12-09
---

# T-104 — Observer v3: stimulus-specific prior (D-041)

## Context
The student asked to improve the observer after D-040, which showed that its evidence term under-predicts the model. Candidates were compared on val, and the item-lean term was the only one that helped. The design and criterion are in DECISIONS D-041.

## Tasks
- [x] Compare candidate improvements on val (leaky and exemplar evidence, interactions, prior timescale, layers, item leans)
- [x] `scripts/run_exp1_observer_v3.py` (freeze / test); tests
- [x] Freeze on val and commit
- [x] Test once on three held-out foo/bar sets; results into D-041, RESULTS_SUMMARY, results/INDEX

## Acceptance criteria
- [x] v3 is frozen and committed before the test
- [x] The test is evaluated once from a clean tree

## Outputs
- `configs/observer_v3_frozen.yaml`
- `results/*_exp1observerv3_*`

## Notes & pitfalls
- The no-demo runs are foo/bar only, so v3 covers foo/bar prompts. Zip/zap needs a tiny no-demo run (ask first).

## References
- DECISIONS D-037, D-038, D-039, D-040, D-041

## Work log
- 2026-12-09 (claude): val comparison (scratch).
  - **No help:** leaky evidence (best λ = 1), exemplar evidence (worse than the prototype), evidence × prior, a second prior timescale, extra layers.
  - **Helps:** the query item's no-demo lean, +0.0073 nats/prompt; with the demo items' summed lean, +0.0082.
- 2026-12-09 (claude): freeze ff216a8. Test once: **not confirmed**.
  - Main test +0.0028 [−0.0026, +0.0078]; the 70-order sets +0.0001 and −0.0027.
  - Post hoc: the lean still correlates 0.28 with the margin on test, but adds too little.
  - Status: review.

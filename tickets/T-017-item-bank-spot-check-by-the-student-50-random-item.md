---
id: T-017
title: Item bank spot-check by the student (50 random items)
status: todo
phase: 1
priority: P1
depends_on: [T-011]
owner: yashwanth
estimate: S
tags: [data, human]
updated: 2026-11-09
---

# T-017 — Item bank spot-check by the student (50 random items)

## Context
The item banks (T-011) were curated by an agent, with no THINGS cross-check and no second rater. Whether an item really belongs to its category, and is unambiguous, is a human judgment. This check was split out of T-011 on 2026-11-09 so that the finished build no longer holds up the tokenization, prompt and knowledge-filter tickets. **Human ticket.**

## Tasks
- [ ] Look at a seeded random sample of 50 Exp 1 items: `uv run python -c "import pandas as pd; print(pd.read_csv('data/items/categories.csv').sample(50, random_state=0).to_string())"`.
- [ ] Look at the thin Exp 2 cells in full: domestic birds (`data/items/animals.csv`) and Asia-landlocked countries (`data/items/countries.csv`).
- [ ] List any item that is wrong or ambiguous. Fix it in `scripts/build_item_banks.py` (not in the CSV), then rerun `build_item_banks.py`, `validate_items.py`, `check_tokenization.py` and `make_prompts.py`.

## Acceptance criteria
- [ ] The student has looked at the sample and the thin cells, and the Work log records what was found (including "no changes").
- [ ] If items changed: the banks, token tables and prompt sets are regenerated, and any knowledge-filter or pilot run made on the old bank is rerun or marked stale.

## Outputs
- Possibly updated `scripts/build_item_banks.py`, `data/items/*.csv`, `results/item_bank_report.md`.

## Notes & pitfalls
- Doing this before the main Exp 1 runs is cheap. Doing it after means rerunning them.
- An error rate of a few percent in the sample suggests checking the whole bank, not only the sampled rows.

## References
- T-011 Work log; D-007; `results/item_bank_report.md`

## Work log
<!-- Append dated entries: YYYY-MM-DD (who): what was done, decisions made (link docs/DECISIONS.md), where results live. -->

---
id: T-017
title: Item bank spot-check by the student (50 random items)
status: done
phase: 1
priority: P1
depends_on: [T-011]
owner: claude
estimate: S
tags: [data, human]
updated: 2026-11-29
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
- 2026-11-29 (claude): The student asked for the check to be done by an agent instead of by hand. Plan (not launched yet; the student said not to run anything until the decision updates are done): an independent agent, which did not build the banks, reviews **every** item rather than a sample of 50 — all 970 Exp 1 items against their category, and the factual Exp 2 attributes in `animals.csv` (class, domestic/wild) and `countries.csv` (continent, landlocked/coastal), with the thin cells read in full — and lists each item it judges wrong or ambiguous with a one-line reason. The student then looks only at the flagged items, and fixes go into `scripts/build_item_banks.py` as above. Limitation to state in the report: a second model-based rater, not a human one. `numbers.csv` and `words.csv` attributes are rule-based and were validated by `validate_items.py`.
- 2026-11-29 (claude): Done by an independent agent (not the bank's builder), every item rather than a sample: `results/item_check/T017_flags.md` (970 + 96 + 84 items; 2 wrong, 53 ambiguous, 74 minor). The student chose the recommended set (D-029): mouse pad and forest to low, 45 ambiguous Exp 1 items to medium (all flagged ones except stiletto, which footwear needs for m = 2), animals and countries unchanged. Applied in `scripts/build_item_banks.py`; reran `build_item_banks.py`, `validate_items.py` (hard checks pass) and `make_prompts.py` for every set. Main Exp 1 counts unchanged, Exp 2 sets identical, neutral cache hash unchanged; no token tables needed (no new or renamed items). Tests pass.

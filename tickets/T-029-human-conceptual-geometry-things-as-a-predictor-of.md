---
id: T-029
title: Human conceptual geometry (THINGS) as a predictor of in-context difficulty
status: in-progress
phase: 2
priority: P1
depends_on: [T-026]
owner: claude
estimate: M
tags: [analysis, exp1, neuro]
updated: 2026-11-29
---

# T-029 — Human conceptual geometry (THINGS) as a predictor of in-context difficulty

## Context
D-026: the strongest neuroscience link available without new data collection. The THINGS similarity embedding (Hebart et al.) places 1,854 object concepts in 66 dimensions learned from 4.7 million human odd-one-out judgements. Does the model's in-context difficulty follow human conceptual structure, and better or worse than the model's own geometry? Also: how close is the model's neutral geometry to the human one, layer by layer (RSA)?

## Tasks
- [x] Files located through the OSF API (2026-11-29): `spose_embedding_66d_sorted.txt` (osf.io/f5rn6, CC-BY-4.0), `unique_id.txt` (its row order), `concepts-metadata_things.tsv` (osf.io/jum2f, CC BY). `scripts/fetch_things.py` downloads them to `data/external/things/` (gitignored) with hashes and checks the row alignment; checked against the real files.
- [x] Coverage: 481 of 970 Exp 1 items are THINGS concepts (8 with several senses, left out); after the 2B knowledge filter 370 items, 17 categories with at least 10 items (136 pairs). No coverage for building, profession, landform.
- [x] `analysis/human_geometry.py` (loading, word matching that excludes ambiguous senses, RSA) and `scripts/run_exp1_human_geometry.py` (Eq. 1 from human vs LLM geometry on the same items and tasks, paired category bootstrap, RSA by layer; tasks table usable by method B with `--representation human --drop-missing`); tests and an end-to-end test with fake THINGS files.
- [ ] Fetch the files and run on the fresh val run (no model needed).
- [ ] Optional: THINGS-fMRI (IT cortex) as a third geometry.

## Acceptance criteria
- [ ] Human vs LLM geometry comparison with CIs on val, recorded in `results/INDEX.md`; citation and license in the report.

## Notes & pitfalls
- The comparison is on the THINGS-covered subset only; say so wherever it's reported.
- Word matching is exact (case and underscores ignored); a word naming two THINGS concepts is dropped, never guessed.

## References
- Hebart et al. 2019 (PLoS ONE), 2020 (Nat Hum Behav), 2023 (eLife); D-026.

## Work log
- 2026-11-29 (claude): Implemented; no runs.

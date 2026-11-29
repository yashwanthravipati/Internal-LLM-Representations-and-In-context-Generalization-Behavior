---
id: T-016
title: Pilot behavioral sweep & difficulty tuning
status: done
phase: 1
priority: P0
depends_on: [T-013, T-015]
owner: claude
estimate: M
tags: [behavior, pilot, milestone]
updated: 2026-11-29
---

# T-016 — Pilot behavioral sweep & difficulty tuning

## Context
Geometry can only predict behavior if behavior **varies**. If every task is at ceiling, or at chance, there is nothing to predict. This pilot checks dynamic range and fixes the final task parameters. Completing it is **milestone M1**.

## Tasks
- [ ] Run small Exp 1 and Exp 2 prompt sets on the dev and main candidate models.
- [ ] Plots:
  - accuracy vs m per task (learning curves);
  - congruent vs incongruent accuracy per Exp 2 domain and cued attribute;
  - label mass;
  - random-label control accuracy (should be at chance on rule-dependent queries);
  - explicit-rule control (should be higher).
- [ ] Check the dynamic range. Exp 1 errors should spread across tasks. Exp 2 incongruent accuracy should sit clearly above chance and below ceiling for at least some conditions. If not, adjust: harder or easier pairs, the m grid, label sets, the template, or the model size.
- [ ] Choose the final template, label sets, m grid, domains and main model(s); log them as **D-010**.
- [ ] Estimate the final sweep size and compute (prompts × models × positions), and add it to `docs/COMPUTE.md`.

## Acceptance criteria
- [ ] `results/pilot/REPORT.md` with figures and a short interpretation.
- [ ] D-010 logged; D-003 (model choice) accepted.
- [ ] Status → `review`: the student confirms the final task parameters before the big sweeps.

## Outputs
- Pilot run directories, `results/pilot/REPORT.md`, DECISIONS D-010.

## Notes & pitfalls
- Don't over-tune on the pilot. Pilot prompts should use items from the **validation** split only, never the test split.
- An attribute where the model can't learn the regrouping at all is still a finding, but keep at least two domains where it can.

## References
- PLAN §4.6, §8 (M1), §10

## Work log
- 2026-10-26 (claude): Infrastructure only, per the student (experiments to be run later): configs `configs/prompts/exp{1,2}_pilot_{arrow,io}.yaml`, `configs/runs/pilot_*`, analysis `scripts/analyze_pilot.py`. A partial run (0.8B only, all 4 sets) was started by mistake and stopped. Its outputs in `results/20261026-01{25,36,43,50}_pilot_qwen3.5-0.8b_*` can serve as smoke tests of the harness but are **not** the official pilot. Nothing was run on 2B-Base.
- 2026-11-10 (claude): Ran the four pilot prompt sets on **Qwen3.5-2B-Base** on Modal (A10G, float32, commit c9ee74d, `dirty: false`; L4 capacity was unavailable). Same prompt files as the 0.8B pilot (hashes unchanged), val split only, **no knowledge filter** (D-020 is open). Runs: `results/20261110-0520_pilot_qwen3.5-2b-base_exp2_pilot_arrow`, `…-0523_…_exp2_pilot_io`, `…-0525_…_exp1_pilot_arrow`, `…-0527_…_exp1_pilot_io`. `scripts/analyze_pilot.py` (local) → `results/pilot/REPORT.md` and figures, now covering both models. 8,448 prompts took 434 s of forward time (~20 prompts/s with calibration passes).
  - **Exp 2 (arrow, incongruent queries):** main 0.68, random-label control 0.53, explicit rule 0.82 (n = 528 each). By m (n = 24 per cell, so ±0.1): most cues go from near chance at m = 2 to 0.83–0.92 at m = 8 (animals class and domestication 0.92, words category 0.92, first letter 0.83, magnitude 0.88). **Parity is not learned** (0.67, 0.46, 0.38). Countries has no m = 8 on val (cell too small) and reaches 0.67–0.75 at m = 4. `io` is lower (main incongruent 0.61).
  - **Exp 1:** accuracy by m = 1, 2, 4, 8 (arrow, unrelated / related pairs): 0.50/0.50, 0.63/0.57, 0.91/0.82, 0.98/0.92. At m = 1 the model is at chance and label mass is 0.26 (it does not follow the format). At m = 8, 86% of tasks have zero errors. Related pairs are harder, as intended.
  - **Problem for Exp 1 (the MVP):** with 4 prompts per task, the task-level error carries almost no reliable signal. Split-half reliability of the soft error is 0.06 (arrow) and 0.03 (io), i.e. a noise ceiling of ρ ≈ 0.24 and 0.18; for the 0/1 error it is ≤ 0. At m = 2 and m = 4 the variance of task means (0.007–0.008) equals what prompt noise alone predicts (0.008). The calibrated soft error is better: reliability 0.24 / 0.21 (ceiling ≈ 0.48). On 0.8B the uncalibrated figure was 0.29. The main sets have 8 prompts per task, which only projects to about 0.11 (uncalibrated).
  - Not done: D-010 (template, m grid, label sets, prompts per task) is the student's decision; `docs/COMPUTE.md` sweep estimate updated. Status → `review`.
- 2026-11-10 (claude): Follow-up runs settle most of D-010's questions (see D-010, now `proposed` with a recommendation): 16 prompts per task raise the Exp 1 noise ceiling from 0.24 to 0.67, and m = 2 and 4 are where Exp 1 has range. Status stays `review` until the student confirms D-010.
- 2026-11-29 (claude): The student accepted D-010 (with its 2026-11-28 update: balanced demo orders, 32 prompts per task, two label pairs for Exp 1) and, with it, D-003 (main model Qwen3.5-2B-Base). All criteria met; status → done.

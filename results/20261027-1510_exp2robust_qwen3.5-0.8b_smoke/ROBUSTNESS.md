# Experiment 2 robustness (T-034): Qwen/Qwen3.5-0.8B

**SMOKE TEST: plumbing check only, not a result.**

Val run `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val` (layer selection, shift axes), test run `results/20261026-0210_smoke_qwen3.5-0.8b_smoke-exp2-test` (all estimates). H2 at state 24, H3 at state 12 (of 25; 0 = embeddings), `query_item` position.

Cells: **holds** = same side of the null as the full-data estimate and the 95% CI (bootstrap over query items) excludes the null; **weakens** = same side, CI includes the null; **fails** = opposite side; **n/a** = too few prompts (< 16) or no CI. Nulls: ΔSNR 0, AUROC 0.5.

H2 ΔSNR_cued on test = -0.004; permutation p (condition labels shuffled within groups, 50 perms) = 0.529.

## Table

| column                   | h2_delta_snr_cued   | h2_selectivity   | h3_shift_auroc   |
|:-------------------------|:--------------------|:-----------------|:-----------------|
| all=all                  | weakens (-0.004)    | weakens (-0.003) | weakens (0.605)  |
| label_map=0              | weakens (0.005)     | weakens (-0.004) | weakens (0.480)  |
| label_map=1              | weakens (0.007)     | weakens (0.023)  | weakens (0.696)  |
| m=2                      | weakens (0.008)     | weakens (0.022)  | weakens (0.564)  |
| m=4                      | weakens (-0.017)    | weakens (-0.027) | weakens (0.652)  |
| neutral=carrier_0        | not run             | not run          | holds (0.616)    |
| neutral=carrier_1        | not run             | not run          | weakens (0.614)  |
| neutral=carrier_2        | not run             | not run          | weakens (0.565)  |
| neutral=carrier_3        | not run             | not run          | weakens (0.567)  |
| transform=drop_top5_dims | weakens (-0.003)    | weakens (-0.003) | weakens (0.606)  |
| transform=standardized   | weakens (-0.006)    | weakens (-0.005) | weakens (0.628)  |

## Estimates and CIs

| claim             | variation   | level          |   estimate |   ci_low |   ci_high |   n |   ref_sign | cell    |
|:------------------|:------------|:---------------|-----------:|---------:|----------:|----:|-----------:|:--------|
| h2_delta_snr_cued | all         | all            |     -0.004 |   -0.043 |     0.028 | 384 |          1 | weakens |
| h2_selectivity    | all         | all            |     -0.003 |   -0.064 |     0.051 | 384 |          1 | weakens |
| h3_shift_auroc    | all         | all            |      0.605 |    0.48  |     0.787 |  64 |          1 | weakens |
| h2_delta_snr_cued | label_map   | 0              |      0.005 |   -0.157 |     0.073 | 192 |          1 | weakens |
| h2_selectivity    | label_map   | 0              |     -0.004 |   -0.191 |     0.066 | 192 |          1 | weakens |
| h3_shift_auroc    | label_map   | 0              |      0.48  |    0.275 |     0.695 |  32 |          1 | weakens |
| h2_delta_snr_cued | label_map   | 1              |      0.007 |   -0.074 |     0.088 | 192 |          1 | weakens |
| h2_selectivity    | label_map   | 1              |      0.023 |   -0.065 |     0.379 | 192 |          1 | weakens |
| h3_shift_auroc    | label_map   | 1              |      0.696 |    0.478 |     0.856 |  32 |          1 | weakens |
| h2_delta_snr_cued | m           | 2              |      0.008 |   -0.026 |     0.03  | 192 |          1 | weakens |
| h2_selectivity    | m           | 2              |      0.022 |   -0.019 |     0.075 | 192 |          1 | weakens |
| h3_shift_auroc    | m           | 2              |      0.564 |    0.338 |     0.747 |  32 |          1 | weakens |
| h2_delta_snr_cued | m           | 4              |     -0.017 |   -0.105 |     0.037 | 192 |          1 | weakens |
| h2_selectivity    | m           | 4              |     -0.027 |   -0.143 |     0.063 | 192 |          1 | weakens |
| h3_shift_auroc    | m           | 4              |      0.652 |    0.454 |     0.844 |  32 |          1 | weakens |
| h3_shift_auroc    | neutral     | carrier_0      |      0.616 |    0.506 |     0.802 |  64 |          1 | holds   |
| h3_shift_auroc    | neutral     | carrier_1      |      0.614 |    0.482 |     0.783 |  64 |          1 | weakens |
| h3_shift_auroc    | neutral     | carrier_2      |      0.565 |    0.429 |     0.751 |  64 |          1 | weakens |
| h3_shift_auroc    | neutral     | carrier_3      |      0.567 |    0.414 |     0.693 |  64 |          1 | weakens |
| h2_delta_snr_cued | transform   | drop_top5_dims |     -0.003 |   -0.039 |     0.027 | 384 |          1 | weakens |
| h2_selectivity    | transform   | drop_top5_dims |     -0.003 |   -0.077 |     0.056 | 384 |          1 | weakens |
| h3_shift_auroc    | transform   | drop_top5_dims |      0.606 |    0.477 |     0.787 |  64 |          1 | weakens |
| h2_delta_snr_cued | transform   | standardized   |     -0.006 |   -0.042 |     0.03  | 384 |          1 | weakens |
| h2_selectivity    | transform   | standardized   |     -0.005 |   -0.076 |     0.065 | 384 |          1 | weakens |
| h3_shift_auroc    | transform   | standardized   |      0.628 |    0.498 |     0.772 |  64 |          1 | weakens |

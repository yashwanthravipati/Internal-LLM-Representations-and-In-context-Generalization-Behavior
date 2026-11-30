# Experiment 2 robustness (T-034): Qwen/Qwen3.5-2B-Base

Val run `results/20261129-2358_exp2_qwen3.5-2b-base_main-val` (layer selection, shift axes), test run `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae` (all estimates). H2 over the D-021 windows (states {'query_item': [5, 7, 9, 11, 13], 'decision': [15, 17, 19]}; 0 = embeddings, of 25); H3 at `query_item` state 7.

Cells (D-015): **holds** = the 95% CI excludes the null on the reference side; **weakens** = the CI includes the null (whatever the side of the estimate); **fails** = the CI excludes the null on the opposite side (a significant reversal); **n/a** = too few prompts (< 16) or no CI. The reference side is the side of the full-data estimate when its CI excludes the null, else the hypothesized direction (+). Nulls: ΔSNR 0, AUROC 0.5. CIs: jackknife over blocks of query items for H2 (20 blocks, SE as D-027, t quantile with 19 df), item bootstrap for H3 (500 draws). The tests of P3/P4 themselves are in the H2 run (run_exp2_h2.py). Groups (domain x cue x m): 22 of the test run's 24, those the val run has, as P3/P4. D-012 transforms are fitted on each layer's val main-condition rows.

## Table

| column                   | h2_decision_selectivity   | h2_delta_snr_cued   | h2_selectivity   | h3_shift_auroc   |
|:-------------------------|:--------------------------|:--------------------|:-----------------|:-----------------|
| all=all                  | holds (0.014)             | weakens (-0.001)    | weakens (-0.002) | holds (0.551)    |
| label_set=foo_bar        | holds (0.049)             | weakens (-0.001)    | weakens (-0.001) | weakens (0.542)  |
| label_set=zip_zap        | weakens (0.013)           | weakens (-0.000)    | fails (-0.002)   | holds (0.562)    |
| label_map=0              | holds (0.033)             | weakens (-0.001)    | weakens (-0.002) | weakens (0.561)  |
| label_map=1              | holds (0.023)             | weakens (-0.001)    | weakens (-0.001) | weakens (0.540)  |
| order=0                  | holds (0.017)             | weakens (-0.002)    | weakens (-0.002) | weakens (0.549)  |
| order=1                  | holds (0.010)             | weakens (-0.001)    | weakens (-0.001) | holds (0.553)    |
| m=2                      | weakens (0.002)           | weakens (-0.001)    | weakens (-0.002) | holds (0.553)    |
| m=4                      | holds (0.014)             | weakens (-0.002)    | weakens (-0.003) | holds (0.574)    |
| m=8                      | holds (0.029)             | weakens (-0.001)    | weakens (-0.001) | weakens (0.531)  |
| neutral=carrier_0        | not run                   | not run             | not run          | holds (0.558)    |
| neutral=carrier_1        | not run                   | not run             | not run          | holds (0.545)    |
| neutral=carrier_2        | not run                   | not run             | not run          | holds (0.548)    |
| neutral=carrier_3        | not run                   | not run             | not run          | weakens (0.540)  |
| transform=drop_top5_dims | holds (0.014)             | fails (-0.002)      | weakens (-0.002) | holds (0.548)    |
| transform=standardized   | holds (0.015)             | weakens (-0.002)    | weakens (-0.002) | holds (0.575)    |

## Estimates and CIs

| claim                   | variation   | level          |   estimate |   ci_low |   ci_high |    n |   ref_sign | cell    |
|:------------------------|:------------|:---------------|-----------:|---------:|----------:|-----:|-----------:|:--------|
| h2_delta_snr_cued       | all         | all            |     -0.001 |   -0.003 |     0     | 5632 |          1 | weakens |
| h2_selectivity          | all         | all            |     -0.002 |   -0.004 |     0.001 | 5632 |          1 | weakens |
| h2_decision_selectivity | all         | all            |      0.014 |    0.007 |     0.02  | 5632 |          1 | holds   |
| h3_shift_auroc          | all         | all            |      0.551 |    0.508 |     0.592 | 1408 |          1 | holds   |
| h2_delta_snr_cued       | label_set   | foo_bar        |     -0.001 |   -0.004 |     0.001 | 2816 |          1 | weakens |
| h2_selectivity          | label_set   | foo_bar        |     -0.001 |   -0.005 |     0.002 | 2816 |          1 | weakens |
| h2_decision_selectivity | label_set   | foo_bar        |      0.049 |    0.009 |     0.088 | 2816 |          1 | holds   |
| h3_shift_auroc          | label_set   | foo_bar        |      0.542 |    0.491 |     0.596 |  704 |          1 | weakens |
| h2_delta_snr_cued       | label_set   | zip_zap        |     -0     |   -0.002 |     0.001 | 2816 |          1 | weakens |
| h2_selectivity          | label_set   | zip_zap        |     -0.002 |   -0.004 |    -0     | 2816 |          1 | fails   |
| h2_decision_selectivity | label_set   | zip_zap        |      0.013 |   -0.013 |     0.04  | 2816 |          1 | weakens |
| h3_shift_auroc          | label_set   | zip_zap        |      0.562 |    0.51  |     0.614 |  704 |          1 | holds   |
| h2_delta_snr_cued       | label_map   | 0              |     -0.001 |   -0.003 |     0.001 | 2816 |          1 | weakens |
| h2_selectivity          | label_map   | 0              |     -0.002 |   -0.005 |     0.001 | 2816 |          1 | weakens |
| h2_decision_selectivity | label_map   | 0              |      0.033 |    0.02  |     0.047 | 2816 |          1 | holds   |
| h3_shift_auroc          | label_map   | 0              |      0.561 |    0.499 |     0.619 |  704 |          1 | weakens |
| h2_delta_snr_cued       | label_map   | 1              |     -0.001 |   -0.003 |     0.001 | 2816 |          1 | weakens |
| h2_selectivity          | label_map   | 1              |     -0.001 |   -0.005 |     0.002 | 2816 |          1 | weakens |
| h2_decision_selectivity | label_map   | 1              |      0.023 |    0.013 |     0.032 | 2816 |          1 | holds   |
| h3_shift_auroc          | label_map   | 1              |      0.54  |    0.485 |     0.605 |  704 |          1 | weakens |
| h2_delta_snr_cued       | order       | 0              |     -0.002 |   -0.004 |     0.001 | 2816 |          1 | weakens |
| h2_selectivity          | order       | 0              |     -0.002 |   -0.005 |     0.001 | 2816 |          1 | weakens |
| h2_decision_selectivity | order       | 0              |      0.017 |    0.009 |     0.026 | 2816 |          1 | holds   |
| h3_shift_auroc          | order       | 0              |      0.549 |    0.492 |     0.609 |  704 |          1 | weakens |
| h2_delta_snr_cued       | order       | 1              |     -0.001 |   -0.003 |     0     | 2816 |          1 | weakens |
| h2_selectivity          | order       | 1              |     -0.001 |   -0.004 |     0.002 | 2816 |          1 | weakens |
| h2_decision_selectivity | order       | 1              |      0.01  |    0.004 |     0.017 | 2816 |          1 | holds   |
| h3_shift_auroc          | order       | 1              |      0.553 |    0.507 |     0.598 |  704 |          1 | holds   |
| h2_delta_snr_cued       | m           | 2              |     -0.001 |   -0.003 |     0.001 | 2048 |          1 | weakens |
| h2_selectivity          | m           | 2              |     -0.002 |   -0.005 |     0.001 | 2048 |          1 | weakens |
| h2_decision_selectivity | m           | 2              |      0.002 |   -0.001 |     0.006 | 2048 |          1 | weakens |
| h3_shift_auroc          | m           | 2              |      0.553 |    0.504 |     0.603 |  512 |          1 | holds   |
| h2_delta_snr_cued       | m           | 4              |     -0.002 |   -0.005 |     0     | 2048 |          1 | weakens |
| h2_selectivity          | m           | 4              |     -0.003 |   -0.006 |     0.001 | 2048 |          1 | weakens |
| h2_decision_selectivity | m           | 4              |      0.014 |    0.004 |     0.024 | 2048 |          1 | holds   |
| h3_shift_auroc          | m           | 4              |      0.574 |    0.508 |     0.644 |  512 |          1 | holds   |
| h2_delta_snr_cued       | m           | 8              |     -0.001 |   -0.004 |     0.002 | 1536 |          1 | weakens |
| h2_selectivity          | m           | 8              |     -0.001 |   -0.004 |     0.003 | 1536 |          1 | weakens |
| h2_decision_selectivity | m           | 8              |      0.029 |    0.014 |     0.044 | 1536 |          1 | holds   |
| h3_shift_auroc          | m           | 8              |      0.531 |    0.448 |     0.616 |  384 |          1 | weakens |
| h3_shift_auroc          | neutral     | carrier_0      |      0.558 |    0.515 |     0.6   | 1408 |          1 | holds   |
| h3_shift_auroc          | neutral     | carrier_1      |      0.545 |    0.501 |     0.588 | 1408 |          1 | holds   |
| h3_shift_auroc          | neutral     | carrier_2      |      0.548 |    0.508 |     0.59  | 1408 |          1 | holds   |
| h3_shift_auroc          | neutral     | carrier_3      |      0.54  |    0.499 |     0.575 | 1408 |          1 | weakens |
| h2_delta_snr_cued       | transform   | drop_top5_dims |     -0.002 |   -0.003 |    -0     | 5632 |          1 | fails   |
| h2_selectivity          | transform   | drop_top5_dims |     -0.002 |   -0.004 |     0     | 5632 |          1 | weakens |
| h2_decision_selectivity | transform   | drop_top5_dims |      0.014 |    0.008 |     0.02  | 5632 |          1 | holds   |
| h3_shift_auroc          | transform   | drop_top5_dims |      0.548 |    0.505 |     0.588 | 1408 |          1 | holds   |
| h2_delta_snr_cued       | transform   | standardized   |     -0.002 |   -0.004 |     0.001 | 5632 |          1 | weakens |
| h2_selectivity          | transform   | standardized   |     -0.002 |   -0.006 |     0.001 | 5632 |          1 | weakens |
| h2_decision_selectivity | transform   | standardized   |      0.015 |    0.009 |     0.021 | 5632 |          1 | holds   |
| h3_shift_auroc          | transform   | standardized   |      0.575 |    0.537 |     0.611 | 1408 |          1 | holds   |

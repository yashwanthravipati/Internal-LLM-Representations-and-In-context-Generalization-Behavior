# Observer fit on val (Qwen/Qwen3.5-9B-Base)

**EXPLORATORY (D-037, T-102).**

Evidence: state 17, shrinkage 0.75, calibration k = 0.01509. Ideal observer accuracy 0.9674 (Euclidean prototype, Sorscher's learner: 0.9365). Sequence prior: alpha_trans 0.85, alpha_label 0.95, R^2 0.230 (val).

## Observers (val, out of fold over category pairs)

| model                  |   val_oof_loglik |   gain_over_order |
|:-----------------------|-----------------:|------------------:|
| bayesian               |          -0.3255 |            0.0068 |
| simple                 |          -0.3279 |            0.0044 |
| switching              |          -0.3604 |           -0.0281 |
| ideal                  |          -1.097  |           -0.7647 |
| order                  |          -0.3323 |            0      |
| theory + order         |          -0.3288 |            0.0034 |
| prototype + order      |          -0.3256 |            0.0067 |
| measured prior + order |          -0.2773 |            0.055  |

## Bayesian observer weights (val, category bootstrap)

| parameter               |   estimate |   ci_low |   ci_high |
|:------------------------|-----------:|---------:|----------:|
| w_trans_m2              |     0.9879 |   0.8998 |    1.07   |
| w_trans_m4              |     1.2406 |   1.0384 |    1.4357 |
| w_label_m2              |     5.5414 |   4.777  |    6.4014 |
| w_label_m4              |    -7.7979 |  -9.6076 |   -6.3007 |
| w_evidence_m2           |     0.0665 |   0.0439 |    0.0879 |
| w_evidence_m4           |     0.287  |   0.209  |    0.3796 |
| b_label                 |    -0.0596 |  -0.2188 |    0.1201 |
| b_label_zip_zap         |     1.4329 |   1.2034 |    1.6579 |
| a_m2                    |     0.7101 |   0.5319 |    0.8548 |
| a_m4                    |     2.0101 |   1.5293 |    2.5991 |
| prior_to_evidence_sd_m2 |     3.5272 |   2.6709 |    5.1164 |
| evidence_weight_m2      |     0.0665 |   0.0439 |    0.0879 |
| prior_to_evidence_sd_m4 |     0.8134 |   0.5718 |    1.2824 |
| evidence_weight_m4      |     0.287  |   0.209  |    0.3796 |

## The sequence prior (R^2 of the content-free margin)

| model                                |    r2 |   r2_m2 |   r2_m4 |
|:-------------------------------------|------:|--------:|--------:|
| DBM (transitions + labels)           | 0.23  |   0.233 |   0.182 |
| DBM transitions only                 | 0.187 |   0.093 |   0.31  |
| DBM labels only                      | 0.211 |   0.216 |   0.159 |
| linear model of positions (flexible) | 0.374 |   0.326 |   0.426 |
| pattern categories x last label      | 0.64  |   0.745 |   0.434 |

## Calibration with no extra model runs (accuracy)

| data       |     n |   raw |   content_free |
|:-----------|------:|------:|---------------:|
| main (val) | 83616 | 0.817 |          0.881 |

## Theory vs model (Spearman within m)

| comparison                                                         |   rho_within_m |   ci_low |   ci_high |   rho_m2 |   rho_m4 |
|:-------------------------------------------------------------------|---------------:|---------:|----------:|---------:|---------:|
| pair: theory error vs model soft error                             |          0.421 |    0.198 |     0.588 |    0.402 |    0.443 |
| pair: theory sensitivity vs model d'                               |          0.42  |    0.23  |     0.569 |    0.364 |    0.484 |
| pair: theory sensitivity vs model AUROC                            |          0.4   |    0.216 |     0.554 |    0.364 |    0.443 |
| pair: theory criterion vs model criterion                          |          0.152 |   -0.133 |     0.367 |    0.092 |    0.22  |
| task: theory error vs model soft error (raw)                       |          0.351 |    0.162 |     0.501 |    0.305 |    0.404 |
| task: theory error vs soft error, predicted sequence prior removed |          0.359 |    0.169 |     0.51  |    0.313 |    0.413 |

Split-half reliability of d' (Spearman-Brown): {2: 0.8477921980767475, 4: 0.8604657815410912}.


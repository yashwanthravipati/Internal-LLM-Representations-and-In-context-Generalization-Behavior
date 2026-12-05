# Experiment 1: logistic model with clustered uncertainty (Qwen/Qwen3.5-2B-Base)

**Secondary (D-026, T-100).** logit P(correct) = SNR (standardized) + demo-order indicators + m + label, maximum likelihood. Intervals: category bootstrap (primary; categories resampled, model refitted) and pair-clustered sandwich SEs; naive SEs for comparison only. Behavior `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (test, 89280 prompts); SNR from `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (full, layer 13).

SNR coefficient (log-odds per SD of SNR): +0.245, category bootstrap [+0.165, +0.355], pair-clustered [+0.208, +0.282] (naive SE 0.011, clustered 0.019).

Fits: with geometry: converged True, bootstrap 1000 ok / 0 failed; order only: converged True, bootstrap 1000 ok / 0 failed.

## Coefficients

| term            |   estimate |   naive_se |   cluster_se |   cluster_ci_low |   cluster_ci_high |   boot_ci_low |   boot_ci_high | model         |
|:----------------|-----------:|-----------:|-------------:|-----------------:|------------------:|--------------:|---------------:|:--------------|
| Intercept       |      1.463 |      0.028 |        0.035 |            1.395 |             1.531 |         1.218 |          1.735 | with geometry |
| C(m)[T.4]       |      1.551 |      0.026 |        0.032 |            1.488 |             1.614 |         1.414 |          1.708 | with geometry |
| C(label)[T.foo] |     -1.37  |      0.029 |        0.055 |           -1.477 |            -1.263 |        -1.857 |         -0.875 | with geometry |
| C(label)[T.zap] |      0.311 |      0.032 |        0.047 |            0.219 |             0.403 |        -0.084 |          0.727 | with geometry |
| C(label)[T.zip] |     -1.932 |      0.028 |        0.037 |           -2.005 |            -1.859 |        -2.247 |         -1.659 | with geometry |
| snr_z           |      0.245 |      0.011 |        0.019 |            0.208 |             0.282 |         0.165 |          0.355 | with geometry |
| alt_continues   |      1.464 |      0.044 |        0.037 |            1.391 |             1.536 |         1.334 |          1.605 | with geometry |
| alt_breaks      |     -1.765 |      0.037 |        0.032 |           -1.827 |            -1.703 |        -1.951 |         -1.602 | with geometry |
| block_continues |      1.83  |      0.042 |        0.039 |            1.753 |             1.906 |         1.626 |          2.06  | with geometry |
| block_breaks    |     -1.266 |      0.035 |        0.032 |           -1.33  |            -1.203 |        -1.426 |         -1.082 | with geometry |
| last_correct    |     -0.264 |      0.012 |        0.015 |           -0.293 |            -0.236 |        -0.367 |         -0.161 | with geometry |
| Intercept       |      1.351 |      0.027 |        0.032 |            1.287 |             1.414 |         1.106 |          1.604 | order only    |
| C(m)[T.4]       |      1.738 |      0.025 |        0.028 |            1.685 |             1.792 |         1.616 |          1.901 | order only    |
| C(label)[T.foo] |     -1.361 |      0.028 |        0.054 |           -1.467 |            -1.255 |        -1.845 |         -0.869 | order only    |
| C(label)[T.zap] |      0.309 |      0.032 |        0.047 |            0.217 |             0.401 |        -0.083 |          0.723 | order only    |
| C(label)[T.zip] |     -1.92  |      0.028 |        0.037 |           -1.992 |            -1.847 |        -2.24  |         -1.647 | order only    |
| alt_continues   |      1.454 |      0.044 |        0.037 |            1.382 |             1.526 |         1.328 |          1.595 | order only    |
| alt_breaks      |     -1.752 |      0.037 |        0.031 |           -1.814 |            -1.691 |        -1.936 |         -1.594 | order only    |
| block_continues |      1.817 |      0.042 |        0.039 |            1.741 |             1.894 |         1.616 |          2.049 | order only    |
| block_breaks    |     -1.257 |      0.035 |        0.032 |           -1.32  |            -1.194 |        -1.418 |         -1.075 | order only    |
| last_correct    |     -0.262 |      0.012 |        0.015 |           -0.291 |            -0.234 |        -0.364 |         -0.16  | order only    |

![logit](exp1_logit.png)


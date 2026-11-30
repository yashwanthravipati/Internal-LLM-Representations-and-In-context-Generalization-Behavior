# Experiment 1: logistic model with clustered uncertainty (Qwen/Qwen3.5-2B-Base)

**Secondary (D-026, T-100).** logit P(correct) = SNR (standardized) + demo-order indicators + m + label, maximum likelihood. Intervals: category bootstrap (primary; categories resampled, model refitted) and pair-clustered sandwich SEs; naive SEs for comparison only. Behavior `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (val, 83616 prompts); SNR from `results/20261130-0421_exp1_qwen3.5-2b-base_exploratory` (full, layer 9).

SNR coefficient (log-odds per SD of SNR): +0.222, category bootstrap [+0.160, +0.268], pair-clustered [+0.189, +0.255] (naive SE 0.011, clustered 0.017).

Fits: with geometry: converged True, bootstrap 1000 ok / 0 failed; order only: converged True, bootstrap 1000 ok / 0 failed.

## Coefficients

| term            |   estimate |   naive_se |   cluster_se |   cluster_ci_low |   cluster_ci_high |   boot_ci_low |   boot_ci_high | model         |
|:----------------|-----------:|-----------:|-------------:|-----------------:|------------------:|--------------:|---------------:|:--------------|
| Intercept       |      1.362 |      0.027 |        0.036 |            1.291 |             1.434 |         1.087 |          1.663 | with geometry |
| C(m)[T.4]       |      1.541 |      0.027 |        0.035 |            1.472 |             1.61  |         1.375 |          1.765 | with geometry |
| C(label)[T.foo] |     -1.269 |      0.028 |        0.057 |           -1.382 |            -1.157 |        -1.808 |         -0.734 | with geometry |
| C(label)[T.zap] |      0.527 |      0.032 |        0.041 |            0.447 |             0.607 |         0.205 |          0.87  | with geometry |
| C(label)[T.zip] |     -1.874 |      0.028 |        0.041 |           -1.954 |            -1.794 |        -2.229 |         -1.524 | with geometry |
| snr_z           |      0.222 |      0.011 |        0.017 |            0.189 |             0.255 |         0.16  |          0.268 | with geometry |
| alt_continues   |      1.319 |      0.042 |        0.037 |            1.248 |             1.391 |         1.152 |          1.515 | with geometry |
| alt_breaks      |     -1.683 |      0.037 |        0.033 |           -1.748 |            -1.618 |        -1.861 |         -1.532 | with geometry |
| block_continues |      1.779 |      0.042 |        0.038 |            1.705 |             1.853 |         1.596 |          1.983 | with geometry |
| block_breaks    |     -1.249 |      0.035 |        0.033 |           -1.314 |            -1.184 |        -1.439 |         -1.07  | with geometry |
| last_correct    |     -0.258 |      0.012 |        0.015 |           -0.288 |            -0.228 |        -0.358 |         -0.16  | with geometry |
| Intercept       |      1.265 |      0.027 |        0.034 |            1.198 |             1.331 |         0.993 |          1.56  | order only    |
| C(m)[T.4]       |      1.718 |      0.025 |        0.032 |            1.656 |             1.781 |         1.53  |          1.937 | order only    |
| C(label)[T.foo] |     -1.262 |      0.028 |        0.057 |           -1.374 |            -1.151 |        -1.797 |         -0.731 | order only    |
| C(label)[T.zap] |      0.524 |      0.032 |        0.04  |            0.445 |             0.603 |         0.205 |          0.866 | order only    |
| C(label)[T.zip] |     -1.863 |      0.028 |        0.041 |           -1.943 |            -1.784 |        -2.218 |         -1.511 | order only    |
| alt_continues   |      1.311 |      0.042 |        0.036 |            1.24  |             1.382 |         1.142 |          1.509 | order only    |
| alt_breaks      |     -1.672 |      0.037 |        0.033 |           -1.737 |            -1.607 |        -1.853 |         -1.517 | order only    |
| block_continues |      1.768 |      0.042 |        0.038 |            1.694 |             1.842 |         1.586 |          1.974 | order only    |
| block_breaks    |     -1.241 |      0.035 |        0.033 |           -1.305 |            -1.177 |        -1.43  |         -1.065 | order only    |
| last_correct    |     -0.256 |      0.012 |        0.015 |           -0.286 |            -0.226 |        -0.355 |         -0.159 | order only    |

![logit](exp1_logit.png)


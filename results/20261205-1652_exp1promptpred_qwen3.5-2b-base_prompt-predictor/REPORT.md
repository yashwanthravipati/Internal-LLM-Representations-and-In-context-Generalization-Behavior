# Experiment 1: a prompt-level predictor of the LLM's answers (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY: designed after P6's test result was seen.** Learner and every parameter chosen and fitted on val (`results/20261130-0339_exp1_qwen3.5-2b-base_main-val`, 83616 prompts); evaluated once on test (`results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`, 89280 prompts). Theory SNR: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`, layer 13. In-context margins: `results/20261130-0442_exp1incontext_qwen3.5-2b-base_incontext-d43a26` -> `results/20261130-1746_exp1incontext_qwen3.5-2b-base_incontext-060837`; neutral margins: `results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level` -> `results/20261130-1726_exp1prompt_qwen3.5-2b-base_prompt-level-cfc547`.

## 1. Choosing the learner (val, out of fold over category pairs)

| learner            | kind       |   val_oof_loglik |   val_oof_auroc |   gain_over_order |
|:-------------------|:-----------|-----------------:|----------------:|------------------:|
| (none: order only) | -          |          -0.413  |          0.8404 |            0      |
| prototype          | in-context |          -0.4102 |          0.8465 |            0.0028 |
| exemplar           | in-context |          -0.4063 |          0.8501 |            0.0067 |
| gcm_1              | in-context |          -0.4128 |          0.8428 |            0.0002 |
| gcm_4              | in-context |          -0.4101 |          0.8463 |            0.0029 |
| recency_2          | in-context |          -0.407  |          0.8496 |            0.006  |
| neutral_prototype  | neutral    |          -0.4036 |          0.8524 |            0.0094 |
| neutral_exemplar   | neutral    |          -0.4061 |          0.8498 |            0.0069 |
| neutral_centroid   | neutral    |          -0.4105 |          0.8462 |            0.0025 |

Selected: **neutral_prototype** (best in-context learner: exemplar).

## 2. Test: predicting whether the LLM answers correctly

| model                                |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:-------------------------------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| order                                |  -0.4037 |  0.1279 |             0.8196 |  0.8418 |     -0.4854 |     -0.322  |
| prior                                |  -0.3683 |  0.1148 |             0.8419 |  0.8765 |     -0.4269 |     -0.3098 |
| prior + order                        |  -0.3448 |  0.1071 |             0.8526 |  0.8911 |     -0.3879 |     -0.3016 |
| neutral_prototype + prior + order    |  -0.3344 |  0.1043 |             0.8548 |  0.8988 |     -0.3845 |     -0.2843 |
| theory + prior + order               |  -0.3411 |  0.1061 |             0.8541 |  0.8937 |     -0.387  |     -0.2952 |
| theory + order                       |  -0.4009 |  0.1271 |             0.8203 |  0.8474 |     -0.485  |     -0.3167 |
| neutral_prototype                    |  -0.4663 |  0.1535 |             0.7713 |  0.7833 |     -0.6169 |     -0.3157 |
| neutral_prototype + order            |  -0.3947 |  0.1253 |             0.8234 |  0.8533 |     -0.483  |     -0.3065 |
| theory + neutral_prototype + order   |  -0.3944 |  0.1252 |             0.8233 |  0.8538 |     -0.4831 |     -0.3056 |
| P6 model (theory + order, no m term) |  -0.4219 |  0.1339 |             0.812  |  0.8226 |     -0.5129 |     -0.331  |
| exemplar + order                     |  -0.3979 |  0.1264 |             0.8206 |  0.8503 |     -0.4868 |     -0.309  |
| theory                               |  -0.8069 |  0.2206 |             0.745  |  0.629  |     -1.1468 |     -0.4671 |

Log-likelihood gains per prompt (nats; category-bootstrap 95% CI, p = share of bootstrap gains <= 0):

| full                               | base                                 |   gain |   ci_low |   ci_high |   p_le_0 |
|:-----------------------------------|:-------------------------------------|-------:|---------:|----------:|---------:|
| neutral_prototype + order          | order                                | 0.009  |   0.0063 |    0.0118 |   0.0005 |
| neutral_prototype + order          | theory + order                       | 0.0061 |   0.0037 |    0.0086 |   0.0005 |
| theory + order                     | order                                | 0.0028 |   0.0011 |    0.0048 |   0.0015 |
| theory + neutral_prototype + order | neutral_prototype + order            | 0.0004 |  -0.0002 |    0.0009 |   0.0985 |
| theory + neutral_prototype + order | theory + order                       | 0.0065 |   0.0043 |    0.0088 |   0.0005 |
| neutral_prototype + order          | P6 model (theory + order, no m term) | 0.0272 |   0.023  |    0.0316 |   0.0005 |
| exemplar + order                   | theory + order                       | 0.003  |   0.001  |    0.005  |   0.0055 |
| prior + order                      | order                                | 0.0589 |   0.0526 |    0.0657 |   0.0005 |
| prior + order                      | neutral_prototype + order            | 0.05   |   0.0433 |    0.0571 |   0.0005 |
| neutral_prototype + prior + order  | prior + order                        | 0.0104 |   0.0073 |    0.0137 |   0.0005 |
| theory + prior + order             | prior + order                        | 0.0037 |   0.0015 |    0.0062 |   0.002  |

Converged (largest gradient below 1e-6 per prompt): {'order': True, 'prior': True, 'prior + order': True, 'neutral_prototype + prior + order': True, 'theory + prior + order': True, 'theory + order': True, 'neutral_prototype': True, 'neutral_prototype + order': True, 'theory + neutral_prototype + order': True, 'P6 model (theory + order, no m term)': True, 'exemplar + order': True}.

## The query-blind prior

`prior` = the LLM's margin with the query replaced by "N/A" (its answer from the demos alone). Accuracy when w x prior is subtracted from the LLM's margin, w chosen on val: **w = 0.6** (w = 1 is full content-free calibration):

|   m | pattern_answer   |   0.0 |   0.6 |   1.0 |
|----:|:-----------------|------:|------:|------:|
|   2 | all              | 0.608 | 0.64  | 0.628 |
|   2 | breaks           | 0.328 | 0.419 | 0.544 |
|   2 | continues        | 0.874 | 0.87  | 0.744 |
|   2 | none             | 0.622 | 0.63  | 0.596 |
|   4 | all              | 0.882 | 0.896 | 0.859 |
|   4 | none             | 0.882 | 0.896 | 0.859 |

## 3. Calibration: observed vs predicted error by m and pattern answer

|   m | pattern_answer   |     n |   observed_error |   predicted_error_order |   predicted_error_prior |   predicted_error_prior + order |   predicted_error_neutral_prototype + prior + order |   predicted_error_theory + prior + order |   predicted_error_theory + order |   predicted_error_neutral_prototype |   predicted_error_neutral_prototype + order |   predicted_error_theory + neutral_prototype + order |   predicted_error_P6 model (theory + order, no m term) |   predicted_error_exemplar + order |   predicted_error_theory |
|----:|:-----------------|------:|-----------------:|------------------------:|------------------------:|--------------------------------:|----------------------------------------------------:|-----------------------------------------:|---------------------------------:|------------------------------------:|--------------------------------------------:|-----------------------------------------------------:|-------------------------------------------------------:|-----------------------------------:|-------------------------:|
|   2 | breaks           | 14880 |            0.672 |                   0.663 |                   0.569 |                           0.666 |                                               0.666 |                                    0.666 |                            0.663 |                               0.393 |                                       0.662 |                                                0.662 |                                                  0.663 |                              0.664 |                    0.089 |
|   2 | continues        | 14880 |            0.126 |                   0.136 |                   0.225 |                           0.129 |                                               0.131 |                                    0.13  |                            0.136 |                               0.393 |                                       0.137 |                                                0.137 |                                                  0.136 |                              0.137 |                    0.089 |
|   2 | none             | 14880 |            0.378 |                   0.379 |                   0.375 |                           0.376 |                                               0.376 |                                    0.376 |                            0.379 |                               0.393 |                                       0.379 |                                                0.379 |                                                  0.224 |                              0.381 |                    0.089 |
|   4 | none             | 44640 |            0.118 |                   0.121 |                   0.122 |                           0.123 |                                               0.121 |                                    0.12  |                            0.118 |                               0.118 |                                       0.119 |                                                0.118 |                                                  0.175 |                              0.12  |                    0.039 |

## 4. Task level

| model                                |   rho_within_m_soft_error |   mae_error |
|:-------------------------------------|--------------------------:|------------:|
| order                                |                   nan     |       0.057 |
| prior                                |                     0.291 |       0.054 |
| prior + order                        |                     0.287 |       0.054 |
| neutral_prototype + prior + order    |                     0.535 |       0.048 |
| theory + prior + order               |                     0.48  |       0.05  |
| theory + order                       |                     0.398 |       0.053 |
| neutral_prototype                    |                     0.479 |       0.052 |
| neutral_prototype + order            |                     0.475 |       0.052 |
| theory + neutral_prototype + order   |                     0.467 |       0.052 |
| P6 model (theory + order, no m term) |                     0.398 |       0.072 |
| exemplar + order                     |                     0.404 |       0.053 |
| theory                               |                     0.398 |       0.193 |

## Parameters (fitted on val)

| model                                | parameter             |   estimate |
|:-------------------------------------|:----------------------|-----------:|
| order                                | delta_m4              |      0.994 |
| order                                | gamma_alt_continues   |      0.783 |
| order                                | gamma_alt_breaks      |     -0.966 |
| order                                | gamma_block_continues |      1.021 |
| order                                | gamma_block_breaks    |     -0.738 |
| order                                | gamma_last_correct    |     -0.152 |
| order                                | beta_bar              |      0.729 |
| order                                | beta_foo              |     -0.72  |
| order                                | beta_zap              |      0.279 |
| order                                | beta_zip              |     -1.052 |
| prior                                | delta_m4              |      1.096 |
| prior                                | w_z_prior             |      1.129 |
| prior                                | beta_bar              |      1.044 |
| prior                                | beta_foo              |     -1.302 |
| prior                                | beta_zap              |     -1.024 |
| prior                                | beta_zip              |     -0.215 |
| prior + order                        | delta_m4              |      1.163 |
| prior + order                        | w_z_prior             |      1.04  |
| prior + order                        | gamma_alt_continues   |      0.053 |
| prior + order                        | gamma_alt_breaks      |     -0.238 |
| prior + order                        | gamma_block_continues |      1.048 |
| prior + order                        | gamma_block_breaks    |     -0.575 |
| prior + order                        | gamma_last_correct    |     -0.291 |
| prior + order                        | beta_bar              |      1.017 |
| prior + order                        | beta_foo              |     -1.314 |
| prior + order                        | beta_zap              |     -0.835 |
| prior + order                        | beta_zip              |     -0.328 |
| neutral_prototype + prior + order    | delta_m4              |      1.038 |
| neutral_prototype + prior + order    | w_z_neutral_prototype |      0.272 |
| neutral_prototype + prior + order    | w_z_prior             |      1.08  |
| neutral_prototype + prior + order    | gamma_alt_continues   |      0.046 |
| neutral_prototype + prior + order    | gamma_alt_breaks      |     -0.237 |
| neutral_prototype + prior + order    | gamma_block_continues |      1.082 |
| neutral_prototype + prior + order    | gamma_block_breaks    |     -0.592 |
| neutral_prototype + prior + order    | gamma_last_correct    |     -0.304 |
| neutral_prototype + prior + order    | beta_bar              |      1.134 |
| neutral_prototype + prior + order    | beta_foo              |     -1.362 |
| neutral_prototype + prior + order    | beta_zap              |     -0.87  |
| neutral_prototype + prior + order    | beta_zip              |     -0.336 |
| theory + prior + order               | delta_m4              |      1.054 |
| theory + prior + order               | alpha                 |      0.265 |
| theory + prior + order               | w_z_prior             |      1.054 |
| theory + prior + order               | gamma_alt_continues   |      0.043 |
| theory + prior + order               | gamma_alt_breaks      |     -0.235 |
| theory + prior + order               | gamma_block_continues |      1.062 |
| theory + prior + order               | gamma_block_breaks    |     -0.582 |
| theory + prior + order               | gamma_last_correct    |     -0.297 |
| theory + prior + order               | beta_bar              |      0.628 |
| theory + prior + order               | beta_foo              |     -1.327 |
| theory + prior + order               | beta_zap              |     -0.848 |
| theory + prior + order               | beta_zip              |     -0.323 |
| theory + order                       | delta_m4              |      0.901 |
| theory + order                       | alpha                 |      0.215 |
| theory + order                       | gamma_alt_continues   |      0.785 |
| theory + order                       | gamma_alt_breaks      |     -0.971 |
| theory + order                       | gamma_block_continues |      1.028 |
| theory + order                       | gamma_block_breaks    |     -0.742 |
| theory + order                       | gamma_last_correct    |     -0.154 |
| theory + order                       | beta_bar              |      0.41  |
| theory + order                       | beta_foo              |     -0.725 |
| theory + order                       | beta_zap              |      0.282 |
| theory + order                       | beta_zip              |     -1.058 |
| neutral_prototype                    | delta_m4              |      0.891 |
| neutral_prototype                    | w_z_neutral_prototype |      0.196 |
| neutral_prototype                    | beta_bar              |      0.691 |
| neutral_prototype                    | beta_foo              |     -0.613 |
| neutral_prototype                    | beta_zap              |      0.225 |
| neutral_prototype                    | beta_zip              |     -0.917 |
| neutral_prototype + order            | delta_m4              |      0.877 |
| neutral_prototype + order            | w_z_neutral_prototype |      0.228 |
| neutral_prototype + order            | gamma_alt_continues   |      0.798 |
| neutral_prototype + order            | gamma_alt_breaks      |     -0.988 |
| neutral_prototype + order            | gamma_block_continues |      1.04  |
| neutral_prototype + order            | gamma_block_breaks    |     -0.749 |
| neutral_prototype + order            | gamma_last_correct    |     -0.155 |
| neutral_prototype + order            | beta_bar              |      0.816 |
| neutral_prototype + order            | beta_foo              |     -0.738 |
| neutral_prototype + order            | beta_zap              |      0.282 |
| neutral_prototype + order            | beta_zip              |     -1.08  |
| theory + neutral_prototype + order   | delta_m4              |      0.851 |
| theory + neutral_prototype + order   | alpha                 |      0.08  |
| theory + neutral_prototype + order   | w_z_neutral_prototype |      0.21  |
| theory + neutral_prototype + order   | gamma_alt_continues   |      0.798 |
| theory + neutral_prototype + order   | gamma_alt_breaks      |     -0.988 |
| theory + neutral_prototype + order   | gamma_block_continues |      1.041 |
| theory + neutral_prototype + order   | gamma_block_breaks    |     -0.75  |
| theory + neutral_prototype + order   | gamma_last_correct    |     -0.156 |
| theory + neutral_prototype + order   | beta_bar              |      0.691 |
| theory + neutral_prototype + order   | beta_foo              |     -0.739 |
| theory + neutral_prototype + order   | beta_zap              |      0.283 |
| theory + neutral_prototype + order   | beta_zip              |     -1.08  |
| P6 model (theory + order, no m term) | alpha                 |      0.383 |
| P6 model (theory + order, no m term) | gamma_alt_continues   |      0.278 |
| P6 model (theory + order, no m term) | gamma_alt_breaks      |     -1.512 |
| P6 model (theory + order, no m term) | gamma_block_continues |      0.482 |
| P6 model (theory + order, no m term) | gamma_block_breaks    |     -1.239 |
| P6 model (theory + order, no m term) | gamma_last_correct    |     -0.133 |
| P6 model (theory + order, no m term) | beta_bar              |      0.644 |
| P6 model (theory + order, no m term) | beta_foo              |     -0.671 |
| P6 model (theory + order, no m term) | beta_zap              |      0.292 |
| P6 model (theory + order, no m term) | beta_zip              |     -0.986 |
| exemplar + order                     | delta_m4              |      0.967 |
| exemplar + order                     | w_z_exemplar          |      0.202 |
| exemplar + order                     | gamma_alt_continues   |      0.833 |
| exemplar + order                     | gamma_alt_breaks      |     -1.038 |
| exemplar + order                     | gamma_block_continues |      0.86  |
| exemplar + order                     | gamma_block_breaks    |     -0.545 |
| exemplar + order                     | gamma_last_correct    |     -0.149 |
| exemplar + order                     | beta_bar              |      0.766 |
| exemplar + order                     | beta_foo              |     -0.734 |
| exemplar + order                     | beta_zap              |      0.28  |
| exemplar + order                     | beta_zip              |     -1.074 |

![predictor](exp1_prompt_predictor.png)


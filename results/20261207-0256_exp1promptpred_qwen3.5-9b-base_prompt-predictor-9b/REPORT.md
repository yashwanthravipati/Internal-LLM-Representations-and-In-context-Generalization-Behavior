# Experiment 1: a prompt-level predictor of the LLM's answers (Qwen/Qwen3.5-9B-Base)

**EXPLORATORY: designed after P6's test result was seen.** Learner and every parameter chosen and fitted on val (`results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`, 83616 prompts); evaluated once on test (`results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9`, 89280 prompts). Theory SNR: `results/20261207-0229_exp1_qwen3.5-9b-base_analysis-9b`, layer 20. In-context margins: `None` -> `None`; neutral margins: `results/20261130-1939_exp1prompt_qwen3.5-9b-base_prompt-level-ea899d` -> `results/20261207-0246_exp1prompt_qwen3.5-9b-base_prompt-level`.

## 1. Choosing the learner (val, out of fold over category pairs)

| learner            | kind    |   val_oof_loglik |   val_oof_auroc |   gain_over_order |
|:-------------------|:--------|-----------------:|----------------:|------------------:|
| (none: order only) | -       |          -0.3323 |          0.8674 |            0      |
| neutral_prototype  | neutral |          -0.3238 |          0.8764 |            0.0085 |
| neutral_exemplar   | neutral |          -0.3274 |          0.8734 |            0.0048 |
| neutral_centroid   | neutral |          -0.3299 |          0.8714 |            0.0024 |

Selected: **neutral_prototype** (best in-context learner: neutral_prototype).

## 2. Test: predicting whether the LLM answers correctly

| model                                |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:-------------------------------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| order                                |  -0.3173 |  0.098  |             0.8641 |  0.8755 |     -0.4824 |     -0.1521 |
| prior                                |  -0.2805 |  0.0844 |             0.8822 |  0.9092 |     -0.3992 |     -0.1618 |
| prior + order                        |  -0.2648 |  0.0791 |             0.8923 |  0.9201 |     -0.3701 |     -0.1594 |
| neutral_prototype + prior + order    |  -0.255  |  0.0767 |             0.8951 |  0.9271 |     -0.3617 |     -0.1482 |
| theory + prior + order               |  -0.2603 |  0.0781 |             0.893  |  0.9234 |     -0.368  |     -0.1526 |
| theory + order                       |  -0.3141 |  0.0975 |             0.8584 |  0.8798 |     -0.4816 |     -0.1465 |
| neutral_prototype                    |  -0.3474 |  0.1092 |             0.85   |  0.8358 |     -0.5466 |     -0.1482 |
| neutral_prototype + order            |  -0.309  |  0.0963 |             0.8594 |  0.8839 |     -0.4764 |     -0.1417 |
| theory + neutral_prototype + order   |  -0.3085 |  0.0962 |             0.8595 |  0.8844 |     -0.4768 |     -0.1401 |
| P6 model (theory + order, no m term) |  -0.3442 |  0.1078 |             0.8439 |  0.8437 |     -0.5187 |     -0.1697 |
| theory                               |  -0.526  |  0.1506 |             0.8246 |  0.6769 |     -0.8833 |     -0.1688 |

Log-likelihood gains per prompt (nats; category-bootstrap 95% CI, p = share of bootstrap gains <= 0):

| full                               | base                                 |   gain |   ci_low |   ci_high |   p_le_0 |
|:-----------------------------------|:-------------------------------------|-------:|---------:|----------:|---------:|
| neutral_prototype + order          | order                                | 0.0082 |   0.0052 |    0.0115 |   0.0005 |
| neutral_prototype + order          | theory + order                       | 0.0051 |   0.0025 |    0.0078 |   0.0005 |
| theory + order                     | order                                | 0.0032 |   0.0012 |    0.0054 |   0.001  |
| theory + neutral_prototype + order | neutral_prototype + order            | 0.0006 |  -0.0003 |    0.0015 |   0.096  |
| theory + neutral_prototype + order | theory + order                       | 0.0056 |   0.0034 |    0.008  |   0.0005 |
| neutral_prototype + order          | P6 model (theory + order, no m term) | 0.0352 |   0.0308 |    0.0394 |   0.0005 |
| prior + order                      | order                                | 0.0525 |   0.0428 |    0.0609 |   0.0005 |
| prior + order                      | neutral_prototype + order            | 0.0443 |   0.0332 |    0.0538 |   0.0005 |
| neutral_prototype + prior + order  | prior + order                        | 0.0098 |   0.0062 |    0.0138 |   0.0005 |
| theory + prior + order             | prior + order                        | 0.0044 |   0.002  |    0.0074 |   0.0005 |

Converged (largest gradient below 1e-6 per prompt): {'order': True, 'prior': True, 'prior + order': True, 'neutral_prototype + prior + order': True, 'theory + prior + order': True, 'theory + order': True, 'neutral_prototype': True, 'neutral_prototype + order': True, 'theory + neutral_prototype + order': True, 'P6 model (theory + order, no m term)': True}.

## The query-blind prior

`prior` = the LLM's margin with the query replaced by "N/A" (its answer from the demos alone). Accuracy when w x prior is subtracted from the LLM's margin, w chosen on val: **w = 0.95** (w = 1 is full content-free calibration):

|   m | pattern_answer   |   0.0 |   0.95 |   1.0 |
|----:|:-----------------|------:|-------:|------:|
|   2 | all              | 0.689 |  0.795 | 0.797 |
|   2 | breaks           | 0.51  |  0.709 | 0.717 |
|   2 | continues        | 0.865 |  0.908 | 0.904 |
|   2 | none             | 0.693 |  0.769 | 0.769 |
|   4 | all              | 0.96  |  0.979 | 0.979 |
|   4 | none             | 0.96  |  0.979 | 0.979 |

## 3. Calibration: observed vs predicted error by m and pattern answer

|   m | pattern_answer   |     n |   observed_error |   predicted_error_order |   predicted_error_prior |   predicted_error_prior + order |   predicted_error_neutral_prototype + prior + order |   predicted_error_theory + prior + order |   predicted_error_theory + order |   predicted_error_neutral_prototype |   predicted_error_neutral_prototype + order |   predicted_error_theory + neutral_prototype + order |   predicted_error_P6 model (theory + order, no m term) |   predicted_error_theory |
|----:|:-----------------|------:|-----------------:|------------------------:|------------------------:|--------------------------------:|----------------------------------------------------:|-----------------------------------------:|---------------------------------:|------------------------------------:|--------------------------------------------:|-----------------------------------------------------:|-------------------------------------------------------:|-------------------------:|
|   2 | breaks           | 14880 |            0.49  |                   0.474 |                   0.405 |                           0.471 |                                               0.471 |                                    0.471 |                            0.475 |                               0.305 |                                       0.475 |                                                0.475 |                                                  0.476 |                    0.092 |
|   2 | continues        | 14880 |            0.135 |                   0.134 |                   0.207 |                           0.13  |                                               0.131 |                                    0.13  |                            0.134 |                               0.304 |                                       0.135 |                                                0.135 |                                                  0.135 |                    0.092 |
|   2 | none             | 14880 |            0.307 |                   0.298 |                   0.285 |                           0.298 |                                               0.298 |                                    0.298 |                            0.298 |                               0.305 |                                       0.299 |                                                0.299 |                                                  0.15  |                    0.092 |
|   4 | none             | 44640 |            0.04  |                   0.046 |                   0.05  |                           0.05  |                                               0.048 |                                    0.048 |                            0.044 |                               0.044 |                                       0.044 |                                                0.044 |                                                  0.096 |                    0.038 |

## 4. Task level

| model                                |   rho_within_m_soft_error |   mae_error |
|:-------------------------------------|--------------------------:|------------:|
| order                                |                   nan     |       0.049 |
| prior                                |                     0.165 |       0.05  |
| prior + order                        |                     0.141 |       0.05  |
| neutral_prototype + prior + order    |                     0.375 |       0.047 |
| theory + prior + order               |                     0.394 |       0.046 |
| theory + order                       |                     0.405 |       0.046 |
| neutral_prototype                    |                     0.437 |       0.046 |
| neutral_prototype + order            |                     0.435 |       0.046 |
| theory + neutral_prototype + order   |                     0.455 |       0.046 |
| P6 model (theory + order, no m term) |                     0.405 |       0.072 |
| theory                               |                     0.405 |       0.124 |

## Parameters (fitted on val)

| model                                | parameter             |   estimate |
|:-------------------------------------|:----------------------|-----------:|
| order                                | delta_m4              |      1.358 |
| order                                | gamma_alt_continues   |      0.175 |
| order                                | gamma_alt_breaks      |     -0.228 |
| order                                | gamma_block_continues |      1.229 |
| order                                | gamma_block_breaks    |     -0.855 |
| order                                | gamma_last_correct    |     -0.213 |
| order                                | beta_bar              |      0.777 |
| order                                | beta_foo              |     -0.079 |
| order                                | beta_zap              |     -1.007 |
| order                                | beta_zip              |      0.369 |
| prior                                | delta_m4              |      1.569 |
| prior                                | w_z_prior             |      0.853 |
| prior                                | beta_bar              |      0.832 |
| prior                                | beta_foo              |     -0.103 |
| prior                                | beta_zap              |     -0.403 |
| prior                                | beta_zip              |      0.104 |
| prior + order                        | delta_m4              |      1.716 |
| prior + order                        | w_z_prior             |      0.842 |
| prior + order                        | gamma_alt_continues   |      0.087 |
| prior + order                        | gamma_alt_breaks      |     -0.093 |
| prior + order                        | gamma_block_continues |      0.991 |
| prior + order                        | gamma_block_breaks    |     -0.272 |
| prior + order                        | gamma_last_correct    |     -0.282 |
| prior + order                        | beta_bar              |      0.823 |
| prior + order                        | beta_foo              |     -0.157 |
| prior + order                        | beta_zap              |     -0.445 |
| prior + order                        | beta_zip              |      0.062 |
| neutral_prototype + prior + order    | delta_m4              |      1.612 |
| neutral_prototype + prior + order    | w_z_neutral_prototype |      0.294 |
| neutral_prototype + prior + order    | w_z_prior             |      0.872 |
| neutral_prototype + prior + order    | gamma_alt_continues   |      0.08  |
| neutral_prototype + prior + order    | gamma_alt_breaks      |     -0.093 |
| neutral_prototype + prior + order    | gamma_block_continues |      1.031 |
| neutral_prototype + prior + order    | gamma_block_breaks    |     -0.279 |
| neutral_prototype + prior + order    | gamma_last_correct    |     -0.298 |
| neutral_prototype + prior + order    | beta_bar              |      0.954 |
| neutral_prototype + prior + order    | beta_foo              |     -0.175 |
| neutral_prototype + prior + order    | beta_zap              |     -0.477 |
| neutral_prototype + prior + order    | beta_zip              |      0.064 |
| theory + prior + order               | delta_m4              |      1.551 |
| theory + prior + order               | alpha                 |      0.415 |
| theory + prior + order               | w_z_prior             |      0.865 |
| theory + prior + order               | gamma_alt_continues   |      0.076 |
| theory + prior + order               | gamma_alt_breaks      |     -0.087 |
| theory + prior + order               | gamma_block_continues |      1.023 |
| theory + prior + order               | gamma_block_breaks    |     -0.273 |
| theory + prior + order               | gamma_last_correct    |     -0.294 |
| theory + prior + order               | beta_bar              |      0.241 |
| theory + prior + order               | beta_foo              |     -0.167 |
| theory + prior + order               | beta_zap              |     -0.451 |
| theory + prior + order               | beta_zip              |      0.058 |
| theory + order                       | delta_m4              |      1.222 |
| theory + order                       | alpha                 |      0.309 |
| theory + order                       | gamma_alt_continues   |      0.173 |
| theory + order                       | gamma_alt_breaks      |     -0.229 |
| theory + order                       | gamma_block_continues |      1.242 |
| theory + order                       | gamma_block_breaks    |     -0.865 |
| theory + order                       | gamma_last_correct    |     -0.216 |
| theory + order                       | beta_bar              |      0.339 |
| theory + order                       | beta_foo              |     -0.081 |
| theory + order                       | beta_zap              |     -1.019 |
| theory + order                       | beta_zip              |      0.37  |
| neutral_prototype                    | delta_m4              |      1.216 |
| neutral_prototype                    | w_z_neutral_prototype |      0.224 |
| neutral_prototype                    | beta_bar              |      0.816 |
| neutral_prototype                    | beta_foo              |     -0.062 |
| neutral_prototype                    | beta_zap              |     -0.944 |
| neutral_prototype                    | beta_zip              |      0.295 |
| neutral_prototype + order            | delta_m4              |      1.246 |
| neutral_prototype + order            | w_z_neutral_prototype |      0.247 |
| neutral_prototype + order            | gamma_alt_continues   |      0.174 |
| neutral_prototype + order            | gamma_alt_breaks      |     -0.234 |
| neutral_prototype + order            | gamma_block_continues |      1.259 |
| neutral_prototype + order            | gamma_block_breaks    |     -0.872 |
| neutral_prototype + order            | gamma_last_correct    |     -0.219 |
| neutral_prototype + order            | beta_bar              |      0.882 |
| neutral_prototype + order            | beta_foo              |     -0.091 |
| neutral_prototype + order            | beta_zap              |     -1.044 |
| neutral_prototype + order            | beta_zip              |      0.367 |
| theory + neutral_prototype + order   | delta_m4              |      1.185 |
| theory + neutral_prototype + order   | alpha                 |      0.165 |
| theory + neutral_prototype + order   | w_z_neutral_prototype |      0.219 |
| theory + neutral_prototype + order   | gamma_alt_continues   |      0.173 |
| theory + neutral_prototype + order   | gamma_alt_breaks      |     -0.233 |
| theory + neutral_prototype + order   | gamma_block_continues |      1.263 |
| theory + neutral_prototype + order   | gamma_block_breaks    |     -0.876 |
| theory + neutral_prototype + order   | gamma_last_correct    |     -0.22  |
| theory + neutral_prototype + order   | beta_bar              |      0.637 |
| theory + neutral_prototype + order   | beta_foo              |     -0.09  |
| theory + neutral_prototype + order   | beta_zap              |     -1.046 |
| theory + neutral_prototype + order   | beta_zip              |      0.368 |
| P6 model (theory + order, no m term) | alpha                 |      0.581 |
| P6 model (theory + order, no m term) | gamma_alt_continues   |     -0.391 |
| P6 model (theory + order, no m term) | gamma_alt_breaks      |     -0.858 |
| P6 model (theory + order, no m term) | gamma_block_continues |      0.618 |
| P6 model (theory + order, no m term) | gamma_block_breaks    |     -1.429 |
| P6 model (theory + order, no m term) | gamma_last_correct    |     -0.181 |
| P6 model (theory + order, no m term) | beta_bar              |      0.518 |
| P6 model (theory + order, no m term) | beta_foo              |     -0.059 |
| P6 model (theory + order, no m term) | beta_zap              |     -0.936 |
| P6 model (theory + order, no m term) | beta_zip              |      0.375 |

![predictor](exp1_prompt_predictor.png)


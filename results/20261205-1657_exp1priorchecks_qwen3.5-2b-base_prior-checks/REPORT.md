# Checks of the content-free prior (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-036).** Choices on val; test is `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; theory `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (layer 13). The prior is the model's log-odds with the query replaced by "N/A" (`cf_margin`).

## 1. "N/A" vs the batch estimate (val fixed context, 452 contexts, 6030 prompts)

Batch estimate on "N/A": slope 1.098, intercept -0.604, R^2 0.641; gap (N/A - batch) mean +0.581, SD 0.517 (SD of N/A 0.625, of batch 0.857).

Accuracy (prompt-weighted over contexts): raw 0.716, after N/A calibration 0.715, after leave-one-out batch calibration 0.835 (label-stratified: uses the categories of the *other* queries, never the scored one's) or 0.812 (plain mean, no labels, as published), best threshold per context 0.911; within-context AUROC 0.886. Accuracy-optimal weight: N/A w = 0.55 (0.732), batch w = 1.05 (0.837).

| m   |   n_contexts |   n_prompts |   bc_on_cf_slope |   bc_on_cf_intercept |   bc_cf_r2 |   gap_mean |   gap_sd |   cf_sd |   bc_sd |   mean_auroc |   mean_acc_raw |   mean_acc_cc |   mean_acc_bc_loo |   mean_acc_bc_unlab |   mean_acc_oracle |
|:----|-------------:|------------:|-----------------:|---------------------:|-----------:|-----------:|---------:|--------:|--------:|-------------:|---------------:|--------------:|------------------:|--------------------:|------------------:|
| all |          452 |        6030 |            1.098 |               -0.604 |      0.641 |      0.581 |    0.517 |   0.625 |   0.857 |        0.886 |          0.716 |         0.715 |             0.835 |               0.812 |             0.911 |
| 2   |          240 |        3584 |            1.085 |               -0.538 |      0.821 |      0.518 |    0.373 |   0.725 |   0.868 |        0.813 |          0.599 |         0.61  |             0.754 |               0.74  |             0.86  |
| 4   |          212 |        2446 |            1.122 |               -0.679 |      0.428 |      0.653 |    0.635 |   0.488 |   0.837 |        0.992 |          0.887 |         0.87  |             0.954 |               0.917 |             0.987 |

## 2. What generates the prior (test)

Mean prior (first-label log-odds, no query) by m = 2 label order (F = the label set's first word), with each rule's prediction (+1 first, -1 second):

| seq   |    n |   cf_first |   cf_first_sd |   margin_first |   order_part |   label_lean |   recency |   anti_recency |   bigram_successor |   alternation |   period4_cycle |
|:------|-----:|-----------:|--------------:|---------------:|-------------:|-------------:|----------:|---------------:|-------------------:|--------------:|----------------:|
| FFSS  | 7440 |     -0.846 |         1.089 |         -1.161 |       -0.376 |       -0.47  |        -1 |              1 |                 -1 |           nan |               1 |
| FSFS  | 7440 |      0.426 |         1.03  |          0.438 |        0.781 |       -0.356 |        -1 |              1 |                  1 |             1 |               1 |
| FSSF  | 7440 |      0.037 |         0.658 |         -0.398 |        0.372 |       -0.335 |         1 |             -1 |                 -1 |           nan |               1 |
| SFFS  | 7440 |     -0.707 |         0.936 |         -0.367 |       -0.372 |       -0.335 |        -1 |              1 |                  1 |           nan |              -1 |
| SFSF  | 7440 |     -1.137 |         0.694 |         -1.387 |       -0.781 |       -0.356 |         1 |             -1 |                 -1 |            -1 |              -1 |
| SSFF  | 7440 |     -0.094 |         0.532 |          0.34  |        0.376 |       -0.47  |         1 |             -1 |                  1 |           nan |              -1 |

`order_part` = half the difference from the mirror order (flips with the labels); `label_lean` = half the sum (a standing lean toward one label word). Share of orders where a rule matches the sign of `order_part`: {'recency': 0.6666666666666666, 'anti_recency': 0.3333333333333333, 'bigram_successor': 0.6666666666666666, 'alternation': 1.0, 'period4_cycle': 0.6666666666666666}.

Prior from the label sequence alone (positions from the end per m, label set; fitted on val): R^2 val 0.679, test 0.684 (shuffled sequences, 95th percentile: 0.007).

Correctness models (probit with order, m and label intercepts; fitted on val):

| model                              |   val_oof_loglik |   test_loglik |   test_auroc |   coef_w_z_prior |   coef_w_z_prior_seq |   coef_w_z_neutral_prototype |   coef_w_z_px |   test_gain_over_order |   val_gain_over_order |
|:-----------------------------------|-----------------:|--------------:|-------------:|-----------------:|---------------------:|-----------------------------:|--------------:|-----------------------:|----------------------:|
| order                              |          -0.413  |       -0.4037 |       0.8418 |         nan      |             nan      |                     nan      |      nan      |                 0      |                0      |
| measured prior + order             |          -0.3544 |       -0.3448 |       0.8911 |           1.0402 |             nan      |                     nan      |      nan      |                 0.0589 |                0.0586 |
| sequence-predicted prior + order   |          -0.4116 |       -0.4022 |       0.8461 |         nan      |               0.3015 |                     nan      |      nan      |                 0.0015 |                0.0014 |
| measured prior + prototype + order |          -0.343  |       -0.3344 |       0.8988 |           1.08   |             nan      |                       0.2716 |      nan      |                 0.0693 |                0.07   |
| measured prior x prototype + order |          -0.3416 |       -0.3337 |       0.8995 |           1.0743 |             nan      |                       0.2447 |       -0.1151 |                 0.07   |                0.0714 |

The sequence-predicted prior keeps **3%** of the measured prior's test gain over order.

## 3. The theory against the LLM with the prior removed (test)

| llm_error                    |   w |   rho_within_m |   ci_low |   ci_high |   n_tasks |   rho_m2 |   rho_m4 |
|:-----------------------------|----:|---------------:|---------:|----------:|----------:|---------:|---------:|
| raw                          | 0   |          0.398 |    0.236 |     0.522 |      1860 |    0.32  |    0.476 |
| prior removed (w = 0.6, val) | 0.6 |          0.447 |    0.292 |     0.569 |      1860 |    0.395 |    0.498 |
| prior removed (w = 1)        | 1   |          0.449 |    0.297 |     0.576 |      1860 |    0.41  |    0.488 |

## 4. Additivity (val fixed context)

|   r2_additive |   r2_items_only |   r2_context_only |   corr_gamma_cf |   corr_gamma_bc |   evidence_slope_mean |   evidence_slope_sd |   corr_slope_abs_gamma |   interaction_test_gain |
|--------------:|----------------:|------------------:|----------------:|----------------:|----------------------:|--------------------:|-----------------------:|------------------------:|
|         0.704 |           0.071 |             0.405 |           0.759 |           0.939 |                 0.666 |               2.384 |                 -0.212 |                   0.001 |

`r2_additive`: margin = item term + sign x context bias; `corr_gamma_cf` / `corr_gamma_bc`: the fitted context bias against N/A and the batch estimate; `corr_slope_abs_gamma`: whether the item evidence is read more weakly in strongly biased contexts (drift-like); `interaction_test_gain`: test log-likelihood gain of a prior x prototype term.

## 5. Comparator by stratum (test)

|   m | pattern_answer   |     n |   llm |   theory |   prototype_neutral |   prototype_incontext |   decoder_query_item |   decoder_decision |
|----:|:-----------------|------:|------:|---------:|--------------------:|----------------------:|---------------------:|-------------------:|
|   2 | breaks           | 14880 | 0.328 |    0.911 |               0.955 |                 0.788 |                0.839 |              0.866 |
|   2 | continues        | 14880 | 0.874 |    0.911 |               0.957 |                 0.866 |                0.887 |              0.906 |
|   2 | none             | 14880 | 0.622 |    0.911 |               0.957 |                 0.874 |                0.871 |              0.876 |
|   4 | none             | 44640 | 0.882 |    0.961 |               0.979 |                 0.898 |                0.931 |              0.968 |

`prototype_incontext`: the prototype learner on the prompt's own demos in the model's own in-context states (an m-shot learner); `decoder_*`: the linear decoder trained across prompts (readout alignment), which can partly learn the task.

![checks](prior_checks.png)


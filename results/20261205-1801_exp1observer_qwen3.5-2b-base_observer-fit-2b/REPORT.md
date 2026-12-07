# Observer fit on val (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-037, T-102).**

Evidence: state 7, shrinkage 1.0, calibration k = 0.01192. Ideal observer accuracy 0.9670 (Euclidean prototype, Sorscher's learner: 0.9670). Sequence prior: alpha_trans 1.0, alpha_label 0.05, R^2 0.572 (val).

## Observers (val, out of fold over category pairs)

| model                  |   val_oof_loglik |   gain_over_order |
|:-----------------------|-----------------:|------------------:|
| bayesian               |          -0.4008 |            0.0122 |
| simple                 |          -0.4018 |            0.0112 |
| switching              |          -0.4522 |           -0.0392 |
| ideal                  |          -1.5728 |           -1.1598 |
| order                  |          -0.413  |            0      |
| theory + order         |          -0.4102 |            0.0028 |
| prototype + order      |          -0.4036 |            0.0094 |
| measured prior + order |          -0.3544 |            0.0586 |

## Bayesian observer weights (val, category bootstrap)

| parameter               |   estimate |   ci_low |   ci_high |
|:------------------------|-----------:|---------:|----------:|
| w_trans_m2              |     1.6714 |   1.5672 |    1.7861 |
| w_trans_m4              |     0.1049 |  -0.0204 |    0.2594 |
| w_label_m2              |    18.0273 |  15.3294 |   21.0578 |
| w_label_m4              |   -15.2855 | -18.4518 |  -12.1706 |
| w_evidence_m2           |     0.0709 |   0.0519 |    0.0871 |
| w_evidence_m4           |     0.1998 |   0.1649 |    0.2335 |
| b_label                 |    -0.635  |  -0.8909 |   -0.3792 |
| b_label_zip_zap         |    -0.5896 |  -0.9317 |   -0.2342 |
| a_m2                    |     0.2289 |   0.1543 |    0.317  |
| a_m4                    |     1.164  |   0.9961 |    1.4281 |
| prior_to_evidence_sd_m2 |     5.0614 |   3.9062 |    7.2151 |
| evidence_weight_m2      |     0.0709 |   0.0519 |    0.0871 |
| prior_to_evidence_sd_m4 |     0.8071 |   0.6261 |    1.071  |
| evidence_weight_m4      |     0.1998 |   0.1649 |    0.2335 |

## The sequence prior (R^2 of the content-free margin)

| model                                |    r2 |   r2_m2 |   r2_m4 |
|:-------------------------------------|------:|--------:|--------:|
| DBM (transitions + labels)           | 0.572 |   0.599 |   0.528 |
| DBM transitions only                 | 0.551 |   0.546 |   0.558 |
| DBM labels only                      | 0.462 |   0.397 |   0.571 |
| linear model of positions (flexible) | 0.679 |   0.669 |   0.695 |
| pattern categories x last label      | 0.706 |   0.783 |   0.577 |

## Calibration with no extra model runs (accuracy)

| data                                        |     n |   raw |   content_free |   sequence_predicted_bias |   batch_plain |   batch_by_label |   best_threshold |   n_known_label_set |   raw_known_label_set |
|:--------------------------------------------|------:|------:|---------------:|--------------------------:|--------------:|-----------------:|-----------------:|--------------------:|----------------------:|
| fixed context (val, out of fold over pairs) |  6030 | 0.716 |          0.715 |                     0.752 |         0.812 |            0.835 |            0.911 |                 nan |               nan     |
| main (val)                                  | 83616 | 0.734 |          0.736 |                     0.772 |       nan     |          nan     |          nan     |               41808 |                 0.748 |

## Theory vs model (Spearman within m)

| comparison                                                         |   rho_within_m |   ci_low |   ci_high |   rho_m2 |   rho_m4 |
|:-------------------------------------------------------------------|---------------:|---------:|----------:|---------:|---------:|
| pair: theory error vs model soft error                             |          0.591 |    0.402 |     0.719 |    0.602 |    0.579 |
| pair: theory sensitivity vs model d'                               |          0.592 |    0.417 |     0.709 |    0.595 |    0.588 |
| pair: theory sensitivity vs model AUROC                            |          0.59  |    0.417 |     0.705 |    0.59  |    0.591 |
| pair: theory criterion vs model criterion                          |         -0.101 |   -0.44  |     0.19  |   -0.071 |   -0.135 |
| task: theory error vs model soft error (raw)                       |          0.388 |    0.238 |     0.508 |    0.342 |    0.441 |
| task: theory error vs soft error, predicted sequence prior removed |          0.382 |    0.237 |     0.502 |    0.345 |    0.425 |

Split-half reliability of d' (Spearman-Brown): {2: 0.7924344911406505, 4: 0.8493419260860954}.

## Readout efficiency

| position   |   state | prompts                  |     n |   auroc_model |   auroc_decoder |   dprime_model |   dprime_decoder |   readout_efficiency |
|:-----------|--------:|:-------------------------|------:|--------------:|----------------:|---------------:|-----------------:|---------------------:|
| decision   |      20 | m = 2, all               | 44640 |         0.662 |           0.959 |          0.59  |            2.465 |                0.239 |
| decision   |      20 | m = 4, all               | 38976 |         0.969 |           0.995 |          2.634 |            3.638 |                0.724 |
| decision   |      20 | m = 2, no simple pattern | 14880 |         0.693 |           0.955 |          0.715 |            2.394 |                0.299 |
| query_item |      16 | m = 2, all               | 44640 |         0.662 |           0.948 |          0.59  |            2.303 |                0.256 |
| query_item |      16 | m = 4, all               | 38976 |         0.969 |           0.985 |          2.634 |            3.066 |                0.859 |
| query_item |      16 | m = 2, no simple pattern | 14880 |         0.693 |           0.956 |          0.715 |            2.407 |                0.297 |


# Observer evaluated on test (Qwen/Qwen3.5-9B-Base)

**EXPLORATORY (D-037, T-102).**

Frozen spec evaluated once.
Ideal observer accuracy 0.9594 (Euclidean prototype: 0.9370).

## Observers (test)

| model                  |   test_loglik |   test_auroc |   loglik_m2 |   loglik_m4 |
|:-----------------------|--------------:|-------------:|------------:|------------:|
| bayesian               |       -0.3113 |       0.8826 |     -0.4853 |     -0.1373 |
| simple                 |       -0.3138 |       0.8802 |     -0.4872 |     -0.1403 |
| switching              |       -0.3472 |       0.8405 |     -0.5447 |     -0.1498 |
| ideal                  |       -1.0595 |       0.6168 |     -1.8802 |     -0.2387 |
| order                  |       -0.3173 |       0.8755 |     -0.4824 |     -0.1521 |
| theory + order         |       -0.3141 |       0.8798 |     -0.4816 |     -0.1465 |
| prototype + order      |       -0.3112 |       0.8821 |     -0.4781 |     -0.1442 |
| measured prior + order |       -0.2648 |       0.9201 |     -0.3701 |     -0.1594 |

## Gains (test, category bootstrap)

| full                   | base              |    gain |   ci_low |   ci_high |   gain_m2 |   gain_m4 |
|:-----------------------|:------------------|--------:|---------:|----------:|----------:|----------:|
| bayesian               | order             |  0.0059 |   0.0029 |    0.0091 |   -0.0029 |    0.0148 |
| simple                 | order             |  0.0035 |   0.0006 |    0.0062 |   -0.0048 |    0.0118 |
| switching              | order             | -0.03   |  -0.0361 |   -0.024  |   -0.0622 |    0.0023 |
| ideal                  | order             | -0.7422 |  -0.8502 |   -0.62   |   -1.3978 |   -0.0866 |
| theory + order         | order             |  0.0032 |   0.0013 |    0.0056 |    0.0008 |    0.0056 |
| prototype + order      | order             |  0.0061 |   0.0037 |    0.0084 |    0.0043 |    0.0079 |
| measured prior + order | order             |  0.0525 |   0.0435 |    0.0605 |    0.1123 |   -0.0073 |
| bayesian               | switching         |  0.0359 |   0.0309 |    0.0416 |    0.0593 |    0.0125 |
| bayesian               | prototype + order | -0.0001 |  -0.002  |    0.0015 |   -0.0072 |    0.0069 |
| bayesian               | simple            |  0.0024 |   0.0006 |    0.0045 |    0.0019 |    0.003  |
| measured prior + order | bayesian          |  0.0466 |   0.037  |    0.0558 |    0.1152 |   -0.0221 |

## The sequence prior (R^2 of the content-free margin)

| model                                |    r2 |   r2_m2 |   r2_m4 |
|:-------------------------------------|------:|--------:|--------:|
| DBM (transitions + labels)           | 0.246 |   0.242 |   0.221 |
| DBM transitions only                 | 0.202 |   0.096 |   0.337 |
| DBM labels only                      | 0.232 |   0.229 |   0.202 |
| linear model of positions (flexible) | 0.387 |   0.347 |   0.424 |
| pattern categories x last label      | 0.629 |   0.738 |   0.435 |

## Calibration with no extra model runs (accuracy)

| data        |     n |   raw |   content_free |
|:------------|------:|------:|---------------:|
| main (test) | 89280 | 0.825 |          0.888 |

## Theory vs model (Spearman within m)

| comparison                                                         |   rho_within_m |   ci_low |   ci_high |   rho_m2 |   rho_m4 |
|:-------------------------------------------------------------------|---------------:|---------:|----------:|---------:|---------:|
| pair: theory error vs model soft error                             |          0.466 |    0.312 |     0.625 |    0.384 |    0.549 |
| pair: theory sensitivity vs model d'                               |          0.49  |    0.357 |     0.63  |    0.389 |    0.591 |
| pair: theory sensitivity vs model AUROC                            |          0.46  |    0.329 |     0.592 |    0.385 |    0.534 |
| pair: theory criterion vs model criterion                          |          0.201 |   -0.133 |     0.491 |    0.24  |    0.161 |
| task: theory error vs model soft error (raw)                       |          0.405 |    0.244 |     0.531 |    0.321 |    0.49  |
| task: theory error vs soft error, predicted sequence prior removed |          0.413 |    0.255 |     0.55  |    0.328 |    0.498 |

Split-half reliability of d' (Spearman-Brown): {2: 0.8459821835928044, 4: 0.8735303675087883}.

## Label orders: frozen prior vs measured

|   m |   n_orders | prediction      | observed       |   spearman |   spearman_p |   pearson |
|----:|-----------:|:----------------|:---------------|-----------:|-------------:|----------:|
|   2 |          6 | predicted_prior | measured_prior |      0.543 |        0.266 |     0.754 |
|   2 |          6 | predicted_prior | model_logodds  |      0.943 |        0.005 |     0.759 |
|   4 |          6 | predicted_prior | measured_prior |     -0.2   |        0.704 |    -0.167 |
|   4 |          6 | predicted_prior | model_logodds  |      0.314 |        0.544 |    -0.015 |

|   m | seq      |    n |   predicted_prior |   measured_prior |   model_logodds |   accuracy |
|----:|:---------|-----:|------------------:|-----------------:|----------------:|-----------:|
|   2 | FFSS     | 7440 |            -0.025 |           -0.698 |          -0.967 |      0.628 |
|   2 | FSFS     | 7440 |             0.317 |            0.383 |           0.793 |      0.642 |
|   2 | FSSF     | 7440 |             0.235 |            0.488 |           0.355 |      0.681 |
|   2 | SFFS     | 7440 |             0.275 |            0.132 |           0.37  |      0.705 |
|   2 | SFSF     | 7440 |             0.192 |            0.316 |           0.239 |      0.705 |
|   2 | SSFF     | 7440 |             0.534 |            0.392 |           0.389 |      0.775 |
|   4 | FFSSSFSF | 7440 |             0.176 |            0.056 |          -0.096 |      0.969 |
|   4 | FSSFFFSS | 7440 |             0.038 |            0.504 |           0.441 |      0.939 |
|   4 | FSSFSFFS | 7440 |             0.294 |            0.395 |           0.532 |      0.952 |
|   4 | SFFSFSSF | 7440 |             0.215 |            0.253 |           0.053 |      0.974 |
|   4 | SFFSSSFF | 7440 |             0.472 |            0.225 |           0.116 |      0.968 |
|   4 | SSFFFSFS | 7440 |             0.334 |            0.479 |           0.519 |      0.957 |

## Readout efficiency

| position   |   state | prompts                  |     n |   auroc_model |   auroc_decoder |   dprime_model |   dprime_decoder |   readout_efficiency |
|:-----------|--------:|:-------------------------|------:|--------------:|----------------:|---------------:|-----------------:|---------------------:|
| decision   |      24 | m = 2, all               | 44640 |         0.779 |           0.984 |          1.089 |            3.017 |                0.361 |
| decision   |      24 | m = 4, all               | 44640 |         0.995 |           0.999 |          3.657 |            4.41  |                0.829 |
| decision   |      24 | m = 2, no simple pattern | 14880 |         0.798 |           0.98  |          1.178 |            2.905 |                0.406 |
| query_item |      20 | m = 2, all               | 44640 |         0.779 |           0.964 |          1.089 |            2.538 |                0.429 |
| query_item |      20 | m = 4, all               | 44640 |         0.995 |           0.996 |          3.657 |            3.744 |                0.977 |
| query_item |      20 | m = 2, no simple pattern | 14880 |         0.798 |           0.96  |          1.178 |            2.483 |                0.475 |


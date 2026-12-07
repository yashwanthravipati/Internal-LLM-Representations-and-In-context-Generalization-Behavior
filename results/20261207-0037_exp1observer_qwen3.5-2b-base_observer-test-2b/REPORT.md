# Observer evaluated on test (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-037, T-102).**

Frozen spec evaluated once.
Ideal observer accuracy 0.9677 (Euclidean prototype: 0.9677).

## Observers (test)

| model                  |   test_loglik |   test_auroc |   loglik_m2 |   loglik_m4 |
|:-----------------------|--------------:|-------------:|------------:|------------:|
| bayesian               |       -0.3927 |       0.8561 |     -0.4826 |     -0.3028 |
| simple                 |       -0.3929 |       0.8561 |     -0.4828 |     -0.3031 |
| switching              |       -0.4446 |       0.8092 |     -0.5449 |     -0.3444 |
| ideal                  |       -1.5591 |       0.6024 |     -2.3968 |     -0.7214 |
| order                  |       -0.4037 |       0.8418 |     -0.4854 |     -0.322  |
| theory + order         |       -0.4009 |       0.8474 |     -0.485  |     -0.3167 |
| prototype + order      |       -0.3947 |       0.8533 |     -0.483  |     -0.3065 |
| measured prior + order |       -0.3448 |       0.8911 |     -0.3879 |     -0.3016 |

## Gains (test, category bootstrap)

| full                   | base              |    gain |   ci_low |   ci_high |   gain_m2 |   gain_m4 |
|:-----------------------|:------------------|--------:|---------:|----------:|----------:|----------:|
| bayesian               | order             |  0.011  |   0.0063 |    0.0151 |    0.0027 |    0.0192 |
| simple                 | order             |  0.0108 |   0.0073 |    0.0144 |    0.0026 |    0.019  |
| switching              | order             | -0.0409 |  -0.046  |   -0.0337 |   -0.0596 |   -0.0223 |
| ideal                  | order             | -1.1554 |  -1.2823 |   -1.0103 |   -1.9114 |   -0.3994 |
| theory + order         | order             |  0.0028 |   0.001  |    0.0048 |    0.0003 |    0.0053 |
| prototype + order      | order             |  0.009  |   0.0063 |    0.0119 |    0.0024 |    0.0155 |
| measured prior + order | order             |  0.0589 |   0.0511 |    0.0649 |    0.0975 |    0.0204 |
| bayesian               | switching         |  0.0519 |   0.0446 |    0.0575 |    0.0623 |    0.0415 |
| bayesian               | prototype + order |  0.002  |  -0.0008 |    0.0041 |    0.0003 |    0.0037 |
| bayesian               | simple            |  0.0002 |  -0.0019 |    0.002  |    0.0001 |    0.0002 |
| measured prior + order | bayesian          |  0.048  |   0.0389 |    0.0555 |    0.0947 |    0.0012 |

## The sequence prior (R^2 of the content-free margin)

| model                                |    r2 |   r2_m2 |   r2_m4 |
|:-------------------------------------|------:|--------:|--------:|
| DBM (transitions + labels)           | 0.565 |   0.607 |   0.503 |
| DBM transitions only                 | 0.55  |   0.558 |   0.538 |
| DBM labels only                      | 0.455 |   0.391 |   0.548 |
| linear model of positions (flexible) | 0.684 |   0.681 |   0.688 |
| pattern categories x last label      | 0.694 |   0.79  |   0.556 |

## Calibration with no extra model runs (accuracy)

| data        |     n |   raw |   content_free |   n_known_label_set |   raw_known_label_set |   sequence_predicted_bias |
|:------------|------:|------:|---------------:|--------------------:|----------------------:|--------------------------:|
| main (test) | 89280 | 0.745 |          0.743 |               44640 |                 0.761 |                     0.783 |

## Theory vs model (Spearman within m)

| comparison                                                         |   rho_within_m |   ci_low |   ci_high |   rho_m2 |   rho_m4 |
|:-------------------------------------------------------------------|---------------:|---------:|----------:|---------:|---------:|
| pair: theory error vs model soft error                             |          0.566 |    0.387 |     0.722 |    0.518 |    0.615 |
| pair: theory sensitivity vs model d'                               |          0.56  |    0.375 |     0.709 |    0.526 |    0.595 |
| pair: theory sensitivity vs model AUROC                            |          0.554 |    0.379 |     0.698 |    0.499 |    0.609 |
| pair: theory criterion vs model criterion                          |         -0.073 |   -0.361 |     0.168 |    0.016 |   -0.161 |
| task: theory error vs model soft error (raw)                       |          0.398 |    0.227 |     0.516 |    0.32  |    0.476 |
| task: theory error vs soft error, predicted sequence prior removed |          0.398 |    0.232 |     0.514 |    0.325 |    0.471 |

Split-half reliability of d' (Spearman-Brown): {2: 0.7146647791659437, 4: 0.8606147027384708}.

## Label orders: frozen prior vs measured

|   m |   n_orders | prediction      | observed       |   spearman |   spearman_p |   pearson |
|----:|-----------:|:----------------|:---------------|-----------:|-------------:|----------:|
|   2 |          6 | predicted_prior | measured_prior |      0.829 |        0.042 |     0.871 |
|   2 |          6 | predicted_prior | model_logodds  |      1     |        0     |     0.992 |
|   4 |          6 | predicted_prior | measured_prior |      0.314 |        0.544 |     0.085 |
|   4 |          6 | predicted_prior | model_logodds  |     -0.029 |        0.957 |    -0.083 |

|   m | seq      |    n |   predicted_prior |   measured_prior |   model_logodds |   accuracy |
|----:|:---------|-----:|------------------:|-----------------:|----------------:|-----------:|
|   2 | FFSS     | 7440 |            -0.774 |           -0.846 |          -1.161 |      0.588 |
|   2 | FSFS     | 7440 |             0.162 |            0.426 |           0.438 |      0.581 |
|   2 | FSSF     | 7440 |            -0.45  |            0.037 |          -0.398 |      0.613 |
|   2 | SFFS     | 7440 |            -0.345 |           -0.707 |          -0.367 |      0.632 |
|   2 | SFSF     | 7440 |            -0.957 |           -1.137 |          -1.387 |      0.535 |
|   2 | SSFF     | 7440 |            -0.02  |           -0.094 |           0.34  |      0.7   |
|   4 | FFSSSFSF | 7440 |            -0.356 |           -0.034 |          -0.508 |      0.866 |
|   4 | FSSFFFSS | 7440 |            -0.68  |           -0.132 |          -0.209 |      0.91  |
|   4 | FSSFSFFS | 7440 |            -0.196 |           -0.028 |          -0.144 |      0.893 |
|   4 | SFFSFSSF | 7440 |            -0.599 |           -0.702 |          -0.769 |      0.85  |
|   4 | SFFSSSFF | 7440 |            -0.115 |           -0.604 |          -0.701 |      0.861 |
|   4 | SSFFFSFS | 7440 |            -0.439 |           -0.769 |          -0.23  |      0.911 |

## Readout efficiency

| position   |   state | prompts                  |     n |   auroc_model |   auroc_decoder |   dprime_model |   dprime_decoder |   readout_efficiency |
|:-----------|--------:|:-------------------------|------:|--------------:|----------------:|---------------:|-----------------:|---------------------:|
| decision   |      20 | m = 2, all               | 44640 |         0.661 |           0.951 |          0.587 |            2.343 |                0.251 |
| decision   |      20 | m = 4, all               | 44640 |         0.966 |           0.995 |          2.586 |            3.658 |                0.707 |
| decision   |      20 | m = 2, no simple pattern | 14880 |         0.693 |           0.947 |          0.715 |            2.283 |                0.313 |
| query_item |      16 | m = 2, all               | 44640 |         0.661 |           0.94  |          0.587 |            2.196 |                0.268 |
| query_item |      16 | m = 4, all               | 44640 |         0.966 |           0.983 |          2.586 |            3.011 |                0.859 |
| query_item |      16 | m = 2, no simple pattern | 14880 |         0.693 |           0.946 |          0.715 |            2.273 |                0.314 |


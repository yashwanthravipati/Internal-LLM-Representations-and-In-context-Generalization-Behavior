# Size of the order bias over the 70 new orders (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY, POST HOC (D-038 part B).** Every prediction of an order comes from a fit on the other 69 orders (leave one order out). Intervals: resampling orders (order metrics), category bootstrap (prompt log-likelihood gains); 1000 draws. A refitted intercept moves against the held-out order, which penalises the per-order metrics of every refitted model (most visibly `frozen + level`); the prompt log-likelihood gain is the fair comparison.

| target                       | predictor                          |   pearson | pearson_ci      |   spearman |   calibration_slope | calibration_slope_ci   |   mae | mae_ci         |     r2 |   pred_min |   pred_max |   obs_min |   obs_max |   prompt_loglik |
|:-----------------------------|:-----------------------------------|----------:|:----------------|-----------:|--------------------:|:-----------------------|------:|:---------------|-------:|-----------:|-----------:|----------:|----------:|----------------:|
| model log-odds (first label) | frozen DBM prior, as is            |     0.863 | [0.767, 0.921]  |      0.703 |               1.686 | [1.354, 1.915]         | 0.733 | [0.650, 0.823] | -0.51  |     -0.667 |      1.168 |    -2.55  |     1.626 |         nan     |
| model log-odds (first label) | frozen DBM prior, rescaled (LOO)   |     0.852 | [0.751, 0.913]  |      0.682 |               0.997 | [0.788, 1.146]         | 0.272 | [0.221, 0.327] |  0.725 |     -1.938 |      1.012 |    -2.55  |     1.626 |         nan     |
| model log-odds (first label) | measured N/A prior, rescaled (LOO) |     0.735 | [0.562, 0.840]  |      0.671 |               0.991 | [0.709, 1.190]         | 0.35  | [0.283, 0.423] |  0.54  |     -1.64  |      1.04  |    -2.55  |     1.626 |         nan     |
| accuracy                     | frozen                             |     0.159 | [-0.070, 0.418] |      0.386 |               0.688 | [-0.344, 1.687]        | 0.061 | [0.046, 0.078] | -0.028 |      0.854 |      0.91  |     0.538 |     0.975 |          -0.343 |
| accuracy                     | frozen + level                     |     0.103 | [-0.131, 0.375] |      0.063 |               0.407 | [-0.566, 1.355]        | 0.065 | [0.052, 0.082] | -0.012 |      0.835 |      0.895 |     0.538 |     0.975 |          -0.342 |
| accuracy                     | prior weight                       |     0.832 | [0.684, 0.907]  |      0.519 |               1.206 | [0.970, 1.416]         | 0.039 | [0.031, 0.048] |  0.673 |      0.613 |      0.92  |     0.538 |     0.975 |          -0.284 |
| accuracy                     | all m = 4 weights                  |     0.802 | [0.636, 0.894]  |      0.445 |               1.028 | [0.795, 1.204]         | 0.04  | [0.032, 0.050] |  0.642 |      0.591 |      0.93  |     0.538 |     0.975 |          -0.282 |

## Prompt log-likelihood gain over the frozen observer

| model             | base   |   gain |   ci_low |   ci_high |
|:------------------|:-------|-------:|---------:|----------:|
| frozen + level    | frozen | 0.001  |  -0.0059 |    0.0096 |
| prior weight      | frozen | 0.0591 |   0.0406 |    0.0807 |
| all m = 4 weights | frozen | 0.0605 |   0.0374 |    0.0824 |

DBM prior -> model log-odds (all 70 orders): slope 1.686, intercept -0.885.

Weights refitted on all 70 orders (descriptive): {"frozen + level": [-0.215], "prior weight": [3.675, 1.285], "all m = 4 weights": [3.835, 0.196, -0.897, 0.0, 1.448]}

![order size](order_size.png)


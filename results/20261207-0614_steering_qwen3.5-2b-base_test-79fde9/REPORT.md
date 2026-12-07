# Order-direction ablation on test (Qwen/Qwen3.5-2B-Base)

**D-031 (exploratory).** State 19 from `results/20261207-0547_steering_qwen3.5-2b-base_select-311300` (val); each prompt ablated along its own label set's direction. 44640 m = 2 prompts; on 6000 of them: 3 variance-matched and 3 isotropic random directions and the correct-label direction (positive control). 95% CIs: category bootstrap.

| condition   |     n |   projection_var |   accuracy |   order_effect |   accuracy_continues |   accuracy_breaks |   accuracy_none |
|:------------|------:|-----------------:|-----------:|---------------:|---------------------:|------------------:|----------------:|
| unablated   | 44640 |          nan     |      0.608 |          0.545 |                0.874 |             0.328 |           0.622 |
| ablated     | 44640 |            1.09  |      0.607 |          0.452 |                0.828 |             0.376 |           0.616 |
| matched_0   |  6000 |            1.09  |      0.606 |          0.556 |                0.88  |             0.324 |           0.616 |
| matched_1   |  6000 |            1.09  |      0.605 |          0.488 |                0.845 |             0.358 |           0.612 |
| matched_2   |  6000 |            1.09  |      0.602 |          0.514 |                0.856 |             0.342 |           0.608 |
| random_0    |  6000 |            0.014 |      0.603 |          0.54  |                0.869 |             0.328 |           0.612 |
| random_1    |  6000 |            0.015 |      0.603 |          0.542 |                0.869 |             0.328 |           0.612 |
| random_2    |  6000 |            0.025 |      0.603 |          0.542 |                0.869 |             0.328 |           0.612 |
| category    |  6000 |            0.61  |      0.56  |          0.502 |                0.814 |             0.311 |           0.554 |

Order-direction ablation minus the mean of the matched random directions (same 6000 prompts):

| metric             |   ablated_minus_matched |    n |   ci_low |   ci_high |
|:-------------------|------------------------:|-----:|---------:|----------:|
| order_effect       |                  -0.073 | 6000 |   -0.103 |    -0.043 |
| accuracy_breaks    |                   0.038 | 6000 |    0.018 |     0.062 |
| accuracy_continues |                  -0.034 | 6000 |   -0.052 |    -0.016 |
| accuracy_none      |                   0.003 | 6000 |   -0.015 |     0.021 |
| accuracy           |                   0.002 | 6000 |   -0.007 |     0.012 |

Change from the unablated run (same prompts):

| condition   | metric             |     n |   change |   ci_low |   ci_high |
|:------------|:-------------------|------:|---------:|---------:|----------:|
| ablated     | order_effect       | 44640 |   -0.093 |   -0.11  |    -0.077 |
| ablated     | accuracy_breaks    | 44640 |    0.048 |    0.038 |     0.057 |
| ablated     | accuracy_continues | 44640 |   -0.045 |   -0.055 |    -0.034 |
| ablated     | accuracy_none      | 44640 |   -0.007 |   -0.017 |     0.003 |
| ablated     | accuracy           | 44640 |   -0.001 |   -0.006 |     0.004 |
| matched_0   | order_effect       |  6000 |    0.015 |   -0.001 |     0.032 |
| matched_0   | accuracy_breaks    |  6000 |   -0.005 |   -0.019 |     0.01  |
| matched_0   | accuracy_continues |  6000 |    0.01  |   -0.002 |     0.024 |
| matched_0   | accuracy_none      |  6000 |    0.004 |   -0.014 |     0.02  |
| matched_0   | accuracy           |  6000 |    0.003 |   -0.006 |     0.013 |
| matched_1   | order_effect       |  6000 |   -0.054 |   -0.075 |    -0.036 |
| matched_1   | accuracy_breaks    |  6000 |    0.03  |    0.017 |     0.044 |
| matched_1   | accuracy_continues |  6000 |   -0.024 |   -0.04  |    -0.011 |
| matched_1   | accuracy_none      |  6000 |   -0     |   -0.01  |     0.009 |
| matched_1   | accuracy           |  6000 |    0.002 |   -0.006 |     0.01  |
| matched_2   | order_effect       |  6000 |   -0.028 |   -0.047 |    -0.011 |
| matched_2   | accuracy_breaks    |  6000 |    0.014 |    0.003 |     0.026 |
| matched_2   | accuracy_continues |  6000 |   -0.014 |   -0.027 |    -0.003 |
| matched_2   | accuracy_none      |  6000 |   -0.004 |   -0.013 |     0.004 |
| matched_2   | accuracy           |  6000 |   -0.001 |   -0.006 |     0.004 |
| random_0    | order_effect       |  6000 |   -0.001 |   -0.004 |     0.002 |
| random_0    | accuracy_breaks    |  6000 |    0.001 |    0     |     0.003 |
| random_0    | accuracy_continues |  6000 |    0     |   -0.002 |     0.002 |
| random_0    | accuracy_none      |  6000 |    0     |   -0.004 |     0.004 |
| random_0    | accuracy           |  6000 |    0     |   -0.001 |     0.002 |
| random_1    | order_effect       |  6000 |    0     |    0     |     0.003 |
| random_1    | accuracy_breaks    |  6000 |   -0.001 |   -0.003 |     0     |
| random_1    | accuracy_continues |  6000 |    0     |    0     |     0     |
| random_1    | accuracy_none      |  6000 |   -0     |   -0.003 |     0     |
| random_1    | accuracy           |  6000 |   -0     |   -0.001 |     0     |
| random_2    | order_effect       |  6000 |    0     |   -0.002 |     0.004 |
| random_2    | accuracy_breaks    |  6000 |   -0.001 |   -0.003 |     0     |
| random_2    | accuracy_continues |  6000 |    0     |   -0.003 |     0.003 |
| random_2    | accuracy_none      |  6000 |   -0     |   -0.004 |     0.002 |
| random_2    | accuracy           |  6000 |   -0     |   -0.002 |     0.001 |
| category    | order_effect       |  6000 |   -0.039 |   -0.07  |    -0.006 |
| category    | accuracy_breaks    |  6000 |   -0.017 |   -0.04  |     0.003 |
| category    | accuracy_continues |  6000 |   -0.056 |   -0.075 |    -0.035 |
| category    | accuracy_none      |  6000 |   -0.058 |   -0.084 |    -0.032 |
| category    | accuracy           |  6000 |   -0.043 |   -0.056 |    -0.031 |

Theory link at m = 2 (task soft error vs Eq. 1 error):

| condition   |   n_tasks |   mean_soft_error |   mean_theory_error |   gap |   rho_theory |
|:------------|----------:|------------------:|--------------------:|------:|-------------:|
| unablated   |       930 |             0.437 |               0.089 | 0.349 |        0.32  |
| ablated     |       930 |             0.439 |               0.089 | 0.35  |        0.279 |


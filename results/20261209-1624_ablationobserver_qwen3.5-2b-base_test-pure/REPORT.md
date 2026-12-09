# Habit-carrier ablation, pure set: test evaluation (D-040)

exploratory: the ranking was designed after the val scan; the set, its controls and these criteria were fixed on val before any test run.

Criteria: A1 met, A2 met, A3 met, A4 met, B1 met, B2 not met; other checks: 

| metric             |   ablated_minus_matched |    n |   ci_low |   ci_high |
|:-------------------|------------------------:|-----:|---------:|----------:|
| order_effect       |                 -0.3819 | 6000 |  -0.4238 |   -0.3416 |
| accuracy_breaks    |                  0.2453 | 6000 |   0.2153 |    0.276  |
| accuracy_continues |                 -0.1366 | 6000 |  -0.1693 |   -0.1048 |
| accuracy_none      |                  0.0093 | 6000 |  -0.018  |    0.0356 |
| accuracy           |                  0.0393 | 6000 |   0.0213 |    0.0572 |

| condition   |   beta_Q |   beta_Q_ci_low |   beta_Q_ci_high |   beta_E |   beta_E_ci_low |   beta_E_ci_high |    e_Q |   e_Q_ci_low |   e_Q_ci_high |    e_E |   e_E_ci_low |   e_E_ci_high |     r2 |   r2_ci_low |   r2_ci_high |
|:------------|---------:|----------------:|-----------------:|---------:|----------------:|-----------------:|-------:|-------------:|--------------:|-------:|-------------:|--------------:|-------:|------------:|-------------:|
| unablated   |   1.7357 |          1.6537 |           1.8136 |   0.0304 |          0.0242 |           0.0373 | 0.6096 |       0.5863 |        0.6337 | 0.1003 |       0.0818 |        0.1192 | 0.3814 |      0.3557 |       0.411  |
| abl         |   0.5469 |          0.5036 |           0.5914 |   0.0291 |          0.0233 |           0.035  | 0.2823 |       0.2603 |        0.3057 | 0.1409 |       0.1149 |        0.1651 | 0.0994 |      0.0864 |       0.1149 |

rho_Q 0.315 [0.298, 0.332], rho_E 0.956 [0.850, 1.054].

Accuracy change from unablated: observed +0.0390 [+0.0301, +0.0481]; observer-predicted (frozen) +0.0156.

Every condition on the control subset (exploratory; rho = weight / unablated weight, category-bootstrap 95% CIs):

| condition         |   accuracy |   rho_Q |   rho_Q_ci_low |   rho_Q_ci_high |   rho_E |   rho_E_ci_low |   rho_E_ci_high |
|:------------------|-----------:|--------:|---------------:|----------------:|--------:|---------------:|----------------:|
| unablated         |      0.603 |   1     |          1     |           1     |   1     |          1     |           1     |
| abl               |      0.643 |   0.297 |          0.246 |           0.342 |   1.035 |          0.809 |           1.375 |
| matched_0         |      0.598 |   1.068 |          1.044 |           1.094 |   0.94  |          0.834 |           1.049 |
| matched_1         |      0.597 |   0.994 |          0.968 |           1.022 |   1.005 |          0.861 |           1.173 |
| matched_2         |      0.605 |   1.024 |          1     |           1.05  |   1.006 |          0.883 |           1.156 |
| matched_3         |      0.61  |   1.034 |          1.011 |           1.059 |   1.074 |          0.952 |           1.231 |
| matched_4         |      0.61  |   1     |          0.984 |           1.014 |   0.994 |          0.903 |           1.127 |
| ref_na_calibrated |      0.62  |   0.302 |          0.252 |           0.35  |   0.893 |          0.637 |           1.2   |

Changes from unablated (habit set on all prompts, extra sets on the control subset):

| condition   | metric        |     n |   change |   ci_low |   ci_high |
|:------------|:--------------|------:|---------:|---------:|----------:|
| ablated     | order_effect  | 44640 |  -0.3382 |  -0.3575 |   -0.3187 |
| ablated     | accuracy_none | 44640 |   0.0016 |  -0.012  |    0.0147 |
| ablated     | accuracy      | 44640 |   0.039  |   0.0301 |    0.0481 |

Theory link: rho 0.320 -> 0.317 (difference -0.003 [-0.086, +0.092]); gap to Eq. 1 +0.349 -> +0.333.

Removed signal: corr with Q 0.572, with E 0.006; DBM alpha_t 0.44, alpha_l 0.6 (R^2 0.490).


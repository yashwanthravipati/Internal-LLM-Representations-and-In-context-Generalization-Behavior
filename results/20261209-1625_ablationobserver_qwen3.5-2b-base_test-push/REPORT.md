# Habit-carrier ablation, push set: test evaluation (D-040)

pre-registered before any run (D-040); k = 1 by the committed fallback of choose_k, as no k passed the damage check.

Criteria: A1 met, A2 not met, A3 met, B1 not met, B2 met; other checks: A4 not met

| metric             |   ablated_minus_matched |    n |   ci_low |   ci_high |
|:-------------------|------------------------:|-----:|---------:|----------:|
| order_effect       |                 -0.1501 | 6000 |  -0.1909 |   -0.109  |
| accuracy_breaks    |                  0.0573 | 6000 |   0.0316 |    0.0835 |
| accuracy_continues |                 -0.0928 | 6000 |  -0.1193 |   -0.0665 |
| accuracy_none      |                 -0.0546 | 6000 |  -0.0844 |   -0.0271 |
| accuracy           |                 -0.03   | 6000 |  -0.0452 |   -0.015  |

| condition   |   beta_Q |   beta_Q_ci_low |   beta_Q_ci_high |   beta_E |   beta_E_ci_low |   beta_E_ci_high |    e_Q |   e_Q_ci_low |   e_Q_ci_high |    e_E |   e_E_ci_low |   e_E_ci_high |     r2 |   r2_ci_low |   r2_ci_high |
|:------------|---------:|----------------:|-----------------:|---------:|----------------:|-----------------:|-------:|-------------:|--------------:|-------:|-------------:|--------------:|-------:|------------:|-------------:|
| unablated   |   1.7357 |          1.6537 |           1.8136 |   0.0304 |          0.0242 |           0.0373 | 0.6096 |       0.5863 |        0.6337 | 0.1003 |       0.0818 |        0.1192 | 0.3814 |      0.3557 |       0.411  |
| abl         |   1.1398 |          1.0845 |           1.1905 |   0.0192 |          0.0147 |           0.0241 | 0.5438 |       0.5175 |        0.57   | 0.086  |       0.0671 |        0.1038 | 0.3029 |      0.2771 |       0.3317 |

rho_Q 0.657 [0.646, 0.668], rho_E 0.632 [0.561, 0.696].

Accuracy change from unablated: observed -0.0214 [-0.0299, -0.0128]; observer-predicted (frozen) -0.0231.

Every condition on the control subset (exploratory; rho = weight / unablated weight, category-bootstrap 95% CIs):

| condition         |   accuracy |   rho_Q |   rho_Q_ci_low |   rho_Q_ci_high |   rho_E |   rho_E_ci_low |   rho_E_ci_high |
|:------------------|-----------:|--------:|---------------:|----------------:|--------:|---------------:|----------------:|
| unablated         |      0.603 |   1     |          1     |           1     |   1     |          1     |           1     |
| abl               |      0.58  |   0.656 |          0.619 |           0.692 |   0.667 |          0.491 |           0.86  |
| matched_0         |      0.598 |   0.99  |          0.982 |           0.998 |   0.965 |          0.911 |           1.012 |
| matched_1         |      0.615 |   0.977 |          0.961 |           0.992 |   1.07  |          1.005 |           1.175 |
| matched_2         |      0.605 |   0.982 |          0.967 |           0.998 |   0.959 |          0.874 |           1.063 |
| matched_3         |      0.615 |   0.977 |          0.961 |           0.992 |   1.07  |          1.005 |           1.175 |
| matched_4         |      0.615 |   0.977 |          0.961 |           0.992 |   1.07  |          1.005 |           1.175 |
| evidence          |      0.593 |   1.017 |          1.01  |           1.025 |   0.968 |          0.93  |           1.002 |
| evidence8         |      0.577 |   1     |          0.985 |           1.016 |   0.871 |          0.771 |           0.953 |
| top2              |      0.55  |   0.51  |          0.46  |           0.559 |   0.454 |          0.224 |           0.677 |
| top4              |      0.526 |   0.307 |          0.246 |           0.367 |   0.367 |          0.106 |           0.606 |
| top8              |      0.487 |   0.172 |          0.093 |           0.245 |   0.013 |         -0.296 |           0.269 |
| top16             |      0.468 |   0.083 |         -0.003 |           0.164 |  -0.122 |         -0.489 |           0.198 |
| top32             |      0.465 |   0.054 |         -0.01  |           0.116 |  -0.204 |         -0.477 |           0.036 |
| matched32_0       |      0.709 |   1.701 |          1.556 |           1.876 |   3.297 |          2.602 |           4.472 |
| mlp12_17          |      0.598 |   0.884 |          0.849 |           0.916 |   0.934 |          0.767 |           1.126 |
| suppress8         |      0.756 |   1.698 |          1.503 |           1.919 |   4.669 |          3.661 |           6.508 |
| pure_all          |      0.65  |   0.303 |          0.252 |           0.345 |   1.147 |          0.89  |           1.573 |
| ref_na_calibrated |      0.62  |   0.302 |          0.252 |           0.35  |   0.893 |          0.637 |           1.2   |

Changes from unablated (habit set on all prompts, extra sets on the control subset):

| condition   | metric        |     n |   change |   ci_low |   ci_high |
|:------------|:--------------|------:|---------:|---------:|----------:|
| ablated     | order_effect  | 44640 |  -0.1569 |  -0.1787 |   -0.1374 |
| ablated     | accuracy_none | 44640 |  -0.0452 |  -0.06   |   -0.0304 |
| ablated     | accuracy      | 44640 |  -0.0214 |  -0.0299 |   -0.0128 |
| evidence    | order_effect  |  6000 |   0.01   |  -0.0049 |    0.0256 |
| evidence    | accuracy_none |  6000 |  -0.008  |  -0.0215 |    0.0042 |
| evidence    | accuracy      |  6000 |  -0.01   |  -0.0164 |   -0.0031 |
| evidence8   | order_effect  |  6000 |   0.0305 |   0.0117 |    0.0498 |
| evidence8   | accuracy_none |  6000 |  -0.029  |  -0.0479 |   -0.0086 |
| evidence8   | accuracy      |  6000 |  -0.0262 |  -0.0343 |   -0.0167 |
| top2        | order_effect  |  6000 |  -0.2965 |  -0.356  |   -0.2385 |
| top2        | accuracy_none |  6000 |  -0.095  |  -0.1285 |   -0.0642 |
| top2        | accuracy      |  6000 |  -0.0525 |  -0.0679 |   -0.036  |
| top4        | order_effect  |  6000 |  -0.419  |  -0.4819 |   -0.3589 |
| top4        | accuracy_none |  6000 |  -0.1195 |  -0.1542 |   -0.0874 |
| top4        | accuracy      |  6000 |  -0.0768 |  -0.0939 |   -0.06   |
| top8        | order_effect  |  6000 |  -0.4995 |  -0.5616 |   -0.4422 |
| top8        | accuracy_none |  6000 |  -0.164  |  -0.2031 |   -0.1254 |
| top8        | accuracy      |  6000 |  -0.1158 |  -0.1353 |   -0.0974 |
| top16       | order_effect  |  6000 |  -0.558  |  -0.6152 |   -0.502  |
| top16       | accuracy_none |  6000 |  -0.1775 |  -0.2228 |   -0.1322 |
| top16       | accuracy      |  6000 |  -0.1352 |  -0.157  |   -0.1153 |
| top32       | order_effect  |  6000 |  -0.548  |  -0.6134 |   -0.4776 |
| top32       | accuracy_none |  6000 |  -0.173  |  -0.2153 |   -0.1295 |
| top32       | accuracy      |  6000 |  -0.138  |  -0.1579 |   -0.1179 |
| matched32_0 | order_effect  |  6000 |  -0.0045 |  -0.0641 |    0.0548 |
| matched32_0 | accuracy_none |  6000 |   0.183  |   0.1509 |    0.2138 |
| matched32_0 | accuracy      |  6000 |   0.1062 |   0.0858 |    0.1281 |
| mlp12_17    | order_effect  |  6000 |  -0.026  |  -0.0568 |    0.0085 |
| mlp12_17    | accuracy_none |  6000 |  -0.0165 |  -0.0428 |    0.0118 |
| mlp12_17    | accuracy      |  6000 |  -0.0048 |  -0.0194 |    0.011  |
| suppress8   | order_effect  |  6000 |  -0.1315 |  -0.201  |   -0.0659 |
| suppress8   | accuracy_none |  6000 |   0.222  |   0.184  |    0.2594 |
| suppress8   | accuracy      |  6000 |   0.1532 |   0.1325 |    0.1748 |
| pure_all    | order_effect  |  6000 |  -0.351  |  -0.3959 |   -0.3026 |
| pure_all    | accuracy_none |  6000 |   0.0135 |  -0.0132 |    0.0416 |
| pure_all    | accuracy      |  6000 |   0.0468 |   0.0305 |    0.0639 |

Theory link: rho 0.320 -> 0.215 (difference -0.105 [-0.156, -0.046]); gap to Eq. 1 +0.349 -> +0.365.

Removed signal: corr with Q 0.395, with E 0.069; DBM alpha_t 0.14, alpha_l 0.02 (R^2 0.280).


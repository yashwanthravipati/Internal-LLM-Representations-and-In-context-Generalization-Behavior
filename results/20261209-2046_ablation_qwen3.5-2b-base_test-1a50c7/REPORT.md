# Habit-carrier ablation on test (Qwen/Qwen3.5-2B-Base)

**D-040 (exploratory).** 1 components from `results/20261209-1927_ablation_qwen3.5-2b-base_select-314a78` (val): L23.mlp. 44640 m = 2 prompts; on 6000 of them, 5 random sets matched in kind and write size. 95% CIs: category bootstrap.

| condition   |     n |   accuracy |   order_effect |   accuracy_continues |   accuracy_breaks |   accuracy_none |   order_push |   evidence |
|:------------|------:|-----------:|---------------:|---------------------:|------------------:|----------------:|-------------:|-----------:|
| unablated   | 44640 |      0.608 |          0.545 |                0.874 |             0.328 |           0.622 |        0     |      0     |
| ablated     | 44640 |      0.587 |          0.388 |                0.786 |             0.397 |           0.577 |       -0.327 |     -0.102 |
| matched_0   |  6000 |      0.598 |          0.538 |                0.862 |             0.324 |           0.61  |       -0.008 |     -0.017 |
| matched_1   |  6000 |      0.615 |          0.525 |                0.872 |             0.348 |           0.624 |       -0.021 |      0.022 |
| matched_2   |  6000 |      0.605 |          0.538 |                0.868 |             0.33  |           0.617 |       -0.011 |     -0.004 |
| matched_3   |  6000 |      0.615 |          0.525 |                0.872 |             0.348 |           0.624 |       -0.021 |      0.022 |
| matched_4   |  6000 |      0.615 |          0.525 |                0.872 |             0.348 |           0.624 |       -0.021 |      0.022 |
| evidence    |  6000 |      0.593 |          0.551 |                0.863 |             0.312 |           0.604 |        0.016 |     -0.018 |
| evidence8   |  6000 |      0.577 |          0.572 |                0.86  |             0.288 |           0.583 |        0.026 |     -0.079 |
| top2        |  6000 |      0.55  |          0.244 |                0.69  |             0.445 |           0.517 |       -0.485 |     -0.181 |
| top4        |  6000 |      0.526 |          0.122 |                0.604 |             0.482 |           0.492 |       -0.67  |     -0.217 |
| top8        |  6000 |      0.487 |          0.041 |                0.528 |             0.486 |           0.448 |       -0.802 |     -0.329 |
| top16       |  6000 |      0.468 |         -0.017 |                0.476 |             0.493 |           0.434 |       -0.89  |     -0.416 |
| top32       |  6000 |      0.465 |         -0.007 |                0.474 |             0.482 |           0.439 |       -0.877 |     -0.433 |
| matched32_0 |  6000 |      0.709 |          0.536 |                0.934 |             0.398 |           0.795 |        0.846 |      0.915 |
| mlp12_17    |  6000 |      0.598 |          0.515 |                0.857 |             0.342 |           0.596 |       -0.095 |     -0.031 |
| suppress8   |  6000 |      0.756 |          0.41  |                0.922 |             0.512 |           0.834 |        0.906 |      1.352 |
| pure_all    |  6000 |      0.65  |          0.19  |                0.757 |             0.567 |           0.626 |       -0.635 |      0.112 |

Ablation minus the mean of the matched sets (same 6000 prompts):

| metric             |   ablated_minus_matched |    n |   ci_low |   ci_high |
|:-------------------|------------------------:|-----:|---------:|----------:|
| order_effect       |                  -0.15  | 6000 |   -0.191 |    -0.109 |
| accuracy_breaks    |                   0.057 | 6000 |    0.032 |     0.083 |
| accuracy_continues |                  -0.093 | 6000 |   -0.119 |    -0.066 |
| accuracy_none      |                  -0.055 | 6000 |   -0.084 |    -0.027 |
| accuracy           |                  -0.03  | 6000 |   -0.045 |    -0.015 |

Change from the unablated run (same prompts):

| condition   | metric             |     n |   change |   ci_low |   ci_high |
|:------------|:-------------------|------:|---------:|---------:|----------:|
| ablated     | order_effect       | 44640 |   -0.157 |   -0.179 |    -0.137 |
| ablated     | accuracy_breaks    | 44640 |    0.069 |    0.057 |     0.082 |
| ablated     | accuracy_continues | 44640 |   -0.088 |   -0.102 |    -0.075 |
| ablated     | accuracy_none      | 44640 |   -0.045 |   -0.06  |    -0.03  |
| ablated     | accuracy           | 44640 |   -0.021 |   -0.03  |    -0.013 |
| matched_0   | order_effect       |  6000 |   -0.003 |   -0.017 |     0.012 |
| matched_0   | accuracy_breaks    |  6000 |   -0.005 |   -0.016 |     0.007 |
| matched_0   | accuracy_continues |  6000 |   -0.008 |   -0.018 |     0.002 |
| matched_0   | accuracy_none      |  6000 |   -0.002 |   -0.015 |     0.012 |
| matched_0   | accuracy           |  6000 |   -0.005 |   -0.011 |     0.002 |
| matched_1   | order_effect       |  6000 |   -0.016 |   -0.038 |     0.007 |
| matched_1   | accuracy_breaks    |  6000 |    0.02  |    0.002 |     0.038 |
| matched_1   | accuracy_continues |  6000 |    0.003 |   -0.008 |     0.016 |
| matched_1   | accuracy_none      |  6000 |    0.013 |   -0.003 |     0.03  |
| matched_1   | accuracy           |  6000 |    0.012 |    0.003 |     0.021 |
| matched_2   | order_effect       |  6000 |   -0.004 |   -0.024 |     0.02  |
| matched_2   | accuracy_breaks    |  6000 |    0.002 |   -0.015 |     0.018 |
| matched_2   | accuracy_continues |  6000 |   -0.002 |   -0.016 |     0.014 |
| matched_2   | accuracy_none      |  6000 |    0.005 |   -0.014 |     0.024 |
| matched_2   | accuracy           |  6000 |    0.002 |   -0.007 |     0.011 |
| matched_3   | order_effect       |  6000 |   -0.016 |   -0.038 |     0.007 |
| matched_3   | accuracy_breaks    |  6000 |    0.02  |    0.002 |     0.038 |
| matched_3   | accuracy_continues |  6000 |    0.003 |   -0.008 |     0.016 |
| matched_3   | accuracy_none      |  6000 |    0.013 |   -0.003 |     0.03  |
| matched_3   | accuracy           |  6000 |    0.012 |    0.003 |     0.021 |
| matched_4   | order_effect       |  6000 |   -0.016 |   -0.038 |     0.007 |
| matched_4   | accuracy_breaks    |  6000 |    0.02  |    0.002 |     0.038 |
| matched_4   | accuracy_continues |  6000 |    0.003 |   -0.008 |     0.016 |
| matched_4   | accuracy_none      |  6000 |    0.013 |   -0.003 |     0.03  |
| matched_4   | accuracy           |  6000 |    0.012 |    0.003 |     0.021 |
| evidence    | order_effect       |  6000 |    0.01  |   -0.005 |     0.026 |
| evidence    | accuracy_breaks    |  6000 |   -0.016 |   -0.027 |    -0.006 |
| evidence    | accuracy_continues |  6000 |   -0.006 |   -0.017 |     0.004 |
| evidence    | accuracy_none      |  6000 |   -0.008 |   -0.022 |     0.004 |
| evidence    | accuracy           |  6000 |   -0.01  |   -0.016 |    -0.003 |
| evidence8   | order_effect       |  6000 |    0.03  |    0.012 |     0.05  |
| evidence8   | accuracy_breaks    |  6000 |   -0.04  |   -0.055 |    -0.026 |
| evidence8   | accuracy_continues |  6000 |   -0.01  |   -0.02  |     0.001 |
| evidence8   | accuracy_none      |  6000 |   -0.029 |   -0.048 |    -0.009 |
| evidence8   | accuracy           |  6000 |   -0.026 |   -0.034 |    -0.017 |
| top2        | order_effect       |  6000 |   -0.297 |   -0.356 |    -0.239 |
| top2        | accuracy_breaks    |  6000 |    0.117 |    0.085 |     0.153 |
| top2        | accuracy_continues |  6000 |   -0.18  |   -0.215 |    -0.146 |
| top2        | accuracy_none      |  6000 |   -0.095 |   -0.128 |    -0.064 |
| top2        | accuracy           |  6000 |   -0.052 |   -0.068 |    -0.036 |
| top4        | order_effect       |  6000 |   -0.419 |   -0.482 |    -0.359 |
| top4        | accuracy_breaks    |  6000 |    0.154 |    0.122 |     0.188 |
| top4        | accuracy_continues |  6000 |   -0.265 |   -0.304 |    -0.229 |
| top4        | accuracy_none      |  6000 |   -0.12  |   -0.154 |    -0.087 |
| top4        | accuracy           |  6000 |   -0.077 |   -0.094 |    -0.06  |
| top8        | order_effect       |  6000 |   -0.5   |   -0.562 |    -0.442 |
| top8        | accuracy_breaks    |  6000 |    0.158 |    0.125 |     0.192 |
| top8        | accuracy_continues |  6000 |   -0.342 |   -0.38  |    -0.306 |
| top8        | accuracy_none      |  6000 |   -0.164 |   -0.203 |    -0.125 |
| top8        | accuracy           |  6000 |   -0.116 |   -0.135 |    -0.097 |
| top16       | order_effect       |  6000 |   -0.558 |   -0.615 |    -0.502 |
| top16       | accuracy_breaks    |  6000 |    0.165 |    0.133 |     0.198 |
| top16       | accuracy_continues |  6000 |   -0.393 |   -0.426 |    -0.36  |
| top16       | accuracy_none      |  6000 |   -0.177 |   -0.223 |    -0.132 |
| top16       | accuracy           |  6000 |   -0.135 |   -0.157 |    -0.115 |
| top32       | order_effect       |  6000 |   -0.548 |   -0.613 |    -0.478 |
| top32       | accuracy_breaks    |  6000 |    0.154 |    0.117 |     0.191 |
| top32       | accuracy_continues |  6000 |   -0.395 |   -0.432 |    -0.353 |
| top32       | accuracy_none      |  6000 |   -0.173 |   -0.215 |    -0.129 |
| top32       | accuracy           |  6000 |   -0.138 |   -0.158 |    -0.118 |
| matched32_0 | order_effect       |  6000 |   -0.005 |   -0.064 |     0.055 |
| matched32_0 | accuracy_breaks    |  6000 |    0.07  |    0.022 |     0.12  |
| matched32_0 | accuracy_continues |  6000 |    0.065 |    0.04  |     0.095 |
| matched32_0 | accuracy_none      |  6000 |    0.183 |    0.151 |     0.214 |
| matched32_0 | accuracy           |  6000 |    0.106 |    0.086 |     0.128 |
| mlp12_17    | order_effect       |  6000 |   -0.026 |   -0.057 |     0.008 |
| mlp12_17    | accuracy_breaks    |  6000 |    0.014 |   -0.012 |     0.042 |
| mlp12_17    | accuracy_continues |  6000 |   -0.012 |   -0.034 |     0.009 |
| mlp12_17    | accuracy_none      |  6000 |   -0.016 |   -0.043 |     0.012 |
| mlp12_17    | accuracy           |  6000 |   -0.005 |   -0.019 |     0.011 |
| suppress8   | order_effect       |  6000 |   -0.132 |   -0.201 |    -0.066 |
| suppress8   | accuracy_breaks    |  6000 |    0.185 |    0.131 |     0.241 |
| suppress8   | accuracy_continues |  6000 |    0.053 |    0.027 |     0.082 |
| suppress8   | accuracy_none      |  6000 |    0.222 |    0.184 |     0.259 |
| suppress8   | accuracy           |  6000 |    0.153 |    0.133 |     0.175 |
| pure_all    | order_effect       |  6000 |   -0.351 |   -0.396 |    -0.303 |
| pure_all    | accuracy_breaks    |  6000 |    0.239 |    0.201 |     0.277 |
| pure_all    | accuracy_continues |  6000 |   -0.112 |   -0.142 |    -0.082 |
| pure_all    | accuracy_none      |  6000 |    0.014 |   -0.013 |     0.042 |
| pure_all    | accuracy           |  6000 |    0.047 |    0.03  |     0.064 |

Theory link at m = 2 (task soft error vs Eq. 1 error):

| condition   |   n_tasks |   mean_soft_error |   mean_theory_error |   gap |   rho_theory |
|:------------|----------:|------------------:|--------------------:|------:|-------------:|
| unablated   |       930 |             0.437 |               0.089 | 0.349 |        0.32  |
| ablated     |       930 |             0.454 |               0.089 | 0.365 |        0.215 |


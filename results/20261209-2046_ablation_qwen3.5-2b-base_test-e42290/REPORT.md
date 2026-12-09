# Habit-carrier ablation on test (Qwen/Qwen3.5-2B-Base)

**D-040 (exploratory).** 16 components from `results/20261209-2018_ablation_qwen3.5-2b-base_select-pure-0609e5` (val): L12.linear7, L11.attn2, L19.mlp, L14.linear6, L14.linear7, L22.mlp, L16.linear7, L18.linear15, L13.linear9, L13.linear12, L11.attn1, L13.linear8, L12.linear9, L14.linear5, L17.linear12, L14.linear8. 44640 m = 2 prompts; on 6000 of them, 5 random sets matched in kind and write size. 95% CIs: category bootstrap.

| condition   |     n |   accuracy |   order_effect |   accuracy_continues |   accuracy_breaks |   accuracy_none |   order_push |   evidence |
|:------------|------:|-----------:|---------------:|---------------------:|------------------:|----------------:|-------------:|-----------:|
| unablated   | 44640 |      0.608 |          0.545 |                0.874 |             0.328 |           0.622 |        0     |      0     |
| ablated     | 44640 |      0.647 |          0.207 |                0.762 |             0.555 |           0.624 |       -0.627 |      0.076 |
| matched_0   |  6000 |      0.598 |          0.57  |                0.886 |             0.316 |           0.592 |        0.054 |      0.003 |
| matched_1   |  6000 |      0.597 |          0.584 |                0.884 |             0.3   |           0.608 |        0.032 |      0.001 |
| matched_2   |  6000 |      0.605 |          0.554 |                0.88  |             0.326 |           0.61  |        0.027 |      0.017 |
| matched_3   |  6000 |      0.61  |          0.587 |                0.894 |             0.308 |           0.628 |        0.065 |      0.026 |
| matched_4   |  6000 |      0.61  |          0.551 |                0.878 |             0.327 |           0.624 |        0.011 |      0.01  |

Ablation minus the mean of the matched sets (same 6000 prompts):

| metric             |   ablated_minus_matched |    n |   ci_low |   ci_high |
|:-------------------|------------------------:|-----:|---------:|----------:|
| order_effect       |                  -0.382 | 6000 |   -0.424 |    -0.342 |
| accuracy_breaks    |                   0.245 | 6000 |    0.215 |     0.276 |
| accuracy_continues |                  -0.137 | 6000 |   -0.169 |    -0.105 |
| accuracy_none      |                   0.009 | 6000 |   -0.018 |     0.036 |
| accuracy           |                   0.039 | 6000 |    0.021 |     0.057 |

Change from the unablated run (same prompts):

| condition   | metric             |     n |   change |   ci_low |   ci_high |
|:------------|:-------------------|------:|---------:|---------:|----------:|
| ablated     | order_effect       | 44640 |   -0.338 |   -0.358 |    -0.319 |
| ablated     | accuracy_breaks    | 44640 |    0.227 |    0.213 |     0.24  |
| ablated     | accuracy_continues | 44640 |   -0.111 |   -0.129 |    -0.095 |
| ablated     | accuracy_none      | 44640 |    0.002 |   -0.012 |     0.015 |
| ablated     | accuracy           | 44640 |    0.039 |    0.03  |     0.048 |
| matched_0   | order_effect       |  6000 |    0.029 |    0.002 |     0.056 |
| matched_0   | accuracy_breaks    |  6000 |   -0.012 |   -0.034 |     0.008 |
| matched_0   | accuracy_continues |  6000 |    0.016 |    0.001 |     0.034 |
| matched_0   | accuracy_none      |  6000 |   -0.019 |   -0.041 |    -0     |
| matched_0   | accuracy           |  6000 |   -0.005 |   -0.016 |     0.005 |
| matched_1   | order_effect       |  6000 |    0.043 |    0.019 |     0.068 |
| matched_1   | accuracy_breaks    |  6000 |   -0.028 |   -0.047 |    -0.011 |
| matched_1   | accuracy_continues |  6000 |    0.015 |   -0.003 |     0.034 |
| matched_1   | accuracy_none      |  6000 |   -0.004 |   -0.031 |     0.02  |
| matched_1   | accuracy           |  6000 |   -0.006 |   -0.016 |     0.006 |
| matched_2   | order_effect       |  6000 |    0.013 |   -0.013 |     0.041 |
| matched_2   | accuracy_breaks    |  6000 |   -0.002 |   -0.023 |     0.02  |
| matched_2   | accuracy_continues |  6000 |    0.011 |   -0.003 |     0.028 |
| matched_2   | accuracy_none      |  6000 |   -0.002 |   -0.026 |     0.022 |
| matched_2   | accuracy           |  6000 |    0.002 |   -0.009 |     0.014 |
| matched_3   | order_effect       |  6000 |    0.046 |    0.022 |     0.072 |
| matched_3   | accuracy_breaks    |  6000 |   -0.021 |   -0.039 |    -0.002 |
| matched_3   | accuracy_continues |  6000 |    0.025 |    0.012 |     0.041 |
| matched_3   | accuracy_none      |  6000 |    0.016 |   -0.008 |     0.039 |
| matched_3   | accuracy           |  6000 |    0.007 |   -0.003 |     0.018 |
| matched_4   | order_effect       |  6000 |    0.01  |   -0.015 |     0.038 |
| matched_4   | accuracy_breaks    |  6000 |   -0.001 |   -0.019 |     0.018 |
| matched_4   | accuracy_continues |  6000 |    0.009 |   -0.006 |     0.026 |
| matched_4   | accuracy_none      |  6000 |    0.012 |   -0.007 |     0.03  |
| matched_4   | accuracy           |  6000 |    0.007 |   -0.003 |     0.016 |

Theory link at m = 2 (task soft error vs Eq. 1 error):

| condition   |   n_tasks |   mean_soft_error |   mean_theory_error |   gap |   rho_theory |
|:------------|----------:|------------------:|--------------------:|------:|-------------:|
| unablated   |       930 |             0.437 |               0.089 | 0.349 |        0.32  |
| ablated     |       930 |             0.422 |               0.089 | 0.333 |        0.317 |


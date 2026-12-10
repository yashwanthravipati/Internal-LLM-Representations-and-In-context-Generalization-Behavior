# Observer v3 on held-out prompts (D-041)

Criterion: per held-out behavior run: mean per-prompt log-likelihood of v3 minus v1-refit, 95% category-bootstrap CI above 0.

| behavior                                                         |     gain |   ci_low |   ci_high |   n_prompts | met   |   loglik_v1_refit |   loglik_v3 |   auroc_errors_v1_refit |   auroc_errors_v3 |
|:-----------------------------------------------------------------|---------:|---------:|----------:|------------:|:------|------------------:|------------:|------------------------:|------------------:|
| results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d      |  0.00279 | -0.0026  |   0.0078  |       44640 | False |          -0.36823 |    -0.36544 |                 0.86385 |           0.86515 |
| results/20261207-0548_exp1_qwen3.5-2b-base_orders70-test-e54426  |  0.0001  | -0.01465 |   0.01649 |       16800 | False |          -0.33472 |    -0.33461 |                 0.78271 |           0.78097 |
| results/20261209-0638_exp1_qwen3.5-2b-base_orders70b-test-3cd0e2 | -0.00272 | -0.01835 |   0.01314 |       16800 | False |          -0.36177 |    -0.36449 |                 0.7824  |           0.78252 |

By m:

| behavior                                                         |   m |     gain |   ci_low |   ci_high |   n_prompts |
|:-----------------------------------------------------------------|----:|---------:|---------:|----------:|------------:|
| results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d      |   2 |  0.00429 | -0.00421 |   0.01276 |       22320 |
| results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d      |   4 |  0.00129 | -0.00275 |   0.00494 |       22320 |
| results/20261207-0548_exp1_qwen3.5-2b-base_orders70-test-e54426  |   4 |  0.0001  | -0.01465 |   0.01649 |       16800 |
| results/20261209-0638_exp1_qwen3.5-2b-base_orders70b-test-3cd0e2 |   4 | -0.00272 | -0.01835 |   0.01314 |       16800 |

Lean weights (val): {"w_query_lean_m2": 0.205434951012545, "w_query_lean_m4": 0.3289354214424383, "w_demo_lean_m2": 0.044127017085036066, "w_demo_lean_m4": 0.02759149293900553}.


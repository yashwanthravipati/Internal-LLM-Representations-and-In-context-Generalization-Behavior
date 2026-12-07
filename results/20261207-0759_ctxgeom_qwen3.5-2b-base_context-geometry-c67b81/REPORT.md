# Query-item geometry in context vs without demos (exp1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-027).** Fixed-context run `results/20261207-0547_exp1_qwen3.5-2b-base_fixedctx-test-e5e99c`, no-demo run `results/20261207-0547_nodemo_qwen3.5-2b-base_nodemo-test-7a54fb`; 420 contexts, median 24 query items each. diff = in context minus no demo; 95% CI from a bootstrap over clusters of contexts sharing query items (category pairs / domain x cue). n_star: critical dimension of simulated capacity (lower = more separable).

| condition   | attribute   |   state |   n_contexts |   loo_accuracy_context |   loo_accuracy_nodemo |   signal_diff |   signal_diff_ci_low |   signal_diff_ci_high |   n_star_diff |
|:------------|:------------|--------:|-------------:|-----------------------:|----------------------:|--------------:|---------------------:|----------------------:|--------------:|
| main        | category    |       0 |          420 |                  0.644 |                 0.644 |         0     |                0     |                 0     |         0     |
| main        | category    |       2 |          420 |                  0.788 |                 0.789 |         0.002 |                0.001 |                 0.003 |        -0.051 |
| main        | category    |       4 |          420 |                  0.984 |                 0.962 |         0.213 |                0.196 |                 0.231 |        -0.802 |
| main        | category    |       6 |          420 |                  0.993 |                 0.969 |         0.269 |                0.246 |                 0.294 |        -0.812 |
| main        | category    |       8 |          420 |                  0.994 |                 0.962 |         0.272 |                0.249 |                 0.297 |        -0.866 |
| main        | category    |      10 |          420 |                  0.995 |                 0.959 |         0.39  |                0.361 |                 0.422 |        -1.058 |
| main        | category    |      12 |          420 |                  0.994 |                 0.954 |         0.342 |                0.314 |                 0.371 |        -1.002 |
| main        | category    |      14 |          420 |                  0.991 |                 0.948 |         0.299 |                0.273 |                 0.326 |        -0.85  |
| main        | category    |      16 |          420 |                  0.985 |                 0.961 |         0.053 |                0.034 |                 0.073 |        -0.267 |
| main        | category    |      18 |          420 |                  0.98  |                 0.961 |        -0.028 |               -0.052 |                -0.001 |         0.048 |
| main        | category    |      20 |          420 |                  0.974 |                 0.96  |        -0.037 |               -0.068 |                -0.004 |        -0.039 |
| main        | category    |      22 |          420 |                  0.97  |                 0.956 |        -0.036 |               -0.075 |                 0.003 |        -0.074 |
| main        | category    |      24 |          420 |                  0.952 |                 0.932 |         0.062 |                0.015 |                 0.112 |        -0.388 |

![geometry](context_geometry.png)


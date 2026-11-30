# Query-item geometry in context vs without demos (exp1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-027).** Fixed-context run `results/20261130-0339_exp1_qwen3.5-2b-base_fixedctx-val`, no-demo run `results/20261130-0338_nodemo_qwen3.5-2b-base_nodemo-val`; 288 contexts, median 16 query items each. diff = in context minus no demo; 95% CI from a bootstrap over contexts. n_star: critical dimension of simulated capacity (lower = more separable).

| condition   | attribute   |   state |   n_contexts |   loo_accuracy_context |   loo_accuracy_nodemo |   signal_diff |   signal_diff_ci_low |   signal_diff_ci_high |   n_star_diff |
|:------------|:------------|--------:|-------------:|-----------------------:|----------------------:|--------------:|---------------------:|----------------------:|--------------:|
| main        | category    |       0 |          288 |                  0.546 |                 0.546 |         0     |                0     |                 0     |         0     |
| main        | category    |       2 |          288 |                  0.691 |                 0.693 |         0.002 |                0.001 |                 0.003 |         0.036 |
| main        | category    |       4 |          288 |                  0.986 |                 0.957 |         0.242 |                0.223 |                 0.26  |        -0.556 |
| main        | category    |       6 |          288 |                  0.989 |                 0.955 |         0.329 |                0.306 |                 0.353 |        -0.563 |
| main        | category    |       8 |          288 |                  0.99  |                 0.949 |         0.33  |                0.309 |                 0.352 |        -0.587 |
| main        | category    |      10 |          288 |                  0.989 |                 0.943 |         0.45  |                0.423 |                 0.478 |        -0.687 |
| main        | category    |      12 |          288 |                  0.987 |                 0.939 |         0.392 |                0.367 |                 0.419 |        -0.706 |
| main        | category    |      14 |          288 |                  0.983 |                 0.927 |         0.347 |                0.322 |                 0.373 |        -0.572 |
| main        | category    |      16 |          288 |                  0.97  |                 0.94  |         0.07  |                0.053 |                 0.086 |        -0.203 |
| main        | category    |      18 |          288 |                  0.956 |                 0.934 |         0.004 |               -0.015 |                 0.023 |        -0.071 |
| main        | category    |      20 |          288 |                  0.948 |                 0.943 |        -0.002 |               -0.027 |                 0.023 |        -0.043 |
| main        | category    |      22 |          288 |                  0.938 |                 0.935 |         0.007 |               -0.023 |                 0.037 |        -0.094 |
| main        | category    |      24 |          288 |                  0.922 |                 0.898 |         0.106 |                0.061 |                 0.152 |        -0.246 |

![geometry](context_geometry.png)


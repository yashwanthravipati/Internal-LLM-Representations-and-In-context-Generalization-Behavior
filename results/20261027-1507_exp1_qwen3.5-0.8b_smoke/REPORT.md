# Experiment 1: Qwen/Qwen3.5-0.8B

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261026-0143_pilot_qwen3.5-0.8b_exp1_pilot_arrow`; neutral cache `data/cache/qwen3.5-0.8b/neutral_bafed9d107e9`; geometry items: split; error: error.

```json
{
  "selected_layer": 2,
  "n_layers_states": 25,
  "rho": 0.5288926263914818,
  "ci95": [
    0.43194024978835527,
    0.6181847012642641
  ],
  "perm_p": 0.000999000999000999,
  "null_95pct": 0.0722214314694752,
  "rho_signal_only": 0.13862017405035154,
  "rho_layer0": 0.5066383990894935,
  "n_tasks": 528,
  "exploratory": true,
  "error_measure": "error",
  "rho_proto_vs_llm": 0.4230925683434689,
  "rho_theory_vs_proto": 0.875352827604897
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Layer profile

|   layer |   rho_theory |   rho_signal_only |   rho_proto |   rho_theory_vs_proto | split   |
|--------:|-------------:|------------------:|------------:|----------------------:|:--------|
|       0 |        0.507 |             0.123 |       0.356 |                 0.869 | val     |
|       1 |        0.487 |             0.114 |       0.338 |                 0.839 | val     |
|       2 |        0.529 |             0.139 |       0.423 |                 0.875 | val     |
|       3 |        0.5   |             0.104 |       0.435 |                 0.932 | val     |
|       4 |        0.48  |             0.076 |       0.457 |                 0.914 | val     |
|       5 |        0.482 |             0.096 |       0.394 |                 0.894 | val     |
|       6 |        0.481 |             0.102 |       0.396 |                 0.899 | val     |
|       7 |        0.482 |             0.101 |       0.403 |                 0.906 | val     |
|       8 |        0.479 |             0.113 |       0.402 |                 0.918 | val     |
|       9 |        0.477 |             0.118 |       0.398 |                 0.925 | val     |
|      10 |        0.474 |             0.114 |       0.389 |                 0.922 | val     |
|      11 |        0.47  |             0.119 |       0.385 |                 0.934 | val     |
|      12 |        0.468 |             0.116 |       0.388 |                 0.933 | val     |
|      13 |        0.464 |             0.119 |       0.379 |                 0.933 | val     |
|      14 |        0.46  |             0.123 |       0.376 |                 0.936 | val     |
|      15 |        0.47  |             0.113 |       0.396 |                 0.938 | val     |
|      16 |        0.451 |             0.087 |       0.388 |                 0.92  | val     |
|      17 |        0.447 |             0.079 |       0.375 |                 0.917 | val     |
|      18 |        0.437 |             0.083 |       0.366 |                 0.923 | val     |
|      19 |        0.436 |             0.07  |       0.351 |                 0.909 | val     |
|      20 |        0.443 |             0.069 |       0.35  |                 0.905 | val     |
|      21 |        0.437 |             0.064 |       0.33  |                 0.896 | val     |
|      22 |        0.444 |             0.069 |       0.327 |                 0.892 | val     |
|      23 |        0.443 |             0.07  |       0.325 |                 0.894 | val     |
|      24 |        0.429 |             0.077 |       0.344 |                 0.918 | val     |

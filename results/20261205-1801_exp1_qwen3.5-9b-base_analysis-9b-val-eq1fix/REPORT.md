# Experiment 1: Qwen/Qwen3.5-9B-Base

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`; neutral cache `data/cache/qwen3.5-9b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 20: **ρ = 0.351** [0.169, 0.509], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.152; shuffling tasks instead would give 0.035, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.882 (48 prompts per task), so no predictor can exceed ρ ≈ 0.939.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.346 (range 0.279 to 0.387).

For reference only (confounded by m): pooled ρ = 0.586, and m alone gives pooled ρ = 0.857.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.351 |    0.169 |     0.509 |
| prototype simulation, selected layer | proto_error    |          0.264 |    0.071 |     0.441 |
| theory, layer 0 (embeddings)         | theory_error   |          0.016 |   -0.175 |     0.197 |
| centroid distance only (-signal)     | neg_signal     |          0.367 |    0.179 |     0.536 |
| related (same superordinate)         | related        |          0.26  |    0.15  |     0.38  |
| Zipf frequency, query                | zipf_query     |          0.134 |   -0.102 |     0.362 |
| Zipf frequency, demos                | zipf_demos     |          0.106 |   -0.126 |     0.331 |
| query token count                    | n_tokens_query |         -0.095 |   -0.337 |     0.14  |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0144 [-0.0037, 0.0357] (R² 0.849 → 0.864). Signal only: 0.0106 [-0.0030, 0.0256].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.129; mean LLM − theory = 0.115; SNR gain α = 0.56 (fit on val; α = 1 is the prototype learner), MAE with α = 0.102.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.397 [-0.541, -0.237] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 20,
  "n_layers_states": 33,
  "rho": 0.35094715107632185,
  "ci95": [
    0.16910134211639913,
    0.5089995411054286
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.15167761250341866,
  "null_95pct_task_permutation": 0.03516316250247475,
  "rho_by_m": {
    "2": 0.30459112716088527,
    "4": 0.4040396415213416
  },
  "noise_ceiling": {
    "split_half": 0.7894751002092679,
    "reliability": 0.8823538255625281,
    "rho_ceiling": 0.9393369073780333,
    "reliability_2x_prompts": 0.9375004991942393,
    "split_half_by_m": {
      "2": 0.7344355069018127,
      "4": 0.8525130580614025
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.585525130528018,
  "rho_pooled_m_only": 0.8570157292047808,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.35094715107632185,
    "prototype simulation, selected layer": 0.2638610332119908,
    "theory, layer 0 (embeddings)": 0.01626982413051859,
    "centroid distance only (-signal)": 0.36698093931259435,
    "related (same superordinate)": 0.2598158965039986,
    "Zipf frequency, query": 0.13449862108678212,
    "Zipf frequency, demos": 0.10552690118475704,
    "query token count": -0.09540475530790692
  },
  "incremental_r2_theory": {
    "base": [
      "m_4",
      "related",
      "zipf_query",
      "zipf_demos",
      "n_tokens_query"
    ],
    "added": [
      "theory_error"
    ],
    "r2_base": 0.849249240178047,
    "r2_full": 0.8636154905988032,
    "gain": 0.014366250420756121,
    "ci95": [
      -0.0036646420588676313,
      0.03571900162220475
    ],
    "p_le_0": 0.06793206793206794,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "incremental_r2_signal_only": {
    "base": [
      "m_4",
      "related",
      "zipf_query",
      "zipf_demos",
      "n_tokens_query"
    ],
    "added": [
      "neg_signal"
    ],
    "r2_base": 0.849249240178047,
    "r2_full": 0.8598050609678323,
    "gain": 0.01055582078978523,
    "ci95": [
      -0.003025635358753917,
      0.025598308751728062
    ],
    "p_le_0": 0.057942057942057944,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.12888554905212843,
    "mae_theory_ci95": [
      0.11502015437451643,
      0.14447669015327472
    ],
    "mae_theory_by_m": {
      "2": 0.21210187598808372,
      "4": 0.03357620908853437
    },
    "mean_llm_minus_theory": 0.11458167145468541,
    "snr_gain_alpha": 0.5626654771122493,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.10249969936209839,
    "mae_proto": 0.14818249050328902
  },
  "rho_learning_slope": -0.3972142623031619,
  "rho_learning_slope_ci95": [
    -0.5413728205322826,
    -0.23667991068900507
  ],
  "n_slope_directions": 812,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.34622139195331053,
    "rho_min": 0.27913855813039395,
    "rho_max": 0.38653466829715966,
    "rho_full_categories": 0.35094715107632185
  },
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.2638610332119908,
  "rho_theory_vs_proto": 0.8965537351145765
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.399 |    0.388 |     0.411 |       930 |
|   2 | error             |  0.304 |    0.282 |     0.328 |       930 |
|   2 | theory_error      |  0.092 |    0.073 |     0.113 |       930 |
|   2 | theory_error_gain |  0.215 |    0.193 |     0.239 |       930 |
|   2 | proto_error       |  0.058 |    0.043 |     0.076 |       930 |
|   4 | soft_error        |  0.173 |    0.15  |     0.196 |       812 |
|   4 | error             |  0.044 |    0.031 |     0.057 |       812 |
|   4 | theory_error      |  0.041 |    0.029 |     0.055 |       812 |
|   4 | theory_error_gain |  0.145 |    0.122 |     0.167 |       812 |
|   4 | proto_error       |  0.034 |    0.024 |     0.047 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.016 |        0.413 |                 0.073 |                0     |                          0.962 | val     |
|       1 |          0.069 |        0.396 |                 0.112 |                0.07  |                          0.977 | val     |
|       2 |         -0.036 |        0.313 |                 0.072 |               -0.047 |                          0.969 | val     |
|       3 |          0.031 |        0.381 |                 0.136 |                0.032 |                          0.966 | val     |
|       4 |          0.13  |        0.462 |                 0.205 |                0.136 |                          0.95  | val     |
|       5 |          0.164 |        0.47  |                 0.238 |                0.154 |                          0.953 | val     |
|       6 |          0.221 |        0.526 |                 0.311 |                0.166 |                          0.931 | val     |
|       7 |          0.269 |        0.551 |                 0.319 |                0.21  |                          0.926 | val     |
|       8 |          0.276 |        0.541 |                 0.32  |                0.221 |                          0.932 | val     |
|       9 |          0.281 |        0.527 |                 0.329 |                0.219 |                          0.932 | val     |
|      10 |          0.282 |        0.522 |                 0.334 |                0.221 |                          0.934 | val     |
|      11 |          0.286 |        0.511 |                 0.334 |                0.222 |                          0.941 | val     |
|      12 |          0.282 |        0.509 |                 0.328 |                0.225 |                          0.942 | val     |
|      13 |          0.282 |        0.507 |                 0.323 |                0.231 |                          0.946 | val     |
|      14 |          0.282 |        0.504 |                 0.321 |                0.234 |                          0.951 | val     |
|      15 |          0.277 |        0.493 |                 0.314 |                0.238 |                          0.957 | val     |
|      16 |          0.284 |        0.499 |                 0.318 |                0.243 |                          0.956 | val     |
|      17 |          0.299 |        0.508 |                 0.331 |                0.253 |                          0.953 | val     |
|      18 |          0.3   |        0.521 |                 0.326 |                0.256 |                          0.949 | val     |
|      19 |          0.293 |        0.537 |                 0.315 |                0.252 |                          0.942 | val     |
|      20 |          0.351 |        0.586 |                 0.367 |                0.264 |                          0.897 | val     |
|      21 |          0.341 |        0.585 |                 0.362 |                0.257 |                          0.876 | val     |
|      22 |          0.326 |        0.584 |                 0.337 |                0.245 |                          0.875 | val     |
|      23 |          0.323 |        0.563 |                 0.33  |                0.26  |                          0.878 | val     |
|      24 |          0.321 |        0.556 |                 0.339 |                0.255 |                          0.883 | val     |
|      25 |          0.317 |        0.558 |                 0.34  |                0.233 |                          0.849 | val     |
|      26 |          0.326 |        0.556 |                 0.346 |                0.226 |                          0.834 | val     |
|      27 |          0.325 |        0.566 |                 0.348 |                0.203 |                          0.821 | val     |
|      28 |          0.309 |        0.56  |                 0.337 |                0.201 |                          0.818 | val     |
|      29 |          0.303 |        0.556 |                 0.336 |                0.192 |                          0.818 | val     |
|      30 |          0.284 |        0.55  |                 0.323 |                0.162 |                          0.807 | val     |
|      31 |          0.271 |        0.542 |                 0.316 |                0.141 |                          0.805 | val     |
|      32 |          0.223 |        0.479 |                 0.276 |                0.144 |                          0.909 | val     |

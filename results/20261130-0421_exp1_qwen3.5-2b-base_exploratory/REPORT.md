# Experiment 1: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; neutral cache `/repo/data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 9: **ρ = 0.348** [0.196, 0.474], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.122; shuffling tasks instead would give 0.041, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.806 (48 prompts per task), so no predictor can exceed ρ ≈ 0.898.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.372 (range 0.332 to 0.417).

For reference only (confounded by m): pooled ρ = 0.553, and m alone gives pooled ρ = 0.847.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.348 |    0.196 |     0.474 |
| prototype simulation, selected layer | proto_error    |          0.362 |    0.215 |     0.484 |
| theory, layer 0 (embeddings)         | theory_error   |          0.148 |   -0.015 |     0.314 |
| centroid distance only (-signal)     | neg_signal     |          0.418 |    0.279 |     0.536 |
| related (same superordinate)         | related        |          0.276 |    0.163 |     0.391 |
| Zipf frequency, query                | zipf_query     |         -0.012 |   -0.21  |     0.216 |
| Zipf frequency, demos                | zipf_demos     |          0.005 |   -0.231 |     0.273 |
| query token count                    | n_tokens_query |          0.086 |   -0.099 |     0.252 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0151 [-0.0000, 0.0333] (R² 0.778 → 0.793). Signal only: 0.0281 [0.0086, 0.0522].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.211; mean LLM − theory = 0.209; SNR gain α = 0.36 (fit on val; α = 1 is the prototype learner), MAE with α = 0.111.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.346 [-0.468, -0.196] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 9,
  "n_layers_states": 25,
  "rho": 0.3484761223035086,
  "ci95": [
    0.19590614540377974,
    0.4742133738432192
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.12221161525835084,
  "null_95pct_task_permutation": 0.04089901403466492,
  "rho_by_m": {
    "2": 0.28792128590513394,
    "4": 0.4178307994592826
  },
  "noise_ceiling": {
    "split_half": 0.6751519874544618,
    "reliability": 0.8060784842340349,
    "rho_ceiling": 0.8978187368472742,
    "reliability_2x_prompts": 0.8926284115232079,
    "split_half_by_m": {
      "2": 0.5724324626530136,
      "4": 0.7927987338403568
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.5530704938983505,
  "rho_pooled_m_only": 0.8468577294025313,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.3484761223035086,
    "prototype simulation, selected layer": 0.36210987857779636,
    "theory, layer 0 (embeddings)": 0.14789425191376115,
    "centroid distance only (-signal)": 0.41835916394668576,
    "related (same superordinate)": 0.276140686610558,
    "Zipf frequency, query": -0.011810690471682692,
    "Zipf frequency, demos": 0.005103257545036168,
    "query token count": 0.08579328755815051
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
    "r2_base": 0.7778622589565751,
    "r2_full": 0.7929192508065449,
    "gain": 0.01505699184996978,
    "ci95": [
      -2.2042717172177087e-05,
      0.033315613544381346
    ],
    "p_le_0": 0.026973026973026972,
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
    "r2_base": 0.7778622589565751,
    "r2_full": 0.8059130077399368,
    "gain": 0.028050748783361668,
    "ci95": [
      0.00860605373429896,
      0.052151604850638335
    ],
    "p_le_0": 0.004995004995004995,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.2108269028403254,
    "mae_theory_ci95": [
      0.19732440933379833,
      0.22775192254306484
    ],
    "mae_theory_by_m": {
      "2": 0.3153137284077893,
      "4": 0.0911560311928605
    },
    "mean_llm_minus_theory": 0.2091372042908911,
    "snr_gain_alpha": 0.3551986033557383,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.11068589368620299,
    "mae_proto": 0.22797418426212554
  },
  "rho_learning_slope": -0.34609519377585524,
  "rho_learning_slope_ci95": [
    -0.46834786391031075,
    -0.19637201365939966
  ],
  "n_slope_directions": 812,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.37222346312552423,
    "rho_min": 0.3323078531761433,
    "rho_max": 0.4170259722877245,
    "rho_full_categories": 0.3484761223035086
  },
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.36210987857779636,
  "rho_theory_vs_proto": 0.8639172875391076
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.437 |    0.427 |     0.446 |       930 |
|   2 | error             |  0.392 |    0.374 |     0.408 |       930 |
|   2 | theory_error      |  0.077 |    0.061 |     0.096 |       930 |
|   2 | theory_error_gain |  0.29  |    0.27  |     0.309 |       930 |
|   2 | proto_error       |  0.049 |    0.036 |     0.064 |       930 |
|   4 | soft_error        |  0.283 |    0.264 |     0.302 |       812 |
|   4 | error             |  0.121 |    0.099 |     0.144 |       812 |
|   4 | theory_error      |  0.033 |    0.023 |     0.046 |       812 |
|   4 | theory_error_gain |  0.232 |    0.212 |     0.251 |       812 |
|   4 | proto_error       |  0.028 |    0.02  |     0.038 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.148 |        0.307 |                 0.18  |                0.142 |                          0.98  | val     |
|       1 |          0.091 |        0.409 |                 0.158 |                0.097 |                          0.975 | val     |
|       2 |          0.226 |        0.413 |                 0.203 |                0.232 |                          0.97  | val     |
|       3 |          0.271 |        0.58  |                 0.348 |                0.288 |                          0.914 | val     |
|       4 |          0.31  |        0.57  |                 0.395 |                0.34  |                          0.854 | val     |
|       5 |          0.328 |        0.553 |                 0.418 |                0.343 |                          0.836 | val     |
|       6 |          0.336 |        0.545 |                 0.422 |                0.343 |                          0.834 | val     |
|       7 |          0.347 |        0.551 |                 0.424 |                0.356 |                          0.843 | val     |
|       8 |          0.339 |        0.548 |                 0.414 |                0.349 |                          0.853 | val     |
|       9 |          0.348 |        0.553 |                 0.418 |                0.362 |                          0.864 | val     |
|      10 |          0.347 |        0.551 |                 0.414 |                0.371 |                          0.873 | val     |
|      11 |          0.34  |        0.538 |                 0.401 |                0.37  |                          0.894 | val     |
|      12 |          0.346 |        0.538 |                 0.405 |                0.378 |                          0.892 | val     |
|      13 |          0.347 |        0.529 |                 0.406 |                0.38  |                          0.9   | val     |
|      14 |          0.345 |        0.508 |                 0.396 |                0.387 |                          0.913 | val     |
|      15 |          0.312 |        0.562 |                 0.388 |                0.362 |                          0.886 | val     |
|      16 |          0.258 |        0.541 |                 0.352 |                0.322 |                          0.83  | val     |
|      17 |          0.208 |        0.493 |                 0.342 |                0.273 |                          0.857 | val     |
|      18 |          0.192 |        0.484 |                 0.31  |                0.259 |                          0.833 | val     |
|      19 |          0.21  |        0.497 |                 0.327 |                0.264 |                          0.778 | val     |
|      20 |          0.207 |        0.482 |                 0.322 |                0.251 |                          0.789 | val     |
|      21 |          0.21  |        0.479 |                 0.319 |                0.249 |                          0.792 | val     |
|      22 |          0.211 |        0.476 |                 0.319 |                0.25  |                          0.801 | val     |
|      23 |          0.216 |        0.478 |                 0.32  |                0.233 |                          0.799 | val     |
|      24 |          0.228 |        0.448 |                 0.291 |                0.279 |                          0.898 | val     |

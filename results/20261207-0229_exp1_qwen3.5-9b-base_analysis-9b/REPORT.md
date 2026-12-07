# Experiment 1: Qwen/Qwen3.5-9B-Base

**layer selected on val, evaluated on test.**

Behavior runs: `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`, `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9`; neutral cache `data/cache/qwen3.5-9b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 20: **ρ = 0.405** [0.260, 0.530], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.138; shuffling tasks instead would give 0.036, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.862 (48 prompts per task), so no predictor can exceed ρ ≈ 0.928.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.394 (range 0.339 to 0.429).

For reference only (confounded by m): pooled ρ = 0.632, and m alone gives pooled ρ = 0.864.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.405 |    0.26  |     0.53  |
| prototype simulation, selected layer | proto_error    |          0.357 |    0.204 |     0.5   |
| theory, layer 0 (embeddings)         | theory_error   |          0.12  |   -0.055 |     0.312 |
| centroid distance only (-signal)     | neg_signal     |          0.445 |    0.319 |     0.571 |
| related (same superordinate)         | related        |          0.243 |    0.084 |     0.406 |
| Zipf frequency, query                | zipf_query     |          0.068 |   -0.15  |     0.265 |
| Zipf frequency, demos                | zipf_demos     |          0.122 |   -0.116 |     0.357 |
| query token count                    | n_tokens_query |         -0.216 |   -0.395 |     0.015 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0138 [0.0005, 0.0308] (R² 0.865 → 0.879). Signal only: 0.0168 [0.0052, 0.0320].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.124; mean LLM − theory = 0.110; SNR gain α = 0.56 (fit on val; α = 1 is the prototype learner), MAE with α = 0.105.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.390 [-0.527, -0.240] over 930 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 20,
  "n_layers_states": 33,
  "rho": 0.4053271109149458,
  "ci95": [
    0.2604874216288606,
    0.5298561440161943
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.13847121996605302,
  "null_95pct_task_permutation": 0.036385905063164366,
  "rho_by_m": {
    "2": 0.32107649787487763,
    "4": 0.489577723955014
  },
  "noise_ceiling": {
    "split_half": 0.7570916223706744,
    "reliability": 0.8617554289504876,
    "rho_ceiling": 0.9283078309216656,
    "reliability_2x_prompts": 0.9257450420716948,
    "split_half_by_m": {
      "2": 0.683916656462852,
      "4": 0.8302665882784969
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.6315635928307147,
  "rho_pooled_m_only": 0.8635182703918097,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.4053271109149458,
    "prototype simulation, selected layer": 0.35748964565516433,
    "theory, layer 0 (embeddings)": 0.12033305846750181,
    "centroid distance only (-signal)": 0.4454250988620001,
    "related (same superordinate)": 0.24313463972727808,
    "Zipf frequency, query": 0.06848720677352428,
    "Zipf frequency, demos": 0.12172180929039686,
    "query token count": -0.21565899483598172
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
    "r2_base": 0.8653210749634122,
    "r2_full": 0.8791493258245962,
    "gain": 0.013828250861184,
    "ci95": [
      0.0004610910089981963,
      0.030798183466807523
    ],
    "p_le_0": 0.023976023976023976,
    "n_fit": 1742,
    "n_eval": 1860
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
    "r2_base": 0.8653210749634122,
    "r2_full": 0.8821089821620446,
    "gain": 0.016787907198632435,
    "ci95": [
      0.005154525659511175,
      0.0320426581143301
    ],
    "p_le_0": 0.000999000999000999,
    "n_fit": 1742,
    "n_eval": 1860
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.12422207736359847,
    "mae_theory_ci95": [
      0.11193468824982182,
      0.136817972348982
    ],
    "mae_theory_by_m": {
      "2": 0.21866089899699376,
      "4": 0.029783255730203226
    },
    "mean_llm_minus_theory": 0.11030602767128662,
    "snr_gain_alpha": 0.5626654771122493,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.10500548616224954,
    "mae_proto": 0.14160111879846954
  },
  "rho_learning_slope": -0.38961830672826264,
  "rho_learning_slope_ci95": [
    -0.5268683525883113,
    -0.2401747506307516
  ],
  "n_slope_directions": 930,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.3943051847672386,
    "rho_min": 0.3385141110453731,
    "rho_max": 0.4294058500733386,
    "rho_full_categories": 0.4053271109149458
  },
  "n_tasks": 1860,
  "exploratory": false,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.35748964565516433,
  "rho_theory_vs_proto": 0.8963416741991617
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.401 |    0.389 |     0.412 |       930 |
|   2 | error             |  0.311 |    0.289 |     0.332 |       930 |
|   2 | theory_error      |  0.092 |    0.073 |     0.113 |       930 |
|   2 | theory_error_gain |  0.215 |    0.193 |     0.239 |       930 |
|   2 | proto_error       |  0.058 |    0.043 |     0.076 |       930 |
|   4 | soft_error        |  0.171 |    0.155 |     0.189 |       930 |
|   4 | error             |  0.04  |    0.031 |     0.051 |       930 |
|   4 | theory_error      |  0.038 |    0.027 |     0.051 |       930 |
|   4 | theory_error_gain |  0.139 |    0.118 |     0.163 |       930 |
|   4 | proto_error       |  0.031 |    0.021 |     0.043 |       930 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.12  |        0.469 |                 0.252 |                0.065 |                          0.951 | test    |
|       1 |          0.145 |        0.425 |                 0.209 |                0.146 |                          0.976 | test    |
|       2 |          0.079 |        0.377 |                 0.206 |                0.055 |                          0.963 | test    |
|       3 |          0.088 |        0.41  |                 0.267 |                0.096 |                          0.966 | test    |
|       4 |          0.167 |        0.485 |                 0.342 |                0.198 |                          0.941 | test    |
|       5 |          0.206 |        0.501 |                 0.349 |                0.228 |                          0.944 | test    |
|       6 |          0.256 |        0.564 |                 0.408 |                0.252 |                          0.925 | test    |
|       7 |          0.344 |        0.613 |                 0.431 |                0.338 |                          0.923 | test    |
|       8 |          0.336 |        0.595 |                 0.42  |                0.328 |                          0.928 | test    |
|       9 |          0.36  |        0.59  |                 0.441 |                0.336 |                          0.927 | test    |
|      10 |          0.369 |        0.589 |                 0.445 |                0.342 |                          0.93  | test    |
|      11 |          0.385 |        0.585 |                 0.455 |                0.351 |                          0.938 | test    |
|      12 |          0.38  |        0.582 |                 0.45  |                0.344 |                          0.939 | test    |
|      13 |          0.379 |        0.578 |                 0.44  |                0.345 |                          0.944 | test    |
|      14 |          0.38  |        0.577 |                 0.436 |                0.346 |                          0.949 | test    |
|      15 |          0.376 |        0.566 |                 0.424 |                0.343 |                          0.956 | test    |
|      16 |          0.382 |        0.571 |                 0.426 |                0.35  |                          0.955 | test    |
|      17 |          0.397 |        0.581 |                 0.439 |                0.363 |                          0.952 | test    |
|      18 |          0.385 |        0.586 |                 0.423 |                0.356 |                          0.947 | test    |
|      19 |          0.364 |        0.594 |                 0.407 |                0.344 |                          0.937 | test    |
|      20 |          0.405 |        0.632 |                 0.445 |                0.357 |                          0.896 | test    |
|      21 |          0.404 |        0.632 |                 0.455 |                0.357 |                          0.876 | test    |
|      22 |          0.371 |        0.623 |                 0.432 |                0.345 |                          0.871 | test    |
|      23 |          0.323 |        0.581 |                 0.406 |                0.315 |                          0.873 | test    |
|      24 |          0.309 |        0.567 |                 0.396 |                0.285 |                          0.879 | test    |
|      25 |          0.323 |        0.576 |                 0.397 |                0.292 |                          0.851 | test    |
|      26 |          0.347 |        0.592 |                 0.419 |                0.309 |                          0.837 | test    |
|      27 |          0.328 |        0.591 |                 0.407 |                0.29  |                          0.818 | test    |
|      28 |          0.327 |        0.592 |                 0.41  |                0.293 |                          0.817 | test    |
|      29 |          0.32  |        0.587 |                 0.401 |                0.287 |                          0.811 | test    |
|      30 |          0.298 |        0.578 |                 0.385 |                0.256 |                          0.794 | test    |
|      31 |          0.292 |        0.571 |                 0.383 |                0.239 |                          0.786 | test    |
|      32 |          0.274 |        0.517 |                 0.353 |                0.22  |                          0.889 | test    |
|       0 |          0.016 |        0.413 |                 0.073 |              nan     |                        nan     | val     |
|       1 |          0.069 |        0.396 |                 0.112 |              nan     |                        nan     | val     |
|       2 |         -0.036 |        0.313 |                 0.072 |              nan     |                        nan     | val     |
|       3 |          0.031 |        0.381 |                 0.136 |              nan     |                        nan     | val     |
|       4 |          0.13  |        0.462 |                 0.205 |              nan     |                        nan     | val     |
|       5 |          0.164 |        0.47  |                 0.238 |              nan     |                        nan     | val     |
|       6 |          0.221 |        0.526 |                 0.311 |              nan     |                        nan     | val     |
|       7 |          0.269 |        0.551 |                 0.319 |              nan     |                        nan     | val     |
|       8 |          0.276 |        0.541 |                 0.32  |              nan     |                        nan     | val     |
|       9 |          0.281 |        0.527 |                 0.329 |              nan     |                        nan     | val     |
|      10 |          0.282 |        0.522 |                 0.334 |              nan     |                        nan     | val     |
|      11 |          0.286 |        0.511 |                 0.334 |              nan     |                        nan     | val     |
|      12 |          0.282 |        0.509 |                 0.328 |              nan     |                        nan     | val     |
|      13 |          0.282 |        0.507 |                 0.323 |              nan     |                        nan     | val     |
|      14 |          0.282 |        0.504 |                 0.321 |              nan     |                        nan     | val     |
|      15 |          0.277 |        0.493 |                 0.314 |              nan     |                        nan     | val     |
|      16 |          0.284 |        0.499 |                 0.318 |              nan     |                        nan     | val     |
|      17 |          0.299 |        0.508 |                 0.331 |              nan     |                        nan     | val     |
|      18 |          0.3   |        0.521 |                 0.326 |              nan     |                        nan     | val     |
|      19 |          0.293 |        0.537 |                 0.315 |              nan     |                        nan     | val     |
|      20 |          0.351 |        0.586 |                 0.367 |              nan     |                        nan     | val     |
|      21 |          0.341 |        0.585 |                 0.362 |              nan     |                        nan     | val     |
|      22 |          0.326 |        0.584 |                 0.337 |              nan     |                        nan     | val     |
|      23 |          0.323 |        0.563 |                 0.33  |              nan     |                        nan     | val     |
|      24 |          0.321 |        0.556 |                 0.339 |              nan     |                        nan     | val     |
|      25 |          0.317 |        0.558 |                 0.34  |              nan     |                        nan     | val     |
|      26 |          0.326 |        0.556 |                 0.346 |              nan     |                        nan     | val     |
|      27 |          0.325 |        0.566 |                 0.348 |              nan     |                        nan     | val     |
|      28 |          0.309 |        0.56  |                 0.337 |              nan     |                        nan     | val     |
|      29 |          0.303 |        0.556 |                 0.336 |              nan     |                        nan     | val     |
|      30 |          0.284 |        0.55  |                 0.323 |              nan     |                        nan     | val     |
|      31 |          0.271 |        0.542 |                 0.316 |              nan     |                        nan     | val     |
|      32 |          0.223 |        0.479 |                 0.276 |              nan     |                        nan     | val     |

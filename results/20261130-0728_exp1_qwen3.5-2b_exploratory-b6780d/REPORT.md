# Experiment 1: Qwen/Qwen3.5-2B

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261130-0425_exp1_qwen3.5-2b_main-val`; neutral cache `/repo/data/cache/qwen3.5-2b/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 14: **ρ = 0.480** [0.332, 0.587], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.141; shuffling tasks instead would give 0.038, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.837 (48 prompts per task), so no predictor can exceed ρ ≈ 0.915.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.462 (range 0.411 to 0.518).

For reference only (confounded by m): pooled ρ = 0.574, and m alone gives pooled ρ = 0.826.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.48  |    0.332 |     0.587 |
| prototype simulation, selected layer | proto_error    |          0.48  |    0.331 |     0.589 |
| theory, layer 0 (embeddings)         | theory_error   |          0.066 |   -0.085 |     0.209 |
| centroid distance only (-signal)     | neg_signal     |          0.49  |    0.333 |     0.608 |
| related (same superordinate)         | related        |          0.336 |    0.214 |     0.451 |
| Zipf frequency, query                | zipf_query     |          0.014 |   -0.21  |     0.258 |
| Zipf frequency, demos                | zipf_demos     |          0.003 |   -0.252 |     0.28  |
| query token count                    | n_tokens_query |         -0.007 |   -0.213 |     0.178 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0423 [0.0094, 0.0787] (R² 0.737 → 0.779). Signal only: 0.0440 [0.0152, 0.0783].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.121; mean LLM − theory = 0.106; SNR gain α = 0.59 (fit on val; α = 1 is the prototype learner), MAE with α = 0.091.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.183 [-0.316, -0.036] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 14,
  "n_layers_states": 25,
  "rho": 0.48000569841691393,
  "ci95": [
    0.33214816582892664,
    0.5868225507845873
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.14093273402925405,
  "null_95pct_task_permutation": 0.03812458328196329,
  "rho_by_m": {
    "2": 0.4581641884047694,
    "4": 0.505021220967769
  },
  "noise_ceiling": {
    "split_half": 0.719825996342423,
    "reliability": 0.8370916567993351,
    "rho_ceiling": 0.9149271319615213,
    "reliability_2x_prompts": 0.9113226917134383,
    "split_half_by_m": {
      "2": 0.6741262461039174,
      "4": 0.7721668432904649
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.573887154247465,
  "rho_pooled_m_only": 0.8264547723768825,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.48000569841691393,
    "prototype simulation, selected layer": 0.4795643523853754,
    "theory, layer 0 (embeddings)": 0.06630576353235718,
    "centroid distance only (-signal)": 0.48975301252423653,
    "related (same superordinate)": 0.335955933347857,
    "Zipf frequency, query": 0.01416646380620715,
    "Zipf frequency, demos": 0.003151630780675648,
    "query token count": -0.007294096764547773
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
    "r2_base": 0.737131972388745,
    "r2_full": 0.7793907896035314,
    "gain": 0.042258817214786415,
    "ci95": [
      0.00938137562672264,
      0.0786520465408493
    ],
    "p_le_0": 0.002997002997002997,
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
    "r2_base": 0.737131972388745,
    "r2_full": 0.7811220117306125,
    "gain": 0.043990039341867515,
    "ci95": [
      0.01523349521100982,
      0.07833745829445221
    ],
    "p_le_0": 0.002997002997002997,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.12069751520504275,
    "mae_theory_ci95": [
      0.10651462312898183,
      0.13640626044885396
    ],
    "mae_theory_by_m": {
      "2": 0.18276230740252722,
      "4": 0.049613455175904125
    },
    "mean_llm_minus_theory": 0.10641445435962743,
    "snr_gain_alpha": 0.5922894313086638,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.09074710431127818,
    "mae_proto": 0.1324551762443541
  },
  "rho_learning_slope": -0.18345044013024786,
  "rho_learning_slope_ci95": [
    -0.3156297726360213,
    -0.03634026087143048
  ],
  "n_slope_directions": 812,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.46226486014642454,
    "rho_min": 0.4111749456213399,
    "rho_max": 0.517834770469924,
    "rho_full_categories": 0.48000569841691393
  },
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.4795643523853754,
  "rho_theory_vs_proto": 0.9254649599190947
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.395 |    0.381 |     0.409 |       930 |
|   2 | error             |  0.298 |    0.275 |     0.322 |       930 |
|   2 | theory_error      |  0.117 |    0.094 |     0.141 |       930 |
|   2 | theory_error_gain |  0.228 |    0.201 |     0.253 |       930 |
|   2 | proto_error       |  0.095 |    0.073 |     0.118 |       930 |
|   4 | soft_error        |  0.247 |    0.229 |     0.267 |       812 |
|   4 | error             |  0.085 |    0.066 |     0.102 |       812 |
|   4 | theory_error      |  0.064 |    0.048 |     0.082 |       812 |
|   4 | theory_error_gain |  0.166 |    0.141 |     0.19  |       812 |
|   4 | proto_error       |  0.062 |    0.046 |     0.079 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.066 |        0.257 |                 0.19  |                0.065 |                          0.98  | val     |
|       1 |          0.166 |        0.436 |                 0.218 |                0.168 |                          0.974 | val     |
|       2 |          0.157 |        0.365 |                 0.215 |                0.18  |                          0.97  | val     |
|       3 |          0.351 |        0.597 |                 0.408 |                0.352 |                          0.923 | val     |
|       4 |          0.369 |        0.596 |                 0.474 |                0.331 |                          0.877 | val     |
|       5 |          0.427 |        0.607 |                 0.512 |                0.362 |                          0.862 | val     |
|       6 |          0.448 |        0.612 |                 0.527 |                0.367 |                          0.858 | val     |
|       7 |          0.474 |        0.628 |                 0.529 |                0.399 |                          0.871 | val     |
|       8 |          0.469 |        0.623 |                 0.518 |                0.408 |                          0.881 | val     |
|       9 |          0.476 |        0.624 |                 0.517 |                0.424 |                          0.893 | val     |
|      10 |          0.478 |        0.62  |                 0.511 |                0.448 |                          0.902 | val     |
|      11 |          0.463 |        0.597 |                 0.488 |                0.449 |                          0.917 | val     |
|      12 |          0.473 |        0.602 |                 0.496 |                0.459 |                          0.915 | val     |
|      13 |          0.475 |        0.593 |                 0.497 |                0.463 |                          0.917 | val     |
|      14 |          0.48  |        0.574 |                 0.49  |                0.48  |                          0.925 | val     |
|      15 |          0.459 |        0.634 |                 0.483 |                0.463 |                          0.899 | val     |
|      16 |          0.446 |        0.638 |                 0.485 |                0.45  |                          0.843 | val     |
|      17 |          0.392 |        0.596 |                 0.475 |                0.4   |                          0.864 | val     |
|      18 |          0.353 |        0.58  |                 0.433 |                0.358 |                          0.831 | val     |
|      19 |          0.384 |        0.6   |                 0.464 |                0.371 |                          0.783 | val     |
|      20 |          0.372 |        0.579 |                 0.451 |                0.333 |                          0.784 | val     |
|      21 |          0.362 |        0.569 |                 0.446 |                0.313 |                          0.785 | val     |
|      22 |          0.358 |        0.562 |                 0.443 |                0.306 |                          0.79  | val     |
|      23 |          0.362 |        0.564 |                 0.444 |                0.292 |                          0.797 | val     |
|      24 |          0.339 |        0.518 |                 0.401 |                0.323 |                          0.877 | val     |

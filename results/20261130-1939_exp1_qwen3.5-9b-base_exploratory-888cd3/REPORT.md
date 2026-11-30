# Experiment 1: Qwen/Qwen3.5-9B-Base

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`; neutral cache `/repo/data/cache/qwen3.5-9b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 20: **ρ = 0.341** [0.173, 0.494], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.147; shuffling tasks instead would give 0.035, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.882 (48 prompts per task), so no predictor can exceed ρ ≈ 0.939.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.344 (range 0.275 to 0.385).

For reference only (confounded by m): pooled ρ = 0.579, and m alone gives pooled ρ = 0.857.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.341 |    0.173 |     0.494 |
| prototype simulation, selected layer | proto_error    |          0.264 |    0.071 |     0.441 |
| theory, layer 0 (embeddings)         | theory_error   |          0.014 |   -0.175 |     0.197 |
| centroid distance only (-signal)     | neg_signal     |          0.367 |    0.179 |     0.536 |
| related (same superordinate)         | related        |          0.26  |    0.15  |     0.38  |
| Zipf frequency, query                | zipf_query     |          0.134 |   -0.102 |     0.362 |
| Zipf frequency, demos                | zipf_demos     |          0.106 |   -0.126 |     0.331 |
| query token count                    | n_tokens_query |         -0.095 |   -0.337 |     0.14  |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0150 [-0.0034, 0.0376] (R² 0.849 → 0.864). Signal only: 0.0106 [-0.0030, 0.0256].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.128; mean LLM − theory = 0.114; SNR gain α = 0.57 (fit on val; α = 1 is the prototype learner), MAE with α = 0.103.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.389 [-0.527, -0.238] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 20,
  "n_layers_states": 33,
  "rho": 0.3410602493919808,
  "ci95": [
    0.17285130932920906,
    0.49389014065263387
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.14728697537757252,
  "null_95pct_task_permutation": 0.035176673330987555,
  "rho_by_m": {
    "2": 0.29191244370170527,
    "4": 0.3973502238894638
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
  "rho_pooled_over_m": 0.5787198964314225,
  "rho_pooled_m_only": 0.8570157292047808,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.3410602493919808,
    "prototype simulation, selected layer": 0.2638610332119908,
    "theory, layer 0 (embeddings)": 0.01431082886446476,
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
    "r2_full": 0.8642840072745926,
    "gain": 0.01503476709654561,
    "ci95": [
      -0.003398807095475009,
      0.03755920709463431
    ],
    "p_le_0": 0.06493506493506493,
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
    "r2_full": 0.8598050609678322,
    "gain": 0.01055582078978512,
    "ci95": [
      -0.0030256353587540252,
      0.025598308751728163
    ],
    "p_le_0": 0.057942057942057944,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.1282577640567106,
    "mae_theory_ci95": [
      0.11448069399888681,
      0.1436934813953022
    ],
    "mae_theory_by_m": {
      "2": 0.2109505917663831,
      "4": 0.033547998330115264
    },
    "mean_llm_minus_theory": 0.11351291355646495,
    "snr_gain_alpha": 0.5650723889981273,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.10267235304467973,
    "mae_proto": 0.14818249050328902
  },
  "rho_learning_slope": -0.38887833327502036,
  "rho_learning_slope_ci95": [
    -0.5271897635804934,
    -0.2382424003848184
  ],
  "n_slope_directions": 812,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.34398021698596065,
    "rho_min": 0.27540504314179065,
    "rho_max": 0.3850509425095066,
    "rho_full_categories": 0.3410602493919808
  },
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.2638610332119908,
  "rho_theory_vs_proto": 0.869968238487125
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
|   2 | theory_error      |  0.094 |    0.075 |     0.114 |       930 |
|   2 | theory_error_gain |  0.216 |    0.194 |     0.239 |       930 |
|   2 | proto_error       |  0.058 |    0.043 |     0.076 |       930 |
|   4 | soft_error        |  0.173 |    0.15  |     0.196 |       812 |
|   4 | error             |  0.044 |    0.031 |     0.057 |       812 |
|   4 | theory_error      |  0.042 |    0.03  |     0.056 |       812 |
|   4 | theory_error_gain |  0.145 |    0.123 |     0.166 |       812 |
|   4 | proto_error       |  0.034 |    0.024 |     0.047 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.014 |        0.405 |                 0.073 |                0     |                          0.961 | val     |
|       1 |          0.063 |        0.39  |                 0.112 |                0.07  |                          0.972 | val     |
|       2 |         -0.036 |        0.305 |                 0.072 |               -0.047 |                          0.967 | val     |
|       3 |          0.03  |        0.368 |                 0.136 |                0.032 |                          0.963 | val     |
|       4 |          0.126 |        0.446 |                 0.205 |                0.136 |                          0.947 | val     |
|       5 |          0.16  |        0.455 |                 0.238 |                0.154 |                          0.948 | val     |
|       6 |          0.216 |        0.514 |                 0.311 |                0.166 |                          0.922 | val     |
|       7 |          0.266 |        0.543 |                 0.319 |                0.21  |                          0.913 | val     |
|       8 |          0.272 |        0.532 |                 0.32  |                0.221 |                          0.919 | val     |
|       9 |          0.276 |        0.518 |                 0.329 |                0.219 |                          0.917 | val     |
|      10 |          0.276 |        0.513 |                 0.334 |                0.221 |                          0.92  | val     |
|      11 |          0.279 |        0.502 |                 0.334 |                0.222 |                          0.926 | val     |
|      12 |          0.276 |        0.5   |                 0.328 |                0.225 |                          0.926 | val     |
|      13 |          0.275 |        0.498 |                 0.323 |                0.231 |                          0.929 | val     |
|      14 |          0.274 |        0.495 |                 0.321 |                0.234 |                          0.933 | val     |
|      15 |          0.269 |        0.484 |                 0.314 |                0.238 |                          0.939 | val     |
|      16 |          0.276 |        0.49  |                 0.318 |                0.243 |                          0.938 | val     |
|      17 |          0.29  |        0.5   |                 0.331 |                0.253 |                          0.933 | val     |
|      18 |          0.288 |        0.512 |                 0.326 |                0.256 |                          0.928 | val     |
|      19 |          0.281 |        0.53  |                 0.315 |                0.252 |                          0.921 | val     |
|      20 |          0.341 |        0.579 |                 0.367 |                0.264 |                          0.87  | val     |
|      21 |          0.33  |        0.576 |                 0.362 |                0.257 |                          0.85  | val     |
|      22 |          0.319 |        0.575 |                 0.337 |                0.245 |                          0.849 | val     |
|      23 |          0.316 |        0.553 |                 0.33  |                0.26  |                          0.856 | val     |
|      24 |          0.316 |        0.547 |                 0.339 |                0.255 |                          0.863 | val     |
|      25 |          0.311 |        0.546 |                 0.34  |                0.233 |                          0.827 | val     |
|      26 |          0.319 |        0.545 |                 0.346 |                0.226 |                          0.813 | val     |
|      27 |          0.317 |        0.553 |                 0.348 |                0.203 |                          0.802 | val     |
|      28 |          0.303 |        0.547 |                 0.337 |                0.201 |                          0.798 | val     |
|      29 |          0.298 |        0.544 |                 0.336 |                0.192 |                          0.797 | val     |
|      30 |          0.28  |        0.538 |                 0.323 |                0.162 |                          0.786 | val     |
|      31 |          0.267 |        0.53  |                 0.316 |                0.141 |                          0.781 | val     |
|      32 |          0.22  |        0.468 |                 0.276 |                0.144 |                          0.885 | val     |

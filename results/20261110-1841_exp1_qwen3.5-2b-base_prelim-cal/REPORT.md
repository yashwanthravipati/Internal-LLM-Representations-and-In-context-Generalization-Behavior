# Experiment 1: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error_cal; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 10: **ρ = 0.301** [0.151, 0.444], permutation p = 0.0010 (null 95th percentile 0.037).

Noise ceiling: split-half reliability 0.583 (16 prompts per task), so no predictor can exceed ρ ≈ 0.763.

For reference only (confounded by m): pooled ρ = 0.525, and m alone gives pooled ρ = 0.821.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.301 |    0.151 |     0.444 |
| prototype simulation, selected layer | proto_error    |          0.245 |    0.069 |     0.398 |
| theory, layer 0 (embeddings)         | theory_error   |         -0.109 |   -0.285 |     0.061 |
| centroid distance only (-signal)     | neg_signal     |          0.331 |    0.181 |     0.47  |
| related (same superordinate)         | related        |          0.208 |    0.087 |     0.316 |
| Zipf frequency, query                | zipf_query     |          0.079 |   -0.137 |     0.299 |
| Zipf frequency, demos                | zipf_demos     |          0.026 |   -0.159 |     0.243 |
| query token count                    | n_tokens_query |         -0.04  |   -0.229 |     0.153 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0191 [0.0012, 0.0418] (R² 0.715 → 0.734). Signal only: 0.0240 [0.0038, 0.0523].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.213; mean LLM − theory = 0.208; SNR gain α = 0.36 (fit on val; α = 1 is the prototype learner), MAE with α = 0.130.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.343 [-0.461, -0.193] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 10,
  "n_layers_states": 25,
  "rho": 0.3008513622640843,
  "ci95": [
    0.1505785685336253,
    0.44379321696623886
  ],
  "perm_p": 0.000999000999000999,
  "null_95pct": 0.03651727375158397,
  "rho_by_m": {
    "2": 0.25945216277164407,
    "4": 0.34826670158424383
  },
  "noise_ceiling": {
    "split_half": 0.4109398298282411,
    "reliability": 0.582505109205495,
    "rho_ceiling": 0.7632202232681567,
    "reliability_2x_prompts": 0.7361810155519117,
    "split_half_by_m": {
      "2": 0.32220969750374345,
      "4": 0.5125642424659047
    },
    "prompts_per_task": 16.0
  },
  "rho_pooled_over_m": 0.5245302634138542,
  "rho_pooled_m_only": 0.8211640998058528,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.3008513622640843,
    "prototype simulation, selected layer": 0.24535308737514103,
    "theory, layer 0 (embeddings)": -0.10871616536048617,
    "centroid distance only (-signal)": 0.33143540843026364,
    "related (same superordinate)": 0.2083266121502284,
    "Zipf frequency, query": 0.07861092217108634,
    "Zipf frequency, demos": 0.026424091506698503,
    "query token count": -0.040471860971575555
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
    "r2_base": 0.7145892510627366,
    "r2_full": 0.7337142289135223,
    "gain": 0.019124977850785707,
    "ci95": [
      0.0012005455188368154,
      0.04177682985711479
    ],
    "p_le_0": 0.021,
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
    "r2_base": 0.7145892510627366,
    "r2_full": 0.7385522776875559,
    "gain": 0.023963026624819306,
    "ci95": [
      0.003768527786677109,
      0.05232114400349959
    ],
    "p_le_0": 0.012,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.2134582869431934,
    "mae_theory_ci95": [
      0.1979130081093303,
      0.23038388508052274
    ],
    "mae_theory_by_m": {
      "2": 0.30563440656042823,
      "4": 0.1078871154603998
    },
    "mean_llm_minus_theory": 0.20848782705148758,
    "snr_gain_alpha": 0.3560558720049427,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.12954783666345485,
    "mae_proto": 0.23045609060199593
  },
  "rho_learning_slope": -0.34334971559126826,
  "rho_learning_slope_ci95": [
    -0.4607545853796303,
    -0.19313304408232992
  ],
  "n_slope_directions": 812,
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error_cal",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.24535308737514103,
  "rho_theory_vs_proto": 0.88587541559865
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error_cal    |  0.441 |    0.43  |     0.45  |       930 |
|   2 | error             |  0.387 |    0.37  |     0.404 |       930 |
|   2 | theory_error      |  0.083 |    0.066 |     0.103 |       930 |
|   2 | theory_error_gain |  0.295 |    0.275 |     0.314 |       930 |
|   2 | proto_error       |  0.055 |    0.041 |     0.071 |       930 |
|   4 | soft_error_cal    |  0.281 |    0.262 |     0.299 |       812 |
|   4 | error             |  0.136 |    0.113 |     0.161 |       812 |
|   4 | theory_error      |  0.037 |    0.026 |     0.05  |       812 |
|   4 | theory_error_gain |  0.238 |    0.218 |     0.258 |       812 |
|   4 | proto_error       |  0.031 |    0.022 |     0.041 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |         -0.109 |        0.162 |                -0.001 |               -0.112 |                          0.983 | val     |
|       1 |          0.024 |        0.362 |                 0.07  |                0.027 |                          0.979 | val     |
|       2 |         -0.022 |        0.285 |                 0.043 |               -0.001 |                          0.975 | val     |
|       3 |          0.159 |        0.524 |                 0.226 |                0.152 |                          0.928 | val     |
|       4 |          0.199 |        0.51  |                 0.308 |                0.149 |                          0.868 | val     |
|       5 |          0.247 |        0.512 |                 0.334 |                0.178 |                          0.843 | val     |
|       6 |          0.282 |        0.515 |                 0.348 |                0.205 |                          0.845 | val     |
|       7 |          0.291 |        0.519 |                 0.342 |                0.212 |                          0.854 | val     |
|       8 |          0.292 |        0.521 |                 0.333 |                0.216 |                          0.863 | val     |
|       9 |          0.298 |        0.524 |                 0.334 |                0.23  |                          0.876 | val     |
|      10 |          0.301 |        0.525 |                 0.331 |                0.245 |                          0.886 | val     |
|      11 |          0.286 |        0.508 |                 0.314 |                0.241 |                          0.902 | val     |
|      12 |          0.292 |        0.509 |                 0.319 |                0.245 |                          0.9   | val     |
|      13 |          0.29  |        0.499 |                 0.316 |                0.25  |                          0.907 | val     |
|      14 |          0.285 |        0.477 |                 0.301 |                0.258 |                          0.919 | val     |
|      15 |          0.292 |        0.548 |                 0.306 |                0.278 |                          0.899 | val     |
|      16 |          0.282 |        0.545 |                 0.307 |                0.248 |                          0.844 | val     |
|      17 |          0.259 |        0.51  |                 0.305 |                0.232 |                          0.872 | val     |
|      18 |          0.246 |        0.501 |                 0.295 |                0.215 |                          0.846 | val     |
|      19 |          0.263 |        0.516 |                 0.319 |                0.208 |                          0.802 | val     |
|      20 |          0.251 |        0.499 |                 0.313 |                0.186 |                          0.807 | val     |
|      21 |          0.25  |        0.495 |                 0.309 |                0.186 |                          0.811 | val     |
|      22 |          0.244 |        0.488 |                 0.304 |                0.177 |                          0.82  | val     |
|      23 |          0.238 |        0.484 |                 0.298 |                0.157 |                          0.816 | val     |
|      24 |          0.238 |        0.449 |                 0.257 |                0.214 |                          0.907 | val     |

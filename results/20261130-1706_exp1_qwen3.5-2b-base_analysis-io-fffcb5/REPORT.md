# Experiment 1: Qwen/Qwen3.5-2B-Base

**layer selected on val, evaluated on test.**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`, `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b`; neutral cache `/repo/data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 9: **ρ = 0.492** [0.289, 0.629], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.231; shuffling tasks instead would give 0.075, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.791 (48 prompts per task), so no predictor can exceed ρ ≈ 0.890.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.467 (range 0.425 to 0.509).

For reference only (confounded by m): pooled ρ = 0.639, and m alone gives pooled ρ = 0.853.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.492 |    0.289 |     0.629 |
| prototype simulation, selected layer | proto_error    |          0.346 |    0.051 |     0.554 |
| theory, layer 0 (embeddings)         | theory_error   |         -0.005 |   -0.248 |     0.2   |
| centroid distance only (-signal)     | neg_signal     |          0.489 |    0.228 |     0.657 |
| related (same superordinate)         | related        |          0.336 |    0.099 |     0.519 |
| Zipf frequency, query                | zipf_query     |          0.032 |   -0.157 |     0.231 |
| Zipf frequency, demos                | zipf_demos     |          0.021 |   -0.211 |     0.268 |
| query token count                    | n_tokens_query |         -0.087 |   -0.338 |     0.174 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: -0.0045 [-0.0433, 0.0422] (R² 0.612 → 0.608). Signal only: -0.0342 [-0.1493, 0.0546].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.211; mean LLM − theory = 0.210; SNR gain α = 0.36 (fit on val; α = 1 is the prototype learner), MAE with α = 0.111.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.362 [-0.545, -0.128] over 240 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 9,
  "n_layers_states": 25,
  "rho": 0.49248337644750767,
  "ci95": [
    0.2891238357689979,
    0.629164475518619
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.2306393972331108,
  "null_95pct_task_permutation": 0.07483094324554243,
  "rho_by_m": {
    "2": 0.45760516675636714,
    "4": 0.5273615861386481
  },
  "noise_ceiling": {
    "split_half": 0.6547309849129325,
    "reliability": 0.7913443222885957,
    "rho_ceiling": 0.8895753606573171,
    "reliability_2x_prompts": 0.8835200608195587,
    "split_half_by_m": {
      "2": 0.49660584385145573,
      "4": 0.8128561259744091
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.6393998020824743,
  "rho_pooled_m_only": 0.8529165923710653,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.49248337644750767,
    "prototype simulation, selected layer": 0.3455855372077869,
    "theory, layer 0 (embeddings)": -0.005036979808677233,
    "centroid distance only (-signal)": 0.48931057830865105,
    "related (same superordinate)": 0.33563263902189,
    "Zipf frequency, query": 0.03172194267528442,
    "Zipf frequency, demos": 0.02054476418130976,
    "query token count": -0.08711630917746134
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
    "r2_base": 0.6120501773456887,
    "r2_full": 0.6075358722968576,
    "gain": -0.004514305048831102,
    "ci95": [
      -0.04331784370956543,
      0.042171373253652805
    ],
    "p_le_0": 0.6113886113886113,
    "n_fit": 1742,
    "n_eval": 480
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
    "r2_base": 0.6120501773456887,
    "r2_full": 0.57789589651651,
    "gain": -0.03415428082917871,
    "ci95": [
      -0.14925931731043318,
      0.05458040613615157
    ],
    "p_le_0": 0.7622377622377622,
    "n_fit": 1742,
    "n_eval": 480
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.21103717743103095,
    "mae_theory_ci95": [
      0.19661932897078693,
      0.22707276205945498
    ],
    "mae_theory_by_m": {
      "2": 0.32629973154687947,
      "4": 0.09577462331518245
    },
    "mean_llm_minus_theory": 0.2104858712631291,
    "snr_gain_alpha": 0.35519860335575143,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.11145310643417175,
    "mae_proto": 0.2279557992974868
  },
  "rho_learning_slope": -0.36156530495321093,
  "rho_learning_slope_ci95": [
    -0.5450768511929146,
    -0.12784227604427298
  ],
  "n_slope_directions": 240,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.4668727755690202,
    "rho_min": 0.42481944130974486,
    "rho_max": 0.5089428635913816,
    "rho_full_categories": 0.49248337644750767
  },
  "n_tasks": 480,
  "exploratory": false,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.3455855372077869,
  "rho_theory_vs_proto": 0.8477602740271166
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.449 |    0.441 |     0.457 |       240 |
|   2 | error             |  0.403 |    0.387 |     0.42  |       240 |
|   2 | theory_error      |  0.077 |    0.054 |     0.101 |       240 |
|   2 | theory_error_gain |  0.29  |    0.264 |     0.312 |       240 |
|   2 | proto_error       |  0.048 |    0.031 |     0.067 |       240 |
|   4 | soft_error        |  0.314 |    0.295 |     0.331 |       240 |
|   4 | error             |  0.126 |    0.098 |     0.154 |       240 |
|   4 | theory_error      |  0.031 |    0.018 |     0.045 |       240 |
|   4 | theory_error_gain |  0.225 |    0.196 |     0.249 |       240 |
|   4 | proto_error       |  0.025 |    0.015 |     0.037 |       240 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |         -0.005 |        0.221 |                 0.057 |               -0.04  |                          0.976 | test    |
|       1 |          0.101 |        0.408 |                 0.131 |                0.094 |                          0.969 | test    |
|       2 |          0.089 |        0.345 |                 0.128 |                0.078 |                          0.96  | test    |
|       3 |          0.286 |        0.598 |                 0.314 |                0.238 |                          0.89  | test    |
|       4 |          0.418 |        0.646 |                 0.474 |                0.249 |                          0.84  | test    |
|       5 |          0.5   |        0.646 |                 0.536 |                0.324 |                          0.826 | test    |
|       6 |          0.492 |        0.633 |                 0.508 |                0.318 |                          0.823 | test    |
|       7 |          0.496 |        0.638 |                 0.499 |                0.322 |                          0.833 | test    |
|       8 |          0.495 |        0.639 |                 0.486 |                0.334 |                          0.837 | test    |
|       9 |          0.492 |        0.639 |                 0.489 |                0.346 |                          0.848 | test    |
|      10 |          0.49  |        0.637 |                 0.482 |                0.363 |                          0.86  | test    |
|      11 |          0.461 |        0.618 |                 0.46  |                0.36  |                          0.88  | test    |
|      12 |          0.466 |        0.616 |                 0.461 |                0.362 |                          0.877 | test    |
|      13 |          0.444 |        0.597 |                 0.451 |                0.356 |                          0.885 | test    |
|      14 |          0.421 |        0.566 |                 0.431 |                0.344 |                          0.894 | test    |
|      15 |          0.436 |        0.645 |                 0.429 |                0.352 |                          0.843 | test    |
|      16 |          0.458 |        0.65  |                 0.433 |                0.332 |                          0.783 | test    |
|      17 |          0.439 |        0.626 |                 0.425 |                0.342 |                          0.807 | test    |
|      18 |          0.466 |        0.633 |                 0.463 |                0.351 |                          0.783 | test    |
|      19 |          0.492 |        0.652 |                 0.474 |                0.356 |                          0.726 | test    |
|      20 |          0.507 |        0.647 |                 0.497 |                0.367 |                          0.754 | test    |
|      21 |          0.502 |        0.639 |                 0.501 |                0.356 |                          0.76  | test    |
|      22 |          0.48  |        0.622 |                 0.481 |                0.341 |                          0.772 | test    |
|      23 |          0.479 |        0.617 |                 0.476 |                0.333 |                          0.763 | test    |
|      24 |          0.463 |        0.56  |                 0.444 |                0.39  |                          0.891 | test    |
|       0 |          0.148 |        0.307 |                 0.18  |              nan     |                        nan     | val     |
|       1 |          0.091 |        0.409 |                 0.158 |              nan     |                        nan     | val     |
|       2 |          0.226 |        0.413 |                 0.203 |              nan     |                        nan     | val     |
|       3 |          0.271 |        0.58  |                 0.348 |              nan     |                        nan     | val     |
|       4 |          0.31  |        0.57  |                 0.395 |              nan     |                        nan     | val     |
|       5 |          0.328 |        0.553 |                 0.418 |              nan     |                        nan     | val     |
|       6 |          0.336 |        0.545 |                 0.422 |              nan     |                        nan     | val     |
|       7 |          0.347 |        0.551 |                 0.424 |              nan     |                        nan     | val     |
|       8 |          0.339 |        0.548 |                 0.414 |              nan     |                        nan     | val     |
|       9 |          0.348 |        0.553 |                 0.418 |              nan     |                        nan     | val     |
|      10 |          0.347 |        0.551 |                 0.414 |              nan     |                        nan     | val     |
|      11 |          0.34  |        0.538 |                 0.401 |              nan     |                        nan     | val     |
|      12 |          0.346 |        0.538 |                 0.405 |              nan     |                        nan     | val     |
|      13 |          0.347 |        0.529 |                 0.406 |              nan     |                        nan     | val     |
|      14 |          0.345 |        0.508 |                 0.396 |              nan     |                        nan     | val     |
|      15 |          0.312 |        0.562 |                 0.388 |              nan     |                        nan     | val     |
|      16 |          0.258 |        0.541 |                 0.352 |              nan     |                        nan     | val     |
|      17 |          0.208 |        0.493 |                 0.342 |              nan     |                        nan     | val     |
|      18 |          0.192 |        0.484 |                 0.31  |              nan     |                        nan     | val     |
|      19 |          0.21  |        0.497 |                 0.327 |              nan     |                        nan     | val     |
|      20 |          0.207 |        0.482 |                 0.322 |              nan     |                        nan     | val     |
|      21 |          0.21  |        0.479 |                 0.319 |              nan     |                        nan     | val     |
|      22 |          0.211 |        0.476 |                 0.319 |              nan     |                        nan     | val     |
|      23 |          0.216 |        0.478 |                 0.32  |              nan     |                        nan     | val     |
|      24 |          0.228 |        0.448 |                 0.291 |              nan     |                        nan     | val     |

# Experiment 1: Qwen/Qwen3.5-2B-Base

**layer selected on val, evaluated on test.**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`, `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-io-538f8b`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 13: **ρ = 0.440** [0.188, 0.623], permutation p = 0.0020 (categories relabelled on the theory side; null 95th percentile 0.233; shuffling tasks instead would give 0.076, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.791 (48 prompts per task), so no predictor can exceed ρ ≈ 0.890.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.430 (range 0.385 to 0.476).

For reference only (confounded by m): pooled ρ = 0.603, and m alone gives pooled ρ = 0.853.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.44  |    0.188 |     0.623 |
| prototype simulation, selected layer | proto_error    |          0.356 |    0.071 |     0.568 |
| theory, layer 0 (embeddings)         | theory_error   |         -0.005 |   -0.252 |     0.205 |
| centroid distance only (-signal)     | neg_signal     |          0.451 |    0.185 |     0.634 |
| related (same superordinate)         | related        |          0.336 |    0.099 |     0.519 |
| Zipf frequency, query                | zipf_query     |          0.032 |   -0.157 |     0.231 |
| Zipf frequency, demos                | zipf_demos     |          0.021 |   -0.211 |     0.268 |
| query token count                    | n_tokens_query |         -0.087 |   -0.338 |     0.174 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0028 [-0.0492, 0.0636] (R² 0.612 → 0.615). Signal only: -0.0331 [-0.1372, 0.0506].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.202; mean LLM − theory = 0.201; SNR gain α = 0.38 (fit on val; α = 1 is the prototype learner), MAE with α = 0.114.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.323 [-0.523, -0.086] over 240 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 13,
  "n_layers_states": 25,
  "rho": 0.44038438167329286,
  "ci95": [
    0.18844798931039963,
    0.6233996581378163
  ],
  "perm_p": 0.001998001998001998,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.23330462251103096,
  "null_95pct_task_permutation": 0.07604511363044494,
  "rho_by_m": {
    "2": 0.4110357818712129,
    "4": 0.4697329814753728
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
  "rho_pooled_over_m": 0.6025743384302883,
  "rho_pooled_m_only": 0.8529165923710653,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.44038438167329286,
    "prototype simulation, selected layer": 0.35607403273228794,
    "theory, layer 0 (embeddings)": -0.005065192104029596,
    "centroid distance only (-signal)": 0.4514106147676174,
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
    "r2_base": 0.6120501773456866,
    "r2_full": 0.6148431184748665,
    "gain": 0.0027929411291799378,
    "ci95": [
      -0.049179989686907066,
      0.06364157618424869
    ],
    "p_le_0": 0.4595404595404595,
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
    "r2_base": 0.6120501773456866,
    "r2_full": 0.5789224606383498,
    "gain": -0.03312771670733672,
    "ci95": [
      -0.13717928015637149,
      0.0506485278170213
    ],
    "p_le_0": 0.7752247752247752,
    "n_fit": 1742,
    "n_eval": 480
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.20184036632741562,
    "mae_theory_ci95": [
      0.18437163237593326,
      0.22088989574403978
    ],
    "mae_theory_by_m": {
      "2": 0.3147782581144038,
      "4": 0.08890247454042746
    },
    "mean_llm_minus_theory": 0.20064272661058224,
    "snr_gain_alpha": 0.37718464024661125,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.11360833310258892,
    "mae_proto": 0.21414397861999787
  },
  "rho_learning_slope": -0.3232304380284379,
  "rho_learning_slope_ci95": [
    -0.5232842044781635,
    -0.08595946101137149
  ],
  "n_slope_directions": 240,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.4299447473046406,
    "rho_min": 0.3852076424937932,
    "rho_max": 0.4763867428253962,
    "rho_full_categories": 0.44038438167329286
  },
  "n_tasks": 480,
  "exploratory": false,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.35607403273228794,
  "rho_theory_vs_proto": 0.9235921854316793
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
|   2 | theory_error      |  0.089 |    0.062 |     0.117 |       240 |
|   2 | theory_error_gain |  0.289 |    0.258 |     0.315 |       240 |
|   2 | proto_error       |  0.066 |    0.044 |     0.09  |       240 |
|   4 | soft_error        |  0.314 |    0.295 |     0.331 |       240 |
|   4 | error             |  0.126 |    0.098 |     0.154 |       240 |
|   4 | theory_error      |  0.039 |    0.023 |     0.057 |       240 |
|   4 | theory_error_gain |  0.226 |    0.194 |     0.254 |       240 |
|   4 | proto_error       |  0.037 |    0.023 |     0.053 |       240 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |         -0.005 |        0.227 |                 0.057 |               -0.04  |                          0.976 | test    |
|       1 |          0.105 |        0.415 |                 0.131 |                0.094 |                          0.974 | test    |
|       2 |          0.092 |        0.353 |                 0.128 |                0.078 |                          0.963 | test    |
|       3 |          0.294 |        0.609 |                 0.314 |                0.238 |                          0.908 | test    |
|       4 |          0.413 |        0.65  |                 0.474 |                0.249 |                          0.868 | test    |
|       5 |          0.501 |        0.655 |                 0.536 |                0.324 |                          0.857 | test    |
|       6 |          0.488 |        0.64  |                 0.508 |                0.318 |                          0.858 | test    |
|       7 |          0.489 |        0.643 |                 0.499 |                0.322 |                          0.868 | test    |
|       8 |          0.489 |        0.645 |                 0.486 |                0.334 |                          0.875 | test    |
|       9 |          0.491 |        0.646 |                 0.489 |                0.346 |                          0.886 | test    |
|      10 |          0.49  |        0.644 |                 0.482 |                0.363 |                          0.896 | test    |
|      11 |          0.459 |        0.624 |                 0.46  |                0.36  |                          0.917 | test    |
|      12 |          0.462 |        0.622 |                 0.461 |                0.362 |                          0.915 | test    |
|      13 |          0.44  |        0.603 |                 0.451 |                0.356 |                          0.924 | test    |
|      14 |          0.412 |        0.569 |                 0.431 |                0.344 |                          0.933 | test    |
|      15 |          0.437 |        0.649 |                 0.429 |                0.352 |                          0.887 | test    |
|      16 |          0.462 |        0.658 |                 0.433 |                0.332 |                          0.828 | test    |
|      17 |          0.446 |        0.642 |                 0.425 |                0.342 |                          0.842 | test    |
|      18 |          0.474 |        0.647 |                 0.463 |                0.351 |                          0.821 | test    |
|      19 |          0.503 |        0.666 |                 0.474 |                0.356 |                          0.768 | test    |
|      20 |          0.514 |        0.66  |                 0.497 |                0.367 |                          0.791 | test    |
|      21 |          0.506 |        0.656 |                 0.501 |                0.356 |                          0.795 | test    |
|      22 |          0.485 |        0.639 |                 0.481 |                0.341 |                          0.809 | test    |
|      23 |          0.48  |        0.634 |                 0.476 |                0.333 |                          0.8   | test    |
|      24 |          0.465 |        0.574 |                 0.444 |                0.39  |                          0.915 | test    |
|       0 |          0.152 |        0.316 |                 0.18  |              nan     |                        nan     | val     |
|       1 |          0.098 |        0.416 |                 0.158 |              nan     |                        nan     | val     |
|       2 |          0.231 |        0.423 |                 0.203 |              nan     |                        nan     | val     |
|       3 |          0.288 |        0.594 |                 0.348 |              nan     |                        nan     | val     |
|       4 |          0.338 |        0.59  |                 0.395 |              nan     |                        nan     | val     |
|       5 |          0.359 |        0.576 |                 0.418 |              nan     |                        nan     | val     |
|       6 |          0.37  |        0.568 |                 0.422 |              nan     |                        nan     | val     |
|       7 |          0.381 |        0.573 |                 0.424 |              nan     |                        nan     | val     |
|       8 |          0.375 |        0.571 |                 0.414 |              nan     |                        nan     | val     |
|       9 |          0.386 |        0.576 |                 0.418 |              nan     |                        nan     | val     |
|      10 |          0.387 |        0.575 |                 0.414 |              nan     |                        nan     | val     |
|      11 |          0.381 |        0.562 |                 0.401 |              nan     |                        nan     | val     |
|      12 |          0.387 |        0.562 |                 0.405 |              nan     |                        nan     | val     |
|      13 |          0.388 |        0.553 |                 0.406 |              nan     |                        nan     | val     |
|      14 |          0.385 |        0.531 |                 0.396 |              nan     |                        nan     | val     |
|      15 |          0.348 |        0.58  |                 0.388 |              nan     |                        nan     | val     |
|      16 |          0.291 |        0.561 |                 0.352 |              nan     |                        nan     | val     |
|      17 |          0.237 |        0.515 |                 0.342 |              nan     |                        nan     | val     |
|      18 |          0.22  |        0.508 |                 0.31  |              nan     |                        nan     | val     |
|      19 |          0.24  |        0.522 |                 0.327 |              nan     |                        nan     | val     |
|      20 |          0.237 |        0.506 |                 0.322 |              nan     |                        nan     | val     |
|      21 |          0.239 |        0.506 |                 0.319 |              nan     |                        nan     | val     |
|      22 |          0.24  |        0.502 |                 0.319 |              nan     |                        nan     | val     |
|      23 |          0.243 |        0.503 |                 0.32  |              nan     |                        nan     | val     |
|      24 |          0.262 |        0.475 |                 0.291 |              nan     |                        nan     | val     |

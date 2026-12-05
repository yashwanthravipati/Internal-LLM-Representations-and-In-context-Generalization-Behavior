# Experiment 1: Qwen/Qwen3.5-2B-Base

**layer selected on val, evaluated on test.**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`, `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 13: **ρ = 0.398** [0.236, 0.522], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.124; shuffling tasks instead would give 0.038, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.764 (48 prompts per task), so no predictor can exceed ρ ≈ 0.874.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.384 (range 0.353 to 0.420).

For reference only (confounded by m): pooled ρ = 0.576, and m alone gives pooled ρ = 0.855.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.398 |    0.236 |     0.522 |
| prototype simulation, selected layer | proto_error    |          0.384 |    0.215 |     0.521 |
| theory, layer 0 (embeddings)         | theory_error   |          0.158 |   -0.031 |     0.344 |
| centroid distance only (-signal)     | neg_signal     |          0.444 |    0.295 |     0.561 |
| related (same superordinate)         | related        |          0.264 |    0.143 |     0.393 |
| Zipf frequency, query                | zipf_query     |         -0.066 |   -0.232 |     0.111 |
| Zipf frequency, demos                | zipf_demos     |          0.027 |   -0.168 |     0.225 |
| query token count                    | n_tokens_query |         -0.104 |   -0.266 |     0.095 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0169 [-0.0045, 0.0364] (R² 0.777 → 0.794). Signal only: 0.0274 [0.0016, 0.0544].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.193; mean LLM − theory = 0.191; SNR gain α = 0.38 (fit on val; α = 1 is the prototype learner), MAE with α = 0.111.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.306 [-0.430, -0.135] over 930 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 13,
  "n_layers_states": 25,
  "rho": 0.397951795154601,
  "ci95": [
    0.23581272863537864,
    0.5221707369579235
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.12353252956740904,
  "null_95pct_task_permutation": 0.03780921613483936,
  "rho_by_m": {
    "2": 0.3201140584418042,
    "4": 0.47578953186739786
  },
  "noise_ceiling": {
    "split_half": 0.6182239962458416,
    "reliability": 0.7640771582674276,
    "rho_ceiling": 0.8741150715251554,
    "reliability_2x_prompts": 0.866262742178306,
    "split_half_by_m": {
      "2": 0.46468304764580176,
      "4": 0.7717649448458813
    },
    "prompts_per_task": 48.0
  },
  "rho_pooled_over_m": 0.5761575015280765,
  "rho_pooled_m_only": 0.855213477078031,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.397951795154601,
    "prototype simulation, selected layer": 0.3838229999327109,
    "theory, layer 0 (embeddings)": 0.1575291226434084,
    "centroid distance only (-signal)": 0.4444198873267654,
    "related (same superordinate)": 0.2642141562029899,
    "Zipf frequency, query": -0.0659015339191802,
    "Zipf frequency, demos": 0.02722434149296911,
    "query token count": -0.10444468867226489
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
    "r2_base": 0.7766136346532585,
    "r2_full": 0.7935176571012398,
    "gain": 0.01690402244798128,
    "ci95": [
      -0.004469048888052934,
      0.036426293745728915
    ],
    "p_le_0": 0.06293706293706294,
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
    "r2_base": 0.7766136346532585,
    "r2_full": 0.804010046751142,
    "gain": 0.02739641209788346,
    "ci95": [
      0.0016465735453001537,
      0.054400896058109716
    ],
    "p_le_0": 0.02197802197802198,
    "n_fit": 1742,
    "n_eval": 1860
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.19295025138830804,
    "mae_theory_ci95": [
      0.17995695403843134,
      0.20775482691307942
    ],
    "mae_theory_by_m": {
      "2": 0.3030784571944973,
      "4": 0.0828220455821188
    },
    "mean_llm_minus_theory": 0.19101352748041106,
    "snr_gain_alpha": 0.37718464024661125,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.11130572646779816,
    "mae_proto": 0.20525140091946756
  },
  "rho_learning_slope": -0.30573166682262987,
  "rho_learning_slope_ci95": [
    -0.4300162065178161,
    -0.13497704695738047
  ],
  "n_slope_directions": 930,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.3839359747729633,
    "rho_min": 0.35283296364009525,
    "rho_max": 0.4199235122325861,
    "rho_full_categories": 0.397951795154601
  },
  "n_tasks": 1860,
  "exploratory": false,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.3838229999327109,
  "rho_theory_vs_proto": 0.9308632841494043
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.437 |    0.429 |     0.446 |       930 |
|   2 | error             |  0.392 |    0.378 |     0.407 |       930 |
|   2 | theory_error      |  0.089 |    0.07  |     0.111 |       930 |
|   2 | theory_error_gain |  0.289 |    0.267 |     0.312 |       930 |
|   2 | proto_error       |  0.066 |    0.05  |     0.086 |       930 |
|   4 | soft_error        |  0.282 |    0.265 |     0.298 |       930 |
|   4 | error             |  0.118 |    0.098 |     0.14  |       930 |
|   4 | theory_error      |  0.039 |    0.028 |     0.053 |       930 |
|   4 | theory_error_gain |  0.226 |    0.201 |     0.25  |       930 |
|   4 | proto_error       |  0.037 |    0.027 |     0.05  |       930 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.158 |        0.316 |                 0.209 |                0.121 |                          0.975 | test    |
|       1 |          0.116 |        0.422 |                 0.178 |                0.113 |                          0.975 | test    |
|       2 |          0.227 |        0.42  |                 0.225 |                0.227 |                          0.964 | test    |
|       3 |          0.292 |        0.604 |                 0.37  |                0.297 |                          0.914 | test    |
|       4 |          0.384 |        0.628 |                 0.466 |                0.357 |                          0.869 | test    |
|       5 |          0.407 |        0.614 |                 0.505 |                0.362 |                          0.867 | test    |
|       6 |          0.41  |        0.603 |                 0.484 |                0.366 |                          0.866 | test    |
|       7 |          0.424 |        0.61  |                 0.493 |                0.381 |                          0.877 | test    |
|       8 |          0.413 |        0.606 |                 0.477 |                0.375 |                          0.887 | test    |
|       9 |          0.419 |        0.609 |                 0.477 |                0.382 |                          0.897 | test    |
|      10 |          0.414 |        0.606 |                 0.469 |                0.387 |                          0.906 | test    |
|      11 |          0.405 |        0.593 |                 0.453 |                0.383 |                          0.924 | test    |
|      12 |          0.408 |        0.59  |                 0.451 |                0.39  |                          0.924 | test    |
|      13 |          0.398 |        0.576 |                 0.444 |                0.384 |                          0.931 | test    |
|      14 |          0.386 |        0.552 |                 0.423 |                0.381 |                          0.943 | test    |
|      15 |          0.362 |        0.604 |                 0.417 |                0.374 |                          0.914 | test    |
|      16 |          0.321 |        0.587 |                 0.398 |                0.341 |                          0.86  | test    |
|      17 |          0.3   |        0.563 |                 0.392 |                0.332 |                          0.873 | test    |
|      18 |          0.312 |        0.566 |                 0.401 |                0.335 |                          0.851 | test    |
|      19 |          0.341 |        0.588 |                 0.416 |                0.37  |                          0.802 | test    |
|      20 |          0.367 |        0.591 |                 0.439 |                0.372 |                          0.811 | test    |
|      21 |          0.36  |        0.584 |                 0.428 |                0.345 |                          0.814 | test    |
|      22 |          0.355 |        0.576 |                 0.42  |                0.348 |                          0.823 | test    |
|      23 |          0.347 |        0.569 |                 0.414 |                0.343 |                          0.817 | test    |
|      24 |          0.326 |        0.514 |                 0.356 |                0.318 |                          0.915 | test    |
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

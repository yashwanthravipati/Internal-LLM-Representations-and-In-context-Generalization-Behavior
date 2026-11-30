# Experiment 1: Qwen/Qwen3.5-2B-Base

**layer selected on val, evaluated on test.**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`, `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; neutral cache `/repo/data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 9: **ρ = 0.384** [0.221, 0.508], permutation p = 0.0010 (categories relabelled on the theory side; null 95th percentile 0.122; shuffling tasks instead would give 0.038, too narrow because tasks share categories).

Noise ceiling: split-half reliability 0.764 (48 prompts per task), so no predictor can exceed ρ ≈ 0.874.

Sensitivity, every category subsampled to 10 items (the smallest; 10 draws, same layer): ρ = 0.407 (range 0.385 to 0.433).

For reference only (confounded by m): pooled ρ = 0.588, and m alone gives pooled ρ = 0.855.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.384 |    0.221 |     0.508 |
| prototype simulation, selected layer | proto_error    |          0.382 |    0.212 |     0.521 |
| theory, layer 0 (embeddings)         | theory_error   |          0.154 |   -0.033 |     0.338 |
| centroid distance only (-signal)     | neg_signal     |          0.477 |    0.341 |     0.585 |
| related (same superordinate)         | related        |          0.264 |    0.143 |     0.393 |
| Zipf frequency, query                | zipf_query     |         -0.066 |   -0.232 |     0.111 |
| Zipf frequency, demos                | zipf_demos     |          0.027 |   -0.168 |     0.225 |
| query token count                    | n_tokens_query |         -0.104 |   -0.266 |     0.095 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0123 [-0.0030, 0.0268] (R² 0.777 → 0.789). Signal only: 0.0344 [0.0052, 0.0625].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.202; mean LLM − theory = 0.201; SNR gain α = 0.36 (fit on val; α = 1 is the prototype learner), MAE with α = 0.110.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.340 [-0.453, -0.170] over 930 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 9,
  "n_layers_states": 25,
  "rho": 0.3842840198868642,
  "ci95": [
    0.22110121009857509,
    0.5083154019233065
  ],
  "perm_p": 0.000999000999000999,
  "null": "category relabelling",
  "n_perm": 1000,
  "null_95pct": 0.12180095874703842,
  "null_95pct_task_permutation": 0.03769951173489619,
  "rho_by_m": {
    "2": 0.29588917505154144,
    "4": 0.47267886472218695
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
  "rho_pooled_over_m": 0.5875458920658612,
  "rho_pooled_m_only": 0.855213477078031,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.3842840198868642,
    "prototype simulation, selected layer": 0.38246668233185277,
    "theory, layer 0 (embeddings)": 0.15390818894423208,
    "centroid distance only (-signal)": 0.4772626406611189,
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
    "r2_base": 0.7766136346532584,
    "r2_full": 0.7889499652505262,
    "gain": 0.012336330597267797,
    "ci95": [
      -0.003014968356961528,
      0.026798396892821767
    ],
    "p_le_0": 0.06693306693306693,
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
    "r2_base": 0.7766136346532584,
    "r2_full": 0.8110230052108878,
    "gain": 0.03440937055762938,
    "ci95": [
      0.005159124124530784,
      0.062454061150876206
    ],
    "p_le_0": 0.00999000999000999,
    "n_fit": 1742,
    "n_eval": 1860
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.20227576625413388,
    "mae_theory_ci95": [
      0.19056703176560089,
      0.2148361195139636
    ],
    "mae_theory_by_m": {
      "2": 0.31502250976979657,
      "4": 0.08952902273847119
    },
    "mean_llm_minus_theory": 0.2012204420804518,
    "snr_gain_alpha": 0.3551986033557383,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.11016494277186534,
    "mae_proto": 0.2187137161106976
  },
  "rho_learning_slope": -0.3398247768553545,
  "rho_learning_slope_ci95": [
    -0.45259308864341774,
    -0.16960586063920044
  ],
  "n_slope_directions": 930,
  "equal_items_per_category": {
    "p_per_category": 10,
    "n_draws": 10,
    "rho_mean": 0.4068623489097309,
    "rho_min": 0.3845384669006102,
    "rho_max": 0.4331673931421937,
    "rho_full_categories": 0.3842840198868642
  },
  "n_tasks": 1860,
  "exploratory": false,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.38246668233185277,
  "rho_theory_vs_proto": 0.8680776389607384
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
|   2 | theory_error      |  0.077 |    0.061 |     0.096 |       930 |
|   2 | theory_error_gain |  0.29  |    0.27  |     0.309 |       930 |
|   2 | proto_error       |  0.049 |    0.036 |     0.064 |       930 |
|   4 | soft_error        |  0.282 |    0.265 |     0.298 |       930 |
|   4 | error             |  0.118 |    0.098 |     0.14  |       930 |
|   4 | theory_error      |  0.031 |    0.022 |     0.042 |       930 |
|   4 | theory_error_gain |  0.224 |    0.203 |     0.246 |       930 |
|   4 | proto_error       |  0.025 |    0.018 |     0.034 |       930 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.154 |        0.308 |                 0.209 |                0.121 |                          0.974 | test    |
|       1 |          0.107 |        0.412 |                 0.178 |                0.113 |                          0.97  | test    |
|       2 |          0.221 |        0.41  |                 0.225 |                0.227 |                          0.962 | test    |
|       3 |          0.272 |        0.589 |                 0.37  |                0.297 |                          0.899 | test    |
|       4 |          0.361 |        0.609 |                 0.466 |                0.357 |                          0.843 | test    |
|       5 |          0.379 |        0.594 |                 0.505 |                0.362 |                          0.843 | test    |
|       6 |          0.381 |        0.583 |                 0.484 |                0.366 |                          0.838 | test    |
|       7 |          0.394 |        0.591 |                 0.493 |                0.381 |                          0.849 | test    |
|       8 |          0.382 |        0.586 |                 0.477 |                0.375 |                          0.857 | test    |
|       9 |          0.384 |        0.588 |                 0.477 |                0.382 |                          0.868 | test    |
|      10 |          0.379 |        0.584 |                 0.469 |                0.387 |                          0.877 | test    |
|      11 |          0.368 |        0.57  |                 0.453 |                0.383 |                          0.896 | test    |
|      12 |          0.371 |        0.568 |                 0.451 |                0.39  |                          0.894 | test    |
|      13 |          0.361 |        0.553 |                 0.444 |                0.384 |                          0.901 | test    |
|      14 |          0.349 |        0.53  |                 0.423 |                0.381 |                          0.913 | test    |
|      15 |          0.326 |        0.586 |                 0.417 |                0.374 |                          0.882 | test    |
|      16 |          0.288 |        0.567 |                 0.398 |                0.341 |                          0.829 | test    |
|      17 |          0.27  |        0.54  |                 0.392 |                0.332 |                          0.848 | test    |
|      18 |          0.282 |        0.542 |                 0.401 |                0.335 |                          0.823 | test    |
|      19 |          0.309 |        0.562 |                 0.416 |                0.37  |                          0.769 | test    |
|      20 |          0.335 |        0.566 |                 0.439 |                0.372 |                          0.781 | test    |
|      21 |          0.328 |        0.557 |                 0.428 |                0.345 |                          0.783 | test    |
|      22 |          0.325 |        0.549 |                 0.42  |                0.348 |                          0.791 | test    |
|      23 |          0.319 |        0.544 |                 0.414 |                0.343 |                          0.787 | test    |
|      24 |          0.299 |        0.491 |                 0.356 |                0.318 |                          0.889 | test    |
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

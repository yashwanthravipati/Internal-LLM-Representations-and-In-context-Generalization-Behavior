# Experiment 1: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 16: **ρ = 0.247** [0.127, 0.361], permutation p = 0.0010 (null 95th percentile 0.039).

Noise ceiling: split-half reliability 0.447 (16 prompts per task), so no predictor can exceed ρ ≈ 0.669.

For reference only (confounded by m): pooled ρ = 0.525, and m alone gives pooled ρ = 0.805.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.247 |    0.127 |     0.361 |
| prototype simulation, selected layer | proto_error    |          0.24  |    0.123 |     0.347 |
| theory, layer 0 (embeddings)         | theory_error   |         -0.053 |   -0.207 |     0.104 |
| centroid distance only (-signal)     | neg_signal     |          0.275 |    0.172 |     0.379 |
| related (same superordinate)         | related        |          0.169 |    0.07  |     0.257 |
| Zipf frequency, query                | zipf_query     |          0.102 |   -0.057 |     0.288 |
| Zipf frequency, demos                | zipf_demos     |          0.022 |   -0.139 |     0.205 |
| query token count                    | n_tokens_query |         -0.058 |   -0.217 |     0.097 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0093 [-0.0031, 0.0234] (R² 0.664 → 0.673). Signal only: 0.0174 [-0.0004, 0.0389].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.201; mean LLM − theory = 0.194; SNR gain α = 0.39 (fit on val; α = 1 is the prototype learner), MAE with α = 0.126.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = -0.261 [-0.374, -0.133] over 812 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 16,
  "n_layers_states": 25,
  "rho": 0.24741791955398204,
  "ci95": [
    0.12706691095168335,
    0.36108909522919447
  ],
  "perm_p": 0.000999000999000999,
  "null_95pct": 0.03925083343456785,
  "rho_by_m": {
    "2": 0.14188062010895244,
    "4": 0.3682919201498904
  },
  "noise_ceiling": {
    "split_half": 0.28779710075873055,
    "reliability": 0.44696031787797835,
    "rho_ceiling": 0.6685509089650379,
    "reliability_2x_prompts": 0.6177920878071659,
    "split_half_by_m": {
      "2": 0.21460396513200922,
      "4": 0.37162667727701976
    },
    "prompts_per_task": 16.0
  },
  "rho_pooled_over_m": 0.5251455126702256,
  "rho_pooled_m_only": 0.805250891735377,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.24741791955398204,
    "prototype simulation, selected layer": 0.24017184275744186,
    "theory, layer 0 (embeddings)": -0.05286382936645919,
    "centroid distance only (-signal)": 0.2749039445719603,
    "related (same superordinate)": 0.16932277885581873,
    "Zipf frequency, query": 0.10179971933247788,
    "Zipf frequency, demos": 0.021706267924098223,
    "query token count": -0.057890728461977375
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
    "r2_base": 0.663909971400007,
    "r2_full": 0.6732507744672542,
    "gain": 0.009340803067247272,
    "ci95": [
      -0.0030865816001231145,
      0.02335645154191126
    ],
    "p_le_0": 0.075,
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
    "r2_base": 0.663909971400007,
    "r2_full": 0.6812702404727901,
    "gain": 0.017360269072783097,
    "ci95": [
      -0.00039857966337908103,
      0.038916638704299726
    ],
    "p_le_0": 0.028,
    "n_fit": 1742,
    "n_eval": 1742
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.2006699341236254,
    "mae_theory_ci95": [
      0.1845321797206001,
      0.21616603027188575
    ],
    "mae_theory_by_m": {
      "2": 0.28573016019785086,
      "4": 0.10324873923565782
    },
    "mean_llm_minus_theory": 0.19433778081070555,
    "snr_gain_alpha": 0.3881424870024688,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.12578609248484948,
    "mae_proto": 0.22644589002664323
  },
  "rho_learning_slope": -0.26132899469586196,
  "rho_learning_slope_ci95": [
    -0.3740936760985167,
    -0.13266360221864454
  ],
  "n_slope_directions": 812,
  "n_tasks": 1742,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.24017184275744186,
  "rho_theory_vs_proto": 0.8436809974302997
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   2 | soft_error        |  0.444 |    0.433 |     0.453 |       930 |
|   2 | error             |  0.387 |    0.37  |     0.404 |       930 |
|   2 | theory_error      |  0.103 |    0.083 |     0.125 |       930 |
|   2 | theory_error_gain |  0.298 |    0.279 |     0.318 |       930 |
|   2 | proto_error       |  0.062 |    0.045 |     0.08  |       930 |
|   4 | soft_error        |  0.281 |    0.262 |     0.299 |       812 |
|   4 | error             |  0.136 |    0.113 |     0.161 |       812 |
|   4 | theory_error      |  0.044 |    0.031 |     0.06  |       812 |
|   4 | theory_error_gain |  0.232 |    0.209 |     0.254 |       812 |
|   4 | proto_error       |  0.031 |    0.02  |     0.043 |       812 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |         -0.053 |        0.182 |                 0.031 |               -0.058 |                          0.983 | val     |
|       1 |          0.042 |        0.361 |                 0.075 |                0.043 |                          0.979 | val     |
|       2 |          0.021 |        0.296 |                 0.063 |                0.034 |                          0.975 | val     |
|       3 |          0.164 |        0.52  |                 0.218 |                0.166 |                          0.928 | val     |
|       4 |          0.172 |        0.495 |                 0.278 |                0.143 |                          0.868 | val     |
|       5 |          0.204 |        0.488 |                 0.299 |                0.155 |                          0.843 | val     |
|       6 |          0.211 |        0.478 |                 0.297 |                0.159 |                          0.845 | val     |
|       7 |          0.219 |        0.482 |                 0.293 |                0.17  |                          0.854 | val     |
|       8 |          0.22  |        0.483 |                 0.284 |                0.176 |                          0.863 | val     |
|       9 |          0.224 |        0.485 |                 0.285 |                0.189 |                          0.876 | val     |
|      10 |          0.224 |        0.484 |                 0.28  |                0.199 |                          0.886 | val     |
|      11 |          0.213 |        0.469 |                 0.266 |                0.199 |                          0.902 | val     |
|      12 |          0.217 |        0.468 |                 0.269 |                0.202 |                          0.9   | val     |
|      13 |          0.213 |        0.457 |                 0.264 |                0.203 |                          0.907 | val     |
|      14 |          0.209 |        0.436 |                 0.252 |                0.212 |                          0.919 | val     |
|      15 |          0.236 |        0.518 |                 0.272 |                0.245 |                          0.899 | val     |
|      16 |          0.247 |        0.525 |                 0.275 |                0.24  |                          0.844 | val     |
|      17 |          0.227 |        0.492 |                 0.273 |                0.224 |                          0.872 | val     |
|      18 |          0.211 |        0.482 |                 0.264 |                0.205 |                          0.846 | val     |
|      19 |          0.229 |        0.497 |                 0.286 |                0.208 |                          0.802 | val     |
|      20 |          0.213 |        0.478 |                 0.278 |                0.18  |                          0.807 | val     |
|      21 |          0.207 |        0.471 |                 0.276 |                0.161 |                          0.811 | val     |
|      22 |          0.197 |        0.462 |                 0.269 |                0.151 |                          0.82  | val     |
|      23 |          0.192 |        0.459 |                 0.264 |                0.135 |                          0.816 | val     |
|      24 |          0.181 |        0.418 |                 0.226 |                0.16  |                          0.907 | val     |

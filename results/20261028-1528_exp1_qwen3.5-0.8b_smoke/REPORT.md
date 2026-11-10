# Experiment 1: Qwen/Qwen3.5-0.8B

**EXPLORATORY (layer selected and evaluated on the same split).**

Behavior runs: `results/20261026-0143_pilot_qwen3.5-0.8b_exp1_pilot_arrow`; neutral cache `data/cache/qwen3.5-0.8b/neutral_bafed9d107e9`; geometry items: all; rank error: soft_error; absolute error: error.

## Primary statistic (D-016)

Spearman ρ within m, averaged over m, at layer 2: **ρ = 0.286** [0.101, 0.452], permutation p = 0.0010 (null 95th percentile 0.078).

Noise ceiling: split-half reliability 0.293 (4 prompts per task), so no predictor can exceed ρ ≈ 0.541.

For reference only (confounded by m): pooled ρ = 0.672, and m alone gives pooled ρ = 0.727.

## Baselines (within-m ρ with LLM error)

| predictor                            | column         |   rho_within_m |   ci_low |   ci_high |
|:-------------------------------------|:---------------|---------------:|---------:|----------:|
| theory, selected layer               | theory_error   |          0.286 |    0.101 |     0.452 |
| prototype simulation, selected layer | proto_error    |          0.287 |    0.11  |     0.449 |
| theory, layer 0 (embeddings)         | theory_error   |          0.282 |    0.054 |     0.483 |
| centroid distance only (-signal)     | neg_signal     |          0.231 |    0.102 |     0.347 |
| related (same superordinate)         | related        |          0.239 |    0.116 |     0.36  |
| Zipf frequency, query                | zipf_query     |          0.01  |   -0.143 |     0.176 |
| Zipf frequency, demos                | zipf_demos     |         -0.011 |   -0.134 |     0.119 |
| query token count                    | n_tokens_query |          0.138 |   -0.04  |     0.288 |

Held-out R² gain of theory error over m + related, zipf_query, zipf_demos, n_tokens_query: 0.0356 [-0.0034, 0.0973] (R² 0.577 → 0.613). Signal only: 0.0236 [0.0006, 0.0551].

## Absolute agreement and m-dependence

MAE(theory, LLM error) = 0.165; mean LLM − theory = 0.045; SNR gain α = 0.79 (fit on val; α = 1 is the prototype learner), MAE with α = 0.163.

Per-direction learning-curve slopes (error vs log₂ m), theory vs LLM: ρ = 0.080 [-0.271, 0.417] over 132 directions.

```json
{
  "primary_metric": "spearman_within_m (theory_error vs LLM error, D-016)",
  "selected_layer": 2,
  "n_layers_states": 25,
  "rho": 0.2861225756967018,
  "ci95": [
    0.10063124001484705,
    0.45210792828314755
  ],
  "perm_p": 0.000999000999000999,
  "null_95pct": 0.07800745357495054,
  "rho_by_m": {
    "1": 0.12275831841922638,
    "2": 0.348969230849504,
    "4": 0.3256823530025619,
    "8": 0.3470804005155149
  },
  "noise_ceiling": {
    "split_half": 0.1716435432787381,
    "reliability": 0.2929961834610708,
    "rho_ceiling": 0.5412912187178643,
    "reliability_2x_prompts": 0.45320502443678284,
    "split_half_by_m": {
      "1": -0.07479141990994138,
      "2": 0.30150845538551435,
      "4": 0.13876641638795112,
      "8": 0.3210907212514283
    },
    "prompts_per_task": 4.0
  },
  "rho_pooled_over_m": 0.6720608371516068,
  "rho_pooled_m_only": 0.7269303146729874,
  "baselines_rho_within_m": {
    "theory, selected layer": 0.2861225756967018,
    "prototype simulation, selected layer": 0.28727214859993694,
    "theory, layer 0 (embeddings)": 0.28158051269742707,
    "centroid distance only (-signal)": 0.2307542798703907,
    "related (same superordinate)": 0.23916876861385314,
    "Zipf frequency, query": 0.009561726849245871,
    "Zipf frequency, demos": -0.010745586224748473,
    "query token count": 0.13792530593712043
  },
  "incremental_r2_theory": {
    "base": [
      "m_2",
      "m_4",
      "m_8",
      "related",
      "zipf_query",
      "zipf_demos",
      "n_tokens_query"
    ],
    "added": [
      "theory_error"
    ],
    "r2_base": 0.5774864245266181,
    "r2_full": 0.6130521183000603,
    "gain": 0.03556569377344221,
    "ci95": [
      -0.003404717827172901,
      0.09731839991495626
    ],
    "p_le_0": 0.036,
    "n_fit": 528,
    "n_eval": 528
  },
  "incremental_r2_signal_only": {
    "base": [
      "m_2",
      "m_4",
      "m_8",
      "related",
      "zipf_query",
      "zipf_demos",
      "n_tokens_query"
    ],
    "added": [
      "neg_signal"
    ],
    "r2_base": 0.5774864245266181,
    "r2_full": 0.6011181455321611,
    "gain": 0.023631721005543005,
    "ci95": [
      0.0005768973307792165,
      0.055066782571318584
    ],
    "p_le_0": 0.021,
    "n_fit": 528,
    "n_eval": 528
  },
  "absolute_agreement": {
    "measure": "error",
    "mae_theory": 0.16544078489989697,
    "mae_theory_ci95": [
      0.14546907219915003,
      0.1834348799460483
    ],
    "mae_theory_by_m": {
      "1": 0.19334663788092316,
      "2": 0.1727038157418157,
      "4": 0.14708774215819062,
      "8": 0.1486249438186584
    },
    "mean_llm_minus_theory": 0.04547038118167275,
    "snr_gain_alpha": 0.7936607325063066,
    "snr_gain_fit_split": "val",
    "mae_theory_gain_fitted": 0.16267573891781434,
    "mae_proto": 0.16898740670751333
  },
  "rho_learning_slope": 0.08030137801130166,
  "rho_learning_slope_ci95": [
    -0.2709610679663164,
    0.4168329723368412
  ],
  "n_slope_directions": 132,
  "n_tasks": 528,
  "exploratory": true,
  "error_measure": "soft_error",
  "calib_error_measure": "error",
  "geometry_items": "all",
  "rho_proto_vs_llm": 0.28727214859993694,
  "rho_theory_vs_proto": 0.9250199864550545
}
```

![rho by layer](exp1_rho_by_layer.png)

![scatter](exp1_scatter.png)

![learning curves](exp1_learning_curves.png)

## Learning curves

|   m | measure           |   mean |   ci_low |   ci_high |   n_tasks |
|----:|:------------------|-------:|---------:|----------:|----------:|
|   1 | soft_error        |  0.484 |    0.472 |     0.494 |       132 |
|   1 | error             |  0.472 |    0.431 |     0.51  |       132 |
|   1 | theory_error      |  0.384 |    0.363 |     0.404 |       132 |
|   1 | theory_error_gain |  0.406 |    0.388 |     0.423 |       132 |
|   1 | proto_error       |  0.401 |    0.376 |     0.427 |       132 |
|   2 | soft_error        |  0.444 |    0.431 |     0.459 |       132 |
|   2 | error             |  0.402 |    0.371 |     0.439 |       132 |
|   2 | theory_error      |  0.321 |    0.292 |     0.349 |       132 |
|   2 | theory_error_gain |  0.354 |    0.329 |     0.379 |       132 |
|   2 | proto_error       |  0.315 |    0.277 |     0.356 |       132 |
|   4 | soft_error        |  0.352 |    0.333 |     0.372 |       132 |
|   4 | error             |  0.277 |    0.209 |     0.336 |       132 |
|   4 | theory_error      |  0.247 |    0.214 |     0.281 |       132 |
|   4 | theory_error_gain |  0.291 |    0.261 |     0.322 |       132 |
|   4 | proto_error       |  0.231 |    0.19  |     0.276 |       132 |
|   8 | soft_error        |  0.234 |    0.208 |     0.266 |       132 |
|   8 | error             |  0.155 |    0.11  |     0.206 |       132 |
|   8 | theory_error      |  0.172 |    0.141 |     0.206 |       132 |
|   8 | theory_error_gain |  0.224 |    0.193 |     0.257 |       132 |
|   8 | proto_error       |  0.168 |    0.131 |     0.211 |       132 |

## Layer profile

|   layer |   rho_within_m |   rho_pooled |   rho_signal_within_m |   rho_proto_within_m |   rho_theory_vs_proto_within_m | split   |
|--------:|---------------:|-------------:|----------------------:|---------------------:|-------------------------------:|:--------|
|       0 |          0.282 |        0.584 |                 0.214 |                0.275 |                          0.967 | val     |
|       1 |          0.161 |        0.631 |                 0.187 |                0.151 |                          0.947 | val     |
|       2 |          0.286 |        0.672 |                 0.231 |                0.287 |                          0.925 | val     |
|       3 |          0.156 |        0.693 |                 0.186 |                0.14  |                          0.87  | val     |
|       4 |          0.129 |        0.663 |                 0.185 |                0.178 |                          0.896 | val     |
|       5 |          0.132 |        0.628 |                 0.207 |                0.161 |                          0.905 | val     |
|       6 |          0.12  |        0.622 |                 0.207 |                0.138 |                          0.918 | val     |
|       7 |          0.124 |        0.633 |                 0.211 |                0.154 |                          0.919 | val     |
|       8 |          0.127 |        0.627 |                 0.214 |                0.151 |                          0.938 | val     |
|       9 |          0.138 |        0.633 |                 0.219 |                0.16  |                          0.944 | val     |
|      10 |          0.138 |        0.63  |                 0.217 |                0.161 |                          0.943 | val     |
|      11 |          0.141 |        0.632 |                 0.225 |                0.156 |                          0.954 | val     |
|      12 |          0.152 |        0.628 |                 0.224 |                0.169 |                          0.954 | val     |
|      13 |          0.152 |        0.622 |                 0.224 |                0.169 |                          0.955 | val     |
|      14 |          0.159 |        0.613 |                 0.23  |                0.167 |                          0.958 | val     |
|      15 |          0.135 |        0.632 |                 0.219 |                0.148 |                          0.937 | val     |
|      16 |          0.136 |        0.633 |                 0.184 |                0.173 |                          0.881 | val     |
|      17 |          0.114 |        0.625 |                 0.185 |                0.147 |                          0.876 | val     |
|      18 |          0.11  |        0.594 |                 0.183 |                0.129 |                          0.889 | val     |
|      19 |          0.101 |        0.601 |                 0.174 |                0.134 |                          0.875 | val     |
|      20 |          0.104 |        0.606 |                 0.168 |                0.121 |                          0.865 | val     |
|      21 |          0.098 |        0.594 |                 0.165 |                0.109 |                          0.879 | val     |
|      22 |          0.089 |        0.594 |                 0.166 |                0.112 |                          0.887 | val     |
|      23 |          0.096 |        0.603 |                 0.18  |                0.12  |                          0.894 | val     |
|      24 |          0.103 |        0.583 |                 0.188 |                0.103 |                          0.938 | val     |

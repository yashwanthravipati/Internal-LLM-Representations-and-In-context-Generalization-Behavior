# Experiment 2, H3: Qwen/Qwen3.5-2B-Base

Val run `results/20261129-2358_exp2_qwen3.5-2b-base_main-val`, test run `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae`. Layer 7 selected on val; numbers below are on **test** (main condition, incongruent queries). The circular row is an upper reference, not a predictor claim.

| predictors                                            | metric   |   value |   ci_low |   ci_high |   n_fit |   n_eval |
|:------------------------------------------------------|:---------|--------:|---------:|----------:|--------:|---------:|
| baseline (label bias + m)                             | auroc    |   0.765 |    0.73  |     0.8   |    1408 |     1536 |
| neutral geometry (selected layer + layer 0)           | auroc    |   0.546 |    0.506 |     0.587 |    1408 |     1536 |
| full baseline (+ neutral geometry, frequency, tokens) | auroc    |   0.769 |    0.735 |     0.801 |    1408 |     1536 |
| shift score                                           | auroc    |   0.555 |    0.514 |     0.596 |    1408 |     1536 |
| full baseline + shift                                 | auroc    |   0.77  |    0.736 |     0.802 |    1408 |     1536 |
| CIRCULAR: last-layer decision projection              | auroc    |   0.505 |    0.462 |     0.545 |    1408 |     1536 |

**H3 (beyond neutral geometry):** incremental AUROC of the shift score over the full baseline: 0.001 (95% CI -0.000 to 0.002). Over label bias + m alone: 0.004 (95% CI -0.002 to 0.009).

The full baseline uses no in-context activations: label bias, m, the query item's neutral projection on the neutral cued axis (selected layer and layer 0; axes from val items), its Zipf frequency and its token count.

![layer profile](h3_layer_profile.png)

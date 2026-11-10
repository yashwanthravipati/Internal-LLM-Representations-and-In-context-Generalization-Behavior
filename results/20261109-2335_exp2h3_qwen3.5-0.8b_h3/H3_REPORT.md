# Experiment 2, H3: Qwen/Qwen3.5-0.8B

Val run `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val`, test run `results/20261026-0210_smoke_qwen3.5-0.8b_smoke-exp2-test`. Layer 12 selected on val; numbers below are on **test** (main condition, incongruent queries). The circular row is an upper reference, not a predictor claim.

| predictors                                            | metric   |   value |   ci_low |   ci_high |   n_fit |   n_eval |
|:------------------------------------------------------|:---------|--------:|---------:|----------:|--------:|---------:|
| baseline (label bias + m)                             | auroc    |   0.538 |    0.378 |     0.689 |      64 |       64 |
| neutral geometry (selected layer + layer 0)           | auroc    |   0.595 |    0.459 |     0.715 |      64 |       64 |
| full baseline (+ neutral geometry, frequency, tokens) | auroc    |   0.626 |    0.477 |     0.772 |      64 |       64 |
| shift score                                           | auroc    |   0.605 |    0.464 |     0.751 |      64 |       64 |
| full baseline + shift                                 | auroc    |   0.694 |    0.551 |     0.832 |      64 |       64 |
| CIRCULAR: last-layer decision projection              | auroc    |   0.515 |    0.343 |     0.691 |      64 |       64 |

**H3 (beyond neutral geometry):** incremental AUROC of the shift score over the full baseline: 0.068 (95% CI -0.033 to 0.171). Over label bias + m alone: 0.081 (95% CI -0.037 to 0.195).

The full baseline uses no in-context activations: label bias, m, the query item's neutral projection on the neutral cued axis (selected layer and layer 0; axes from val items), its Zipf frequency and its token count.

![layer profile](h3_layer_profile.png)

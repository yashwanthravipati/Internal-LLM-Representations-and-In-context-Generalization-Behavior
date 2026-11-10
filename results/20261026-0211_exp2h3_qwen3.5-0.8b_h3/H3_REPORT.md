# Experiment 2, H3: Qwen/Qwen3.5-0.8B

Val run `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val`, test run `results/20261026-0210_smoke_qwen3.5-0.8b_smoke-exp2-test`. Layer 12 selected on val; numbers below are on **test** (main condition, incongruent queries). The circular row is an upper reference, not a predictor claim.

| predictors                               | metric   |   value |   ci_low |   ci_high |   n_fit |   n_eval |
|:-----------------------------------------|:---------|--------:|---------:|----------:|--------:|---------:|
| baseline (label bias + m)                | auroc    |   0.538 |    0.409 |     0.688 |      64 |       64 |
| shift score                              | auroc    |   0.605 |    0.48  |     0.787 |      64 |       64 |
| baseline + shift                         | auroc    |   0.619 |    0.502 |     0.785 |      64 |       64 |
| CIRCULAR: last-layer decision projection | auroc    |   0.515 |    0.361 |     0.663 |      64 |       64 |

Incremental AUROC of the shift score over the baseline: 0.081 (95% CI -0.028 to 0.224).

![layer profile](h3_layer_profile.png)

# H5: J-space vs full states vs matched baselines (Qwen/Qwen3.5-0.8B)

Val `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val` (fitting), test `results/20261026-0210_smoke_qwen3.5-0.8b_smoke-exp2-test` (evaluation); lens layers [10]; k = 25; vocabulary 2029 tokens.

## Test AUROC of shift score (main, incongruent)

| predictors   | metric   |   value |   ci_low |   ci_high |   n_fit |   n_eval |   layer |
|:-------------|:---------|--------:|---------:|----------:|--------:|---------:|--------:|
| full         | auroc    |   0.597 |    0.328 |     0.788 |      25 |       25 |      10 |
| jspace       | auroc    |   0.389 |    0.125 |     0.683 |      25 |       25 |      10 |
| attr_span    | auroc    |   0.611 |    0.294 |     0.868 |      25 |       25 |      10 |
| logit_span   | auroc    |   0.528 |    0.289 |     0.742 |      25 |       25 |      10 |
| pca_r        | auroc    |   0.59  |    0.313 |     0.788 |      25 |       25 |      10 |

Random r-dim subspaces (mean ± sd over seeds):

|   layer |   random_r_mean |   random_r_sd |
|--------:|----------------:|--------------:|
|      10 |            0.51 |         0.074 |

## Geometry (ΔSNR_cued on test) and J-space statistics

|   layer | representation   |   dim |   delta_snr_cued_test |   variance_explained |   D_jspace |   rank_attr_span |
|--------:|:-----------------|------:|----------------------:|---------------------:|-----------:|-----------------:|
|      10 | full             |  1024 |                   nan |             nan      |   nan      |              nan |
|      10 | jspace           |  1024 |                   nan |             nan      |   nan      |              nan |
|      10 | attr_span        |    40 |                   nan |             nan      |   nan      |              nan |
|      10 | logit_span       |    40 |                   nan |             nan      |   nan      |              nan |
|      10 | pca_r            |    40 |                   nan |             nan      |   nan      |              nan |
|      10 | random_r_0       |    40 |                   nan |             nan      |   nan      |              nan |
|      10 | random_r_1       |    40 |                   nan |             nan      |   nan      |              nan |
|      10 | _jspace_stats    |   nan |                   nan |               0.1124 |     6.8418 |               40 |

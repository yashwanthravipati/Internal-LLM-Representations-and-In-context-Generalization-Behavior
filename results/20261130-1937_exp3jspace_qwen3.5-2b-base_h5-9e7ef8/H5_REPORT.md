# H5: J-space vs full states vs matched baselines (Qwen/Qwen3.5-2B-Base)

Val `results/20261129-2358_exp2_qwen3.5-2b-base_main-val` (fitting), test `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae` (evaluation); lens layers [8, 11, 13]; k = 25; vocabulary 8014 tokens.

## Test AUROC of shift score (main, incongruent)

| predictors   | metric   |   value |   ci_low |   ci_high |   n_fit |   n_eval |   layer |
|:-------------|:---------|--------:|---------:|----------:|--------:|---------:|--------:|
| full         | auroc    |   0.535 |    0.495 |     0.582 |    1408 |     1536 |       8 |
| jspace       | auroc    |   0.472 |    0.432 |     0.512 |    1408 |     1536 |       8 |
| attr_span    | auroc    |   0.509 |    0.47  |     0.549 |    1408 |     1536 |       8 |
| logit_span   | auroc    |   0.522 |    0.482 |     0.56  |    1408 |     1536 |       8 |
| pca_r        | auroc    |   0.527 |    0.488 |     0.572 |    1408 |     1536 |       8 |
| full         | auroc    |   0.557 |    0.516 |     0.602 |    1408 |     1536 |      11 |
| jspace       | auroc    |   0.502 |    0.459 |     0.545 |    1408 |     1536 |      11 |
| attr_span    | auroc    |   0.545 |    0.507 |     0.583 |    1408 |     1536 |      11 |
| logit_span   | auroc    |   0.521 |    0.478 |     0.562 |    1408 |     1536 |      11 |
| pca_r        | auroc    |   0.548 |    0.507 |     0.592 |    1408 |     1536 |      11 |
| full         | auroc    |   0.55  |    0.514 |     0.591 |    1408 |     1536 |      13 |
| jspace       | auroc    |   0.514 |    0.47  |     0.557 |    1408 |     1536 |      13 |
| attr_span    | auroc    |   0.55  |    0.511 |     0.59  |    1408 |     1536 |      13 |
| logit_span   | auroc    |   0.535 |    0.491 |     0.578 |    1408 |     1536 |      13 |
| pca_r        | auroc    |   0.545 |    0.508 |     0.585 |    1408 |     1536 |      13 |

Random r-dim subspaces (mean ± sd over seeds):

|   layer |   random_r_mean |   random_r_sd |
|--------:|----------------:|--------------:|
|       8 |           0.496 |         0.042 |
|      11 |           0.483 |         0.057 |
|      13 |           0.516 |         0.046 |

## Geometry (ΔSNR_cued on test) and J-space statistics

|   layer | representation   |   dim |   delta_snr_cued_test |   variance_explained |   D_jspace |   rank_attr_span |
|--------:|:-----------------|------:|----------------------:|---------------------:|-----------:|-----------------:|
|       8 | full             |  2048 |               -0.0021 |             nan      |   nan      |              nan |
|       8 | jspace           |  2048 |               -0.0011 |             nan      |   nan      |              nan |
|       8 | attr_span        |    40 |               -0.0016 |             nan      |   nan      |              nan |
|       8 | logit_span       |    40 |               -0.0043 |             nan      |   nan      |              nan |
|       8 | pca_r            |    40 |               -0.003  |             nan      |   nan      |              nan |
|       8 | random_r_0       |    40 |               -0.0027 |             nan      |   nan      |              nan |
|       8 | random_r_1       |    40 |               -0.0004 |             nan      |   nan      |              nan |
|       8 | random_r_2       |    40 |                0.0017 |             nan      |   nan      |              nan |
|       8 | random_r_3       |    40 |                0.0005 |             nan      |   nan      |              nan |
|       8 | random_r_4       |    40 |               -0.0009 |             nan      |   nan      |              nan |
|       8 | _jspace_stats    |   nan |              nan      |               0.0839 |    12.1418 |               40 |
|      11 | full             |  2048 |               -0.0024 |             nan      |   nan      |              nan |
|      11 | jspace           |  2048 |               -0.0026 |             nan      |   nan      |              nan |
|      11 | attr_span        |    40 |               -0.0004 |             nan      |   nan      |              nan |
|      11 | logit_span       |    40 |               -0.0061 |             nan      |   nan      |              nan |
|      11 | pca_r            |    40 |               -0.0029 |             nan      |   nan      |              nan |
|      11 | random_r_0       |    40 |               -0.0014 |             nan      |   nan      |              nan |
|      11 | random_r_1       |    40 |               -0.0004 |             nan      |   nan      |              nan |
|      11 | random_r_2       |    40 |               -0.0018 |             nan      |   nan      |              nan |
|      11 | random_r_3       |    40 |               -0.0019 |             nan      |   nan      |              nan |
|      11 | random_r_4       |    40 |               -0.0046 |             nan      |   nan      |              nan |
|      11 | _jspace_stats    |   nan |              nan      |               0.0757 |    11.912  |               40 |
|      13 | full             |  2048 |               -0.0013 |             nan      |   nan      |              nan |
|      13 | jspace           |  2048 |               -0.0023 |             nan      |   nan      |              nan |
|      13 | attr_span        |    40 |                0.0008 |             nan      |   nan      |              nan |
|      13 | logit_span       |    40 |               -0.0046 |             nan      |   nan      |              nan |
|      13 | pca_r            |    40 |               -0.0021 |             nan      |   nan      |              nan |
|      13 | random_r_0       |    40 |               -0.0004 |             nan      |   nan      |              nan |
|      13 | random_r_1       |    40 |                0.0029 |             nan      |   nan      |              nan |
|      13 | random_r_2       |    40 |               -0.0006 |             nan      |   nan      |              nan |
|      13 | random_r_3       |    40 |               -0.0044 |             nan      |   nan      |              nan |
|      13 | random_r_4       |    40 |               -0.0043 |             nan      |   nan      |              nan |
|      13 | _jspace_stats    |   nan |              nan      |               0.0732 |    14.2306 |               40 |

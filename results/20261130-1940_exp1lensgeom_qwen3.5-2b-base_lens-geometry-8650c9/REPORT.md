# Experiment 1: geometry in what the model can verbalize (Qwen/Qwen3.5-2B-Base)

**Layers fixed on val (`results/20261130-0422_exp1lensgeom_qwen3.5-2b-base_lens-geometry`).** Behavior `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; lens codes `/repo/data/cache/qwen3.5-2b-base/lenscodes_neutral_bafed9d107e9`; noise ceiling rho 0.874.

## Theory vs LLM error at each representation's selected layer, against full states (paired category bootstrap)

| representation   |   layer |   layer_full |   rho |   rho_full |   p_le_0 |   n_boot |   diff_ci_low |   diff_ci_high |
|:-----------------|--------:|-------------:|------:|-----------:|---------:|---------:|--------------:|---------------:|
| concepts         |      11 |            8 | 0.351 |      0.384 |    0.731 |     2000 |        -0.15  |          0.089 |
| concepts_logit   |      13 |            8 | 0.351 |      0.384 |    0.934 |     2000 |        -0.076 |          0.009 |
| jspace           |      11 |            8 | 0.193 |      0.384 |    0.989 |     2000 |        -0.358 |         -0.027 |
| jspace_logit     |       8 |            8 | 0.336 |      0.384 |    0.806 |     2000 |        -0.145 |          0.059 |
| pca_559          |       8 |            8 | 0.384 |      0.384 |    0.829 |     2000 |        -0.002 |          0     |
| pca_724          |       8 |            8 | 0.384 |      0.384 |    1     |     2000 |         0     |          0     |
| random_559_0     |      11 |            8 | 0.368 |      0.384 |    0.824 |     2000 |        -0.05  |          0.017 |
| random_559_1     |       8 |            8 | 0.392 |      0.384 |    0.266 |     2000 |        -0.013 |          0.028 |
| random_724_0     |      13 |            8 | 0.333 |      0.384 |    0.994 |     2000 |        -0.084 |         -0.013 |
| random_724_1     |      13 |            8 | 0.327 |      0.384 |    0.987 |     2000 |        -0.113 |         -0.005 |

## All representations and layers

| representation   |   layer |   state |   dim |   rho_within_m |   r2_order_geometry |   answer_agreement |   prototype_accuracy | selected   |
|:-----------------|--------:|--------:|------:|---------------:|--------------------:|-------------------:|---------------------:|:-----------|
| full             |       8 |       9 |  2048 |          0.384 |               0.465 |              0.82  |                0.962 | True       |
| jspace           |       8 |       9 |  2048 |          0.191 |               0.453 |              0.819 |                0.955 | False      |
| jspace_logit     |       8 |       9 |  2048 |          0.336 |               0.453 |              0.816 |                0.883 | True       |
| concepts         |       8 |       9 |   559 |          0.354 |               0.46  |              0.819 |                0.975 | False      |
| concepts_logit   |       8 |       9 |   559 |          0.368 |               0.463 |              0.819 |                0.966 | False      |
| pca_559          |       8 |       9 |   559 |          0.384 |               0.465 |              0.82  |                0.962 | True       |
| random_559_0     |       8 |       9 |   559 |          0.376 |               0.463 |              0.82  |                0.96  | False      |
| random_559_1     |       8 |       9 |   559 |          0.392 |               0.465 |              0.82  |                0.961 | True       |
| pca_724          |       8 |       9 |   724 |          0.384 |               0.465 |              0.82  |                0.962 | True       |
| random_724_0     |       8 |       9 |   724 |          0.343 |               0.464 |              0.819 |                0.96  | False      |
| random_724_1     |       8 |       9 |   724 |          0.373 |               0.464 |              0.82  |                0.962 | False      |
| full             |      11 |      12 |  2048 |          0.371 |               0.462 |              0.819 |                0.952 | False      |
| jspace           |      11 |      12 |  2048 |          0.193 |               0.454 |              0.819 |                0.962 | True       |
| jspace_logit     |      11 |      12 |  2048 |          0.313 |               0.452 |              0.816 |                0.883 | False      |
| concepts         |      11 |      12 |   559 |          0.351 |               0.46  |              0.819 |                0.976 | True       |
| concepts_logit   |      11 |      12 |   559 |          0.367 |               0.462 |              0.819 |                0.962 | False      |
| pca_559          |      11 |      12 |   559 |          0.37  |               0.462 |              0.819 |                0.952 | False      |
| random_559_0     |      11 |      12 |   559 |          0.368 |               0.461 |              0.82  |                0.949 | True       |
| random_559_1     |      11 |      12 |   559 |          0.372 |               0.462 |              0.819 |                0.948 | False      |
| pca_724          |      11 |      12 |   724 |          0.371 |               0.462 |              0.819 |                0.952 | False      |
| random_724_0     |      11 |      12 |   724 |          0.341 |               0.461 |              0.82  |                0.95  | False      |
| random_724_1     |      11 |      12 |   724 |          0.348 |               0.462 |              0.82  |                0.952 | False      |
| full             |      13 |      14 |  2048 |          0.349 |               0.46  |              0.819 |                0.941 | False      |
| jspace           |      13 |      14 |  2048 |          0.2   |               0.456 |              0.82  |                0.964 | False      |
| jspace_logit     |      13 |      14 |  2048 |          0.37  |               0.454 |              0.817 |                0.894 | False      |
| concepts         |      13 |      14 |   559 |          0.312 |               0.458 |              0.818 |                0.971 | False      |
| concepts_logit   |      13 |      14 |   559 |          0.351 |               0.459 |              0.819 |                0.953 | True       |
| pca_559          |      13 |      14 |   559 |          0.349 |               0.46  |              0.819 |                0.941 | False      |
| random_559_0     |      13 |      14 |   559 |          0.343 |               0.459 |              0.82  |                0.941 | False      |
| random_559_1     |      13 |      14 |   559 |          0.355 |               0.46  |              0.819 |                0.939 | False      |
| pca_724          |      13 |      14 |   724 |          0.349 |               0.46  |              0.819 |                0.941 | False      |
| random_724_0     |      13 |      14 |   724 |          0.333 |               0.459 |              0.82  |                0.938 | True       |
| random_724_1     |      13 |      14 |   724 |          0.327 |               0.459 |              0.82  |                0.943 | True       |
| full             |      -1 |       0 |  2048 |          0.154 |             nan     |            nan     |              nan     | False      |
| full             |       0 |       1 |  2048 |          0.107 |             nan     |            nan     |              nan     | False      |
| full             |       1 |       2 |  2048 |          0.221 |             nan     |            nan     |              nan     | False      |
| full             |       2 |       3 |  2048 |          0.272 |             nan     |            nan     |              nan     | False      |
| full             |       3 |       4 |  2048 |          0.361 |             nan     |            nan     |              nan     | False      |
| full             |       4 |       5 |  2048 |          0.379 |             nan     |            nan     |              nan     | False      |
| full             |       5 |       6 |  2048 |          0.381 |             nan     |            nan     |              nan     | False      |
| full             |       6 |       7 |  2048 |          0.394 |             nan     |            nan     |              nan     | False      |
| full             |       7 |       8 |  2048 |          0.382 |             nan     |            nan     |              nan     | False      |
| full             |       9 |      10 |  2048 |          0.379 |             nan     |            nan     |              nan     | False      |
| full             |      10 |      11 |  2048 |          0.368 |             nan     |            nan     |              nan     | False      |
| full             |      12 |      13 |  2048 |          0.361 |             nan     |            nan     |              nan     | False      |
| full             |      14 |      15 |  2048 |          0.326 |             nan     |            nan     |              nan     | False      |
| full             |      15 |      16 |  2048 |          0.288 |             nan     |            nan     |              nan     | False      |
| full             |      16 |      17 |  2048 |          0.27  |             nan     |            nan     |              nan     | False      |
| full             |      17 |      18 |  2048 |          0.282 |             nan     |            nan     |              nan     | False      |
| full             |      18 |      19 |  2048 |          0.309 |             nan     |            nan     |              nan     | False      |
| full             |      19 |      20 |  2048 |          0.335 |             nan     |            nan     |              nan     | False      |
| full             |      20 |      21 |  2048 |          0.328 |             nan     |            nan     |              nan     | False      |
| full             |      21 |      22 |  2048 |          0.325 |             nan     |            nan     |              nan     | False      |
| full             |      22 |      23 |  2048 |          0.319 |             nan     |            nan     |              nan     | False      |
| full             |      23 |      24 |  2048 |          0.299 |             nan     |            nan     |              nan     | False      |

![lens geometry](exp1_lens_geometry.png)


# Experiment 1: geometry in what the model can verbalize (Qwen/Qwen3.5-2B-Base)

**Layers fixed on val (`results/20261205-1645_exp1lensgeom_qwen3.5-2b-base_lens-geometry-eq1fix`).** Behavior `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; lens codes `/Users/yashwanthravipati/Desktop/Projects/NEURO240-FinalProject/data/cache/qwen3.5-2b-base/lenscodes_neutral_bafed9d107e9`; noise ceiling rho 0.874.

## Theory vs LLM error at each representation's selected layer, against full states (paired category bootstrap)

| representation   |   layer |   layer_full |   rho |   rho_full |   p_le_0 |   n_boot |   diff_ci_low |   diff_ci_high |
|:-----------------|--------:|-------------:|------:|-----------:|---------:|---------:|--------------:|---------------:|
| concepts         |      11 |           12 | 0.391 |      0.398 |    0.56  |     2000 |        -0.114 |          0.108 |
| concepts_logit   |      13 |           12 | 0.389 |      0.398 |    0.655 |     2000 |        -0.055 |          0.035 |
| jspace           |      11 |           12 | 0.248 |      0.398 |    0.963 |     2000 |        -0.32  |          0.018 |
| jspace_logit     |       8 |           12 | 0.351 |      0.398 |    0.807 |     2000 |        -0.145 |          0.054 |
| jspace_random_0  |      13 |           12 | 0.378 |      0.398 |    0.721 |     2000 |        -0.101 |          0.048 |
| jspace_random_1  |       8 |           12 | 0.378 |      0.398 |    0.743 |     2000 |        -0.084 |          0.041 |
| pca_559          |      11 |           12 | 0.408 |      0.398 |    0.125 |     2000 |        -0.005 |          0.025 |
| random_559_0     |      11 |           12 | 0.406 |      0.398 |    0.262 |     2000 |        -0.017 |          0.031 |
| random_559_1     |       8 |           12 | 0.426 |      0.398 |    0.037 |     2000 |        -0.003 |          0.058 |

## All representations and layers

| representation   |   layer |   state |   dim |   effective_dim |   rho_within_m |   r2_order_geometry |   answer_agreement |   prototype_accuracy | selected   |
|:-----------------|--------:|--------:|------:|----------------:|---------------:|--------------------:|-------------------:|---------------------:|:-----------|
| full             |       8 |       9 |  2048 |          56.475 |          0.419 |               0.465 |              0.82  |                0.962 | False      |
| jspace           |       8 |       9 |  2048 |          35.579 |          0.241 |               0.453 |              0.819 |                0.955 | False      |
| jspace_logit     |       8 |       9 |  2048 |         147.714 |          0.351 |               0.453 |              0.816 |                0.883 | True       |
| concepts         |       8 |       9 |   559 |          20.369 |          0.398 |               0.46  |              0.819 |                0.975 | False      |
| concepts_logit   |       8 |       9 |   559 |          54.494 |          0.405 |               0.463 |              0.819 |                0.966 | False      |
| jspace_random_0  |       8 |       9 |  2048 |         171.717 |          0.385 |               0.456 |              0.817 |                0.867 | False      |
| jspace_random_1  |       8 |       9 |  2048 |         174.174 |          0.378 |               0.453 |              0.817 |                0.863 | True       |
| pca_559          |       8 |       9 |   559 |          55.788 |          0.418 |               0.465 |              0.82  |                0.962 | False      |
| random_559_0     |       8 |       9 |   559 |          53.836 |          0.412 |               0.463 |              0.82  |                0.96  | False      |
| random_559_1     |       8 |       9 |   559 |          52.958 |          0.426 |               0.465 |              0.82  |                0.961 | True       |
| full             |      11 |      12 |  2048 |          45.481 |          0.408 |               0.462 |              0.819 |                0.952 | False      |
| jspace           |      11 |      12 |  2048 |          33.958 |          0.248 |               0.454 |              0.819 |                0.962 | True       |
| jspace_logit     |      11 |      12 |  2048 |         120.201 |          0.333 |               0.452 |              0.816 |                0.883 | False      |
| concepts         |      11 |      12 |   559 |          19.08  |          0.391 |               0.46  |              0.819 |                0.976 | True       |
| concepts_logit   |      11 |      12 |   559 |          47.179 |          0.402 |               0.462 |              0.819 |                0.962 | False      |
| jspace_random_0  |      11 |      12 |  2048 |         122.487 |          0.33  |               0.451 |              0.815 |                0.863 | False      |
| jspace_random_1  |      11 |      12 |  2048 |         128.769 |          0.311 |               0.45  |              0.815 |                0.857 | False      |
| pca_559          |      11 |      12 |   559 |          45.095 |          0.408 |               0.462 |              0.819 |                0.952 | True       |
| random_559_0     |      11 |      12 |   559 |          45.369 |          0.406 |               0.461 |              0.82  |                0.949 | True       |
| random_559_1     |      11 |      12 |   559 |          43.72  |          0.409 |               0.462 |              0.819 |                0.948 | False      |
| full             |      13 |      14 |  2048 |          36.104 |          0.386 |               0.46  |              0.819 |                0.941 | False      |
| jspace           |      13 |      14 |  2048 |          36.69  |          0.256 |               0.456 |              0.82  |                0.964 | False      |
| jspace_logit     |      13 |      14 |  2048 |         110.671 |          0.392 |               0.454 |              0.817 |                0.894 | False      |
| concepts         |      13 |      14 |   559 |          19.856 |          0.355 |               0.458 |              0.818 |                0.971 | False      |
| concepts_logit   |      13 |      14 |   559 |          37.61  |          0.389 |               0.459 |              0.819 |                0.953 | True       |
| jspace_random_0  |      13 |      14 |  2048 |         113.034 |          0.378 |               0.451 |              0.815 |                0.869 | True       |
| jspace_random_1  |      13 |      14 |  2048 |         119.653 |          0.352 |               0.453 |              0.816 |                0.874 | False      |
| pca_559          |      13 |      14 |   559 |          35.841 |          0.386 |               0.46  |              0.819 |                0.941 | False      |
| random_559_0     |      13 |      14 |   559 |          36.91  |          0.379 |               0.459 |              0.82  |                0.941 | False      |
| random_559_1     |      13 |      14 |   559 |          35.708 |          0.391 |               0.46  |              0.819 |                0.939 | False      |
| full             |      -1 |       0 |  2048 |         nan     |          0.158 |             nan     |            nan     |              nan     | False      |
| full             |       0 |       1 |  2048 |         nan     |          0.116 |             nan     |            nan     |              nan     | False      |
| full             |       1 |       2 |  2048 |         nan     |          0.227 |             nan     |            nan     |              nan     | False      |
| full             |       2 |       3 |  2048 |         nan     |          0.292 |             nan     |            nan     |              nan     | False      |
| full             |       3 |       4 |  2048 |         nan     |          0.384 |             nan     |            nan     |              nan     | False      |
| full             |       4 |       5 |  2048 |         nan     |          0.407 |             nan     |            nan     |              nan     | False      |
| full             |       5 |       6 |  2048 |         nan     |          0.41  |             nan     |            nan     |              nan     | False      |
| full             |       6 |       7 |  2048 |         nan     |          0.424 |             nan     |            nan     |              nan     | False      |
| full             |       7 |       8 |  2048 |         nan     |          0.413 |             nan     |            nan     |              nan     | False      |
| full             |       9 |      10 |  2048 |         nan     |          0.414 |             nan     |            nan     |              nan     | False      |
| full             |      10 |      11 |  2048 |         nan     |          0.405 |             nan     |            nan     |              nan     | False      |
| full             |      12 |      13 |  2048 |         nan     |          0.398 |             nan     |            nan     |              nan     | True       |
| full             |      14 |      15 |  2048 |         nan     |          0.362 |             nan     |            nan     |              nan     | False      |
| full             |      15 |      16 |  2048 |         nan     |          0.321 |             nan     |            nan     |              nan     | False      |
| full             |      16 |      17 |  2048 |         nan     |          0.3   |             nan     |            nan     |              nan     | False      |
| full             |      17 |      18 |  2048 |         nan     |          0.312 |             nan     |            nan     |              nan     | False      |
| full             |      18 |      19 |  2048 |         nan     |          0.341 |             nan     |            nan     |              nan     | False      |
| full             |      19 |      20 |  2048 |         nan     |          0.367 |             nan     |            nan     |              nan     | False      |
| full             |      20 |      21 |  2048 |         nan     |          0.36  |             nan     |            nan     |              nan     | False      |
| full             |      21 |      22 |  2048 |         nan     |          0.355 |             nan     |            nan     |              nan     | False      |
| full             |      22 |      23 |  2048 |         nan     |          0.347 |             nan     |            nan     |              nan     | False      |
| full             |      23 |      24 |  2048 |         nan     |          0.326 |             nan     |            nan     |              nan     | False      |

![lens geometry](exp1_lens_geometry.png)


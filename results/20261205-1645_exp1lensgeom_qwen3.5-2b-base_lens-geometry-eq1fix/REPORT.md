# Experiment 1: geometry in what the model can verbalize (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method A): layers selected on the same data.** Behavior `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; lens codes `/Users/yashwanthravipati/Desktop/Projects/NEURO240-FinalProject/data/cache/qwen3.5-2b-base/lenscodes_neutral_bafed9d107e9`; noise ceiling rho 0.898.

## Theory vs LLM error at each representation's selected layer, against full states (paired category bootstrap)

| representation   |   layer |   layer_full |   rho |   rho_full |   p_le_0 |   n_boot |   diff_ci_low |   diff_ci_high |
|:-----------------|--------:|-------------:|------:|-----------:|---------:|---------:|--------------:|---------------:|
| concepts         |      11 |           12 | 0.33  |      0.388 |    0.807 |     2000 |        -0.179 |          0.06  |
| concepts_logit   |      13 |           12 | 0.366 |      0.388 |    0.795 |     2000 |        -0.077 |          0.03  |
| jspace           |      11 |           12 | 0.18  |      0.388 |    0.997 |     2000 |        -0.362 |         -0.048 |
| jspace_logit     |       8 |           12 | 0.302 |      0.388 |    0.915 |     2000 |        -0.197 |          0.035 |
| jspace_random_0  |      13 |           12 | 0.388 |      0.388 |    0.491 |     2000 |        -0.082 |          0.078 |
| jspace_random_1  |       8 |           12 | 0.355 |      0.388 |    0.77  |     2000 |        -0.12  |          0.055 |
| pca_559          |      11 |           12 | 0.386 |      0.388 |    0.606 |     2000 |        -0.016 |          0.015 |
| random_559_0     |      11 |           12 | 0.387 |      0.388 |    0.545 |     2000 |        -0.023 |          0.024 |
| random_559_1     |       8 |           12 | 0.397 |      0.388 |    0.302 |     2000 |        -0.022 |          0.039 |

## All representations and layers

| representation   |   layer |   state |   dim |   effective_dim |   rho_within_m |   r2_order_geometry |   answer_agreement |   prototype_accuracy | selected   |
|:-----------------|--------:|--------:|------:|----------------:|---------------:|--------------------:|-------------------:|---------------------:|:-----------|
| full             |       8 |       9 |  2048 |          56.475 |          0.386 |               0.476 |              0.812 |                0.961 | False      |
| jspace           |       8 |       9 |  2048 |          35.579 |          0.165 |               0.461 |              0.81  |                0.958 | False      |
| jspace_logit     |       8 |       9 |  2048 |         147.714 |          0.302 |               0.465 |              0.808 |                0.882 | True       |
| concepts         |       8 |       9 |   559 |          20.369 |          0.324 |               0.471 |              0.811 |                0.979 | False      |
| concepts_logit   |       8 |       9 |   559 |          54.494 |          0.345 |               0.471 |              0.81  |                0.97  | False      |
| jspace_random_0  |       8 |       9 |  2048 |         171.717 |          0.307 |               0.464 |              0.807 |                0.857 | False      |
| jspace_random_1  |       8 |       9 |  2048 |         174.174 |          0.355 |               0.464 |              0.807 |                0.873 | True       |
| pca_559          |       8 |       9 |   559 |          55.788 |          0.386 |               0.476 |              0.812 |                0.961 | False      |
| random_559_0     |       8 |       9 |   559 |          53.836 |          0.383 |               0.475 |              0.811 |                0.961 | False      |
| random_559_1     |       8 |       9 |   559 |          52.958 |          0.397 |               0.475 |              0.812 |                0.962 | True       |
| full             |      11 |      12 |  2048 |          45.481 |          0.387 |               0.474 |              0.811 |                0.949 | False      |
| jspace           |      11 |      12 |  2048 |          33.958 |          0.18  |               0.462 |              0.81  |                0.964 | True       |
| jspace_logit     |      11 |      12 |  2048 |         120.201 |          0.259 |               0.466 |              0.808 |                0.882 | False      |
| concepts         |      11 |      12 |   559 |          19.08  |          0.33  |               0.471 |              0.811 |                0.981 | True       |
| concepts_logit   |      11 |      12 |   559 |          47.179 |          0.356 |               0.471 |              0.811 |                0.964 | False      |
| jspace_random_0  |      11 |      12 |  2048 |         122.487 |          0.346 |               0.467 |              0.809 |                0.871 | False      |
| jspace_random_1  |      11 |      12 |  2048 |         128.769 |          0.244 |               0.461 |              0.805 |                0.864 | False      |
| pca_559          |      11 |      12 |   559 |          45.095 |          0.386 |               0.474 |              0.811 |                0.949 | True       |
| random_559_0     |      11 |      12 |   559 |          45.369 |          0.387 |               0.473 |              0.811 |                0.949 | True       |
| random_559_1     |      11 |      12 |   559 |          43.72  |          0.383 |               0.473 |              0.811 |                0.947 | False      |
| full             |      13 |      14 |  2048 |          36.104 |          0.385 |               0.471 |              0.811 |                0.938 | False      |
| jspace           |      13 |      14 |  2048 |          36.69  |          0.167 |               0.463 |              0.81  |                0.967 | False      |
| jspace_logit     |      13 |      14 |  2048 |         110.671 |          0.298 |               0.464 |              0.807 |                0.876 | False      |
| concepts         |      13 |      14 |   559 |          19.856 |          0.318 |               0.469 |              0.81  |                0.973 | False      |
| concepts_logit   |      13 |      14 |   559 |          37.61  |          0.366 |               0.469 |              0.81  |                0.951 | True       |
| jspace_random_0  |      13 |      14 |  2048 |         113.034 |          0.388 |               0.466 |              0.807 |                0.846 | True       |
| jspace_random_1  |      13 |      14 |  2048 |         119.653 |          0.343 |               0.462 |              0.807 |                0.849 | False      |
| pca_559          |      13 |      14 |   559 |          35.841 |          0.385 |               0.471 |              0.811 |                0.938 | False      |
| random_559_0     |      13 |      14 |   559 |          36.91  |          0.375 |               0.47  |              0.81  |                0.943 | False      |
| random_559_1     |      13 |      14 |   559 |          35.708 |          0.389 |               0.471 |              0.811 |                0.94  | False      |
| full             |      -1 |       0 |  2048 |         nan     |          0.152 |             nan     |            nan     |              nan     | False      |
| full             |       0 |       1 |  2048 |         nan     |          0.098 |             nan     |            nan     |              nan     | False      |
| full             |       1 |       2 |  2048 |         nan     |          0.231 |             nan     |            nan     |              nan     | False      |
| full             |       2 |       3 |  2048 |         nan     |          0.288 |             nan     |            nan     |              nan     | False      |
| full             |       3 |       4 |  2048 |         nan     |          0.338 |             nan     |            nan     |              nan     | False      |
| full             |       4 |       5 |  2048 |         nan     |          0.359 |             nan     |            nan     |              nan     | False      |
| full             |       5 |       6 |  2048 |         nan     |          0.37  |             nan     |            nan     |              nan     | False      |
| full             |       6 |       7 |  2048 |         nan     |          0.381 |             nan     |            nan     |              nan     | False      |
| full             |       7 |       8 |  2048 |         nan     |          0.375 |             nan     |            nan     |              nan     | False      |
| full             |       9 |      10 |  2048 |         nan     |          0.387 |             nan     |            nan     |              nan     | False      |
| full             |      10 |      11 |  2048 |         nan     |          0.381 |             nan     |            nan     |              nan     | False      |
| full             |      12 |      13 |  2048 |         nan     |          0.388 |             nan     |            nan     |              nan     | True       |
| full             |      14 |      15 |  2048 |         nan     |          0.348 |             nan     |            nan     |              nan     | False      |
| full             |      15 |      16 |  2048 |         nan     |          0.291 |             nan     |            nan     |              nan     | False      |
| full             |      16 |      17 |  2048 |         nan     |          0.237 |             nan     |            nan     |              nan     | False      |
| full             |      17 |      18 |  2048 |         nan     |          0.22  |             nan     |            nan     |              nan     | False      |
| full             |      18 |      19 |  2048 |         nan     |          0.24  |             nan     |            nan     |              nan     | False      |
| full             |      19 |      20 |  2048 |         nan     |          0.237 |             nan     |            nan     |              nan     | False      |
| full             |      20 |      21 |  2048 |         nan     |          0.239 |             nan     |            nan     |              nan     | False      |
| full             |      21 |      22 |  2048 |         nan     |          0.24  |             nan     |            nan     |              nan     | False      |
| full             |      22 |      23 |  2048 |         nan     |          0.243 |             nan     |            nan     |              nan     | False      |
| full             |      23 |      24 |  2048 |         nan     |          0.262 |             nan     |            nan     |              nan     | False      |

![lens geometry](exp1_lens_geometry.png)


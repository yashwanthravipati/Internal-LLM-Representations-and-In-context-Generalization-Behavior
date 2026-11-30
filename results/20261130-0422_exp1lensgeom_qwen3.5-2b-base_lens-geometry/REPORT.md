# Experiment 1: geometry in what the model can verbalize (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method A): layers selected on the same data.** Behavior `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; lens codes `/repo/data/cache/qwen3.5-2b-base/lenscodes_neutral_bafed9d107e9`; noise ceiling rho 0.898.

## Theory vs LLM error at each representation's selected layer, against full states (paired category bootstrap)

| representation   |   layer |   layer_full |   rho |   rho_full |   p_le_0 |   n_boot |   diff_ci_low |   diff_ci_high |
|:-----------------|--------:|-------------:|------:|-----------:|---------:|---------:|--------------:|---------------:|
| concepts         |      11 |            8 | 0.291 |      0.348 |    0.808 |     2000 |        -0.179 |          0.06  |
| concepts_logit   |      13 |            8 | 0.327 |      0.348 |    0.766 |     2000 |        -0.08  |          0.036 |
| jspace           |      11 |            8 | 0.131 |      0.348 |    0.998 |     2000 |        -0.36  |         -0.068 |
| jspace_logit     |       8 |            8 | 0.284 |      0.348 |    0.857 |     2000 |        -0.17  |          0.055 |
| pca_559          |       8 |            8 | 0.348 |      0.348 |    0.891 |     2000 |        -0.001 |          0     |
| pca_724          |       8 |            8 | 0.348 |      0.348 |    1     |     2000 |         0     |          0     |
| random_559_0     |      11 |            8 | 0.344 |      0.348 |    0.615 |     2000 |        -0.027 |          0.022 |
| random_559_1     |       8 |            8 | 0.358 |      0.348 |    0.159 |     2000 |        -0.008 |          0.03  |
| random_724_0     |      13 |            8 | 0.337 |      0.348 |    0.732 |     2000 |        -0.051 |          0.028 |
| random_724_1     |      13 |            8 | 0.326 |      0.348 |    0.779 |     2000 |        -0.078 |          0.029 |

## All representations and layers

| representation   |   layer |   state |   dim |   rho_within_m |   r2_order_geometry |   answer_agreement |   prototype_accuracy | selected   |
|:-----------------|--------:|--------:|------:|---------------:|--------------------:|-------------------:|---------------------:|:-----------|
| full             |       8 |       9 |  2048 |          0.348 |               0.476 |              0.812 |                0.961 | True       |
| jspace           |       8 |       9 |  2048 |          0.12  |               0.461 |              0.81  |                0.958 | False      |
| jspace_logit     |       8 |       9 |  2048 |          0.284 |               0.465 |              0.808 |                0.882 | True       |
| concepts         |       8 |       9 |   559 |          0.282 |               0.471 |              0.811 |                0.979 | False      |
| concepts_logit   |       8 |       9 |   559 |          0.308 |               0.471 |              0.81  |                0.97  | False      |
| pca_559          |       8 |       9 |   559 |          0.348 |               0.476 |              0.812 |                0.961 | True       |
| random_559_0     |       8 |       9 |   559 |          0.343 |               0.475 |              0.811 |                0.961 | False      |
| random_559_1     |       8 |       9 |   559 |          0.358 |               0.475 |              0.812 |                0.962 | True       |
| pca_724          |       8 |       9 |   724 |          0.348 |               0.476 |              0.812 |                0.961 | True       |
| random_724_0     |       8 |       9 |   724 |          0.326 |               0.476 |              0.812 |                0.958 | False      |
| random_724_1     |       8 |       9 |   724 |          0.326 |               0.476 |              0.812 |                0.961 | False      |
| full             |      11 |      12 |  2048 |          0.346 |               0.474 |              0.811 |                0.949 | False      |
| jspace           |      11 |      12 |  2048 |          0.131 |               0.462 |              0.81  |                0.964 | True       |
| jspace_logit     |      11 |      12 |  2048 |          0.239 |               0.466 |              0.808 |                0.882 | False      |
| concepts         |      11 |      12 |   559 |          0.291 |               0.471 |              0.811 |                0.981 | True       |
| concepts_logit   |      11 |      12 |   559 |          0.321 |               0.471 |              0.811 |                0.964 | False      |
| pca_559          |      11 |      12 |   559 |          0.346 |               0.474 |              0.811 |                0.949 | False      |
| random_559_0     |      11 |      12 |   559 |          0.344 |               0.473 |              0.811 |                0.949 | True       |
| random_559_1     |      11 |      12 |   559 |          0.343 |               0.473 |              0.811 |                0.947 | False      |
| pca_724          |      11 |      12 |   724 |          0.346 |               0.474 |              0.811 |                0.949 | False      |
| random_724_0     |      11 |      12 |   724 |          0.329 |               0.473 |              0.812 |                0.947 | False      |
| random_724_1     |      11 |      12 |   724 |          0.322 |               0.474 |              0.812 |                0.95  | False      |
| full             |      13 |      14 |  2048 |          0.345 |               0.471 |              0.811 |                0.938 | False      |
| jspace           |      13 |      14 |  2048 |          0.116 |               0.463 |              0.81  |                0.967 | False      |
| jspace_logit     |      13 |      14 |  2048 |          0.276 |               0.464 |              0.807 |                0.876 | False      |
| concepts         |      13 |      14 |   559 |          0.275 |               0.469 |              0.81  |                0.973 | False      |
| concepts_logit   |      13 |      14 |   559 |          0.327 |               0.469 |              0.81  |                0.951 | True       |
| pca_559          |      13 |      14 |   559 |          0.344 |               0.471 |              0.811 |                0.938 | False      |
| random_559_0     |      13 |      14 |   559 |          0.333 |               0.47  |              0.81  |                0.943 | False      |
| random_559_1     |      13 |      14 |   559 |          0.349 |               0.471 |              0.811 |                0.94  | False      |
| pca_724          |      13 |      14 |   724 |          0.345 |               0.471 |              0.811 |                0.938 | False      |
| random_724_0     |      13 |      14 |   724 |          0.337 |               0.471 |              0.811 |                0.935 | True       |
| random_724_1     |      13 |      14 |   724 |          0.326 |               0.471 |              0.811 |                0.94  | True       |
| full             |      -1 |       0 |  2048 |          0.148 |             nan     |            nan     |              nan     | False      |
| full             |       0 |       1 |  2048 |          0.091 |             nan     |            nan     |              nan     | False      |
| full             |       1 |       2 |  2048 |          0.226 |             nan     |            nan     |              nan     | False      |
| full             |       2 |       3 |  2048 |          0.271 |             nan     |            nan     |              nan     | False      |
| full             |       3 |       4 |  2048 |          0.31  |             nan     |            nan     |              nan     | False      |
| full             |       4 |       5 |  2048 |          0.328 |             nan     |            nan     |              nan     | False      |
| full             |       5 |       6 |  2048 |          0.336 |             nan     |            nan     |              nan     | False      |
| full             |       6 |       7 |  2048 |          0.347 |             nan     |            nan     |              nan     | False      |
| full             |       7 |       8 |  2048 |          0.339 |             nan     |            nan     |              nan     | False      |
| full             |       9 |      10 |  2048 |          0.347 |             nan     |            nan     |              nan     | False      |
| full             |      10 |      11 |  2048 |          0.34  |             nan     |            nan     |              nan     | False      |
| full             |      12 |      13 |  2048 |          0.347 |             nan     |            nan     |              nan     | False      |
| full             |      14 |      15 |  2048 |          0.312 |             nan     |            nan     |              nan     | False      |
| full             |      15 |      16 |  2048 |          0.258 |             nan     |            nan     |              nan     | False      |
| full             |      16 |      17 |  2048 |          0.208 |             nan     |            nan     |              nan     | False      |
| full             |      17 |      18 |  2048 |          0.192 |             nan     |            nan     |              nan     | False      |
| full             |      18 |      19 |  2048 |          0.21  |             nan     |            nan     |              nan     | False      |
| full             |      19 |      20 |  2048 |          0.207 |             nan     |            nan     |              nan     | False      |
| full             |      20 |      21 |  2048 |          0.21  |             nan     |            nan     |              nan     | False      |
| full             |      21 |      22 |  2048 |          0.211 |             nan     |            nan     |              nan     | False      |
| full             |      22 |      23 |  2048 |          0.216 |             nan     |            nan     |              nan     | False      |
| full             |      23 |      24 |  2048 |          0.228 |             nan     |            nan     |              nan     | False      |

![lens geometry](exp1_lens_geometry.png)


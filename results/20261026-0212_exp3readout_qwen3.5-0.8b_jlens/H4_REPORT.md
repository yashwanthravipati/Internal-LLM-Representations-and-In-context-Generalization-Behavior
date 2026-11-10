# H4 rule readout: Qwen/Qwen3.5-0.8B

Source `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val`; lens: J-lens; 40 prompts.

![readout](h4_readout.png)

## Mean rule readout by condition

|                    |   explicit_rule |    main |   random_label |
|:-------------------|----------------:|--------:|---------------:|
| ('decision', 0)    |         -0.0054 |  0.0282 |         0.0414 |
| ('decision', 4)    |         -0.0062 |  0.0287 |         0.0229 |
| ('decision', 8)    |          0.0079 |  0.0153 |         0.0296 |
| ('decision', 12)   |          0.0115 | -0.0066 |         0.008  |
| ('decision', 16)   |          0.0738 | -0.0243 |        -0.0144 |
| ('decision', 20)   |          0.0663 | -0.0145 |        -0.0153 |
| ('query_item', 0)  |          0.0156 | -0.1777 |        -0.089  |
| ('query_item', 4)  |          0.0803 | -0.1401 |        -0.1012 |
| ('query_item', 8)  |          0.0608 | -0.181  |        -0.1467 |
| ('query_item', 12) |          0.0809 | -0.1263 |        -0.11   |
| ('query_item', 16) |          0.1156 | -0.2098 |        -0.1362 |
| ('query_item', 20) |          0.0657 | -0.0402 |        -0.0619 |

## AUROC of rule readout for correctness (main, incongruent)

| position   |   layer |   auroc_correct |
|:-----------|--------:|----------------:|
| decision   |       0 |           1     |
| decision   |       4 |           1     |
| decision   |       8 |           1     |
| decision   |      12 |           0.889 |
| decision   |      16 |           0     |
| decision   |      20 |           0     |
| query_item |       0 |           0.667 |
| query_item |       4 |           0.667 |
| query_item |       8 |           0.667 |
| query_item |      12 |           0.667 |
| query_item |      16 |           0     |
| query_item |      20 |           0     |

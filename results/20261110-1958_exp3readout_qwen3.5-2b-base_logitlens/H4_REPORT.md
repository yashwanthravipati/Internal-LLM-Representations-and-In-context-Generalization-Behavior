# H4 rule readout: Qwen/Qwen3.5-2B-Base

Source `results/20261110-1822_exp2_qwen3.5-2b-base_main-val`; lens: logit lens (J = I); 8448 prompts.

![readout](h4_readout.png)

## Mean rule readout by condition

|                    |   explicit_rule |    main |   random_label |
|:-------------------|----------------:|--------:|---------------:|
| ('decision', 0)    |          0.0018 | -0.0003 |        -0.0001 |
| ('decision', 1)    |          0.0034 | -0.0003 |        -0.0003 |
| ('decision', 2)    |          0.0112 |  0.0002 |         0.0004 |
| ('decision', 3)    |          0.0328 |  0.0001 |         0.0006 |
| ('decision', 4)    |          0.0007 | -0.0018 |        -0.0001 |
| ('decision', 5)    |          0.0289 | -0.0021 |        -0.0015 |
| ('decision', 6)    |          0.0187 |  0.0001 |         0.0004 |
| ('decision', 7)    |          0.0135 |  0.0008 |         0.0019 |
| ('decision', 8)    |          0.0023 |  0.0004 |         0.0021 |
| ('decision', 9)    |          0.013  |  0.0007 |         0.002  |
| ('decision', 10)   |         -0.0019 | -0.0009 |        -0.0017 |
| ('decision', 11)   |          0.0061 | -0.0037 |        -0.0037 |
| ('decision', 12)   |          0.0027 | -0.0034 |        -0.0036 |
| ('decision', 13)   |          0.0223 | -0.0044 |        -0.0048 |
| ('decision', 14)   |          0.0257 | -0.0063 |         0.0002 |
| ('decision', 15)   |          0.0471 | -0.0019 |         0.0035 |
| ('decision', 16)   |          0.0629 | -0.0029 |         0.001  |
| ('decision', 17)   |          0.055  | -0.0026 |         0.0021 |
| ('decision', 18)   |          0.1016 | -0.0044 |         0.0032 |
| ('decision', 19)   |          0.2688 | -0.008  |         0.0013 |
| ('decision', 20)   |          0.2937 | -0.0083 |         0.0019 |
| ('decision', 21)   |          0.2786 | -0.0093 |         0.0021 |
| ('decision', 22)   |          0.1282 | -0.0015 |         0.0026 |
| ('query_item', 0)  |          0.0128 |  0.0117 |         0.0118 |
| ('query_item', 1)  |          0.0149 |  0.0154 |         0.0154 |
| ('query_item', 2)  |          0.0141 |  0.0113 |         0.0117 |
| ('query_item', 3)  |          0.0243 |  0.0081 |         0.0082 |
| ('query_item', 4)  |          0.0109 |  0.0083 |         0.0081 |
| ('query_item', 5)  |          0.0012 |  0.008  |         0.0083 |
| ('query_item', 6)  |          0.0058 |  0.0043 |         0.0038 |
| ('query_item', 7)  |         -0.0022 |  0.0056 |         0.0051 |
| ('query_item', 8)  |         -0.0017 |  0.0054 |         0.0055 |
| ('query_item', 9)  |         -0.0007 |  0.0058 |         0.0053 |
| ('query_item', 10) |          0.003  |  0.0065 |         0.0065 |
| ('query_item', 11) |          0.01   |  0.0011 |         0.0008 |
| ('query_item', 12) |          0.0069 |  0.0002 |         0.0003 |
| ('query_item', 13) |          0.0095 |  0.0021 |         0.0016 |
| ('query_item', 14) |          0.0188 |  0.0055 |         0.0066 |
| ('query_item', 15) |          0.0329 |  0.0055 |         0.0053 |
| ('query_item', 16) |          0.0537 |  0.0025 |         0.0029 |
| ('query_item', 17) |          0.0529 |  0.0046 |         0.006  |
| ('query_item', 18) |          0.0774 |  0.003  |         0.0048 |
| ('query_item', 19) |          0.1763 |  0.004  |         0.0065 |
| ('query_item', 20) |          0.1986 |  0.0027 |         0.0055 |
| ('query_item', 21) |          0.211  |  0.0011 |         0.0044 |
| ('query_item', 22) |          0.1362 |  0.0023 |         0.0044 |

## AUROC of rule readout for correctness (main, incongruent)

| position   |   layer |   auroc_correct |
|:-----------|--------:|----------------:|
| decision   |       0 |           0.451 |
| decision   |       1 |           0.453 |
| decision   |       2 |           0.406 |
| decision   |       3 |           0.448 |
| decision   |       4 |           0.51  |
| decision   |       5 |           0.45  |
| decision   |       6 |           0.432 |
| decision   |       7 |           0.467 |
| decision   |       8 |           0.431 |
| decision   |       9 |           0.425 |
| decision   |      10 |           0.407 |
| decision   |      11 |           0.422 |
| decision   |      12 |           0.456 |
| decision   |      13 |           0.432 |
| decision   |      14 |           0.426 |
| decision   |      15 |           0.467 |
| decision   |      16 |           0.498 |
| decision   |      17 |           0.513 |
| decision   |      18 |           0.526 |
| decision   |      19 |           0.554 |
| decision   |      20 |           0.547 |
| decision   |      21 |           0.555 |
| decision   |      22 |           0.528 |
| query_item |       0 |           0.511 |
| query_item |       1 |           0.484 |
| query_item |       2 |           0.447 |
| query_item |       3 |           0.517 |
| query_item |       4 |           0.503 |
| query_item |       5 |           0.539 |
| query_item |       6 |           0.492 |
| query_item |       7 |           0.471 |
| query_item |       8 |           0.449 |
| query_item |       9 |           0.446 |
| query_item |      10 |           0.445 |
| query_item |      11 |           0.444 |
| query_item |      12 |           0.45  |
| query_item |      13 |           0.472 |
| query_item |      14 |           0.47  |
| query_item |      15 |           0.487 |
| query_item |      16 |           0.458 |
| query_item |      17 |           0.467 |
| query_item |      18 |           0.493 |
| query_item |      19 |           0.505 |
| query_item |      20 |           0.495 |
| query_item |      21 |           0.5   |
| query_item |      22 |           0.461 |

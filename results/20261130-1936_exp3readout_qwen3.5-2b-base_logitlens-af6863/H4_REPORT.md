# H4 rule readout: Qwen/Qwen3.5-2B-Base

Source `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae`; lens: logit lens (J = I); 9216 prompts.

![readout](h4_readout.png)

## Mean rule readout by condition

|                    |   explicit_rule |    main |   random_label |
|:-------------------|----------------:|--------:|---------------:|
| ('decision', 0)    |          0.0021 |  0.0001 |         0.0004 |
| ('decision', 1)    |          0.0033 |  0.0002 |        -0.0002 |
| ('decision', 2)    |          0.0109 |  0.0011 |         0.0009 |
| ('decision', 3)    |          0.0288 | -0.0001 |         0      |
| ('decision', 4)    |         -0.0042 | -0      |         0.0003 |
| ('decision', 5)    |          0.0253 | -0.0011 |        -0.0012 |
| ('decision', 6)    |          0.0149 | -0.0028 |        -0.0033 |
| ('decision', 7)    |          0.0095 | -0.0043 |        -0.0047 |
| ('decision', 8)    |         -0.0046 | -0.0057 |        -0.0064 |
| ('decision', 9)    |          0.0085 | -0.0031 |        -0.0052 |
| ('decision', 10)   |         -0.0058 | -0.004  |        -0.0077 |
| ('decision', 11)   |          0.0046 | -0.0083 |        -0.0063 |
| ('decision', 12)   |          0.0083 | -0.0008 |        -0.0013 |
| ('decision', 13)   |          0.0236 | -0.0042 |         0.0003 |
| ('decision', 14)   |          0.0214 | -0.0069 |         0      |
| ('decision', 15)   |          0.0425 | -0.0005 |        -0.0013 |
| ('decision', 16)   |          0.0611 | -0.0014 |        -0.0019 |
| ('decision', 17)   |          0.0506 | -0.0028 |        -0.0037 |
| ('decision', 18)   |          0.0993 | -0.0032 |        -0.0024 |
| ('decision', 19)   |          0.263  | -0.002  |        -0.0019 |
| ('decision', 20)   |          0.2914 | -0.0023 |        -0.0032 |
| ('decision', 21)   |          0.2768 | -0.0031 |        -0.0025 |
| ('decision', 22)   |          0.1311 | -0.0022 |        -0.0004 |
| ('query_item', 0)  |          0.0032 |  0.0016 |         0.0016 |
| ('query_item', 1)  |         -0.0006 | -0.0001 |        -0.0002 |
| ('query_item', 2)  |          0.0033 | -0.0005 |        -0.0005 |
| ('query_item', 3)  |          0.0175 | -0.0005 |        -0.0002 |
| ('query_item', 4)  |          0.0037 | -0.0026 |        -0.0026 |
| ('query_item', 5)  |         -0.006  | -0.0027 |        -0.0029 |
| ('query_item', 6)  |          0.0005 | -0.0032 |        -0.0029 |
| ('query_item', 7)  |         -0.0099 | -0.007  |        -0.0068 |
| ('query_item', 8)  |         -0.0085 | -0.004  |        -0.0047 |
| ('query_item', 9)  |         -0.0104 | -0.0052 |        -0.0055 |
| ('query_item', 10) |         -0.0103 | -0.0098 |        -0.0098 |
| ('query_item', 11) |          0.0061 | -0.0074 |        -0.0073 |
| ('query_item', 12) |          0.0026 | -0.0097 |        -0.008  |
| ('query_item', 13) |          0.0002 | -0.0054 |        -0.0045 |
| ('query_item', 14) |          0.0082 | -0.0032 |        -0.0006 |
| ('query_item', 15) |          0.0291 |  0.0039 |         0.0027 |
| ('query_item', 16) |          0.0526 |  0.0045 |         0.0031 |
| ('query_item', 17) |          0.0477 |  0.0021 |         0.001  |
| ('query_item', 18) |          0.0758 |  0.0024 |         0.0013 |
| ('query_item', 19) |          0.168  |  0.0012 |         0.0008 |
| ('query_item', 20) |          0.1947 |  0.0004 |        -0      |
| ('query_item', 21) |          0.2057 | -0.0009 |        -0      |
| ('query_item', 22) |          0.1412 |  0.0015 |         0.0033 |

## AUROC of rule readout for correctness (main, incongruent)

| position   |   layer |   auroc_correct |
|:-----------|--------:|----------------:|
| decision   |       0 |           0.478 |
| decision   |       1 |           0.434 |
| decision   |       2 |           0.405 |
| decision   |       3 |           0.455 |
| decision   |       4 |           0.5   |
| decision   |       5 |           0.481 |
| decision   |       6 |           0.459 |
| decision   |       7 |           0.487 |
| decision   |       8 |           0.45  |
| decision   |       9 |           0.471 |
| decision   |      10 |           0.45  |
| decision   |      11 |           0.466 |
| decision   |      12 |           0.495 |
| decision   |      13 |           0.447 |
| decision   |      14 |           0.43  |
| decision   |      15 |           0.463 |
| decision   |      16 |           0.482 |
| decision   |      17 |           0.494 |
| decision   |      18 |           0.526 |
| decision   |      19 |           0.539 |
| decision   |      20 |           0.542 |
| decision   |      21 |           0.541 |
| decision   |      22 |           0.532 |
| query_item |       0 |           0.491 |
| query_item |       1 |           0.441 |
| query_item |       2 |           0.447 |
| query_item |       3 |           0.513 |
| query_item |       4 |           0.521 |
| query_item |       5 |           0.539 |
| query_item |       6 |           0.522 |
| query_item |       7 |           0.502 |
| query_item |       8 |           0.49  |
| query_item |       9 |           0.5   |
| query_item |      10 |           0.476 |
| query_item |      11 |           0.457 |
| query_item |      12 |           0.468 |
| query_item |      13 |           0.49  |
| query_item |      14 |           0.483 |
| query_item |      15 |           0.481 |
| query_item |      16 |           0.438 |
| query_item |      17 |           0.46  |
| query_item |      18 |           0.503 |
| query_item |      19 |           0.513 |
| query_item |      20 |           0.504 |
| query_item |      21 |           0.512 |
| query_item |      22 |           0.474 |

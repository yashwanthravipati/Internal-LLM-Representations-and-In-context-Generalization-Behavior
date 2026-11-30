# H4 rule readout: Qwen/Qwen3.5-2B-Base

Source `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae`; lens: J-lens; 9216 prompts.

![readout](h4_readout.png)

## Mean rule readout by condition

|                    |   explicit_rule |    main |   random_label |
|:-------------------|----------------:|--------:|---------------:|
| ('decision', 0)    |          0.0001 |  0.0003 |         0.0002 |
| ('decision', 1)    |          0.0004 |  0.0002 |         0.0001 |
| ('decision', 2)    |          0.0022 | -0.0001 |        -0.0001 |
| ('decision', 3)    |          0.0113 |  0.0001 |         0.0002 |
| ('decision', 4)    |          0.013  | -0.0002 |        -0.0003 |
| ('decision', 5)    |          0.0155 | -0.0005 |        -0.0007 |
| ('decision', 6)    |          0.0189 | -0.0006 |        -0.0011 |
| ('decision', 7)    |          0.0121 | -0.001  |        -0.0013 |
| ('decision', 8)    |          0.006  | -0.001  |        -0.0012 |
| ('decision', 9)    |          0.0072 | -0.0008 |        -0.0009 |
| ('decision', 10)   |          0.0083 | -0.0004 |        -0.0008 |
| ('decision', 11)   |          0.0048 | -0.0007 |        -0.0003 |
| ('decision', 12)   |          0.006  | -0.0004 |        -0.0001 |
| ('decision', 13)   |          0.014  |  0      |         0.0001 |
| ('decision', 14)   |          0.0533 |  0.0004 |         0.0001 |
| ('decision', 15)   |          0.0867 |  0.0018 |         0.0003 |
| ('decision', 16)   |          0.1118 | -0.0009 |        -0.0001 |
| ('decision', 17)   |          0.1006 | -0.0016 |        -0.0001 |
| ('decision', 18)   |          0.1269 | -0.0019 |        -0.0009 |
| ('decision', 19)   |          0.1262 |  0.0001 |         0.0003 |
| ('decision', 20)   |          0.0614 |  0.0002 |         0.0002 |
| ('decision', 21)   |          0.0275 |  0.0001 |         0.0001 |
| ('decision', 22)   |          0.0237 |  0.0001 |         0.0001 |
| ('query_item', 0)  |         -0.0015 | -0.0016 |        -0.0018 |
| ('query_item', 1)  |         -0.0007 |  0.0006 |         0.0003 |
| ('query_item', 2)  |          0.0018 |  0.0018 |         0.0016 |
| ('query_item', 3)  |          0.0029 |  0.001  |         0.0008 |
| ('query_item', 4)  |         -0.0001 |  0.002  |         0.0016 |
| ('query_item', 5)  |          0.0006 | -0.001  |        -0.0012 |
| ('query_item', 6)  |          0.0108 | -0.0001 |        -0.0003 |
| ('query_item', 7)  |          0.0114 |  0.0002 |        -0      |
| ('query_item', 8)  |          0.0102 |  0.0001 |        -0.0003 |
| ('query_item', 9)  |          0.0045 |  0.0002 |        -0.0002 |
| ('query_item', 10) |          0.0032 | -0.0001 |        -0.0005 |
| ('query_item', 11) |          0.0033 | -0.0002 |        -0.0005 |
| ('query_item', 12) |          0.0034 | -0.0002 |        -0.0005 |
| ('query_item', 13) |          0.0091 |  0.0008 |         0.0003 |
| ('query_item', 14) |          0.0179 |  0.0018 |         0.0002 |
| ('query_item', 15) |          0.0453 |  0.0046 |         0.0012 |
| ('query_item', 16) |          0.0696 |  0.0036 |         0.0014 |
| ('query_item', 17) |          0.071  |  0.0006 |        -0.0001 |
| ('query_item', 18) |          0.0879 |  0.0014 |        -0.0006 |
| ('query_item', 19) |          0.0801 |  0.0001 |        -0.0002 |
| ('query_item', 20) |          0.0542 |  0.0006 |         0.0003 |
| ('query_item', 21) |          0.0443 |  0.0004 |         0.0005 |
| ('query_item', 22) |          0.0423 |  0      |         0.0003 |

## AUROC of rule readout for correctness (main, incongruent)

| position   |   layer |   auroc_correct |
|:-----------|--------:|----------------:|
| decision   |       0 |           0.407 |
| decision   |       1 |           0.434 |
| decision   |       2 |           0.413 |
| decision   |       3 |           0.412 |
| decision   |       4 |           0.461 |
| decision   |       5 |           0.506 |
| decision   |       6 |           0.593 |
| decision   |       7 |           0.583 |
| decision   |       8 |           0.592 |
| decision   |       9 |           0.602 |
| decision   |      10 |           0.598 |
| decision   |      11 |           0.605 |
| decision   |      12 |           0.59  |
| decision   |      13 |           0.611 |
| decision   |      14 |           0.538 |
| decision   |      15 |           0.578 |
| decision   |      16 |           0.563 |
| decision   |      17 |           0.551 |
| decision   |      18 |           0.583 |
| decision   |      19 |           0.602 |
| decision   |      20 |           0.566 |
| decision   |      21 |           0.551 |
| decision   |      22 |           0.544 |
| query_item |       0 |           0.559 |
| query_item |       1 |           0.605 |
| query_item |       2 |           0.605 |
| query_item |       3 |           0.599 |
| query_item |       4 |           0.603 |
| query_item |       5 |           0.595 |
| query_item |       6 |           0.595 |
| query_item |       7 |           0.597 |
| query_item |       8 |           0.605 |
| query_item |       9 |           0.603 |
| query_item |      10 |           0.6   |
| query_item |      11 |           0.608 |
| query_item |      12 |           0.591 |
| query_item |      13 |           0.603 |
| query_item |      14 |           0.606 |
| query_item |      15 |           0.59  |
| query_item |      16 |           0.564 |
| query_item |      17 |           0.556 |
| query_item |      18 |           0.547 |
| query_item |      19 |           0.515 |
| query_item |      20 |           0.481 |
| query_item |      21 |           0.489 |
| query_item |      22 |           0.475 |

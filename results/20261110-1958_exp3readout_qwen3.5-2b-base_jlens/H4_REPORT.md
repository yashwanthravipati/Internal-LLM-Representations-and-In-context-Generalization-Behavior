# H4 rule readout: Qwen/Qwen3.5-2B-Base

Source `results/20261110-1822_exp2_qwen3.5-2b-base_main-val`; lens: J-lens; 8448 prompts.

![readout](h4_readout.png)

## Mean rule readout by condition

|                    |   explicit_rule |    main |   random_label |
|:-------------------|----------------:|--------:|---------------:|
| ('decision', 0)    |          0.0001 | -0.0001 |        -0.0001 |
| ('decision', 1)    |         -0.0003 | -0.0007 |        -0.0007 |
| ('decision', 2)    |          0.0023 |  0.0001 |        -0.0001 |
| ('decision', 3)    |          0.0101 |  0.0001 |        -0.0001 |
| ('decision', 4)    |          0.0113 |  0.0005 |         0.0008 |
| ('decision', 5)    |          0.0157 |  0.0004 |         0.0004 |
| ('decision', 6)    |          0.0204 |  0.0006 |         0.0005 |
| ('decision', 7)    |          0.0155 |  0.0006 |         0.0006 |
| ('decision', 8)    |          0.0073 | -0.0001 |        -0      |
| ('decision', 9)    |          0.0082 | -0.0002 |        -0.0001 |
| ('decision', 10)   |          0.0085 |  0.0001 |         0.0001 |
| ('decision', 11)   |          0.0048 | -0.0002 |        -0.0002 |
| ('decision', 12)   |          0.006  | -0.0005 |        -0.0003 |
| ('decision', 13)   |          0.0151 | -0.0006 |        -0.0008 |
| ('decision', 14)   |          0.0502 |  0.0003 |        -0.0001 |
| ('decision', 15)   |          0.0816 |  0.0021 |         0.0019 |
| ('decision', 16)   |          0.1085 | -0      |         0.0013 |
| ('decision', 17)   |          0.1007 | -0.0005 |         0.0018 |
| ('decision', 18)   |          0.1248 |  0.0008 |         0.0031 |
| ('decision', 19)   |          0.1233 |  0      |         0.0013 |
| ('decision', 20)   |          0.0572 | -0.0001 |         0.0008 |
| ('decision', 21)   |          0.0254 | -0      |         0.0007 |
| ('decision', 22)   |          0.0218 |  0      |         0.0006 |
| ('query_item', 0)  |          0.0007 |  0.0006 |         0.0007 |
| ('query_item', 1)  |         -0.0041 | -0.0036 |        -0.0035 |
| ('query_item', 2)  |         -0.0013 | -0.0016 |        -0.0018 |
| ('query_item', 3)  |          0.0033 |  0.0004 |         0.0004 |
| ('query_item', 4)  |          0.0013 | -0      |         0.0001 |
| ('query_item', 5)  |          0.0018 | -0.0013 |        -0.0012 |
| ('query_item', 6)  |          0.0115 | -0.0002 |        -0      |
| ('query_item', 7)  |          0.0108 | -0.0015 |        -0.0014 |
| ('query_item', 8)  |          0.0086 | -0.0007 |        -0.0007 |
| ('query_item', 9)  |          0.003  | -0.0009 |        -0.0007 |
| ('query_item', 10) |          0.0029 | -0.0008 |        -0.001  |
| ('query_item', 11) |          0.0023 | -0.0011 |        -0.0013 |
| ('query_item', 12) |          0.0013 | -0.0015 |        -0.0017 |
| ('query_item', 13) |          0.0083 | -0.001  |        -0.0014 |
| ('query_item', 14) |          0.016  |  0.0008 |        -0.0008 |
| ('query_item', 15) |          0.0417 |  0.003  |         0.0005 |
| ('query_item', 16) |          0.0681 |  0.0035 |         0.0017 |
| ('query_item', 17) |          0.0723 |  0.0042 |         0.0037 |
| ('query_item', 18) |          0.0911 |  0.005  |         0.0041 |
| ('query_item', 19) |          0.0776 |  0.0023 |         0.0031 |
| ('query_item', 20) |          0.0492 |  0.002  |         0.0024 |
| ('query_item', 21) |          0.0396 |  0.0017 |         0.0022 |
| ('query_item', 22) |          0.0388 |  0.001  |         0.0018 |

## AUROC of rule readout for correctness (main, incongruent)

| position   |   layer |   auroc_correct |
|:-----------|--------:|----------------:|
| decision   |       0 |           0.435 |
| decision   |       1 |           0.469 |
| decision   |       2 |           0.431 |
| decision   |       3 |           0.434 |
| decision   |       4 |           0.505 |
| decision   |       5 |           0.467 |
| decision   |       6 |           0.571 |
| decision   |       7 |           0.56  |
| decision   |       8 |           0.554 |
| decision   |       9 |           0.578 |
| decision   |      10 |           0.574 |
| decision   |      11 |           0.595 |
| decision   |      12 |           0.574 |
| decision   |      13 |           0.599 |
| decision   |      14 |           0.514 |
| decision   |      15 |           0.592 |
| decision   |      16 |           0.573 |
| decision   |      17 |           0.541 |
| decision   |      18 |           0.59  |
| decision   |      19 |           0.615 |
| decision   |      20 |           0.584 |
| decision   |      21 |           0.583 |
| decision   |      22 |           0.576 |
| query_item |       0 |           0.588 |
| query_item |       1 |           0.592 |
| query_item |       2 |           0.6   |
| query_item |       3 |           0.599 |
| query_item |       4 |           0.608 |
| query_item |       5 |           0.579 |
| query_item |       6 |           0.583 |
| query_item |       7 |           0.578 |
| query_item |       8 |           0.588 |
| query_item |       9 |           0.577 |
| query_item |      10 |           0.568 |
| query_item |      11 |           0.584 |
| query_item |      12 |           0.561 |
| query_item |      13 |           0.57  |
| query_item |      14 |           0.59  |
| query_item |      15 |           0.565 |
| query_item |      16 |           0.556 |
| query_item |      17 |           0.536 |
| query_item |      18 |           0.527 |
| query_item |      19 |           0.499 |
| query_item |      20 |           0.481 |
| query_item |      21 |           0.487 |
| query_item |      22 |           0.466 |

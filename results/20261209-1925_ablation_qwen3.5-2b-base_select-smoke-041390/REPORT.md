# Habit-carrier ablation: selection on val (Qwen/Qwen3.5-2B-Base)

**D-040, val (exploratory).** Scan: every component mean-ablated alone at the answer token on 60 prompts (half the category pairs); selection: the top k jointly on 60 prompts of the other half, against 2 random sets matched in kind and write size per k. **SMOKE (subset of components).**

Unablated (selection half): accuracy 0.550, order effect +0.550. Habit carriers (order push < 0): 11 of 24.

Strongest 20 (order push and evidence: change in the correct-label margin, logits):

| name        |   layer | kind   |   head |   write_size |   order_push |   evidence |    none |   accuracy_change |   order_effect_change |   rank |
|:------------|--------:|:-------|-------:|-------------:|-------------:|-----------:|--------:|------------------:|----------------------:|-------:|
| L0.linear13 |       0 | linear |     13 |       0.0673 |      -0.0021 |     0.0009 |  0      |                 0 |                     0 |      1 |
| L0.linear14 |       0 | linear |     14 |       0.0632 |      -0.0008 |     0.0004 |  0.0009 |                 0 |                     0 |      2 |
| L0.linear3  |       0 | linear |      3 |       0.0192 |      -0.0006 |     0.0005 | -0.0007 |                 0 |                     0 |      3 |
| L0.linear0  |       0 | linear |      0 |       0.023  |      -0.0005 |     0.0001 | -0.0001 |                 0 |                     0 |      4 |
| L0.linear1  |       0 | linear |      1 |       0.0159 |      -0.0004 |    -0.0002 |  0.0008 |                 0 |                     0 |      5 |
| L0.linear9  |       0 | linear |      9 |       0.0131 |      -0.0004 |     0.0001 |  0.0001 |                 0 |                     0 |      6 |
| L0.linear7  |       0 | linear |      7 |       0.0121 |      -0.0001 |     0.0001 | -0.0001 |                 0 |                     0 |      7 |
| L0.linear6  |       0 | linear |      6 |       0.0195 |      -0      |    -0.0004 |  0      |                 0 |                     0 |      8 |
| L1.linear1  |       1 | linear |      1 |       0.0344 |      -0      |     0.0001 |  0.0001 |                 0 |                     0 |      9 |
| L1.linear6  |       1 | linear |      6 |       0.0117 |      -0      |     0.0001 | -0.0001 |                 0 |                     0 |     10 |
| L0.linear5  |       0 | linear |      5 |       0.0094 |      -0      |     0      |  0.0001 |                 0 |                     0 |     11 |
| L1.linear3  |       1 | linear |      3 |       0.044  |       0.0001 |    -0.0002 |  0.0005 |                 0 |                     0 |    nan |
| L1.linear2  |       1 | linear |      2 |       0.0164 |       0.0001 |    -0.0002 | -0.0002 |                 0 |                     0 |    nan |
| L0.linear15 |       0 | linear |     15 |       0.0161 |       0.0001 |    -0.0001 |  0.001  |                 0 |                     0 |    nan |
| L1.linear4  |       1 | linear |      4 |       0.0135 |       0.0002 |     0.0002 | -0      |                 0 |                     0 |    nan |
| L1.linear0  |       1 | linear |      0 |       0.057  |       0.0002 |     0.0007 | -0.0009 |                 0 |                     0 |    nan |
| L0.linear10 |       0 | linear |     10 |       0.0589 |       0.0003 |     0.0012 | -0.0006 |                 0 |                     0 |    nan |
| L0.linear8  |       0 | linear |      8 |       0.0122 |       0.0003 |     0      | -0.0004 |                 0 |                     0 |    nan |
| L1.linear5  |       1 | linear |      5 |       0.0824 |       0.0003 |    -0.0008 | -0.0018 |                 0 |                     0 |    nan |
| L0.linear2  |       0 | linear |      2 |       0.0158 |       0.0005 |    -0.0002 | -0.0002 |                 0 |                     0 |    nan |

Sum by kind:

| kind   |   order_push |   evidence |
|:-------|-------------:|-----------:|
| linear |       -0.001 |      0.003 |
| mlp    |        0.001 |      0.001 |

Joint ablation of the top k (selection half):

|   k |   accuracy |   order_effect |   accuracy_continues |   accuracy_breaks |   accuracy_none |   accuracy_matched |   order_effect_matched |   accuracy_continues_matched |   accuracy_breaks_matched |   accuracy_none_matched |   reduction_beyond_matched |   accuracy_beyond_matched |   none_drop_beyond_matched |   order_push |   evidence |   order_push_matched |   evidence_matched |
|----:|-----------:|---------------:|---------------------:|------------------:|----------------:|-------------------:|-----------------------:|-----------------------------:|--------------------------:|------------------------:|---------------------------:|--------------------------:|---------------------------:|-------------:|-----------:|---------------------:|-------------------:|
|   1 |       0.55 |           0.55 |                 0.85 |               0.3 |             0.5 |               0.55 |                   0.55 |                         0.85 |                       0.3 |                     0.5 |                          0 |                         0 |                          0 |      -0.0002 |    -0      |               0.0003 |            -0.0005 |
|   2 |       0.55 |           0.55 |                 0.85 |               0.3 |             0.5 |               0.55 |                   0.55 |                         0.85 |                       0.3 |                     0.5 |                          0 |                         0 |                          0 |       0.0021 |    -0.0012 |               0.0025 |            -0.0003 |

Selected k = **1**: L0.linear13.


# Patching: where the order takes over and where the rule is applied (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044), test split.** Runs: `results/20261207-0547_patching_qwen3.5-2b-base_exp1-order-5f1811`, `results/20261207-0547_patching_qwen3.5-2b-base_exp2-4dd0ff`. 95% CIs: bootstrap over query items (Exp 1) and demo contexts (Exp 2) (2000 draws).

## Exp 1: demo order

1920 targets (405 query items), m = 2, answer breaks an alternating label sequence. Unpatched accuracy 0.240; the same demos in the source order: 0.612. Source patterns: {'other': 1920}.

- First decision state whose accuracy change is reliably above 0: 11; first with recovery >= 0.5: 16.
- Largest recovery before state 20: state 19, 1.008 [0.958, 1.063] (accuracy 0.615).
- Query item: largest |recovery| at state 14, 0.036 [0.023, 0.051]; accuracy change +0.014 [+0.009, +0.019]. States with a change whose CI excludes 0: [8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 22].

States from 20 on are near the output, where recovery is expected by construction.

| position   |   state |    n |   accuracy |   change |   change_ci_low |   change_ci_high |   recovery |   recovery_ci_low |   recovery_ci_high |   follows_source |   follows_unpatched |
|:-----------|--------:|-----:|-----------:|---------:|----------------:|-----------------:|-----------:|------------------:|-------------------:|-----------------:|--------------------:|
| decision   |       1 | 1920 |      0.24  |    0     |           0     |            0     |      0     |             0     |              0     |            0.571 |               0.571 |
| decision   |       2 | 1920 |      0.239 |   -0.001 |          -0.002 |            0     |     -0.001 |            -0.005 |              0     |            0.571 |               0.571 |
| decision   |       3 | 1920 |      0.241 |    0.001 |          -0.002 |            0.004 |      0.003 |            -0.004 |              0.01  |            0.571 |               0.571 |
| decision   |       4 | 1920 |      0.24  |    0     |          -0.003 |            0.003 |      0     |            -0.008 |              0.007 |            0.573 |               0.571 |
| decision   |       5 | 1920 |      0.24  |    0     |          -0.004 |            0.004 |      0     |            -0.011 |              0.011 |            0.574 |               0.571 |
| decision   |       6 | 1920 |      0.24  |    0     |          -0.004 |            0.004 |      0     |            -0.012 |              0.011 |            0.574 |               0.571 |
| decision   |       7 | 1920 |      0.243 |    0.004 |          -0.001 |            0.008 |      0.01  |            -0.001 |              0.021 |            0.575 |               0.571 |
| decision   |       8 | 1920 |      0.239 |   -0.001 |          -0.006 |            0.006 |     -0.001 |            -0.018 |              0.016 |            0.577 |               0.571 |
| decision   |       9 | 1920 |      0.24  |    0     |          -0.006 |            0.007 |      0     |            -0.016 |              0.017 |            0.576 |               0.571 |
| decision   |      10 | 1920 |      0.244 |    0.005 |          -0.002 |            0.011 |      0.013 |            -0.004 |              0.03  |            0.579 |               0.571 |
| decision   |      11 | 1920 |      0.253 |    0.014 |           0.006 |            0.021 |      0.036 |             0.016 |              0.057 |            0.588 |               0.571 |
| decision   |      12 | 1920 |      0.267 |    0.027 |           0.018 |            0.037 |      0.073 |             0.049 |              0.098 |            0.607 |               0.571 |
| decision   |      13 | 1920 |      0.296 |    0.056 |           0.042 |            0.07  |      0.151 |             0.115 |              0.185 |            0.635 |               0.571 |
| decision   |      14 | 1920 |      0.329 |    0.089 |           0.072 |            0.107 |      0.239 |             0.197 |              0.285 |            0.647 |               0.571 |
| decision   |      15 | 1920 |      0.391 |    0.151 |           0.131 |            0.172 |      0.406 |             0.354 |              0.462 |            0.694 |               0.571 |
| decision   |      16 | 1920 |      0.537 |    0.297 |           0.273 |            0.322 |      0.799 |             0.746 |              0.851 |            0.817 |               0.571 |
| decision   |      17 | 1920 |      0.61  |    0.371 |           0.346 |            0.398 |      0.996 |             0.942 |              1.05  |            0.843 |               0.571 |
| decision   |      18 | 1920 |      0.611 |    0.371 |           0.347 |            0.398 |      0.997 |             0.946 |              1.053 |            0.846 |               0.571 |
| decision   |      19 | 1920 |      0.615 |    0.376 |           0.351 |            0.402 |      1.008 |             0.958 |              1.063 |            0.847 |               0.571 |
| decision   |      20 | 1920 |      0.535 |    0.296 |           0.272 |            0.321 |      0.794 |             0.755 |              0.833 |            0.887 |               0.571 |
| decision   |      21 | 1920 |      0.54  |    0.301 |           0.276 |            0.326 |      0.807 |             0.766 |              0.845 |            0.893 |               0.571 |
| decision   |      22 | 1920 |      0.552 |    0.312 |           0.287 |            0.337 |      0.839 |             0.801 |              0.876 |            0.902 |               0.571 |
| decision   |      23 | 1920 |      0.554 |    0.315 |           0.29  |            0.34  |      0.845 |             0.808 |              0.882 |            0.904 |               0.571 |
| decision   |      24 | 1920 |      0.612 |    0.372 |           0.348 |            0.398 |      1     |             1     |              1     |            1     |               0.571 |
| query_item |       1 | 1920 |      0.241 |    0.001 |           0     |            0.003 |      0.003 |             0     |              0.007 |            0.571 |               0.571 |
| query_item |       2 | 1920 |      0.24  |    0.001 |          -0.001 |            0.002 |      0.001 |            -0.003 |              0.006 |            0.572 |               0.571 |
| query_item |       3 | 1920 |      0.24  |    0.001 |          -0.002 |            0.003 |      0.001 |            -0.005 |              0.008 |            0.571 |               0.571 |
| query_item |       4 | 1920 |      0.241 |    0.002 |          -0.002 |            0.005 |      0.004 |            -0.004 |              0.014 |            0.572 |               0.571 |
| query_item |       5 | 1920 |      0.24  |    0.001 |          -0.003 |            0.004 |      0.001 |            -0.008 |              0.011 |            0.573 |               0.571 |
| query_item |       6 | 1920 |      0.24  |    0.001 |          -0.003 |            0.004 |      0.001 |            -0.009 |              0.011 |            0.574 |               0.571 |
| query_item |       7 | 1920 |      0.239 |   -0.001 |          -0.004 |            0.003 |     -0.001 |            -0.011 |              0.008 |            0.574 |               0.571 |
| query_item |       8 | 1920 |      0.233 |   -0.006 |          -0.012 |           -0.001 |     -0.017 |            -0.033 |             -0.003 |            0.569 |               0.571 |
| query_item |       9 | 1920 |      0.234 |   -0.006 |          -0.011 |           -0.001 |     -0.015 |            -0.029 |             -0.003 |            0.57  |               0.571 |
| query_item |      10 | 1920 |      0.232 |   -0.007 |          -0.012 |           -0.003 |     -0.02  |            -0.034 |             -0.007 |            0.57  |               0.571 |
| query_item |      11 | 1920 |      0.241 |    0.002 |          -0.003 |            0.006 |      0.004 |            -0.008 |              0.016 |            0.573 |               0.571 |
| query_item |      12 | 1920 |      0.241 |    0.001 |          -0.004 |            0.006 |      0.003 |            -0.012 |              0.016 |            0.576 |               0.571 |
| query_item |      13 | 1920 |      0.248 |    0.009 |           0.004 |            0.014 |      0.024 |             0.011 |              0.037 |            0.581 |               0.571 |
| query_item |      14 | 1920 |      0.253 |    0.014 |           0.009 |            0.019 |      0.036 |             0.023 |              0.051 |            0.582 |               0.571 |
| query_item |      15 | 1920 |      0.25  |    0.01  |           0.006 |            0.015 |      0.028 |             0.017 |              0.041 |            0.58  |               0.571 |
| query_item |      16 | 1920 |      0.249 |    0.01  |           0.005 |            0.015 |      0.027 |             0.014 |              0.04  |            0.579 |               0.571 |
| query_item |      17 | 1920 |      0.245 |    0.006 |           0.002 |            0.01  |      0.015 |             0.006 |              0.026 |            0.574 |               0.571 |
| query_item |      18 | 1920 |      0.246 |    0.006 |           0.003 |            0.01  |      0.017 |             0.008 |              0.027 |            0.576 |               0.571 |
| query_item |      19 | 1920 |      0.242 |    0.003 |           0.001 |            0.005 |      0.007 |             0.001 |              0.014 |            0.575 |               0.571 |
| query_item |      20 | 1920 |      0.241 |    0.002 |          -0.001 |            0.004 |      0.004 |            -0.001 |              0.011 |            0.573 |               0.571 |
| query_item |      21 | 1920 |      0.241 |    0.002 |          -0.001 |            0.004 |      0.004 |            -0.001 |              0.01  |            0.573 |               0.571 |
| query_item |      22 | 1920 |      0.242 |    0.003 |           0.001 |            0.005 |      0.007 |             0.001 |              0.014 |            0.573 |               0.571 |
| query_item |      23 | 1920 |      0.241 |    0.002 |          -0.001 |            0.004 |      0.004 |            -0.001 |              0.011 |            0.572 |               0.571 |
| query_item |      24 | 1920 |      0.24  |    0     |           0     |            0     |      0     |             0     |              0     |            0.571 |               0.571 |

Windows of states patched at once:

| condition              | states   |    n |   accuracy |   change |   change_ci_low |   change_ci_high |   recovery |   recovery_ci_low |   recovery_ci_high |
|:-----------------------|:---------|-----:|-----------:|---------:|----------------:|-----------------:|-----------:|------------------:|-------------------:|
| query_item window 5-14 | 5-14     | 1920 |      0.249 |     0.01 |           0.004 |            0.016 |      0.027 |              0.01 |              0.044 |

Recovery by the source's label pattern:

| position   |   state |   other |
|:-----------|--------:|--------:|
| decision   |       1 |   0     |
| decision   |       2 |  -0.001 |
| decision   |       3 |   0.003 |
| decision   |       4 |   0     |
| decision   |       5 |   0     |
| decision   |       6 |   0     |
| decision   |       7 |   0.01  |
| decision   |       8 |  -0.001 |
| decision   |       9 |   0     |
| decision   |      10 |   0.013 |
| decision   |      11 |   0.036 |
| decision   |      12 |   0.073 |
| decision   |      13 |   0.151 |
| decision   |      14 |   0.239 |
| decision   |      15 |   0.406 |
| decision   |      16 |   0.799 |
| decision   |      17 |   0.996 |
| decision   |      18 |   0.997 |
| decision   |      19 |   1.008 |
| decision   |      20 |   0.794 |
| decision   |      21 |   0.807 |
| decision   |      22 |   0.839 |
| decision   |      23 |   0.845 |
| decision   |      24 |   1     |
| query_item |       1 |   0.003 |
| query_item |       2 |   0.001 |
| query_item |       3 |   0.001 |
| query_item |       4 |   0.004 |
| query_item |       5 |   0.001 |
| query_item |       6 |   0.001 |
| query_item |       7 |  -0.001 |
| query_item |       8 |  -0.017 |
| query_item |       9 |  -0.015 |
| query_item |      10 |  -0.02  |
| query_item |      11 |   0.004 |
| query_item |      12 |   0.003 |
| query_item |      13 |   0.024 |
| query_item |      14 |   0.036 |
| query_item |      15 |   0.028 |
| query_item |      16 |   0.027 |
| query_item |      17 |   0.015 |
| query_item |      18 |   0.017 |
| query_item |      19 |   0.007 |
| query_item |      20 |   0.004 |
| query_item |      21 |   0.004 |
| query_item |      22 |   0.007 |
| query_item |      23 |   0.004 |
| query_item |      24 |   0     |

## Exp 2: regrouping (Mante vs Flesch)

1088 incongruent targets (79 query items, 64 demo contexts); unpatched accuracy 0.626. Change = patched minus unpatched accuracy (paired); follows shift = how much more often the answer follows the source than the unpatched target already did.

| condition             | states   |    n |   accuracy |   change |   change_ci_low |   change_ci_high |   follows_source |   follows_unpatched |   follows_shift |   follows_shift_ci_low |   follows_shift_ci_high |
|:----------------------|:---------|-----:|-----------:|---------:|----------------:|-----------------:|-----------------:|--------------------:|----------------:|-----------------------:|------------------------:|
| item <- shuffled      | 5-14     | 1088 |      0.631 |    0.006 |          -0.009 |            0.02  |            0.569 |               0.567 |           0.002 |                 -0.015 |                   0.019 |
| item <- other cue     | 5-14     | 1088 |      0.63  |    0.004 |          -0.01  |            0.017 |            0.502 |               0.502 |           0     |                 -0.018 |                   0.018 |
| decision <- shuffled  | 15-19    | 1088 |      0.585 |   -0.04  |          -0.098 |            0.017 |            0.744 |               0.567 |           0.176 |                  0.094 |                   0.256 |
| decision <- other cue | 15-19    | 1088 |      0.47  |   -0.156 |          -0.215 |           -0.097 |            0.779 |               0.502 |           0.278 |                  0.199 |                   0.355 |

Contrasts (paired by target): item: other cue - shuffled (accuracy): -0.002 [-0.015, +0.011]; decision: other cue - shuffled (accuracy): -0.116 [-0.177, -0.056].

By m:

| condition             |   m |   n |   change |   follows_shift |
|:----------------------|----:|----:|---------:|----------------:|
| item <- shuffled      |   2 | 576 |   -0.003 |           0.01  |
| item <- shuffled      |   4 | 512 |    0.016 |          -0.008 |
| item <- other cue     |   2 | 576 |    0     |          -0.007 |
| item <- other cue     |   4 | 512 |    0.008 |           0.008 |
| decision <- shuffled  |   2 | 576 |   -0.052 |           0.146 |
| decision <- shuffled  |   4 | 512 |   -0.027 |           0.211 |
| decision <- other cue |   2 | 576 |   -0.097 |           0.257 |
| decision <- other cue |   4 | 512 |   -0.223 |           0.301 |

Caveat (D-028): the other-cue and shuffled sources differ from the target in their demo-label sequence; the items and demo order match.

![patching](patching_summary.png)


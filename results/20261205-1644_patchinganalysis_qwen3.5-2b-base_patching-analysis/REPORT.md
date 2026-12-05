# Patching: where the order takes over and where the rule is applied (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044), val split.** Runs: `results/20261130-0424_patching_qwen3.5-2b-base_exp1-order`, `results/20261130-0424_patching_qwen3.5-2b-base_exp2`. 95% CIs: bootstrap over query items (Exp 1) and demo contexts (Exp 2) (2000 draws).

## Exp 1: demo order

1000 targets (258 query items), m = 2, answer breaks an alternating label sequence. Unpatched accuracy 0.248; the same demos in the source order: 0.649. Source patterns: {'other': 1000}.

- First decision state whose accuracy change is reliably above 0: 12; first with recovery >= 0.5: 16.
- Largest recovery before state 20: state 17, 0.940 [0.874, 1.006] (accuracy 0.625).
- Query item: largest |recovery| at state 13, 0.032 [0.013, 0.054]; accuracy change +0.013 [+0.005, +0.022]. States with a change whose CI excludes 0: [6, 13, 14, 16].

States from 20 on are near the output, where recovery is expected by construction.

| position   |   state |    n |   accuracy |   change |   change_ci_low |   change_ci_high |   recovery |   recovery_ci_low |   recovery_ci_high |   follows_source |   follows_unpatched |
|:-----------|--------:|-----:|-----------:|---------:|----------------:|-----------------:|-----------:|------------------:|-------------------:|-----------------:|--------------------:|
| decision   |       1 | 1000 |      0.248 |    0     |           0     |            0     |      0     |             0     |              0     |            0.563 |               0.563 |
| decision   |       2 | 1000 |      0.248 |    0     |          -0.003 |            0.003 |      0     |            -0.008 |              0.007 |            0.561 |               0.563 |
| decision   |       3 | 1000 |      0.249 |    0.001 |           0     |            0.003 |      0.002 |             0     |              0.008 |            0.564 |               0.563 |
| decision   |       4 | 1000 |      0.247 |   -0.001 |          -0.004 |            0.002 |     -0.002 |            -0.011 |              0.005 |            0.562 |               0.563 |
| decision   |       5 | 1000 |      0.247 |   -0.001 |          -0.005 |            0.003 |     -0.002 |            -0.014 |              0.008 |            0.562 |               0.563 |
| decision   |       6 | 1000 |      0.248 |    0     |          -0.005 |            0.005 |      0     |            -0.013 |              0.012 |            0.561 |               0.563 |
| decision   |       7 | 1000 |      0.249 |    0.001 |          -0.005 |            0.007 |      0.002 |            -0.012 |              0.017 |            0.562 |               0.563 |
| decision   |       8 | 1000 |      0.244 |   -0.004 |          -0.011 |            0.002 |     -0.01  |            -0.028 |              0.005 |            0.561 |               0.563 |
| decision   |       9 | 1000 |      0.245 |   -0.003 |          -0.01  |            0.003 |     -0.007 |            -0.024 |              0.008 |            0.56  |               0.563 |
| decision   |      10 | 1000 |      0.246 |   -0.002 |          -0.009 |            0.004 |     -0.005 |            -0.023 |              0.011 |            0.561 |               0.563 |
| decision   |      11 | 1000 |      0.255 |    0.007 |          -0.002 |            0.016 |      0.017 |            -0.006 |              0.041 |            0.564 |               0.563 |
| decision   |      12 | 1000 |      0.271 |    0.023 |           0.011 |            0.035 |      0.057 |             0.028 |              0.086 |            0.584 |               0.563 |
| decision   |      13 | 1000 |      0.297 |    0.049 |           0.034 |            0.064 |      0.122 |             0.085 |              0.16  |            0.608 |               0.563 |
| decision   |      14 | 1000 |      0.327 |    0.079 |           0.059 |            0.1   |      0.197 |             0.149 |              0.248 |            0.626 |               0.563 |
| decision   |      15 | 1000 |      0.394 |    0.146 |           0.118 |            0.174 |      0.364 |             0.299 |              0.432 |            0.663 |               0.563 |
| decision   |      16 | 1000 |      0.551 |    0.303 |           0.271 |            0.335 |      0.756 |             0.691 |              0.822 |            0.812 |               0.563 |
| decision   |      17 | 1000 |      0.625 |    0.377 |           0.344 |            0.407 |      0.94  |             0.874 |              1.006 |            0.838 |               0.563 |
| decision   |      18 | 1000 |      0.616 |    0.368 |           0.335 |            0.398 |      0.918 |             0.855 |              0.979 |            0.843 |               0.563 |
| decision   |      19 | 1000 |      0.62  |    0.372 |           0.339 |            0.402 |      0.928 |             0.867 |              0.99  |            0.843 |               0.563 |
| decision   |      20 | 1000 |      0.557 |    0.309 |           0.275 |            0.343 |      0.771 |             0.72  |              0.819 |            0.882 |               0.563 |
| decision   |      21 | 1000 |      0.567 |    0.319 |           0.285 |            0.353 |      0.796 |             0.745 |              0.842 |            0.892 |               0.563 |
| decision   |      22 | 1000 |      0.574 |    0.326 |           0.291 |            0.36  |      0.813 |             0.765 |              0.859 |            0.903 |               0.563 |
| decision   |      23 | 1000 |      0.577 |    0.329 |           0.295 |            0.363 |      0.82  |             0.776 |              0.865 |            0.91  |               0.563 |
| decision   |      24 | 1000 |      0.649 |    0.401 |           0.367 |            0.435 |      1     |             1     |              1     |            1     |               0.563 |
| query_item |       1 | 1000 |      0.248 |    0     |           0     |            0     |      0     |             0     |              0     |            0.563 |               0.563 |
| query_item |       2 | 1000 |      0.25  |    0.002 |           0     |            0.005 |      0.005 |             0     |              0.013 |            0.565 |               0.563 |
| query_item |       3 | 1000 |      0.249 |    0.001 |          -0.002 |            0.005 |      0.002 |            -0.005 |              0.011 |            0.564 |               0.563 |
| query_item |       4 | 1000 |      0.243 |   -0.005 |          -0.011 |            0     |     -0.012 |            -0.029 |              0     |            0.558 |               0.563 |
| query_item |       5 | 1000 |      0.243 |   -0.005 |          -0.011 |            0     |     -0.012 |            -0.027 |              0     |            0.558 |               0.563 |
| query_item |       6 | 1000 |      0.242 |   -0.006 |          -0.012 |           -0.001 |     -0.015 |            -0.03  |             -0.002 |            0.557 |               0.563 |
| query_item |       7 | 1000 |      0.245 |   -0.003 |          -0.008 |            0.002 |     -0.007 |            -0.021 |              0.005 |            0.56  |               0.563 |
| query_item |       8 | 1000 |      0.243 |   -0.005 |          -0.013 |            0.003 |     -0.012 |            -0.034 |              0.008 |            0.56  |               0.563 |
| query_item |       9 | 1000 |      0.243 |   -0.005 |          -0.013 |            0.003 |     -0.012 |            -0.033 |              0.008 |            0.56  |               0.563 |
| query_item |      10 | 1000 |      0.247 |   -0.001 |          -0.008 |            0.006 |     -0.002 |            -0.022 |              0.016 |            0.564 |               0.563 |
| query_item |      11 | 1000 |      0.254 |    0.006 |          -0.002 |            0.014 |      0.015 |            -0.005 |              0.035 |            0.569 |               0.563 |
| query_item |      12 | 1000 |      0.255 |    0.007 |          -0.001 |            0.015 |      0.017 |            -0.002 |              0.038 |            0.572 |               0.563 |
| query_item |      13 | 1000 |      0.261 |    0.013 |           0.005 |            0.022 |      0.032 |             0.013 |              0.054 |            0.574 |               0.563 |
| query_item |      14 | 1000 |      0.258 |    0.01  |           0.002 |            0.019 |      0.025 |             0.005 |              0.048 |            0.569 |               0.563 |
| query_item |      15 | 1000 |      0.255 |    0.007 |           0     |            0.014 |      0.017 |             0     |              0.035 |            0.566 |               0.563 |
| query_item |      16 | 1000 |      0.256 |    0.008 |           0.003 |            0.014 |      0.02  |             0.008 |              0.035 |            0.571 |               0.563 |
| query_item |      17 | 1000 |      0.253 |    0.005 |           0     |            0.01  |      0.012 |             0     |              0.026 |            0.568 |               0.563 |
| query_item |      18 | 1000 |      0.252 |    0.004 |          -0.001 |            0.009 |      0.01  |            -0.003 |              0.024 |            0.567 |               0.563 |
| query_item |      19 | 1000 |      0.251 |    0.003 |          -0.001 |            0.008 |      0.007 |            -0.003 |              0.019 |            0.566 |               0.563 |
| query_item |      20 | 1000 |      0.25  |    0.002 |          -0.003 |            0.007 |      0.005 |            -0.007 |              0.017 |            0.565 |               0.563 |
| query_item |      21 | 1000 |      0.25  |    0.002 |          -0.003 |            0.007 |      0.005 |            -0.007 |              0.017 |            0.565 |               0.563 |
| query_item |      22 | 1000 |      0.251 |    0.003 |           0     |            0.007 |      0.007 |             0     |              0.017 |            0.566 |               0.563 |
| query_item |      23 | 1000 |      0.248 |    0     |          -0.003 |            0.003 |      0     |            -0.007 |              0.007 |            0.563 |               0.563 |
| query_item |      24 | 1000 |      0.248 |    0     |           0     |            0     |      0     |             0     |              0     |            0.563 |               0.563 |

Recovery by the source's label pattern:

| position   |   state |   other |
|:-----------|--------:|--------:|
| decision   |       1 |   0     |
| decision   |       2 |   0     |
| decision   |       3 |   0.002 |
| decision   |       4 |  -0.002 |
| decision   |       5 |  -0.002 |
| decision   |       6 |   0     |
| decision   |       7 |   0.002 |
| decision   |       8 |  -0.01  |
| decision   |       9 |  -0.007 |
| decision   |      10 |  -0.005 |
| decision   |      11 |   0.017 |
| decision   |      12 |   0.057 |
| decision   |      13 |   0.122 |
| decision   |      14 |   0.197 |
| decision   |      15 |   0.364 |
| decision   |      16 |   0.756 |
| decision   |      17 |   0.94  |
| decision   |      18 |   0.918 |
| decision   |      19 |   0.928 |
| decision   |      20 |   0.771 |
| decision   |      21 |   0.796 |
| decision   |      22 |   0.813 |
| decision   |      23 |   0.82  |
| decision   |      24 |   1     |
| query_item |       1 |   0     |
| query_item |       2 |   0.005 |
| query_item |       3 |   0.002 |
| query_item |       4 |  -0.012 |
| query_item |       5 |  -0.012 |
| query_item |       6 |  -0.015 |
| query_item |       7 |  -0.007 |
| query_item |       8 |  -0.012 |
| query_item |       9 |  -0.012 |
| query_item |      10 |  -0.002 |
| query_item |      11 |   0.015 |
| query_item |      12 |   0.017 |
| query_item |      13 |   0.032 |
| query_item |      14 |   0.025 |
| query_item |      15 |   0.017 |
| query_item |      16 |   0.02  |
| query_item |      17 |   0.012 |
| query_item |      18 |   0.01  |
| query_item |      19 |   0.007 |
| query_item |      20 |   0.005 |
| query_item |      21 |   0.005 |
| query_item |      22 |   0.007 |
| query_item |      23 |   0     |
| query_item |      24 |   0     |

## Exp 2: regrouping (Mante vs Flesch)

720 incongruent targets (57 query items, 64 demo contexts); unpatched accuracy 0.597. Change = patched minus unpatched accuracy (paired); follows shift = how much more often the answer follows the source than the unpatched target already did.

| condition             | states   |   n |   accuracy |   change |   change_ci_low |   change_ci_high |   follows_source |   follows_unpatched |   follows_shift |   follows_shift_ci_low |   follows_shift_ci_high |
|:----------------------|:---------|----:|-----------:|---------:|----------------:|-----------------:|-----------------:|--------------------:|----------------:|-----------------------:|------------------------:|
| item <- shuffled      | 5-14     | 720 |      0.601 |    0.004 |          -0.006 |            0.015 |            0.504 |               0.489 |           0.015 |                 -0.001 |                   0.036 |
| item <- other cue     | 5-14     | 720 |      0.606 |    0.008 |          -0.004 |            0.022 |            0.5   |               0.508 |          -0.008 |                 -0.025 |                   0.007 |
| decision <- shuffled  | 15-19    | 720 |      0.554 |   -0.043 |          -0.089 |            0.003 |            0.76  |               0.489 |           0.271 |                  0.169 |                   0.38  |
| decision <- other cue | 15-19    | 720 |      0.438 |   -0.16  |          -0.211 |           -0.11  |            0.849 |               0.508 |           0.34  |                  0.251 |                   0.436 |

Contrasts (paired by target): item: other cue - shuffled (accuracy): +0.004 [-0.007, +0.015]; decision: other cue - shuffled (accuracy): -0.117 [-0.168, -0.067].

By m:

| condition             |   m |   n |   change |   follows_shift |
|:----------------------|----:|----:|---------:|----------------:|
| item <- shuffled      |   2 | 392 |   -0.003 |           0.028 |
| item <- shuffled      |   4 | 328 |    0.012 |           0     |
| item <- other cue     |   2 | 392 |    0     |          -0.005 |
| item <- other cue     |   4 | 328 |    0.018 |          -0.012 |
| decision <- shuffled  |   2 | 392 |    0.008 |           0.263 |
| decision <- shuffled  |   4 | 328 |   -0.104 |           0.28  |
| decision <- other cue |   2 | 392 |   -0.12  |           0.288 |
| decision <- other cue |   4 | 328 |   -0.207 |           0.402 |

Caveat (D-028): the other-cue and shuffled sources differ from the target in their demo-label sequence; the items and demo order match.

![patching](patching_summary.png)


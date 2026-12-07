# Causal patching (exp2, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044).** Prompt set `data/prompts/exp2_fixedctx_test.jsonl`; 2176 pairs, 1088 targets (unpatched accuracy 0.626). 95% CIs: bootstrap over query items. Accuracies are on the target's labels (source_accuracy: how often the unpatched source gives the target's correct answer); recovery = share of the target-to-source accuracy difference restored; follows_source = the patched target gives the source's own answer.

| condition             | position   | states   |    n |   accuracy |   ci_low |   ci_high |   target_accuracy |   source_accuracy |   change |   recovery |   follows_source |
|:----------------------|:-----------|:---------|-----:|-----------:|---------:|----------:|------------------:|------------------:|---------:|-----------:|-----------------:|
| item <- shuffled      | query_item | 5-14     | 1088 |      0.631 |    0.6   |     0.66  |             0.626 |             0.529 |    0.006 |     -0.057 |            0.569 |
| item <- other cue     | query_item | 5-14     | 1088 |      0.63  |    0.598 |     0.659 |             0.626 |             0.334 |    0.004 |     -0.013 |            0.502 |
| decision <- other cue | decision   | 15-19    | 1088 |      0.47  |    0.444 |     0.495 |             0.626 |             0.334 |   -0.156 |      0.535 |            0.779 |
| decision <- shuffled  | decision   | 15-19    | 1088 |      0.585 |    0.56  |     0.61  |             0.626 |             0.529 |   -0.04  |      0.419 |            0.744 |

![patching](patching.png)


# Causal patching (exp2, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044).** Prompt set `data/prompts/exp2_fixedctx_val.jsonl`; 1440 pairs, 720 targets (unpatched accuracy 0.597). 95% CIs: bootstrap over query items. Accuracies are on the target's labels (source_accuracy: how often the unpatched source gives the target's correct answer); recovery = share of the target-to-source accuracy difference restored; follows_source = the patched target gives the source's own answer.

| condition             | position   | states   |   n |   accuracy |   ci_low |   ci_high |   target_accuracy |   source_accuracy |   change |   recovery |   follows_source |
|:----------------------|:-----------|:---------|----:|-----------:|---------:|----------:|------------------:|------------------:|---------:|-----------:|-----------------:|
| item <- shuffled      | query_item | 5-14     | 720 |      0.601 |    0.561 |     0.64  |             0.597 |             0.469 |    0.004 |     -0.033 |            0.504 |
| item <- other cue     | query_item | 5-14     | 720 |      0.606 |    0.568 |     0.642 |             0.597 |             0.364 |    0.008 |     -0.036 |            0.5   |
| decision <- other cue | decision   | 15-19    | 720 |      0.438 |    0.401 |     0.476 |             0.597 |             0.364 |   -0.16  |      0.685 |            0.849 |
| decision <- shuffled  | decision   | 15-19    | 720 |      0.554 |    0.52  |     0.589 |             0.597 |             0.469 |   -0.043 |      0.337 |            0.76  |

![patching](patching.png)


# Causal patching (exp1-order, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044).** Prompt set `data/prompts/exp1_orderpairs_val.jsonl`; 12 pairs, 12 targets (unpatched accuracy 0.250). 95% CIs: bootstrap over query items. Accuracies are on the target's labels (source_accuracy: how often the unpatched source gives the target's correct answer); recovery = share of the target-to-source accuracy difference restored; follows_source = the patched target gives the source's own answer.

| condition              | position   | states   |   n |   accuracy |   ci_low |   ci_high |   target_accuracy |   source_accuracy |   change |   recovery |   follows_source |
|:-----------------------|:-----------|:---------|----:|-----------:|---------:|----------:|------------------:|------------------:|---------:|-----------:|-----------------:|
| decision state 1       | decision   | 1-1      |  12 |      0.25  |    0.081 |     0.5   |              0.25 |             0.417 |    0     |        0   |            0.833 |
| decision state 9       | decision   | 9-9      |  12 |      0.167 |    0     |     0.417 |              0.25 |             0.417 |   -0.083 |       -0.5 |            0.75  |
| decision state 17      | decision   | 17-17    |  12 |      0.417 |    0.167 |     0.667 |              0.25 |             0.417 |    0.167 |        1   |            0.833 |
| query_item state 1     | query_item | 1-1      |  12 |      0.25  |    0.081 |     0.5   |              0.25 |             0.417 |    0     |        0   |            0.833 |
| query_item state 9     | query_item | 9-9      |  12 |      0.167 |    0     |     0.417 |              0.25 |             0.417 |   -0.083 |       -0.5 |            0.75  |
| query_item state 17    | query_item | 17-17    |  12 |      0.25  |    0.081 |     0.5   |              0.25 |             0.417 |    0     |        0   |            0.833 |
| query_item window 5-14 | query_item | 5-14     |  12 |      0.167 |    0     |     0.417 |              0.25 |             0.417 |   -0.083 |       -0.5 |            0.75  |

![patching](patching.png)


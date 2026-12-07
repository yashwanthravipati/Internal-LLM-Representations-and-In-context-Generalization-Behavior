# Causal patching (exp1-order, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044).** Prompt set `data/prompts/exp1_orderpairs_test.jsonl`; 1920 pairs, 1920 targets (unpatched accuracy 0.240). 95% CIs: bootstrap over query items. Accuracies are on the target's labels (source_accuracy: how often the unpatched source gives the target's correct answer); recovery = share of the target-to-source accuracy difference restored; follows_source = the patched target gives the source's own answer.

| condition              | position   | states   |    n |   accuracy |   ci_low |   ci_high |   target_accuracy |   source_accuracy |   change |   recovery |   follows_source |
|:-----------------------|:-----------|:---------|-----:|-----------:|---------:|----------:|------------------:|------------------:|---------:|-----------:|-----------------:|
| decision state 1       | decision   | 1-1      | 1920 |      0.24  |    0.22  |     0.26  |              0.24 |             0.612 |    0     |      0     |            0.571 |
| decision state 2       | decision   | 2-2      | 1920 |      0.239 |    0.22  |     0.259 |              0.24 |             0.612 |   -0.001 |     -0.001 |            0.571 |
| decision state 3       | decision   | 3-3      | 1920 |      0.241 |    0.222 |     0.261 |              0.24 |             0.612 |    0.001 |      0.003 |            0.571 |
| decision state 4       | decision   | 4-4      | 1920 |      0.24  |    0.221 |     0.26  |              0.24 |             0.612 |    0     |      0     |            0.573 |
| decision state 5       | decision   | 5-5      | 1920 |      0.24  |    0.221 |     0.26  |              0.24 |             0.612 |    0     |      0     |            0.574 |
| decision state 6       | decision   | 6-6      | 1920 |      0.24  |    0.221 |     0.26  |              0.24 |             0.612 |    0     |      0     |            0.574 |
| decision state 7       | decision   | 7-7      | 1920 |      0.243 |    0.224 |     0.263 |              0.24 |             0.612 |    0.004 |      0.01  |            0.575 |
| decision state 8       | decision   | 8-8      | 1920 |      0.239 |    0.221 |     0.259 |              0.24 |             0.612 |   -0.001 |     -0.001 |            0.577 |
| decision state 9       | decision   | 9-9      | 1920 |      0.24  |    0.221 |     0.259 |              0.24 |             0.612 |    0     |      0     |            0.576 |
| decision state 10      | decision   | 10-10    | 1920 |      0.244 |    0.226 |     0.265 |              0.24 |             0.612 |    0.005 |      0.013 |            0.579 |
| decision state 11      | decision   | 11-11    | 1920 |      0.253 |    0.233 |     0.273 |              0.24 |             0.612 |    0.014 |      0.036 |            0.588 |
| decision state 12      | decision   | 12-12    | 1920 |      0.267 |    0.246 |     0.287 |              0.24 |             0.612 |    0.027 |      0.073 |            0.607 |
| decision state 13      | decision   | 13-13    | 1920 |      0.296 |    0.276 |     0.318 |              0.24 |             0.612 |    0.056 |      0.151 |            0.635 |
| decision state 14      | decision   | 14-14    | 1920 |      0.329 |    0.306 |     0.352 |              0.24 |             0.612 |    0.089 |      0.239 |            0.647 |
| decision state 15      | decision   | 15-15    | 1920 |      0.391 |    0.365 |     0.418 |              0.24 |             0.612 |    0.151 |      0.406 |            0.694 |
| decision state 16      | decision   | 16-16    | 1920 |      0.537 |    0.513 |     0.563 |              0.24 |             0.612 |    0.297 |      0.799 |            0.817 |
| decision state 17      | decision   | 17-17    | 1920 |      0.61  |    0.584 |     0.638 |              0.24 |             0.612 |    0.371 |      0.996 |            0.843 |
| decision state 18      | decision   | 18-18    | 1920 |      0.611 |    0.586 |     0.637 |              0.24 |             0.612 |    0.371 |      0.997 |            0.846 |
| decision state 19      | decision   | 19-19    | 1920 |      0.615 |    0.591 |     0.641 |              0.24 |             0.612 |    0.376 |      1.008 |            0.847 |
| decision state 20      | decision   | 20-20    | 1920 |      0.535 |    0.513 |     0.559 |              0.24 |             0.612 |    0.296 |      0.794 |            0.887 |
| decision state 21      | decision   | 21-21    | 1920 |      0.54  |    0.517 |     0.564 |              0.24 |             0.612 |    0.301 |      0.807 |            0.893 |
| decision state 22      | decision   | 22-22    | 1920 |      0.552 |    0.531 |     0.576 |              0.24 |             0.612 |    0.312 |      0.839 |            0.902 |
| decision state 23      | decision   | 23-23    | 1920 |      0.554 |    0.532 |     0.58  |              0.24 |             0.612 |    0.315 |      0.845 |            0.904 |
| decision state 24      | decision   | 24-24    | 1920 |      0.612 |    0.589 |     0.636 |              0.24 |             0.612 |    0.372 |      1     |            1     |
| query_item state 1     | query_item | 1-1      | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.001 |      0.003 |            0.571 |
| query_item state 2     | query_item | 2-2      | 1920 |      0.24  |    0.221 |     0.261 |              0.24 |             0.612 |    0.001 |      0.001 |            0.572 |
| query_item state 3     | query_item | 3-3      | 1920 |      0.24  |    0.221 |     0.26  |              0.24 |             0.612 |    0.001 |      0.001 |            0.571 |
| query_item state 4     | query_item | 4-4      | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.002 |      0.004 |            0.572 |
| query_item state 5     | query_item | 5-5      | 1920 |      0.24  |    0.22  |     0.26  |              0.24 |             0.612 |    0.001 |      0.001 |            0.573 |
| query_item state 6     | query_item | 6-6      | 1920 |      0.24  |    0.221 |     0.26  |              0.24 |             0.612 |    0.001 |      0.001 |            0.574 |
| query_item state 7     | query_item | 7-7      | 1920 |      0.239 |    0.219 |     0.259 |              0.24 |             0.612 |   -0.001 |     -0.001 |            0.574 |
| query_item state 8     | query_item | 8-8      | 1920 |      0.233 |    0.214 |     0.253 |              0.24 |             0.612 |   -0.006 |     -0.017 |            0.569 |
| query_item state 9     | query_item | 9-9      | 1920 |      0.234 |    0.215 |     0.253 |              0.24 |             0.612 |   -0.006 |     -0.015 |            0.57  |
| query_item state 10    | query_item | 10-10    | 1920 |      0.232 |    0.213 |     0.253 |              0.24 |             0.612 |   -0.007 |     -0.02  |            0.57  |
| query_item state 11    | query_item | 11-11    | 1920 |      0.241 |    0.221 |     0.262 |              0.24 |             0.612 |    0.002 |      0.004 |            0.573 |
| query_item state 12    | query_item | 12-12    | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.001 |      0.003 |            0.576 |
| query_item state 13    | query_item | 13-13    | 1920 |      0.248 |    0.229 |     0.269 |              0.24 |             0.612 |    0.009 |      0.024 |            0.581 |
| query_item state 14    | query_item | 14-14    | 1920 |      0.253 |    0.233 |     0.274 |              0.24 |             0.612 |    0.014 |      0.036 |            0.582 |
| query_item state 15    | query_item | 15-15    | 1920 |      0.25  |    0.23  |     0.27  |              0.24 |             0.612 |    0.01  |      0.028 |            0.58  |
| query_item state 16    | query_item | 16-16    | 1920 |      0.249 |    0.23  |     0.269 |              0.24 |             0.612 |    0.01  |      0.027 |            0.579 |
| query_item state 17    | query_item | 17-17    | 1920 |      0.245 |    0.225 |     0.265 |              0.24 |             0.612 |    0.006 |      0.015 |            0.574 |
| query_item state 18    | query_item | 18-18    | 1920 |      0.246 |    0.226 |     0.266 |              0.24 |             0.612 |    0.006 |      0.017 |            0.576 |
| query_item state 19    | query_item | 19-19    | 1920 |      0.242 |    0.223 |     0.263 |              0.24 |             0.612 |    0.003 |      0.007 |            0.575 |
| query_item state 20    | query_item | 20-20    | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.002 |      0.004 |            0.573 |
| query_item state 21    | query_item | 21-21    | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.002 |      0.004 |            0.573 |
| query_item state 22    | query_item | 22-22    | 1920 |      0.242 |    0.223 |     0.262 |              0.24 |             0.612 |    0.003 |      0.007 |            0.573 |
| query_item state 23    | query_item | 23-23    | 1920 |      0.241 |    0.221 |     0.261 |              0.24 |             0.612 |    0.002 |      0.004 |            0.572 |
| query_item state 24    | query_item | 24-24    | 1920 |      0.24  |    0.22  |     0.26  |              0.24 |             0.612 |    0     |      0     |            0.571 |
| query_item window 5-14 | query_item | 5-14     | 1920 |      0.249 |    0.23  |     0.269 |              0.24 |             0.612 |    0.01  |      0.027 |            0.582 |

![patching](patching.png)


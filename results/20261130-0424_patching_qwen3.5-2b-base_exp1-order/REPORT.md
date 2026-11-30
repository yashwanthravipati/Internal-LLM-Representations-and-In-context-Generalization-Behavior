# Causal patching (exp1-order, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-044).** Prompt set `data/prompts/exp1_orderpairs_val.jsonl`; 1000 pairs, 1000 targets (unpatched accuracy 0.248). 95% CIs: bootstrap over query items. Accuracies are on the target's labels (source_accuracy: how often the unpatched source gives the target's correct answer); recovery = share of the target-to-source accuracy difference restored; follows_source = the patched target gives the source's own answer.

| condition           | position   | states   |    n |   accuracy |   ci_low |   ci_high |   target_accuracy |   source_accuracy |   change |   recovery |   follows_source |
|:--------------------|:-----------|:---------|-----:|-----------:|---------:|----------:|------------------:|------------------:|---------:|-----------:|-----------------:|
| decision state 1    | decision   | 1-1      | 1000 |      0.248 |    0.22  |     0.277 |             0.248 |             0.649 |    0     |      0     |            0.563 |
| decision state 2    | decision   | 2-2      | 1000 |      0.248 |    0.22  |     0.277 |             0.248 |             0.649 |    0     |      0     |            0.561 |
| decision state 3    | decision   | 3-3      | 1000 |      0.249 |    0.221 |     0.278 |             0.248 |             0.649 |    0.001 |      0.002 |            0.564 |
| decision state 4    | decision   | 4-4      | 1000 |      0.247 |    0.219 |     0.275 |             0.248 |             0.649 |   -0.001 |     -0.002 |            0.562 |
| decision state 5    | decision   | 5-5      | 1000 |      0.247 |    0.219 |     0.275 |             0.248 |             0.649 |   -0.001 |     -0.002 |            0.562 |
| decision state 6    | decision   | 6-6      | 1000 |      0.248 |    0.219 |     0.276 |             0.248 |             0.649 |    0     |      0     |            0.561 |
| decision state 7    | decision   | 7-7      | 1000 |      0.249 |    0.219 |     0.279 |             0.248 |             0.649 |    0.001 |      0.002 |            0.562 |
| decision state 8    | decision   | 8-8      | 1000 |      0.244 |    0.215 |     0.273 |             0.248 |             0.649 |   -0.004 |     -0.01  |            0.561 |
| decision state 9    | decision   | 9-9      | 1000 |      0.245 |    0.216 |     0.274 |             0.248 |             0.649 |   -0.003 |     -0.007 |            0.56  |
| decision state 10   | decision   | 10-10    | 1000 |      0.246 |    0.218 |     0.275 |             0.248 |             0.649 |   -0.002 |     -0.005 |            0.561 |
| decision state 11   | decision   | 11-11    | 1000 |      0.255 |    0.226 |     0.284 |             0.248 |             0.649 |    0.007 |      0.017 |            0.564 |
| decision state 12   | decision   | 12-12    | 1000 |      0.271 |    0.24  |     0.3   |             0.248 |             0.649 |    0.023 |      0.057 |            0.584 |
| decision state 13   | decision   | 13-13    | 1000 |      0.297 |    0.265 |     0.327 |             0.248 |             0.649 |    0.049 |      0.122 |            0.608 |
| decision state 14   | decision   | 14-14    | 1000 |      0.327 |    0.293 |     0.357 |             0.248 |             0.649 |    0.079 |      0.197 |            0.626 |
| decision state 15   | decision   | 15-15    | 1000 |      0.394 |    0.358 |     0.429 |             0.248 |             0.649 |    0.146 |      0.364 |            0.663 |
| decision state 16   | decision   | 16-16    | 1000 |      0.551 |    0.515 |     0.586 |             0.248 |             0.649 |    0.303 |      0.756 |            0.812 |
| decision state 17   | decision   | 17-17    | 1000 |      0.625 |    0.591 |     0.66  |             0.248 |             0.649 |    0.377 |      0.94  |            0.838 |
| decision state 18   | decision   | 18-18    | 1000 |      0.616 |    0.581 |     0.651 |             0.248 |             0.649 |    0.368 |      0.918 |            0.843 |
| decision state 19   | decision   | 19-19    | 1000 |      0.62  |    0.586 |     0.655 |             0.248 |             0.649 |    0.372 |      0.928 |            0.843 |
| decision state 20   | decision   | 20-20    | 1000 |      0.557 |    0.524 |     0.59  |             0.248 |             0.649 |    0.309 |      0.771 |            0.882 |
| decision state 21   | decision   | 21-21    | 1000 |      0.567 |    0.534 |     0.599 |             0.248 |             0.649 |    0.319 |      0.796 |            0.892 |
| decision state 22   | decision   | 22-22    | 1000 |      0.574 |    0.541 |     0.606 |             0.248 |             0.649 |    0.326 |      0.813 |            0.903 |
| decision state 23   | decision   | 23-23    | 1000 |      0.577 |    0.545 |     0.61  |             0.248 |             0.649 |    0.329 |      0.82  |            0.91  |
| decision state 24   | decision   | 24-24    | 1000 |      0.649 |    0.618 |     0.679 |             0.248 |             0.649 |    0.401 |      1     |            1     |
| query_item state 1  | query_item | 1-1      | 1000 |      0.248 |    0.22  |     0.277 |             0.248 |             0.649 |    0     |      0     |            0.563 |
| query_item state 2  | query_item | 2-2      | 1000 |      0.25  |    0.221 |     0.28  |             0.248 |             0.649 |    0.002 |      0.005 |            0.565 |
| query_item state 3  | query_item | 3-3      | 1000 |      0.249 |    0.221 |     0.278 |             0.248 |             0.649 |    0.001 |      0.002 |            0.564 |
| query_item state 4  | query_item | 4-4      | 1000 |      0.243 |    0.214 |     0.272 |             0.248 |             0.649 |   -0.005 |     -0.012 |            0.558 |
| query_item state 5  | query_item | 5-5      | 1000 |      0.243 |    0.214 |     0.273 |             0.248 |             0.649 |   -0.005 |     -0.012 |            0.558 |
| query_item state 6  | query_item | 6-6      | 1000 |      0.242 |    0.214 |     0.27  |             0.248 |             0.649 |   -0.006 |     -0.015 |            0.557 |
| query_item state 7  | query_item | 7-7      | 1000 |      0.245 |    0.216 |     0.274 |             0.248 |             0.649 |   -0.003 |     -0.007 |            0.56  |
| query_item state 8  | query_item | 8-8      | 1000 |      0.243 |    0.216 |     0.271 |             0.248 |             0.649 |   -0.005 |     -0.012 |            0.56  |
| query_item state 9  | query_item | 9-9      | 1000 |      0.243 |    0.215 |     0.273 |             0.248 |             0.649 |   -0.005 |     -0.012 |            0.56  |
| query_item state 10 | query_item | 10-10    | 1000 |      0.247 |    0.218 |     0.276 |             0.248 |             0.649 |   -0.001 |     -0.002 |            0.564 |
| query_item state 11 | query_item | 11-11    | 1000 |      0.254 |    0.224 |     0.286 |             0.248 |             0.649 |    0.006 |      0.015 |            0.569 |
| query_item state 12 | query_item | 12-12    | 1000 |      0.255 |    0.225 |     0.285 |             0.248 |             0.649 |    0.007 |      0.017 |            0.572 |
| query_item state 13 | query_item | 13-13    | 1000 |      0.261 |    0.232 |     0.29  |             0.248 |             0.649 |    0.013 |      0.032 |            0.574 |
| query_item state 14 | query_item | 14-14    | 1000 |      0.258 |    0.228 |     0.289 |             0.248 |             0.649 |    0.01  |      0.025 |            0.569 |
| query_item state 15 | query_item | 15-15    | 1000 |      0.255 |    0.227 |     0.285 |             0.248 |             0.649 |    0.007 |      0.017 |            0.566 |
| query_item state 16 | query_item | 16-16    | 1000 |      0.256 |    0.227 |     0.286 |             0.248 |             0.649 |    0.008 |      0.02  |            0.571 |
| query_item state 17 | query_item | 17-17    | 1000 |      0.253 |    0.224 |     0.283 |             0.248 |             0.649 |    0.005 |      0.012 |            0.568 |
| query_item state 18 | query_item | 18-18    | 1000 |      0.252 |    0.223 |     0.281 |             0.248 |             0.649 |    0.004 |      0.01  |            0.567 |
| query_item state 19 | query_item | 19-19    | 1000 |      0.251 |    0.222 |     0.28  |             0.248 |             0.649 |    0.003 |      0.007 |            0.566 |
| query_item state 20 | query_item | 20-20    | 1000 |      0.25  |    0.221 |     0.28  |             0.248 |             0.649 |    0.002 |      0.005 |            0.565 |
| query_item state 21 | query_item | 21-21    | 1000 |      0.25  |    0.221 |     0.28  |             0.248 |             0.649 |    0.002 |      0.005 |            0.565 |
| query_item state 22 | query_item | 22-22    | 1000 |      0.251 |    0.222 |     0.281 |             0.248 |             0.649 |    0.003 |      0.007 |            0.566 |
| query_item state 23 | query_item | 23-23    | 1000 |      0.248 |    0.219 |     0.277 |             0.248 |             0.649 |    0     |      0     |            0.563 |
| query_item state 24 | query_item | 24-24    | 1000 |      0.248 |    0.22  |     0.277 |             0.248 |             0.649 |    0     |      0     |            0.563 |

![patching](patching.png)


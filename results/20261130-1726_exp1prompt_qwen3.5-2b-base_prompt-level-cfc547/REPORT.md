# Experiment 1, prompt level: Qwen/Qwen3.5-2B-Base

Layer fixed in advance (results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level); secondary analysis.

Behavior runs: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; neutral cache `/repo/data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; LLM outcome: `margin`; 89280 prompts in 1860 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.005 within m, 0.007 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.169 |    0.147 |     0.19  |             0.133 |         0.116 |          0.151 |
| nearest shown exemplar       |          0.16  |    0.134 |     0.183 |             0.118 |         0.1   |          0.137 |
| whole-category centroid      |          0.081 |    0.058 |     0.1   |             0.073 |         0.058 |          0.088 |
| related (same superordinate) |         -0.066 |   -0.096 |    -0.037 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |          0.006 |   -0.022 |     0.032 |            -0.002 |        -0.021 |          0.02  |
| query token count            |          0.021 |   -0.004 |     0.044 |             0.006 |        -0.015 |          0.025 |

Partial rho within m: demo prototype given the category centroid 0.155; category centroid given the demo prototype -0.050.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.96, LLM 0.61, same answer 0.61 (independent: 0.60); m = 4: learner 0.98, LLM 0.88, same answer 0.87 (independent: 0.87).

Whole-category centroid: m = 2: learner 0.99, LLM 0.61, same answer 0.61 (independent: 0.61); m = 4: learner 0.99, LLM 0.88, same answer 0.88 (independent: 0.87).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": false,
  "outcome": "margin",
  "selected_layer": 7,
  "layer_source": "results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level",
  "n_layers_states": 25,
  "n_prompts": 89280,
  "n_tasks": 1860,
  "null_95pct_within_m": 0.00507463595766687,
  "null_95pct_within_task": 0.00683337255121309,
  "partial_proto_given_centroid": 0.15536004207736004,
  "partial_centroid_given_proto": -0.04966157621233008
}
```

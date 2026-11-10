# Experiment 1, prompt level: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; LLM outcome: `margin`; 27872 prompts in 1742 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.011 within m, 0.010 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.13  |    0.099 |     0.161 |             0.094 |         0.071 |          0.118 |
| nearest shown exemplar       |          0.122 |    0.092 |     0.149 |             0.077 |         0.055 |          0.098 |
| whole-category centroid      |          0.065 |    0.036 |     0.095 |             0.038 |         0.011 |          0.069 |
| related (same superordinate) |         -0.059 |   -0.087 |    -0.026 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.036 |   -0.076 |    -0.002 |            -0.025 |        -0.053 |          0.002 |
| query token count            |          0.03  |    0.004 |     0.059 |             0.024 |        -0.002 |          0.054 |

Partial rho within m: demo prototype given the category centroid 0.117; category centroid given the demo prototype -0.030.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.96, LLM 0.61, same answer 0.61 (independent: 0.60); m = 4: learner 0.98, LLM 0.86, same answer 0.86 (independent: 0.85).

Whole-category centroid: m = 2: learner 0.99, LLM 0.61, same answer 0.61 (independent: 0.61); m = 4: learner 0.99, LLM 0.86, same answer 0.86 (independent: 0.86).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": true,
  "outcome": "margin",
  "selected_layer": 7,
  "n_layers_states": 25,
  "n_prompts": 27872,
  "n_tasks": 1742,
  "null_95pct_within_m": 0.010641541757600504,
  "null_95pct_within_task": 0.01048582552304827,
  "partial_proto_given_centroid": 0.11651625271602588,
  "partial_centroid_given_proto": -0.030339509263624144
}
```

# Experiment 1, prompt level: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val`; neutral cache `data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; LLM outcome: `margin_calibrated`; 27872 prompts in 1742 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.009 within m, 0.010 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.147 |    0.121 |     0.174 |             0.103 |         0.08  |          0.124 |
| nearest shown exemplar       |          0.148 |    0.117 |     0.177 |             0.094 |         0.074 |          0.114 |
| whole-category centroid      |          0.081 |    0.051 |     0.108 |             0.052 |         0.027 |          0.077 |
| related (same superordinate) |         -0.062 |   -0.09  |    -0.028 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.033 |   -0.08  |     0.011 |            -0.026 |        -0.053 |          0.002 |
| query token count            |          0.028 |   -0.005 |     0.062 |             0.025 |        -0.007 |          0.058 |

Partial rho within m: demo prototype given the category centroid 0.124; category centroid given the demo prototype -0.021.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.96, LLM 0.61, same answer 0.61 (independent: 0.60); m = 4: learner 0.98, LLM 0.86, same answer 0.86 (independent: 0.85).

Whole-category centroid: m = 2: learner 0.99, LLM 0.61, same answer 0.61 (independent: 0.61); m = 4: learner 0.99, LLM 0.86, same answer 0.86 (independent: 0.86).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": true,
  "outcome": "margin_calibrated",
  "selected_layer": 7,
  "n_layers_states": 25,
  "n_prompts": 27872,
  "n_tasks": 1742,
  "null_95pct_within_m": 0.009113530546110925,
  "null_95pct_within_task": 0.009774965747117984,
  "partial_proto_given_centroid": 0.12423770715095553,
  "partial_centroid_given_proto": -0.02105059665969741
}
```

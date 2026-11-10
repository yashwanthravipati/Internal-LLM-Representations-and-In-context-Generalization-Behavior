# Experiment 1, prompt level: Qwen/Qwen3.5-0.8B

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261026-0143_pilot_qwen3.5-0.8b_exp1_pilot_arrow`; neutral cache `data/cache/qwen3.5-0.8b/neutral_bafed9d107e9`; LLM outcome: `margin`; 2112 prompts in 528 tasks.

## Spearman rho with the LLM margin at layer 10

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.046 within m, 0.061 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.15  |    0.103 |     0.233 |             0.097 |         0.052 |          0.165 |
| nearest shown exemplar       |          0.138 |    0.072 |     0.204 |             0.068 |        -0.006 |          0.133 |
| whole-category centroid      |          0.078 |   -0.006 |     0.182 |             0.058 |        -0.032 |          0.153 |
| related (same superordinate) |         -0.097 |   -0.179 |    -0.042 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.006 |   -0.038 |     0.078 |            -0.012 |        -0.105 |          0.073 |
| query token count            |         -0.044 |   -0.165 |     0.018 |             0.005 |        -0.102 |          0.069 |

Partial rho within m: demo prototype given the category centroid 0.126; category centroid given the demo prototype -0.023.

## The learners' own answers

Prototype of the shown demos: m = 1: learner 0.83, LLM 0.53, same answer 0.55 (independent: 0.52); m = 2: learner 0.89, LLM 0.60, same answer 0.59 (independent: 0.58); m = 4: learner 0.93, LLM 0.72, same answer 0.73 (independent: 0.69); m = 8: learner 0.96, LLM 0.84, same answer 0.83 (independent: 0.82).

Whole-category centroid: m = 1: learner 0.98, LLM 0.53, same answer 0.53 (independent: 0.53); m = 2: learner 0.99, LLM 0.60, same answer 0.59 (independent: 0.60); m = 4: learner 0.97, LLM 0.72, same answer 0.73 (independent: 0.71); m = 8: learner 0.98, LLM 0.84, same answer 0.84 (independent: 0.83).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": true,
  "outcome": "margin",
  "selected_layer": 10,
  "n_layers_states": 25,
  "n_prompts": 2112,
  "n_tasks": 528,
  "null_95pct_within_m": 0.04625168879185411,
  "null_95pct_within_task": 0.06134519572043542,
  "partial_proto_given_centroid": 0.12648787012750923,
  "partial_centroid_given_proto": -0.02349547431646905
}
```

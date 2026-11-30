# Experiment 1, prompt level: Qwen/Qwen3.5-9B-Base

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`; neutral cache `/repo/data/cache/qwen3.5-9b-base/neutral_bafed9d107e9`; LLM outcome: `margin`; 83616 prompts in 1742 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.005 within m, 0.006 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.192 |    0.143 |     0.236 |             0.162 |         0.131 |          0.191 |
| nearest shown exemplar       |          0.161 |    0.108 |     0.207 |             0.136 |         0.108 |          0.163 |
| whole-category centroid      |          0.112 |    0.06  |     0.161 |             0.065 |         0.032 |          0.097 |
| related (same superordinate) |         -0.093 |   -0.138 |    -0.051 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.02  |   -0.062 |     0.021 |            -0.003 |        -0.038 |          0.032 |
| query token count            |          0.011 |   -0.028 |     0.053 |            -0.005 |        -0.039 |          0.028 |

Partial rho within m: demo prototype given the category centroid 0.157; category centroid given the demo prototype -0.006.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.94, LLM 0.70, same answer 0.68 (independent: 0.67); m = 4: learner 0.97, LLM 0.96, same answer 0.94 (independent: 0.93).

Whole-category centroid: m = 2: learner 0.99, LLM 0.70, same answer 0.69 (independent: 0.69); m = 4: learner 0.99, LLM 0.96, same answer 0.95 (independent: 0.95).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": true,
  "outcome": "margin",
  "selected_layer": 7,
  "layer_source": "selected on these data",
  "n_layers_states": 33,
  "n_prompts": 83616,
  "n_tasks": 1742,
  "null_95pct_within_m": 0.00455063776182854,
  "null_95pct_within_task": 0.005559520368351528,
  "partial_proto_given_centroid": 0.156552187491332,
  "partial_centroid_given_proto": -0.005635030688954345
}
```

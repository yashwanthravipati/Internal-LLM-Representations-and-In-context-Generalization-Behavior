# Experiment 1, prompt level: Qwen/Qwen3.5-2B-Base

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; neutral cache `/repo/data/cache/qwen3.5-2b-base/neutral_bafed9d107e9`; LLM outcome: `margin`; 83616 prompts in 1742 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.004 within m, 0.005 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.162 |    0.133 |     0.185 |             0.129 |         0.104 |          0.153 |
| nearest shown exemplar       |          0.149 |    0.122 |     0.171 |             0.109 |         0.087 |          0.131 |
| whole-category centroid      |          0.087 |    0.058 |     0.113 |             0.067 |         0.045 |          0.088 |
| related (same superordinate) |         -0.067 |   -0.094 |    -0.038 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.014 |   -0.051 |     0.017 |            -0.013 |        -0.035 |          0.01  |
| query token count            |          0.01  |   -0.01  |     0.031 |             0.015 |        -0.008 |          0.039 |

Partial rho within m: demo prototype given the category centroid 0.140; category centroid given the demo prototype -0.032.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.96, LLM 0.61, same answer 0.60 (independent: 0.60); m = 4: learner 0.98, LLM 0.88, same answer 0.87 (independent: 0.86).

Whole-category centroid: m = 2: learner 0.99, LLM 0.61, same answer 0.61 (independent: 0.61); m = 4: learner 0.99, LLM 0.88, same answer 0.88 (independent: 0.87).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": true,
  "outcome": "margin",
  "selected_layer": 7,
  "layer_source": "selected on these data",
  "n_layers_states": 25,
  "n_prompts": 83616,
  "n_tasks": 1742,
  "null_95pct_within_m": 0.004398177162469273,
  "null_95pct_within_task": 0.005260387214960316,
  "partial_proto_given_centroid": 0.1401031905859933,
  "partial_centroid_given_proto": -0.03212634970411648
}
```

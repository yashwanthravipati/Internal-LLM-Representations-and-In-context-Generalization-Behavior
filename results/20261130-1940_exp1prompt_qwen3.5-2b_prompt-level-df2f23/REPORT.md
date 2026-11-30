# Experiment 1, prompt level: Qwen/Qwen3.5-2B

**EXPLORATORY (T-025): not a pre-specified test; the layer is the one with the highest within-m rho on the same data.**

Behavior runs: `results/20261130-0425_exp1_qwen3.5-2b_main-val`; neutral cache `/repo/data/cache/qwen3.5-2b/neutral_bafed9d107e9`; LLM outcome: `margin`; 83616 prompts in 1742 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories. Permutation null, 95th percentile, for the demo prototype: 0.005 within m, 0.005 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.227 |    0.197 |     0.252 |             0.182 |         0.157 |          0.206 |
| nearest shown exemplar       |          0.219 |    0.19  |     0.242 |             0.163 |         0.142 |          0.183 |
| whole-category centroid      |          0.129 |    0.097 |     0.161 |             0.104 |         0.078 |          0.133 |
| related (same superordinate) |         -0.092 |   -0.121 |    -0.058 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.033 |   -0.077 |     0.006 |            -0.028 |        -0.055 |         -0     |
| query token count            |          0.034 |    0.008 |     0.062 |             0.03  |         0.004 |          0.062 |

Partial rho within m: demo prototype given the category centroid 0.190; category centroid given the demo prototype -0.029.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.95, LLM 0.70, same answer 0.69 (independent: 0.68); m = 4: learner 0.97, LLM 0.92, same answer 0.90 (independent: 0.89).

Whole-category centroid: m = 2: learner 0.99, LLM 0.70, same answer 0.70 (independent: 0.70); m = 4: learner 0.99, LLM 0.92, same answer 0.91 (independent: 0.91).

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
  "null_95pct_within_m": 0.005092356808370842,
  "null_95pct_within_task": 0.005417293224570933,
  "partial_proto_given_centroid": 0.190098854541075,
  "partial_centroid_given_proto": -0.02904972137652125
}
```

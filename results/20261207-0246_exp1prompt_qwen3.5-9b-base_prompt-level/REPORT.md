# Experiment 1, prompt level: Qwen/Qwen3.5-9B-Base

Layer fixed in advance (results/20261130-1939_exp1prompt_qwen3.5-9b-base_prompt-level-ea899d); secondary analysis.

Behavior runs: `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9`; neutral cache `data/cache/qwen3.5-9b-base/neutral_bafed9d107e9`; LLM outcome: `margin`; 89280 prompts in 1860 tasks.

## Spearman rho with the LLM margin at layer 7

Within m: across all prompts with the same m. Within task: among the prompts of one (pair, direction, m), which differ only in the demos and query drawn. 95% CIs from a bootstrap over categories (the inference to use). Permutation null, 95th percentile, for the demo prototype: 0.005 within m (prompts shuffled: too narrow, since prompts share categories; a reference only), 0.005 within task.

| predictor                    |   rho_within_m |   ci_low |   ci_high |   rho_within_task |   task_ci_low |   task_ci_high |
|:-----------------------------|---------------:|---------:|----------:|------------------:|--------------:|---------------:|
| prototype of the shown demos |          0.209 |    0.175 |     0.246 |             0.17  |         0.138 |          0.202 |
| nearest shown exemplar       |          0.186 |    0.151 |     0.22  |             0.137 |         0.107 |          0.166 |
| whole-category centroid      |          0.088 |    0.048 |     0.129 |             0.081 |         0.052 |          0.11  |
| related (same superordinate) |         -0.088 |   -0.14  |    -0.037 |           nan     |       nan     |        nan     |
| Zipf frequency, query        |         -0.029 |   -0.074 |     0.013 |            -0.021 |        -0.048 |          0.006 |
| query token count            |          0.04  |    0.006 |     0.074 |             0.013 |        -0.008 |          0.035 |

Partial rho within m: demo prototype given the category centroid 0.197; category centroid given the demo prototype -0.052.

## The learners' own answers

Prototype of the shown demos: m = 2: learner 0.93, LLM 0.69, same answer 0.68 (independent: 0.66); m = 4: learner 0.97, LLM 0.96, same answer 0.94 (independent: 0.94).

Whole-category centroid: m = 2: learner 0.99, LLM 0.69, same answer 0.69 (independent: 0.69); m = 4: learner 0.99, LLM 0.96, same answer 0.95 (independent: 0.95).

![by layer](exp1_prompt_level.png)

```json
{
  "exploratory": false,
  "outcome": "margin",
  "selected_layer": 7,
  "layer_source": "results/20261130-1939_exp1prompt_qwen3.5-9b-base_prompt-level-ea899d",
  "n_layers_states": 33,
  "n_prompts": 89280,
  "n_tasks": 1860,
  "null_95pct_within_m": 0.005426335181270327,
  "null_95pct_within_task": 0.005319382081038487,
  "partial_proto_given_centroid": 0.1973643557298905,
  "partial_centroid_given_proto": -0.05209353088736634
}
```

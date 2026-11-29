# Experiment 1: demo-order effects (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-026): designed after seeing the val behavior; learner and theory layers selected on the same data.**

Behavior: `results/20261110-1811_exp1_qwen3.5-2b-base_prelim-val` (val, 27872 prompts, 1742 tasks). Learner margins: `results/20261110-2003_exp1prompt_qwen3.5-2b-base_prompt-level` (layer 7). Theory error: `results/20261110-1836_exp1_qwen3.5-2b-base_prelim-soft` (layer 16). 95% CIs: bootstrap over categories.

Label sequence = demo labels in order, 1 = the query's correct label. Pattern: alternating (switches at every demo), blocked (one switch), other. Pattern answer: whether the correct label continues an alternating or blocked sequence.

## 1. Accuracy by demo order

Share of prompts per pattern:

|   m |   alternating |   blocked |   other |
|----:|--------------:|----------:|--------:|
|   2 |         0.335 |     0.332 |   0.333 |
|   4 |         0.031 |     0.03  |   0.939 |

Prompts per task at m = 2, by pattern (orders are drawn at random, so the mix differs between tasks):

| index   |   alternating |   blocked |   other |
|:--------|--------------:|----------:|--------:|
| mean    |           5.4 |       5.3 |     5.3 |
| min     |           1   |       0   |     1   |
| max     |          12   |      10   |    10   |

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.047 |  2493 |    0.026 |     0.072 |
|   2 | alternating | continues        |      0.993 |  2493 |    0.986 |     0.998 |
|   2 | blocked     | breaks           |      0.621 |  2473 |    0.576 |     0.671 |
|   2 | blocked     | continues        |      0.784 |  2473 |    0.738 |     0.827 |
|   2 | other       | none             |      0.616 |  4948 |    0.593 |     0.641 |
|   4 | alternating | breaks           |      0.224 |   201 |    0.113 |     0.339 |
|   4 | alternating | continues        |      1     |   201 |    1     |     1     |
|   4 | blocked     | breaks           |      0.378 |   193 |    0.256 |     0.526 |
|   4 | blocked     | continues        |      0.995 |   193 |    0.973 |     1     |
|   4 | other       | none             |      0.878 | 12204 |    0.854 |     0.9   |

### Easy contrasts (midterm feedback): animate vs inanimate pairs

| pair_type            |   m |   accuracy |    n |   ci_low |   ci_high | pattern_answer   |
|:---------------------|----:|-----------:|-----:|---------:|----------:|:-----------------|
| animate vs inanimate |   2 |      0.628 | 4800 |    0.61  |     0.647 | all              |
| animate vs inanimate |   2 |      0.341 | 1606 |    0.293 |     0.387 | breaks           |
| animate vs inanimate |   2 |      0.905 | 1606 |    0.86  |     0.944 | continues        |
| animate vs inanimate |   2 |      0.639 | 1588 |    0.606 |     0.679 | none             |
| animate vs inanimate |   4 |      0.881 | 4416 |    0.853 |     0.903 | all              |
| animate vs inanimate |   4 |      0.411 |  151 |    0.268 |     0.594 | breaks           |
| animate vs inanimate |   4 |      1     |  151 |    1     |     1     | continues        |
| animate vs inanimate |   4 |      0.894 | 4114 |    0.868 |     0.917 | none             |
| other unrelated      |   2 |      0.613 | 7040 |    0.592 |     0.637 | all              |
| other unrelated      |   2 |      0.344 | 2345 |    0.304 |     0.386 | breaks           |
| other unrelated      |   2 |      0.886 | 2345 |    0.853 |     0.916 | continues        |
| other unrelated      |   2 |      0.61  | 2350 |    0.58  |     0.642 | none             |
| other unrelated      |   4 |      0.873 | 6016 |    0.842 |     0.899 | all              |
| other unrelated      |   4 |      0.238 |  164 |    0.111 |     0.363 | breaks           |
| other unrelated      |   4 |      1     |  164 |    1     |     1     | continues        |
| other unrelated      |   4 |      0.888 | 5688 |    0.858 |     0.913 | none             |
| related              |   2 |      0.586 | 3040 |    0.565 |     0.61  | all              |
| related              |   2 |      0.294 | 1015 |    0.239 |     0.349 | breaks           |
| related              |   2 |      0.87  | 1015 |    0.833 |     0.906 | continues        |
| related              |   2 |      0.594 | 1010 |    0.555 |     0.629 | none             |
| related              |   4 |      0.816 | 2560 |    0.77  |     0.851 | all              |
| related              |   4 |      0.215 |   79 |    0.076 |     0.398 | breaks           |
| related              |   4 |      0.987 |   79 |    0.923 |     1     | continues        |
| related              |   4 |      0.83  | 2402 |    0.782 |     0.866 | none             |

## 2. The gap: LLM vs prototype learner vs theory

Prototype accuracy: the nearest-prototype learner on the prompt's own demos in neutral reps (sign of `proto_margin`). Theory accuracy: 1 - Eq. 1 error of the prompt's task.

|   m | pattern_answer   |   llm_accuracy |   prototype_accuracy |   theory_accuracy |     n |
|----:|:-----------------|---------------:|---------------------:|------------------:|------:|
|   2 | breaks           |          0.333 |                0.96  |             0.897 |  4966 |
|   2 | continues        |          0.889 |                0.963 |             0.897 |  4966 |
|   2 | none             |          0.616 |                0.953 |             0.897 |  4948 |
|   4 | breaks           |          0.299 |                0.985 |             0.953 |   394 |
|   4 | continues        |          0.997 |                0.99  |             0.956 |   394 |
|   4 | none             |          0.878 |                0.98  |             0.956 | 12204 |
|   2 | all              |          0.613 |                0.958 |             0.897 | 14880 |
|   4 | all              |          0.864 |                0.98  |             0.956 | 12992 |

## 3. Predicting the LLM's margin per prompt

Linear models, out-of-fold over 5 folds of category pairs. Base = m and the correct label; order = one column per (m, label sequence); geometry = prototype, nearest-exemplar and category-centroid margins; interactions = each margin x pattern. Answer agreement = how often the sign of the prediction matches whether the LLM was right (majority baseline: {2: 0.6126344086021506, 4: 0.8644550492610837}).

| features         |    r2 |   answer_agreement |   r2_m2 |   answer_agreement_m2 |   r2_m4 |   answer_agreement_m4 |
|:-----------------|------:|-------------------:|--------:|----------------------:|--------:|----------------------:|
| base             | 0.23  |              0.722 |   0.061 |                 0.597 |   0.118 |                 0.864 |
| order            | 0.581 |              0.822 |   0.602 |                 0.769 |   0.429 |                 0.882 |
| geometry         | 0.248 |              0.734 |   0.062 |                 0.62  |   0.155 |                 0.864 |
| order + geometry | 0.599 |              0.827 |   0.602 |                 0.776 |   0.469 |                 0.885 |
| order x geometry | 0.602 |              0.829 |   0.602 |                 0.779 |   0.473 |                 0.886 |

R^2 gains (category-bootstrap 95% CI): order: +0.352 [+0.316, +0.396] (order + geometry vs geometry); geometry: +0.019 [+0.012, +0.026] (order + geometry vs order); geometry alone: +0.017 [+0.010, +0.025] (geometry vs base); interactions: +0.002 [+0.000, +0.004] (order x geometry vs order + geometry).

Spearman rho of the LLM margin with each learner margin, within m and pattern:

|   m | pattern     |     n |   rho_proto_margin |   rho_centroid_margin |   rho_exemplar_margin |
|----:|:------------|------:|-------------------:|----------------------:|----------------------:|
|   2 | alternating |  4986 |              0.046 |                 0.019 |                 0.03  |
|   2 | blocked     |  4946 |              0.114 |                 0.05  |                 0.099 |
|   2 | other       |  4948 |              0.09  |                 0.026 |                 0.093 |
|   4 | alternating |   402 |              0.045 |                 0.033 |                 0.071 |
|   4 | blocked     |   386 |              0.095 |                 0.073 |                 0.045 |
|   4 | other       | 12204 |              0.216 |                 0.122 |                 0.208 |

## 4. Theory vs task error, raw and order-adjusted

Order-adjusted soft_error: each prompt's value minus the mean over prompts with the same m and label sequence in other category pairs (plus the mean at that m). Primary statistic as in D-016 (Spearman rho within m with Eq. 1 error); ceiling = sqrt of the split-half reliability.

| measure        |   rho |   ci_low |   ci_high |   null_95pct |   rho_m2 |   rho_m4 |   reliability |   rho_ceiling |   split_half_m2 |   split_half_m4 |
|:---------------|------:|---------:|----------:|-------------:|---------:|---------:|--------------:|--------------:|----------------:|----------------:|
| raw            | 0.247 |    0.127 |     0.361 |        0.039 |    0.142 |    0.368 |         0.447 |         0.669 |           0.215 |           0.372 |
| order-adjusted | 0.272 |    0.134 |     0.408 |        0.04  |    0.171 |    0.388 |         0.606 |         0.778 |           0.339 |           0.544 |

Raw: rho = 0.247 [0.127, 0.361], ceiling 0.669. Order-adjusted: rho = 0.272 [0.134, 0.408], ceiling 0.778.

![order](exp1_order.png)


# Experiment 1: demo-order effects (Qwen/Qwen3.5-9B-Base)

**EXPLORATORY (T-026): designed after seeing the val behavior; learner and theory layers selected on the same data.**

Behavior: `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9` (test, 89280 prompts, 1860 tasks). Learner margins: `results/20261207-0246_exp1prompt_qwen3.5-9b-base_prompt-level` (layer 7). Theory error: `results/20261207-0229_exp1_qwen3.5-9b-base_analysis-9b` (layer 20). 95% CIs: bootstrap over categories.

Label sequence = demo labels in order, 1 = the query's correct label. Pattern: alternating (switches at every demo), blocked (one switch), other. Pattern answer: whether the correct label continues an alternating or blocked sequence.

## 1. Accuracy by demo order

Share of prompts per pattern:

|   m |   alternating |   blocked |   other |
|----:|--------------:|----------:|--------:|
|   2 |         0.333 |     0.333 |   0.333 |
|   4 |       nan     |   nan     |   1     |

Prompts per task at m = 2, by pattern (orders are drawn at random, so the mix differs between tasks):

| index   |   alternating |   blocked |   other |
|:--------|--------------:|----------:|--------:|
| mean    |            16 |        16 |      16 |
| min     |            16 |        16 |      16 |
| max     |            16 |        16 |      16 |

|   m | pattern     | pattern_answer   |   accuracy |     n |   ci_low |   ci_high |
|----:|:------------|:-----------------|-----------:|------:|---------:|----------:|
|   2 | alternating | breaks           |      0.551 |  7440 |    0.518 |     0.586 |
|   2 | alternating | continues        |      0.797 |  7440 |    0.77  |     0.824 |
|   2 | blocked     | breaks           |      0.47  |  7440 |    0.429 |     0.512 |
|   2 | blocked     | continues        |      0.933 |  7440 |    0.914 |     0.953 |
|   2 | other       | none             |      0.693 | 14880 |    0.667 |     0.719 |
|   4 | other       | none             |      0.96  | 44640 |    0.949 |     0.969 |

Order effect at m = 2 (accuracy when the answer continues an alternating or blocked sequence minus when it breaks one; D-023 P2): +0.355, one-sided within-task permutation p = 0.0010 (29760 prompts).

### Easy contrasts (midterm feedback): animate vs inanimate pairs

| pair_type            |   m |   accuracy |     n |   ci_low |   ci_high | pattern_answer   |
|:---------------------|----:|-----------:|------:|---------:|----------:|:-----------------|
| animate vs inanimate |   2 |      0.688 | 14400 |    0.656 |     0.716 | all              |
| animate vs inanimate |   2 |      0.514 |  4800 |    0.462 |     0.556 | breaks           |
| animate vs inanimate |   2 |      0.866 |  4800 |    0.844 |     0.89  | continues        |
| animate vs inanimate |   2 |      0.685 |  4800 |    0.654 |     0.715 | none             |
| animate vs inanimate |   4 |      0.965 | 14400 |    0.949 |     0.977 | all              |
| animate vs inanimate |   4 |      0.965 | 14400 |    0.949 |     0.977 | none             |
| other unrelated      |   2 |      0.697 | 21120 |    0.674 |     0.722 | all              |
| other unrelated      |   2 |      0.516 |  7040 |    0.482 |     0.555 | breaks           |
| other unrelated      |   2 |      0.871 |  7040 |    0.855 |     0.887 | continues        |
| other unrelated      |   2 |      0.704 |  7040 |    0.674 |     0.735 | none             |
| other unrelated      |   4 |      0.971 | 21120 |    0.961 |     0.979 | all              |
| other unrelated      |   4 |      0.971 | 21120 |    0.961 |     0.979 | none             |
| related              |   2 |      0.673 |  9120 |    0.638 |     0.704 | all              |
| related              |   2 |      0.491 |  3040 |    0.439 |     0.543 | breaks           |
| related              |   2 |      0.849 |  3040 |    0.823 |     0.872 | continues        |
| related              |   2 |      0.678 |  3040 |    0.634 |     0.716 | none             |
| related              |   4 |      0.926 |  9120 |    0.895 |     0.949 | all              |
| related              |   4 |      0.926 |  9120 |    0.895 |     0.949 | none             |

## 2. The gap: LLM vs prototype learner vs theory

Prototype accuracy: the nearest-prototype learner on the prompt's own demos in neutral reps (sign of `proto_margin`). Theory accuracy: 1 - Eq. 1 error of the prompt's task.

|   m | pattern_answer   |   llm_accuracy |   prototype_accuracy |   theory_accuracy |     n |
|----:|:-----------------|---------------:|---------------------:|------------------:|------:|
|   2 | breaks           |          0.51  |                0.933 |             0.908 | 14880 |
|   2 | continues        |          0.865 |                0.937 |             0.908 | 14880 |
|   2 | none             |          0.693 |                0.933 |             0.908 | 14880 |
|   4 | none             |          0.96  |                0.973 |             0.962 | 44640 |
|   2 | all              |          0.689 |                0.934 |             0.908 | 44640 |
|   4 | all              |          0.96  |                0.973 |             0.962 | 44640 |

## 3. Predicting the LLM's margin per prompt

Linear models, out-of-fold over 5 folds of category pairs. Base = m and the correct label; order = one column per (m, label sequence); geometry = prototype, nearest-exemplar and category-centroid margins; interactions = each margin x pattern. Answer agreement = how often the sign of the prediction matches whether the LLM was right (majority baseline: {2: 0.6894489247311828, 4: 0.9597894265232975}).

| features         |    r2 |   answer_agreement |   r2_m2 |   answer_agreement_m2 |   r2_m4 |   answer_agreement_m4 |
|:-----------------|------:|-------------------:|--------:|----------------------:|--------:|----------------------:|
| base             | 0.405 |              0.851 |   0.132 |                 0.743 |   0.094 |                  0.96 |
| order            | 0.494 |              0.864 |   0.358 |                 0.768 |   0.165 |                  0.96 |
| geometry         | 0.442 |              0.845 |   0.143 |                 0.731 |   0.179 |                  0.96 |
| order + geometry | 0.531 |              0.862 |   0.369 |                 0.763 |   0.251 |                  0.96 |
| order x geometry | 0.534 |              0.858 |   0.369 |                 0.756 |   0.256 |                  0.96 |

R^2 gains (category-bootstrap 95% CI): order: +0.089 [+0.077, +0.102] (order + geometry vs geometry); geometry: +0.037 [+0.025, +0.051] (order + geometry vs order); geometry alone: +0.037 [+0.025, +0.051] (geometry vs base); interactions: +0.002 [+0.001, +0.004] (order x geometry vs order + geometry).

Spearman rho of the LLM margin with each learner margin, within m and pattern:

|   m | pattern     |     n |   rho_proto_margin |   rho_centroid_margin |   rho_exemplar_margin |
|----:|:------------|------:|-------------------:|----------------------:|----------------------:|
|   2 | alternating | 14880 |              0.144 |                 0.049 |                 0.131 |
|   2 | blocked     | 14880 |              0.138 |                 0.03  |                 0.127 |
|   2 | other       | 14880 |              0.141 |                 0.055 |                 0.131 |
|   4 | other       | 44640 |              0.282 |                 0.133 |                 0.248 |

## 4. Theory vs task error, raw and order-adjusted

Order-adjusted soft_error: each prompt's value minus the mean over prompts with the same m and label sequence in other category pairs (plus the mean at that m). Primary statistic as in D-016 (Spearman rho within m with Eq. 1 error); ceiling = sqrt of the split-half reliability.

| measure        |   rho |   ci_low |   ci_high |   null_95pct |   rho_m2 |   rho_m4 |   reliability |   rho_ceiling |   split_half_m2 |   split_half_m4 |
|:---------------|------:|---------:|----------:|-------------:|---------:|---------:|--------------:|--------------:|----------------:|----------------:|
| raw            | 0.405 |    0.26  |      0.53 |        0.138 |    0.321 |     0.49 |         0.862 |         0.928 |           0.684 |           0.83  |
| order-adjusted | 0.405 |    0.261 |      0.53 |        0.139 |    0.321 |     0.49 |         0.862 |         0.928 |           0.685 |           0.831 |

Raw: rho = 0.405 [0.260, 0.530], ceiling 0.928. Order-adjusted: rho = 0.405 [0.261, 0.530], ceiling 0.928.

![order](exp1_order.png)


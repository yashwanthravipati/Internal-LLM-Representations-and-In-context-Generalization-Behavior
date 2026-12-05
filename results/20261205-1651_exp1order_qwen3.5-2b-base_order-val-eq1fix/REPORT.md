# Experiment 1: demo-order effects (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-026): designed after seeing the val behavior; learner and theory layers selected on the same data.**

Behavior: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (val, 83616 prompts, 1742 tasks). Learner margins: `results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level` (layer 7). Theory error: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (layer 13). 95% CIs: bootstrap over categories.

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
|   2 | alternating | breaks           |      0.252 |  7440 |    0.224 |     0.284 |
|   2 | alternating | continues        |      0.866 |  7440 |    0.849 |     0.884 |
|   2 | blocked     | breaks           |      0.426 |  7440 |    0.402 |     0.451 |
|   2 | blocked     | continues        |      0.86  |  7440 |    0.837 |     0.883 |
|   2 | other       | none             |      0.622 | 14880 |    0.601 |     0.649 |
|   4 | other       | none             |      0.879 | 38976 |    0.855 |     0.901 |

Order effect at m = 2 (accuracy when the answer continues an alternating or blocked sequence minus when it breaks one; D-023 P2): +0.524, one-sided within-task permutation p = 0.0010 (29760 prompts).

### Easy contrasts (midterm feedback): animate vs inanimate pairs

| pair_type            |   m |   accuracy |     n |   ci_low |   ci_high | pattern_answer   |
|:---------------------|----:|-----------:|------:|---------:|----------:|:-----------------|
| animate vs inanimate |   2 |      0.616 | 14400 |    0.598 |     0.633 | all              |
| animate vs inanimate |   2 |      0.344 |  4800 |    0.322 |     0.37  | breaks           |
| animate vs inanimate |   2 |      0.871 |  4800 |    0.843 |     0.894 | continues        |
| animate vs inanimate |   2 |      0.632 |  4800 |    0.606 |     0.658 | none             |
| animate vs inanimate |   4 |      0.892 | 13248 |    0.867 |     0.915 | all              |
| animate vs inanimate |   4 |      0.892 | 13248 |    0.867 |     0.915 | none             |
| other unrelated      |   2 |      0.615 | 21120 |    0.596 |     0.639 | all              |
| other unrelated      |   2 |      0.354 |  7040 |    0.328 |     0.382 | breaks           |
| other unrelated      |   2 |      0.864 |  7040 |    0.846 |     0.881 | continues        |
| other unrelated      |   2 |      0.627 |  7040 |    0.602 |     0.661 | none             |
| other unrelated      |   4 |      0.89  | 18048 |    0.861 |     0.915 | all              |
| other unrelated      |   4 |      0.89  | 18048 |    0.861 |     0.915 | none             |
| related              |   2 |      0.579 |  9120 |    0.56  |     0.603 | all              |
| related              |   2 |      0.294 |  3040 |    0.27  |     0.323 | breaks           |
| related              |   2 |      0.848 |  3040 |    0.823 |     0.872 | continues        |
| related              |   2 |      0.595 |  3040 |    0.564 |     0.631 | none             |
| related              |   4 |      0.832 |  7680 |    0.794 |     0.865 | all              |
| related              |   4 |      0.832 |  7680 |    0.794 |     0.865 | none             |

## 2. The gap: LLM vs prototype learner vs theory

Prototype accuracy: the nearest-prototype learner on the prompt's own demos in neutral reps (sign of `proto_margin`). Theory accuracy: 1 - Eq. 1 error of the prompt's task.

|   m | pattern_answer   |   llm_accuracy |   prototype_accuracy |   theory_accuracy |     n |
|----:|:-----------------|---------------:|---------------------:|------------------:|------:|
|   2 | breaks           |          0.339 |                0.958 |             0.911 | 14880 |
|   2 | continues        |          0.863 |                0.956 |             0.911 | 14880 |
|   2 | none             |          0.622 |                0.958 |             0.911 | 14880 |
|   4 | none             |          0.879 |                0.978 |             0.958 | 38976 |
|   2 | all              |          0.608 |                0.957 |             0.911 | 44640 |
|   4 | all              |          0.879 |                0.978 |             0.958 | 38976 |

## 3. Predicting the LLM's margin per prompt

Linear models, out-of-fold over 5 folds of category pairs. Base = m and the correct label; order = one column per (m, label sequence); geometry = prototype, nearest-exemplar and category-centroid margins; interactions = each margin x pattern. Answer agreement = how often the sign of the prediction matches whether the LLM was right (majority baseline: {2: 0.6078629032258065, 4: 0.8791820607553367}).

| features         |    r2 |   answer_agreement |   r2_m2 |   answer_agreement_m2 |   r2_m4 |   answer_agreement_m4 |
|:-----------------|------:|-------------------:|--------:|----------------------:|--------:|----------------------:|
| base             | 0.263 |              0.756 |   0.145 |                 0.649 |   0.206 |                 0.879 |
| order            | 0.454 |              0.793 |   0.457 |                 0.718 |   0.266 |                 0.879 |
| geometry         | 0.289 |              0.764 |   0.153 |                 0.663 |   0.268 |                 0.88  |
| order + geometry | 0.479 |              0.813 |   0.464 |                 0.752 |   0.328 |                 0.882 |
| order x geometry | 0.48  |              0.813 |   0.464 |                 0.753 |   0.331 |                 0.882 |

R^2 gains (category-bootstrap 95% CI): order: +0.190 [+0.174, +0.212] (order + geometry vs geometry); geometry: +0.025 [+0.018, +0.032] (order + geometry vs order); geometry alone: +0.025 [+0.018, +0.032] (geometry vs base); interactions: +0.001 [+0.000, +0.002] (order x geometry vs order + geometry).

Spearman rho of the LLM margin with each learner margin, within m and pattern:

|   m | pattern     |     n |   rho_proto_margin |   rho_centroid_margin |   rho_exemplar_margin |
|----:|:------------|------:|-------------------:|----------------------:|----------------------:|
|   2 | alternating | 14880 |              0.077 |                 0.026 |                 0.073 |
|   2 | blocked     | 14880 |              0.11  |                 0.051 |                 0.1   |
|   2 | other       | 14880 |              0.107 |                 0.041 |                 0.091 |
|   4 | other       | 38976 |              0.24  |                 0.144 |                 0.223 |

## 4. Theory vs task error, raw and order-adjusted

Order-adjusted soft_error: each prompt's value minus the mean over prompts with the same m and label sequence in other category pairs (plus the mean at that m). Primary statistic as in D-016 (Spearman rho within m with Eq. 1 error); ceiling = sqrt of the split-half reliability.

| measure        |   rho |   ci_low |   ci_high |   null_95pct |   rho_m2 |   rho_m4 |   reliability |   rho_ceiling |   split_half_m2 |   split_half_m4 |
|:---------------|------:|---------:|----------:|-------------:|---------:|---------:|--------------:|--------------:|----------------:|----------------:|
| raw            | 0.388 |    0.237 |     0.506 |        0.123 |    0.342 |    0.441 |         0.806 |         0.898 |           0.572 |           0.793 |
| order-adjusted | 0.388 |    0.237 |     0.507 |        0.123 |    0.343 |    0.441 |         0.807 |         0.898 |           0.573 |           0.794 |

Raw: rho = 0.388 [0.237, 0.506], ceiling 0.898. Order-adjusted: rho = 0.388 [0.237, 0.507], ceiling 0.898.

![order](exp1_order.png)


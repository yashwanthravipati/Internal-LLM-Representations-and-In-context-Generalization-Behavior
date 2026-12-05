# Experiment 1: demo-order effects (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-026): designed after seeing the val behavior; learner and theory layers selected on the same data.**

Behavior: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (test, 89280 prompts, 1860 tasks). Learner margins: `results/20261130-1726_exp1prompt_qwen3.5-2b-base_prompt-level-cfc547` (layer 7). Theory error: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (layer 13). 95% CIs: bootstrap over categories.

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
|   2 | alternating | breaks           |      0.235 |  7440 |    0.21  |     0.26  |
|   2 | alternating | continues        |      0.882 |  7440 |    0.864 |     0.898 |
|   2 | blocked     | breaks           |      0.422 |  7440 |    0.395 |     0.45  |
|   2 | blocked     | continues        |      0.865 |  7440 |    0.838 |     0.89  |
|   2 | other       | none             |      0.622 | 14880 |    0.602 |     0.642 |
|   4 | other       | none             |      0.882 | 44640 |    0.86  |     0.902 |

Order effect at m = 2 (accuracy when the answer continues an alternating or blocked sequence minus when it breaks one; D-023 P2): +0.545, one-sided within-task permutation p = 0.0010 (29760 prompts).

### Easy contrasts (midterm feedback): animate vs inanimate pairs

| pair_type            |   m |   accuracy |     n |   ci_low |   ci_high | pattern_answer   |
|:---------------------|----:|-----------:|------:|---------:|----------:|:-----------------|
| animate vs inanimate |   2 |      0.611 | 14400 |    0.593 |     0.628 | all              |
| animate vs inanimate |   2 |      0.337 |  4800 |    0.316 |     0.357 | breaks           |
| animate vs inanimate |   2 |      0.875 |  4800 |    0.838 |     0.903 | continues        |
| animate vs inanimate |   2 |      0.621 |  4800 |    0.596 |     0.644 | none             |
| animate vs inanimate |   4 |      0.891 | 14400 |    0.865 |     0.913 | all              |
| animate vs inanimate |   4 |      0.891 | 14400 |    0.865 |     0.913 | none             |
| other unrelated      |   2 |      0.616 | 21120 |    0.598 |     0.633 | all              |
| other unrelated      |   2 |      0.337 |  7040 |    0.313 |     0.36  | breaks           |
| other unrelated      |   2 |      0.879 |  7040 |    0.861 |     0.897 | continues        |
| other unrelated      |   2 |      0.632 |  7040 |    0.608 |     0.658 | none             |
| other unrelated      |   4 |      0.896 | 21120 |    0.872 |     0.92  | all              |
| other unrelated      |   4 |      0.896 | 21120 |    0.872 |     0.92  | none             |
| related              |   2 |      0.586 |  9120 |    0.565 |     0.604 | all              |
| related              |   2 |      0.295 |  3040 |    0.268 |     0.322 | breaks           |
| related              |   2 |      0.861 |  3040 |    0.841 |     0.88  | continues        |
| related              |   2 |      0.601 |  3040 |    0.565 |     0.63  | none             |
| related              |   4 |      0.835 |  9120 |    0.8   |     0.867 | all              |
| related              |   4 |      0.835 |  9120 |    0.8   |     0.867 | none             |

## 2. The gap: LLM vs prototype learner vs theory

Prototype accuracy: the nearest-prototype learner on the prompt's own demos in neutral reps (sign of `proto_margin`). Theory accuracy: 1 - Eq. 1 error of the prompt's task.

|   m | pattern_answer   |   llm_accuracy |   prototype_accuracy |   theory_accuracy |     n |
|----:|:-----------------|---------------:|---------------------:|------------------:|------:|
|   2 | breaks           |          0.328 |                0.955 |             0.911 | 14880 |
|   2 | continues        |          0.874 |                0.957 |             0.911 | 14880 |
|   2 | none             |          0.622 |                0.957 |             0.911 | 14880 |
|   4 | none             |          0.882 |                0.979 |             0.961 | 44640 |
|   2 | all              |          0.608 |                0.956 |             0.911 | 44640 |
|   4 | all              |          0.882 |                0.979 |             0.961 | 44640 |

## 3. Predicting the LLM's margin per prompt

Linear models, out-of-fold over 5 folds of category pairs. Base = m and the correct label; order = one column per (m, label sequence); geometry = prototype, nearest-exemplar and category-centroid margins; interactions = each margin x pattern. Answer agreement = how often the sign of the prediction matches whether the LLM was right (majority baseline: {2: 0.6081541218637992, 4: 0.8818996415770609}).

| features         |    r2 |   answer_agreement |   r2_m2 |   answer_agreement_m2 |   r2_m4 |   answer_agreement_m4 |
|:-----------------|------:|-------------------:|--------:|----------------------:|--------:|----------------------:|
| base             | 0.252 |              0.766 |   0.138 |                 0.649 |   0.172 |                 0.882 |
| order            | 0.441 |              0.808 |   0.465 |                 0.734 |   0.229 |                 0.882 |
| geometry         | 0.279 |              0.771 |   0.142 |                 0.659 |   0.24  |                 0.882 |
| order + geometry | 0.468 |              0.821 |   0.469 |                 0.758 |   0.298 |                 0.883 |
| order x geometry | 0.47  |              0.819 |   0.47  |                 0.754 |   0.303 |                 0.884 |

R^2 gains (category-bootstrap 95% CI): order: +0.189 [+0.171, +0.209] (order + geometry vs geometry); geometry: +0.028 [+0.021, +0.035] (order + geometry vs order); geometry alone: +0.027 [+0.020, +0.034] (geometry vs base); interactions: +0.002 [+0.001, +0.003] (order x geometry vs order + geometry).

Spearman rho of the LLM margin with each learner margin, within m and pattern:

|   m | pattern     |     n |   rho_proto_margin |   rho_centroid_margin |   rho_exemplar_margin |
|----:|:------------|------:|-------------------:|----------------------:|----------------------:|
|   2 | alternating | 14880 |              0.061 |                 0.018 |                 0.049 |
|   2 | blocked     | 14880 |              0.1   |                 0.034 |                 0.098 |
|   2 | other       | 14880 |              0.102 |                 0.017 |                 0.084 |
|   4 | other       | 44640 |              0.254 |                 0.139 |                 0.246 |

## 4. Theory vs task error, raw and order-adjusted

Order-adjusted soft_error: each prompt's value minus the mean over prompts with the same m and label sequence in other category pairs (plus the mean at that m). Primary statistic as in D-016 (Spearman rho within m with Eq. 1 error); ceiling = sqrt of the split-half reliability.

| measure        |   rho |   ci_low |   ci_high |   null_95pct |   rho_m2 |   rho_m4 |   reliability |   rho_ceiling |   split_half_m2 |   split_half_m4 |
|:---------------|------:|---------:|----------:|-------------:|---------:|---------:|--------------:|--------------:|----------------:|----------------:|
| raw            | 0.398 |    0.236 |     0.522 |        0.124 |     0.32 |    0.476 |         0.764 |         0.874 |           0.465 |           0.772 |
| order-adjusted | 0.398 |    0.236 |     0.522 |        0.124 |     0.32 |    0.476 |         0.765 |         0.874 |           0.465 |           0.773 |

Raw: rho = 0.398 [0.236, 0.522], ceiling 0.874. Order-adjusted: rho = 0.398 [0.236, 0.522], ceiling 0.874.

![order](exp1_order.png)


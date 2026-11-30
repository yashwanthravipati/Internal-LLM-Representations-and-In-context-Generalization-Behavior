# Experiment 1: learners on in-context states (Qwen/Qwen3.5-2B-Base)

State fixed in advance (results/20261130-0442_exp1incontext_qwen3.5-2b-base_incontext-d43a26); secondary analysis.

Behavior and states: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; 89280 prompts; demo states saved: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]. Reported state: 8.

## Predicting the LLM margin (out of fold, folds = category pairs)

| features                    |    r2 |   answer_agreement |
|:----------------------------|------:|-------------------:|
| base                        | 0.252 |              0.766 |
| order                       | 0.441 |              0.808 |
| in-context geometry         | 0.312 |              0.778 |
| order + in-context geometry | 0.468 |              0.819 |
| neutral geometry            | 0.279 |              0.771 |
| order + neutral geometry    | 0.468 |              0.821 |

R^2 gains (category-bootstrap 95% CI): in-context geometry over order: +0.028 [+0.021, +0.034]; in-context over neutral geometry (with order): +0.000 [-0.003, +0.003].

## First demo at token 0 (attention sink)

18.5% of prompts have their first demo item at token 0. Within-m rho with the LLM margin, at the reported state:

|           |   first_demo_at_token0 |   first_demo_after_token0 |
|:----------|-----------------------:|--------------------------:|
| prototype |                  0.044 |                     0.208 |
| exemplar  |                  0.2   |                     0.215 |
| gcm_1     |                  0.058 |                     0.153 |
| gcm_4     |                  0.099 |                     0.176 |
| recency_2 |                  0.153 |                     0.239 |

## Learners vs the LLM, by m and pattern answer

|   m | pattern_answer   | learner   |     n |   learner_accuracy |   llm_accuracy |   same_answer_as_llm |
|----:|:-----------------|:----------|------:|-------------------:|---------------:|---------------------:|
|   2 | breaks           | prototype | 14880 |              0.788 |          0.328 |                0.373 |
|   2 | breaks           | exemplar  | 14880 |              0.817 |          0.328 |                0.376 |
|   2 | breaks           | gcm_1     | 14880 |              0.731 |          0.328 |                0.378 |
|   2 | breaks           | gcm_4     | 14880 |              0.748 |          0.328 |                0.378 |
|   2 | breaks           | recency_2 | 14880 |              0.805 |          0.328 |                0.373 |
|   2 | continues        | prototype | 14880 |              0.866 |          0.874 |                0.771 |
|   2 | continues        | exemplar  | 14880 |              0.944 |          0.874 |                0.835 |
|   2 | continues        | gcm_1     | 14880 |              0.833 |          0.874 |                0.745 |
|   2 | continues        | gcm_4     | 14880 |              0.876 |          0.874 |                0.783 |
|   2 | continues        | recency_2 | 14880 |              0.894 |          0.874 |                0.795 |
|   2 | none             | prototype | 14880 |              0.874 |          0.622 |                0.603 |
|   2 | none             | exemplar  | 14880 |              0.935 |          0.622 |                0.611 |
|   2 | none             | gcm_1     | 14880 |              0.847 |          0.622 |                0.596 |
|   2 | none             | gcm_4     | 14880 |              0.894 |          0.622 |                0.604 |
|   2 | none             | recency_2 | 14880 |              0.924 |          0.622 |                0.614 |
|   4 | none             | prototype | 44640 |              0.898 |          0.882 |                0.813 |
|   4 | none             | exemplar  | 44640 |              0.974 |          0.882 |                0.872 |
|   4 | none             | gcm_1     | 44640 |              0.887 |          0.882 |                0.809 |
|   4 | none             | gcm_4     | 44640 |              0.966 |          0.882 |                0.869 |
|   4 | none             | recency_2 | 44640 |              0.986 |          0.882 |                0.879 |

## By state

|   state |   depth |   r2_geometry |   r2_order_geometry |   rho_within_m_prototype |   accuracy_prototype |   rho_within_m_exemplar |   accuracy_exemplar |   rho_within_m_gcm_1 |   accuracy_gcm_1 |   rho_within_m_gcm_4 |   accuracy_gcm_4 |   rho_within_m_recency_2 |   accuracy_recency_2 |   r2_order |
|--------:|--------:|--------------:|--------------------:|-------------------------:|---------------------:|------------------------:|--------------------:|---------------------:|-----------------:|---------------------:|-----------------:|-------------------------:|---------------------:|-----------:|
|       8 |  33.333 |         0.312 |               0.468 |                    0.132 |                 0.87 |                   0.213 |               0.937 |                0.084 |            0.845 |                 0.15 |            0.903 |                    0.211 |                 0.93 |      0.441 |

![in context](exp1_incontext.png)


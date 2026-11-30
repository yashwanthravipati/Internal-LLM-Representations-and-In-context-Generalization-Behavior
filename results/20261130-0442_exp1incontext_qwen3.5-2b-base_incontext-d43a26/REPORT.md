# Experiment 1: learners on in-context states (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (T-027): the state is chosen on the same data.**

Behavior and states: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; 83616 prompts; demo states saved: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]. Reported state: 8 (best out-of-fold R^2 of order + in-context margins for the LLM margin).

## Predicting the LLM margin (out of fold, folds = category pairs)

| features                    |    r2 |   answer_agreement |
|:----------------------------|------:|-------------------:|
| base                        | 0.263 |              0.756 |
| order                       | 0.454 |              0.793 |
| in-context geometry         | 0.327 |              0.77  |
| order + in-context geometry | 0.482 |              0.812 |
| neutral geometry            | 0.289 |              0.764 |
| order + neutral geometry    | 0.479 |              0.813 |

R^2 gains (category-bootstrap 95% CI): in-context geometry over order: +0.028 [+0.019, +0.037]; in-context over neutral geometry (with order): +0.003 [-0.003, +0.010].

## First demo at token 0 (attention sink)

16.1% of prompts have their first demo item at token 0. Within-m rho with the LLM margin, at the reported state:

|           |   first_demo_at_token0 |   first_demo_after_token0 |
|:----------|-----------------------:|--------------------------:|
| prototype |                  0.05  |                     0.213 |
| exemplar  |                  0.186 |                     0.215 |
| gcm_1     |                  0.066 |                     0.152 |
| gcm_4     |                  0.097 |                     0.177 |
| recency_2 |                  0.153 |                     0.245 |

## Learners vs the LLM, by m and pattern answer

|   m | pattern_answer   | learner   |     n |   learner_accuracy |   llm_accuracy |   same_answer_as_llm |
|----:|:-----------------|:----------|------:|-------------------:|---------------:|---------------------:|
|   2 | breaks           | prototype | 14880 |              0.804 |          0.339 |                0.385 |
|   2 | breaks           | exemplar  | 14880 |              0.831 |          0.339 |                0.385 |
|   2 | breaks           | gcm_1     | 14880 |              0.746 |          0.339 |                0.39  |
|   2 | breaks           | gcm_4     | 14880 |              0.76  |          0.339 |                0.388 |
|   2 | breaks           | recency_2 | 14880 |              0.822 |          0.339 |                0.386 |
|   2 | continues        | prototype | 14880 |              0.883 |          0.863 |                0.776 |
|   2 | continues        | exemplar  | 14880 |              0.95  |          0.863 |                0.829 |
|   2 | continues        | gcm_1     | 14880 |              0.851 |          0.863 |                0.751 |
|   2 | continues        | gcm_4     | 14880 |              0.889 |          0.863 |                0.783 |
|   2 | continues        | recency_2 | 14880 |              0.905 |          0.863 |                0.793 |
|   2 | none             | prototype | 14880 |              0.891 |          0.622 |                0.612 |
|   2 | none             | exemplar  | 14880 |              0.944 |          0.622 |                0.611 |
|   2 | none             | gcm_1     | 14880 |              0.866 |          0.622 |                0.603 |
|   2 | none             | gcm_4     | 14880 |              0.908 |          0.622 |                0.609 |
|   2 | none             | recency_2 | 14880 |              0.937 |          0.622 |                0.613 |
|   4 | none             | prototype | 38976 |              0.909 |          0.879 |                0.819 |
|   4 | none             | exemplar  | 38976 |              0.975 |          0.879 |                0.871 |
|   4 | none             | gcm_1     | 38976 |              0.896 |          0.879 |                0.813 |
|   4 | none             | gcm_4     | 38976 |              0.972 |          0.879 |                0.87  |
|   4 | none             | recency_2 | 38976 |              0.985 |          0.879 |                0.877 |

## By state

|   state |   depth |   r2_geometry |   r2_order_geometry |   rho_within_m_prototype |   accuracy_prototype |   rho_within_m_exemplar |   accuracy_exemplar |   rho_within_m_gcm_1 |   accuracy_gcm_1 |   rho_within_m_gcm_4 |   accuracy_gcm_4 |   rho_within_m_recency_2 |   accuracy_recency_2 |   r2_order |
|--------:|--------:|--------------:|--------------------:|-------------------------:|---------------------:|------------------------:|--------------------:|---------------------:|-----------------:|---------------------:|-----------------:|-------------------------:|---------------------:|-----------:|
|       0 |   0     |         0.268 |               0.454 |                    0.012 |                0.56  |                   0.003 |               0.535 |                0.003 |            0.539 |                0.003 |            0.54  |                    0.058 |                0.54  |      0.454 |
|       4 |  16.667 |         0.294 |               0.476 |                    0.143 |                0.957 |                   0.13  |               0.937 |                0.099 |            0.921 |                0.11  |            0.932 |                    0.171 |                0.953 |      0.454 |
|       8 |  33.333 |         0.327 |               0.482 |                    0.147 |                0.882 |                   0.211 |               0.939 |                0.094 |            0.856 |                0.152 |            0.908 |                    0.219 |                0.933 |      0.454 |
|      12 |  50     |         0.329 |               0.481 |                    0.164 |                0.872 |                   0.196 |               0.905 |                0.093 |            0.806 |                0.149 |            0.862 |                    0.226 |                0.914 |      0.454 |
|      16 |  66.667 |         0.313 |               0.477 |                    0.159 |                0.893 |                   0.128 |               0.865 |                0.073 |            0.828 |                0.097 |            0.849 |                    0.176 |                0.889 |      0.454 |
|      20 |  83.333 |         0.303 |               0.473 |                    0.104 |                0.853 |                   0.103 |               0.842 |                0.023 |            0.784 |                0.055 |            0.817 |                    0.13  |                0.851 |      0.454 |
|      24 | 100     |         0.307 |               0.467 |                    0.081 |                0.737 |                   0.068 |               0.764 |                0.014 |            0.683 |                0.06  |            0.747 |                    0.1   |                0.777 |      0.454 |

![in context](exp1_incontext.png)


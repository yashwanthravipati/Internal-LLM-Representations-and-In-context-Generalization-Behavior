# Experiment 1: where the theory-model gap comes from (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY: designed after the test results were seen.** Split val; behavior `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (83616 prompts). Theory: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (layer 13). Prototype learner on each prompt's own demos: `results/20261130-0424_exp1prompt_qwen3.5-2b-base_prompt-level` (layer 7). Decoder: `results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8`, states {'decision': 20, 'query_item': 16} (selected on these data). 95% CIs: bootstrap over categories (1000 draws).

Error rates (1 - accuracy) per cell. Theory gap = LLM error - Eq. 1 error; share = the cell's part of the m-level gap (prompt-weighted).

|   m | pattern_answer   |     n |   llm_error |   llm_soft_error |   theory_error |   prototype_error |   decoder_error_decision |   decoder_error_query_item |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |   share_of_gap_ci_low |   share_of_gap_ci_high |
|----:|:-----------------|------:|------------:|-----------------:|---------------:|------------------:|-------------------------:|---------------------------:|-------------:|--------------------:|---------------------:|---------------:|----------------------:|-----------------------:|
|   2 | all              | 44640 |       0.392 |            0.437 |          0.089 |             0.043 |                    0.106 |                      0.124 |        0.303 |               0.284 |                0.322 |          1     |                 1     |                  1     |
|   2 | breaks           | 14880 |       0.661 |            0.594 |          0.089 |             0.042 |                    0.118 |                      0.149 |        0.573 |               0.55  |                0.593 |          0.629 |                 0.608 |                  0.652 |
|   2 | continues        | 14880 |       0.137 |            0.277 |          0.089 |             0.044 |                    0.087 |                      0.108 |        0.048 |               0.027 |                0.069 |          0.053 |                 0.032 |                  0.073 |
|   2 | none             | 14880 |       0.378 |            0.441 |          0.089 |             0.042 |                    0.113 |                      0.115 |        0.289 |               0.267 |                0.312 |          0.318 |                 0.306 |                  0.327 |
|   4 | all              | 38976 |       0.121 |            0.283 |          0.042 |             0.022 |                    0.034 |                      0.062 |        0.079 |               0.061 |                0.097 |          1     |                 1     |                  1     |
|   4 | none             | 38976 |       0.121 |            0.283 |          0.042 |             0.022 |                    0.034 |                      0.062 |        0.079 |               0.061 |                0.097 |          1     |                 1     |                  1     |

Headlines:

- m = 2: LLM error 0.392 [0.374, 0.408], theory 0.089, gap 0.303 [0.284, 0.322].
  - continues: LLM 0.137, decoder at the answer position 0.087; gap 0.048 [0.027, 0.069], share of the m = 2 gap 0.053 [0.032, 0.073].
  - breaks: LLM 0.661, decoder at the answer position 0.118; gap 0.573 [0.550, 0.593], share of the m = 2 gap 0.629 [0.608, 0.652].
  - none: LLM 0.378, decoder at the answer position 0.113; gap 0.289 [0.267, 0.312], share of the m = 2 gap 0.318 [0.306, 0.327].
- m = 4: LLM error 0.121 [0.099, 0.145], theory 0.042, gap 0.079 [0.061, 0.097].
  - none: LLM 0.121, decoder at the answer position 0.034; gap 0.079 [0.061, 0.097], share of the m = 4 gap 1.000 [1.000, 1.000].

Reading the shares: they split the m-level gap by cell (prompt-weighted). They are an accounting split, not a causal one: prompts with no simple label pattern have a gap close to the m-level gap on their own, while the order effect mostly moves errors between the continues and breaks cells. The error here is hard (1 - accuracy), as Eq. 1's error is; with the soft error the shares differ.

## By label sequence (m = 2; 1 = the correct label)

|   seq | pattern     | pattern_answer   |   llm_error |   theory_error |   decoder_error_decision |   decoder_error_query_item |    n |   m |
|------:|:------------|:-----------------|------------:|---------------:|-------------------------:|---------------------------:|-----:|----:|
|  0011 | blocked     | continues        |       0.14  |          0.089 |                    0.048 |                      0.079 | 7440 |   2 |
|  0101 | alternating | breaks           |       0.748 |          0.089 |                    0.101 |                      0.125 | 7440 |   2 |
|  0110 | other       | none             |       0.387 |          0.089 |                    0.148 |                      0.113 | 7440 |   2 |
|  1001 | other       | none             |       0.369 |          0.089 |                    0.077 |                      0.116 | 7440 |   2 |
|  1010 | alternating | continues        |       0.134 |          0.089 |                    0.126 |                      0.138 | 7440 |   2 |
|  1100 | blocked     | breaks           |       0.574 |          0.089 |                    0.136 |                      0.174 | 7440 |   2 |

## By pair type (easy contrasts: animate vs inanimate)

| pair_type            |   m | pattern_answer   |     n |   llm_error |   theory_error |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |
|:---------------------|----:|:-----------------|------:|------------:|---------------:|-------------:|--------------------:|---------------------:|---------------:|
| animate vs inanimate |   2 | all              | 14400 |       0.384 |          0.074 |        0.311 |               0.289 |                0.33  |          1     |
| animate vs inanimate |   2 | breaks           |  4800 |       0.656 |          0.074 |        0.583 |               0.551 |                0.608 |          0.625 |
| animate vs inanimate |   2 | continues        |  4800 |       0.129 |          0.074 |        0.056 |               0.028 |                0.079 |          0.06  |
| animate vs inanimate |   2 | none             |  4800 |       0.368 |          0.074 |        0.294 |               0.269 |                0.319 |          0.315 |
| animate vs inanimate |   4 | all              | 13248 |       0.108 |          0.029 |        0.079 |               0.062 |                0.098 |          1     |
| animate vs inanimate |   4 | none             | 13248 |       0.108 |          0.029 |        0.079 |               0.062 |                0.098 |          1     |
| other unrelated      |   2 | all              | 21120 |       0.385 |          0.068 |        0.317 |               0.3   |                0.336 |          1     |
| other unrelated      |   2 | breaks           |  7040 |       0.646 |          0.068 |        0.578 |               0.556 |                0.605 |          0.607 |
| other unrelated      |   2 | continues        |  7040 |       0.136 |          0.068 |        0.068 |               0.046 |                0.09  |          0.072 |
| other unrelated      |   2 | none             |  7040 |       0.373 |          0.068 |        0.306 |               0.282 |                0.328 |          0.321 |
| other unrelated      |   4 | all              | 18048 |       0.11  |          0.028 |        0.082 |               0.062 |                0.105 |          1     |
| other unrelated      |   4 | none             | 18048 |       0.11  |          0.028 |        0.082 |               0.062 |                0.105 |          1     |
| related              |   2 | all              |  9120 |       0.421 |          0.162 |        0.259 |               0.226 |                0.296 |          1     |
| related              |   2 | breaks           |  3040 |       0.706 |          0.162 |        0.544 |               0.505 |                0.583 |          0.699 |
| related              |   2 | continues        |  3040 |       0.152 |          0.162 |       -0.009 |              -0.053 |                0.031 |         -0.012 |
| related              |   2 | none             |  3040 |       0.405 |          0.162 |        0.243 |               0.208 |                0.282 |          0.312 |
| related              |   4 | all              |  7680 |       0.168 |          0.099 |        0.069 |               0.038 |                0.101 |          1     |
| related              |   4 | none             |  7680 |       0.168 |          0.099 |        0.069 |               0.038 |                0.101 |          1     |

![gap](exp1_gap.png)


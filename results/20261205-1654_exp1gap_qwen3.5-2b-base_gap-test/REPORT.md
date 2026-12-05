# Experiment 1: where the theory-model gap comes from (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY: designed after the test results were seen.** Split test; behavior `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (89280 prompts). Theory: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix` (layer 13). Prototype learner on each prompt's own demos: `results/20261130-1726_exp1prompt_qwen3.5-2b-base_prompt-level-cfc547` (layer 7). Decoder: `results/20261130-1726_readoutalign_qwen3.5-2b-base_ridge-all-c8f273`, states {'decision': 20, 'query_item': 16} (results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8). 95% CIs: bootstrap over categories (1000 draws).

Error rates (1 - accuracy) per cell. Theory gap = LLM error - Eq. 1 error; share = the cell's part of the m-level gap (prompt-weighted).

|   m | pattern_answer   |     n |   llm_error |   llm_soft_error |   theory_error |   prototype_error |   decoder_error_decision |   decoder_error_query_item |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |   share_of_gap_ci_low |   share_of_gap_ci_high |
|----:|:-----------------|------:|------------:|-----------------:|---------------:|------------------:|-------------------------:|---------------------------:|-------------:|--------------------:|---------------------:|---------------:|----------------------:|-----------------------:|
|   2 | all              | 44640 |       0.392 |            0.437 |          0.089 |             0.044 |                    0.117 |                      0.134 |        0.303 |               0.286 |                0.319 |          1     |                 1     |                  1     |
|   2 | breaks           | 14880 |       0.672 |            0.598 |          0.089 |             0.045 |                    0.134 |                      0.161 |        0.583 |               0.561 |                0.604 |          0.641 |                 0.618 |                  0.665 |
|   2 | continues        | 14880 |       0.126 |            0.273 |          0.089 |             0.043 |                    0.094 |                      0.113 |        0.038 |               0.018 |                0.057 |          0.041 |                 0.02  |                  0.06  |
|   2 | none             | 14880 |       0.378 |            0.441 |          0.089 |             0.043 |                    0.124 |                      0.129 |        0.289 |               0.268 |                0.31  |          0.318 |                 0.308 |                  0.328 |
|   4 | all              | 44640 |       0.118 |            0.282 |          0.039 |             0.021 |                    0.032 |                      0.069 |        0.079 |               0.063 |                0.097 |          1     |                 1     |                  1     |
|   4 | none             | 44640 |       0.118 |            0.282 |          0.039 |             0.021 |                    0.032 |                      0.069 |        0.079 |               0.063 |                0.097 |          1     |                 1     |                  1     |

Headlines:

- m = 2: LLM error 0.392 [0.378, 0.407], theory 0.089, gap 0.303 [0.286, 0.319].
  - continues: LLM 0.126, decoder at the answer position 0.094; gap 0.038 [0.018, 0.057], share of the m = 2 gap 0.041 [0.020, 0.060].
  - breaks: LLM 0.672, decoder at the answer position 0.134; gap 0.583 [0.561, 0.604], share of the m = 2 gap 0.641 [0.618, 0.665].
  - none: LLM 0.378, decoder at the answer position 0.124; gap 0.289 [0.268, 0.310], share of the m = 2 gap 0.318 [0.308, 0.328].
- m = 4: LLM error 0.118 [0.098, 0.140], theory 0.039, gap 0.079 [0.063, 0.097].
  - none: LLM 0.118, decoder at the answer position 0.032; gap 0.079 [0.063, 0.097], share of the m = 4 gap 1.000 [1.000, 1.000].

Reading the shares: they split the m-level gap by cell (prompt-weighted). They are an accounting split, not a causal one: prompts with no simple label pattern have a gap close to the m-level gap on their own, while the order effect mostly moves errors between the continues and breaks cells. The error here is hard (1 - accuracy), as Eq. 1's error is; with the soft error the shares differ.

## By label sequence (m = 2; 1 = the correct label)

|   seq | pattern     | pattern_answer   |   llm_error |   theory_error |   decoder_error_decision |   decoder_error_query_item |    n |   m |
|------:|:------------|:-----------------|------------:|---------------:|-------------------------:|---------------------------:|-----:|----:|
|  0011 | blocked     | continues        |       0.135 |          0.089 |                    0.053 |                      0.084 | 7440 |   2 |
|  0101 | alternating | breaks           |       0.765 |          0.089 |                    0.118 |                      0.142 | 7440 |   2 |
|  0110 | other       | none             |       0.386 |          0.089 |                    0.153 |                      0.121 | 7440 |   2 |
|  1001 | other       | none             |       0.369 |          0.089 |                    0.094 |                      0.137 | 7440 |   2 |
|  1010 | alternating | continues        |       0.118 |          0.089 |                    0.136 |                      0.141 | 7440 |   2 |
|  1100 | blocked     | breaks           |       0.578 |          0.089 |                    0.15  |                      0.18  | 7440 |   2 |

## By pair type (easy contrasts: animate vs inanimate)

| pair_type            |   m | pattern_answer   |     n |   llm_error |   theory_error |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |
|:---------------------|----:|:-----------------|------:|------------:|---------------:|-------------:|--------------------:|---------------------:|---------------:|
| animate vs inanimate |   2 | all              | 14400 |       0.389 |          0.074 |        0.315 |               0.294 |                0.334 |          1     |
| animate vs inanimate |   2 | breaks           |  4800 |       0.663 |          0.074 |        0.589 |               0.559 |                0.616 |          0.623 |
| animate vs inanimate |   2 | continues        |  4800 |       0.125 |          0.074 |        0.052 |               0.025 |                0.079 |          0.054 |
| animate vs inanimate |   2 | none             |  4800 |       0.379 |          0.074 |        0.305 |               0.278 |                0.33  |          0.323 |
| animate vs inanimate |   4 | all              | 14400 |       0.109 |          0.027 |        0.082 |               0.06  |                0.106 |          1     |
| animate vs inanimate |   4 | none             | 14400 |       0.109 |          0.027 |        0.082 |               0.06  |                0.106 |          1     |
| other unrelated      |   2 | all              | 21120 |       0.384 |          0.068 |        0.316 |               0.298 |                0.335 |          1     |
| other unrelated      |   2 | breaks           |  7040 |       0.663 |          0.068 |        0.595 |               0.571 |                0.623 |          0.627 |
| other unrelated      |   2 | continues        |  7040 |       0.121 |          0.068 |        0.054 |               0.034 |                0.072 |          0.057 |
| other unrelated      |   2 | none             |  7040 |       0.368 |          0.068 |        0.3   |               0.278 |                0.322 |          0.316 |
| other unrelated      |   4 | all              | 21120 |       0.104 |          0.025 |        0.079 |               0.061 |                0.099 |          1     |
| other unrelated      |   4 | none             | 21120 |       0.104 |          0.025 |        0.079 |               0.061 |                0.099 |          1     |
| related              |   2 | all              |  9120 |       0.414 |          0.162 |        0.253 |               0.221 |                0.281 |          1     |
| related              |   2 | breaks           |  3040 |       0.705 |          0.162 |        0.543 |               0.51  |                0.57  |          0.716 |
| related              |   2 | continues        |  3040 |       0.139 |          0.162 |       -0.022 |              -0.062 |                0.014 |         -0.029 |
| related              |   2 | none             |  3040 |       0.399 |          0.162 |        0.237 |               0.2   |                0.275 |          0.313 |
| related              |   4 | all              |  9120 |       0.165 |          0.091 |        0.075 |               0.046 |                0.104 |          1     |
| related              |   4 | none             |  9120 |       0.165 |          0.091 |        0.075 |               0.046 |                0.104 |          1     |

![gap](exp1_gap.png)


# Experiment 1: where the theory-model gap comes from (Qwen/Qwen3.5-9B-Base)

**EXPLORATORY: designed after the test results were seen.** Split test; behavior `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9` (89280 prompts). Theory: `results/20261207-0229_exp1_qwen3.5-9b-base_analysis-9b` (layer 20). Prototype learner on each prompt's own demos: `results/20261207-0246_exp1prompt_qwen3.5-9b-base_prompt-level` (layer 7). Decoder: `results/20261207-1422_readoutalign_qwen3.5-9b-base_ridge-all-03588b`, states {'decision': 24, 'query_item': 20} (results/20261207-0759_readoutalign_qwen3.5-9b-base_ridge-all-3966a7). 95% CIs: bootstrap over categories (1000 draws).

Error rates (1 - accuracy) per cell. Theory gap = LLM error - Eq. 1 error; share = the cell's part of the m-level gap (prompt-weighted).

|   m | pattern_answer   |     n |   llm_error |   llm_soft_error |   theory_error |   prototype_error |   decoder_error_decision |   decoder_error_query_item |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |   share_of_gap_ci_low |   share_of_gap_ci_high |
|----:|:-----------------|------:|------------:|-----------------:|---------------:|------------------:|-------------------------:|---------------------------:|-------------:|--------------------:|---------------------:|---------------:|----------------------:|-----------------------:|
|   2 | all              | 44640 |       0.311 |            0.401 |          0.092 |             0.066 |                    0.064 |                      0.101 |        0.218 |               0.193 |                0.242 |          1     |                 1     |                  1     |
|   2 | breaks           | 14880 |       0.49  |            0.487 |          0.092 |             0.067 |                    0.066 |                      0.109 |        0.397 |               0.362 |                0.431 |          0.607 |                 0.581 |                  0.638 |
|   2 | continues        | 14880 |       0.135 |            0.295 |          0.092 |             0.063 |                    0.053 |                      0.089 |        0.043 |               0.022 |                0.062 |          0.065 |                 0.037 |                  0.088 |
|   2 | none             | 14880 |       0.307 |            0.421 |          0.092 |             0.067 |                    0.073 |                      0.107 |        0.215 |               0.187 |                0.241 |          0.328 |                 0.313 |                  0.343 |
|   4 | all              | 44640 |       0.04  |            0.171 |          0.038 |             0.027 |                    0.011 |                      0.031 |        0.002 |              -0.008 |                0.013 |          1     |                 1     |                  1     |
|   4 | none             | 44640 |       0.04  |            0.171 |          0.038 |             0.027 |                    0.011 |                      0.031 |        0.002 |              -0.008 |                0.013 |          1     |                 1     |                  1     |

Headlines:

- m = 2: LLM error 0.311 [0.289, 0.332], theory 0.092, gap 0.218 [0.193, 0.242].
  - continues: LLM 0.135, decoder at the answer position 0.053; gap 0.043 [0.022, 0.062], share of the m = 2 gap 0.065 [0.037, 0.088].
  - breaks: LLM 0.490, decoder at the answer position 0.066; gap 0.397 [0.362, 0.431], share of the m = 2 gap 0.607 [0.581, 0.638].
  - none: LLM 0.307, decoder at the answer position 0.073; gap 0.215 [0.187, 0.241], share of the m = 2 gap 0.328 [0.313, 0.343].
- m = 4: LLM error 0.040 [0.031, 0.051], theory 0.038, gap 0.002 [-0.008, 0.013].
  - none: LLM 0.040, decoder at the answer position 0.011; gap 0.002 [-0.008, 0.013], share of the m = 4 gap 1.000 [1.000, 1.000].

Reading the shares: they split the m-level gap by cell (prompt-weighted). They are an accounting split, not a causal one: prompts with no simple label pattern have a gap close to the m-level gap on their own, while the order effect mostly moves errors between the continues and breaks cells. The error here is hard (1 - accuracy), as Eq. 1's error is; with the soft error the shares differ.

## By label sequence (m = 2; 1 = the correct label)

|   seq | pattern     | pattern_answer   |   llm_error |   theory_error |   decoder_error_decision |   decoder_error_query_item |    n |   m |
|------:|:------------|:-----------------|------------:|---------------:|-------------------------:|---------------------------:|-----:|----:|
|  0011 | blocked     | continues        |       0.067 |          0.092 |                    0.039 |                      0.06  | 7440 |   2 |
|  0101 | alternating | breaks           |       0.449 |          0.092 |                    0.067 |                      0.08  | 7440 |   2 |
|  0110 | other       | none             |       0.268 |          0.092 |                    0.084 |                      0.146 | 7440 |   2 |
|  1001 | other       | none             |       0.346 |          0.092 |                    0.061 |                      0.067 | 7440 |   2 |
|  1010 | alternating | continues        |       0.203 |          0.092 |                    0.067 |                      0.118 | 7440 |   2 |
|  1100 | blocked     | breaks           |       0.53  |          0.092 |                    0.064 |                      0.138 | 7440 |   2 |

## By pair type (easy contrasts: animate vs inanimate)

| pair_type            |   m | pattern_answer   |     n |   llm_error |   theory_error |   theory_gap |   theory_gap_ci_low |   theory_gap_ci_high |   share_of_gap |
|:---------------------|----:|:-----------------|------:|------------:|---------------:|-------------:|--------------------:|---------------------:|---------------:|
| animate vs inanimate |   2 | all              | 14400 |       0.312 |          0.078 |        0.233 |               0.203 |                0.265 |          1     |
| animate vs inanimate |   2 | breaks           |  4800 |       0.486 |          0.078 |        0.408 |               0.36  |                0.459 |          0.583 |
| animate vs inanimate |   2 | continues        |  4800 |       0.134 |          0.078 |        0.056 |               0.037 |                0.075 |          0.079 |
| animate vs inanimate |   2 | none             |  4800 |       0.315 |          0.078 |        0.236 |               0.205 |                0.27  |          0.338 |
| animate vs inanimate |   4 | all              | 14400 |       0.035 |          0.027 |        0.008 |              -0.006 |                0.023 |          1     |
| animate vs inanimate |   4 | none             | 14400 |       0.035 |          0.027 |        0.008 |              -0.006 |                0.023 |          1     |
| other unrelated      |   2 | all              | 21120 |       0.303 |          0.071 |        0.232 |               0.206 |                0.257 |          1     |
| other unrelated      |   2 | breaks           |  7040 |       0.484 |          0.071 |        0.413 |               0.374 |                0.448 |          0.593 |
| other unrelated      |   2 | continues        |  7040 |       0.129 |          0.071 |        0.058 |               0.037 |                0.08  |          0.083 |
| other unrelated      |   2 | none             |  7040 |       0.296 |          0.071 |        0.225 |               0.197 |                0.251 |          0.323 |
| other unrelated      |   4 | all              | 21120 |       0.029 |          0.023 |        0.006 |              -0.004 |                0.015 |          1     |
| other unrelated      |   4 | none             | 21120 |       0.029 |          0.023 |        0.006 |              -0.004 |                0.015 |          1     |
| related              |   2 | all              |  9120 |       0.327 |          0.165 |        0.163 |               0.13  |                0.203 |          1     |
| related              |   2 | breaks           |  3040 |       0.509 |          0.165 |        0.344 |               0.294 |                0.396 |          0.705 |
| related              |   2 | continues        |  3040 |       0.151 |          0.165 |       -0.013 |              -0.042 |                0.018 |         -0.027 |
| related              |   2 | none             |  3040 |       0.322 |          0.165 |        0.158 |               0.118 |                0.205 |          0.322 |
| related              |   4 | all              |  9120 |       0.074 |          0.089 |       -0.015 |              -0.036 |                0.012 |          1     |
| related              |   4 | none             |  9120 |       0.074 |          0.089 |       -0.015 |              -0.036 |                0.012 |          1     |

![gap](exp1_gap.png)


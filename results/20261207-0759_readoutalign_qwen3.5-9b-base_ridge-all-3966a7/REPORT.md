# Decoder vs model (exp1, Qwen/Qwen3.5-9B-Base)

**EXPLORATORY.** Out-of-fold linear decoder of which label is correct, `ridge`, trained on all prompts; source `results/20261130-0442_exp1_qwen3.5-9b-base_main-val-9a8c8c`; 83616 prompts. Strata: m x pattern answer (T-026).

## decision: best state 24

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.962 |          0.817 |                     0.161 |                     0.016 |
| m=2 breaks    | 14880 |              0.938 |          0.525 |                     0.428 |                     0.015 |
| m=2 continues | 14880 |              0.951 |          0.866 |                     0.117 |                     0.033 |
| m=2 none      | 14880 |              0.933 |          0.696 |                     0.266 |                     0.03  |
| m=4 none      | 38976 |              0.987 |          0.956 |                     0.036 |                     0.005 |

## query_item: best state 20

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.933 |          0.817 |                     0.156 |                     0.04  |
| m=2 breaks    | 14880 |              0.9   |          0.525 |                     0.409 |                     0.034 |
| m=2 continues | 14880 |              0.911 |          0.866 |                     0.112 |                     0.067 |
| m=2 none      | 14880 |              0.9   |          0.696 |                     0.261 |                     0.057 |
| m=4 none      | 38976 |              0.967 |          0.956 |                     0.037 |                     0.026 |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


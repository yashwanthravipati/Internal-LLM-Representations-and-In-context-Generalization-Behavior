# Decoder vs model (exp1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY.** Out-of-fold linear decoder of which label is correct, `ridge`, trained on all prompts; source `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; 83616 prompts. Strata: m x pattern answer (T-026).

## decision: best state 20

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.928 |          0.734 |                     0.226 |                     0.032 |
| m=2 breaks    | 14880 |              0.882 |          0.339 |                     0.568 |                     0.025 |
| m=2 continues | 14880 |              0.913 |          0.863 |                     0.115 |                     0.065 |
| m=2 none      | 14880 |              0.887 |          0.622 |                     0.313 |                     0.048 |
| m=4 none      | 38976 |              0.966 |          0.879 |                     0.104 |                     0.016 |

## query_item: best state 16

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.905 |          0.734 |                     0.226 |                     0.055 |
| m=2 breaks    | 14880 |              0.851 |          0.339 |                     0.557 |                     0.045 |
| m=2 continues | 14880 |              0.892 |          0.863 |                     0.115 |                     0.086 |
| m=2 none      | 14880 |              0.885 |          0.622 |                     0.327 |                     0.064 |
| m=4 none      | 38976 |              0.938 |          0.879 |                     0.103 |                     0.044 |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


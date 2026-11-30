# Decoder vs model (exp1, Qwen/Qwen3.5-2B-Base)

**EXPLORATORY.** Out-of-fold linear decoder of which label is correct, `ridge`, trained on other prompts; source `results/20261130-0339_exp1_qwen3.5-2b-base_main-val`; 83616 prompts. Strata: m x pattern answer (T-026).

## decision: best state 16

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.871 |          0.734 |                     0.195 |                     0.059 |
| m=2 breaks    | 14880 |              0.625 |          0.339 |                     0.406 |                     0.12  |
| m=2 continues | 14880 |              0.828 |          0.863 |                     0.092 |                     0.127 |
| m=2 none      | 14880 |              0.894 |          0.622 |                     0.319 |                     0.047 |
| m=4 none      | 38976 |              0.973 |          0.879 |                     0.107 |                     0.014 |

## query_item: best state 16

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 83616 |              0.891 |          0.734 |                     0.215 |                     0.059 |
| m=2 breaks    | 14880 |              0.77  |          0.339 |                     0.499 |                     0.067 |
| m=2 continues | 14880 |              0.873 |          0.863 |                     0.106 |                     0.096 |
| m=2 none      | 14880 |              0.891 |          0.622 |                     0.329 |                     0.06  |
| m=4 none      | 38976 |              0.943 |          0.879 |                     0.105 |                     0.041 |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


# Decoder vs model (exp1, Qwen/Qwen3.5-9B-Base)

States fixed in advance (results/20261207-0759_readoutalign_qwen3.5-9b-base_ridge-all-3966a7). Out-of-fold linear decoder of which label is correct, `ridge`, trained on all prompts; source `results/20261207-0547_exp1_qwen3.5-9b-base_main-test-db54d9`; 89280 prompts. Strata: m x pattern answer (T-026).

## decision: fixed state 24

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 89280 |              0.963 |          0.825 |                     0.154 |                     0.016 |
| m=2 breaks    | 14880 |              0.934 |          0.51  |                     0.439 |                     0.015 |
| m=2 continues | 14880 |              0.947 |          0.865 |                     0.119 |                     0.037 |
| m=2 none      | 14880 |              0.927 |          0.693 |                     0.267 |                     0.032 |
| m=4 none      | 44640 |              0.989 |          0.96  |                     0.033 |                     0.004 |

## query_item: fixed state 20

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 89280 |              0.934 |          0.825 |                     0.149 |                     0.04  |
| m=2 breaks    | 14880 |              0.891 |          0.51  |                     0.417 |                     0.036 |
| m=2 continues | 14880 |              0.911 |          0.865 |                     0.115 |                     0.069 |
| m=2 none      | 14880 |              0.893 |          0.693 |                     0.26  |                     0.059 |
| m=4 none      | 44640 |              0.969 |          0.96  |                     0.033 |                     0.025 |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


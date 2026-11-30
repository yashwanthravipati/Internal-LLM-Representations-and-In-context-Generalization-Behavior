# Decoder vs model (exp1, Qwen/Qwen3.5-2B-Base)

States fixed in advance (results/20261130-0441_readoutalign_qwen3.5-2b-base_ridge-all-e730d8). Out-of-fold linear decoder of which label is correct, `ridge`, trained on all prompts; source `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d`; 89280 prompts. Strata: m x pattern answer (T-026).

## decision: fixed state 20

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 89280 |              0.925 |          0.745 |                     0.213 |                     0.033 |
| m=2 breaks    | 14880 |              0.866 |          0.328 |                     0.565 |                     0.027 |
| m=2 continues | 14880 |              0.906 |          0.874 |                     0.104 |                     0.072 |
| m=2 none      | 14880 |              0.876 |          0.622 |                     0.309 |                     0.055 |
| m=4 none      | 44640 |              0.968 |          0.882 |                     0.101 |                     0.015 |

## query_item: fixed state 16

| stratum       |     n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------|------:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all           | 89280 |              0.899 |          0.745 |                     0.215 |                     0.061 |
| m=2 breaks    | 14880 |              0.839 |          0.328 |                     0.558 |                     0.047 |
| m=2 continues | 14880 |              0.887 |          0.874 |                     0.107 |                     0.093 |
| m=2 none      | 14880 |              0.871 |          0.622 |                     0.322 |                     0.073 |
| m=4 none      | 44640 |              0.931 |          0.882 |                     0.101 |                     0.051 |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


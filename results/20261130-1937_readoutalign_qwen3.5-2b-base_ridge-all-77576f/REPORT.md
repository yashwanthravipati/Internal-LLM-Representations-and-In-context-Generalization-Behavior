# Decoder vs model (exp2, Qwen/Qwen3.5-2B-Base)

States fixed in advance (results/20261130-0422_readoutalign_qwen3.5-2b-base_ridge-all). Out-of-fold linear decoder of which label is correct, `ridge`, trained on all prompts; source `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae`; 9216 prompts. Strata: condition x congruence.

## decision: fixed state 20

| stratum                   |    n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------------------|-----:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all                       | 9216 |              0.617 |          0.677 |                     0.13  |                     0.19  |
| explicit_rule congruent   | 1536 |              0.829 |          0.867 |                     0.059 |                     0.096 |
| explicit_rule incongruent | 1536 |              0.784 |          0.827 |                     0.068 |                     0.111 |
| main congruent            | 1536 |              0.597 |          0.688 |                     0.131 |                     0.221 |
| main incongruent          | 1536 |              0.609 |          0.675 |                     0.154 |                     0.22  |
| random_label congruent    | 1536 |              0.428 |          0.488 |                     0.188 |                     0.247 |
| random_label incongruent  | 1536 |              0.454 |          0.518 |                     0.179 |                     0.243 |

## query_item: fixed state 16

| stratum                   |    n |   decoder_accuracy |   llm_accuracy |   decoder_right_llm_wrong |   decoder_wrong_llm_right |
|:--------------------------|-----:|-------------------:|---------------:|--------------------------:|--------------------------:|
| all                       | 9216 |              0.509 |          0.677 |                     0.154 |                     0.322 |
| explicit_rule congruent   | 1536 |              0.551 |          0.867 |                     0.066 |                     0.382 |
| explicit_rule incongruent | 1536 |              0.533 |          0.827 |                     0.081 |                     0.376 |
| main congruent            | 1536 |              0.51  |          0.688 |                     0.151 |                     0.328 |
| main incongruent          | 1536 |              0.499 |          0.675 |                     0.15  |                     0.326 |
| random_label congruent    | 1536 |              0.484 |          0.488 |                     0.253 |                     0.257 |
| random_label incongruent  | 1536 |              0.476 |          0.518 |                     0.219 |                     0.26  |

Full profile: `profile.csv`.

![alignment](readout_alignment.png)


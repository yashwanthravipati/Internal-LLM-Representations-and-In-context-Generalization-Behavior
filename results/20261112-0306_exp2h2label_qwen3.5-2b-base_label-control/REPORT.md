# Experiment 2, H2 label control: Qwen/Qwen3.5-2B-Base

Source run `results/20261110-1822_exp2_qwen3.5-2b-base_main-val`. Window statistics as in D-021 (mean over the window's layers and over domain × cue × m groups; 95% CI: bootstrap over query items; `perm_p`: one-sided, main / random-label labels shuffled within groups), on the raw states and after subtracting, within each group and condition, the mean state of the prompts with the same predicted label. EXPLORATORY.

| position   | layers   | states                     | claim               |   estimate |   ci_low |   ci_high |   null_95 |   perm_p |   n_layers |
|:-----------|:---------|:---------------------------|:--------------------|-----------:|---------:|----------:|----------:|---------:|-----------:|
| decision   | 15-19    | raw                        | h2_delta_snr_cued   |     0.0336 |   0.0315 |    0.0451 |    0.0072 |   0.005  |          5 |
| decision   | 15-19    | raw                        | h2_delta_snr_uncued |     0.0175 |   0.0181 |    0.03   |    0.0085 |   0.005  |          5 |
| decision   | 15-19    | raw                        | h2_selectivity      |     0.0161 |   0.0088 |    0.0215 |    0.0109 |   0.01   |          5 |
| decision   | 15-19    | minus predicted-label mean | h2_delta_snr_cued   |     0.0371 |  -0.0111 |    0.066  |    0.0272 |   0.005  |          5 |
| decision   | 15-19    | minus predicted-label mean | h2_delta_snr_uncued |     0.0137 |  -0.0228 |    0.0486 |    0.0237 |   0.1642 |          5 |
| decision   | 15-19    | minus predicted-label mean | h2_selectivity      |     0.0235 |  -0.0343 |    0.0575 |    0.0331 |   0.1144 |          5 |

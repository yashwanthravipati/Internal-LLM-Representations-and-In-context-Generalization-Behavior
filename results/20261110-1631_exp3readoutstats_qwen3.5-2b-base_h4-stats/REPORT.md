# H4 rule readout: uncertainty (Qwen/Qwen3.5-2B-Base)

Readout = percentile rank of the cued minus the uncued attribute words, averaged over each window's layers per prompt. AUROC: correctness on incongruent queries, within domain × cued attribute × m, size-weighted. 95% CIs: bootstrap over query items (1000 draws). Windows from D-021; on val they are exploratory.

| lens       | position   | layers   | statistic                      |   estimate |   ci_low |   ci_high |
|:-----------|:-----------|:---------|:-------------------------------|-----------:|---------:|----------:|
| J-lens     | query_item | 5-14     | readout_main                   |    -0.0008 |  -0.0072 |    0.0048 |
| J-lens     | query_item | 5-14     | readout_random_label           |    -0.001  |  -0.0074 |    0.0046 |
| J-lens     | query_item | 5-14     | readout_explicit_rule          |     0.0066 |  -0.0008 |    0.013  |
| J-lens     | query_item | 5-14     | main_minus_random_label        |     0.0002 |  -0      |    0.0004 |
| J-lens     | query_item | 5-14     | explicit_minus_random_label    |     0.0076 |   0.0058 |    0.0097 |
| J-lens     | query_item | 5-14     | auroc_within_cell_main         |     0.478  |   0.4281 |    0.5255 |
| J-lens     | query_item | 5-14     | auroc_within_cell_random_label |     0.5057 |   0.4717 |    0.5401 |
| J-lens     | decision   | 15-19    | readout_main                   |     0.0005 |  -0.0046 |    0.0053 |
| J-lens     | decision   | 15-19    | readout_random_label           |     0.0019 |  -0.0031 |    0.0068 |
| J-lens     | decision   | 15-19    | readout_explicit_rule          |     0.1078 |   0.0943 |    0.1211 |
| J-lens     | decision   | 15-19    | main_minus_random_label        |    -0.0014 |  -0.0028 |    0      |
| J-lens     | decision   | 15-19    | explicit_minus_random_label    |     0.1059 |   0.0933 |    0.119  |
| J-lens     | decision   | 15-19    | auroc_within_cell_main         |     0.5408 |   0.4899 |    0.5866 |
| J-lens     | decision   | 15-19    | auroc_within_cell_random_label |     0.5047 |   0.4757 |    0.5324 |
| logit lens | query_item | 5-14     | readout_main                   |     0.0044 |  -0.0021 |    0.011  |
| logit lens | query_item | 5-14     | readout_random_label           |     0.0044 |  -0.0022 |    0.0109 |
| logit lens | query_item | 5-14     | readout_explicit_rule          |     0.0051 |  -0.0066 |    0.0167 |
| logit lens | query_item | 5-14     | main_minus_random_label        |     0      |  -0.0008 |    0.0009 |
| logit lens | query_item | 5-14     | explicit_minus_random_label    |     0.0007 |  -0.0088 |    0.0103 |
| logit lens | query_item | 5-14     | auroc_within_cell_main         |     0.5118 |   0.4594 |    0.5686 |
| logit lens | query_item | 5-14     | auroc_within_cell_random_label |     0.5186 |   0.483  |    0.5508 |
| logit lens | decision   | 15-19    | readout_main                   |    -0.004  |  -0.0153 |    0.0081 |
| logit lens | decision   | 15-19    | readout_random_label           |     0.0022 |  -0.0093 |    0.0143 |
| logit lens | decision   | 15-19    | readout_explicit_rule          |     0.1071 |   0.0884 |    0.1243 |
| logit lens | decision   | 15-19    | main_minus_random_label        |    -0.0062 |  -0.0094 |   -0.0031 |
| logit lens | decision   | 15-19    | explicit_minus_random_label    |     0.1049 |   0.0909 |    0.1184 |
| logit lens | decision   | 15-19    | auroc_within_cell_main         |     0.5478 |   0.5036 |    0.5846 |
| logit lens | decision   | 15-19    | auroc_within_cell_random_label |     0.5075 |   0.4776 |    0.539  |

Source runs: `results/20261110-1958_exp3readout_qwen3.5-2b-base_jlens`, `results/20261110-1958_exp3readout_qwen3.5-2b-base_logitlens`

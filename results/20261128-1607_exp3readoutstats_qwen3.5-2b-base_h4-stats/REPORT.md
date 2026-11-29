# H4 rule readout: uncertainty (Qwen/Qwen3.5-2B-Base)

Readout = percentile rank of the cued minus the uncued attribute words, averaged over each window's layers per prompt. AUROC: correctness on incongruent queries, within domain × cued attribute × m, size-weighted. 95% CIs: bootstrap over query items (1000 draws). Windows from D-021; on val they are exploratory.

| lens       | position   | layers   | statistic                      |   estimate |   ci_low |   ci_high |
|:-----------|:-----------|:---------|:-------------------------------|-----------:|---------:|----------:|
| J-lens     | query_item | 5-14     | readout_main                   |    -0.0009 |  -0.0073 |    0.0046 |
| J-lens     | query_item | 5-14     | readout_random_label           |    -0.0009 |  -0.0073 |    0.0046 |
| J-lens     | query_item | 5-14     | readout_explicit_rule          |     0.0052 |  -0.002  |    0.0113 |
| J-lens     | query_item | 5-14     | main_minus_random_label        |     0      |  -0.0002 |    0.0002 |
| J-lens     | query_item | 5-14     | explicit_minus_random_label    |     0.0061 |   0.0045 |    0.0079 |
| J-lens     | query_item | 5-14     | auroc_within_cell_main         |     0.4869 |   0.4386 |    0.5371 |
| J-lens     | query_item | 5-14     | auroc_within_cell_random_label |     0.506  |   0.4723 |    0.5402 |
| J-lens     | decision   | 15-19    | readout_main                   |     0.0005 |  -0.0039 |    0.0049 |
| J-lens     | decision   | 15-19    | readout_random_label           |     0.0016 |  -0.0026 |    0.0058 |
| J-lens     | decision   | 15-19    | readout_explicit_rule          |     0.0932 |   0.0802 |    0.1059 |
| J-lens     | decision   | 15-19    | main_minus_random_label        |    -0.001  |  -0.0025 |    0.0004 |
| J-lens     | decision   | 15-19    | explicit_minus_random_label    |     0.0916 |   0.0798 |    0.1033 |
| J-lens     | decision   | 15-19    | auroc_within_cell_main         |     0.5425 |   0.4913 |    0.5875 |
| J-lens     | decision   | 15-19    | auroc_within_cell_random_label |     0.5056 |   0.477  |    0.5337 |
| logit lens | query_item | 5-14     | readout_main                   |     0.0047 |  -0.002  |    0.0114 |
| logit lens | query_item | 5-14     | readout_random_label           |     0.0045 |  -0.0024 |    0.0112 |
| logit lens | query_item | 5-14     | readout_explicit_rule          |     0.0043 |  -0.0069 |    0.0157 |
| logit lens | query_item | 5-14     | main_minus_random_label        |     0.0002 |  -0.0006 |    0.0009 |
| logit lens | query_item | 5-14     | explicit_minus_random_label    |    -0.0003 |  -0.0094 |    0.0089 |
| logit lens | query_item | 5-14     | auroc_within_cell_main         |     0.5144 |   0.4602 |    0.5704 |
| logit lens | query_item | 5-14     | auroc_within_cell_random_label |     0.5204 |   0.4828 |    0.5534 |
| logit lens | decision   | 15-19    | readout_main                   |    -0.0036 |  -0.0143 |    0.0071 |
| logit lens | decision   | 15-19    | readout_random_label           |     0.002  |  -0.0084 |    0.0128 |
| logit lens | decision   | 15-19    | readout_explicit_rule          |     0.0585 |   0.0449 |    0.0715 |
| logit lens | decision   | 15-19    | main_minus_random_label        |    -0.0056 |  -0.0088 |   -0.0026 |
| logit lens | decision   | 15-19    | explicit_minus_random_label    |     0.0565 |   0.0476 |    0.065  |
| logit lens | decision   | 15-19    | auroc_within_cell_main         |     0.5419 |   0.4965 |    0.5814 |
| logit lens | decision   | 15-19    | auroc_within_cell_random_label |     0.5056 |   0.4737 |    0.5374 |

Source runs: `results/20261110-1958_exp3readout_qwen3.5-2b-base_jlens`, `results/20261110-1958_exp3readout_qwen3.5-2b-base_logitlens`

# H4 rule readout: uncertainty (Qwen/Qwen3.5-2B-Base)

Readout = percentile rank of the cued minus the uncued attribute words, averaged over each window's layers per prompt. AUROC: correctness on incongruent queries, within domain × cued attribute × m, size-weighted. 95% CIs: bootstrap over query items (1000 draws). Windows from D-021; on val they are exploratory.

| lens       | position   | layers   | statistic                      |   estimate |   ci_low |   ci_high |
|:-----------|:-----------|:---------|:-------------------------------|-----------:|---------:|----------:|
| J-lens     | query_item | 5-14     | readout_main                   |     0.0002 |  -0.0038 |    0.0041 |
| J-lens     | query_item | 5-14     | readout_random_label           |    -0.0002 |  -0.0042 |    0.0038 |
| J-lens     | query_item | 5-14     | readout_explicit_rule          |     0.0056 |   0.0012 |    0.0101 |
| J-lens     | query_item | 5-14     | main_minus_random_label        |     0.0003 |   0.0002 |    0.0005 |
| J-lens     | query_item | 5-14     | explicit_minus_random_label    |     0.0058 |   0.0045 |    0.0072 |
| J-lens     | query_item | 5-14     | auroc_within_cell_main         |     0.506  |   0.4654 |    0.5583 |
| J-lens     | query_item | 5-14     | auroc_within_cell_random_label |     0.5087 |   0.4727 |    0.5403 |
| J-lens     | decision   | 15-19    | readout_main                   |    -0.0004 |  -0.0048 |    0.0037 |
| J-lens     | decision   | 15-19    | readout_random_label           |    -0.0002 |  -0.0041 |    0.0037 |
| J-lens     | decision   | 15-19    | readout_explicit_rule          |     0.0959 |   0.0839 |    0.1078 |
| J-lens     | decision   | 15-19    | main_minus_random_label        |    -0.0003 |  -0.0018 |    0.0011 |
| J-lens     | decision   | 15-19    | explicit_minus_random_label    |     0.096  |   0.0851 |    0.107  |
| J-lens     | decision   | 15-19    | auroc_within_cell_main         |     0.5088 |   0.4648 |    0.5396 |
| J-lens     | decision   | 15-19    | auroc_within_cell_random_label |     0.532  |   0.4984 |    0.5595 |
| logit lens | query_item | 5-14     | readout_main                   |    -0.0057 |  -0.0148 |    0.002  |
| logit lens | query_item | 5-14     | readout_random_label           |    -0.0055 |  -0.0145 |    0.0027 |
| logit lens | query_item | 5-14     | readout_explicit_rule          |    -0.0032 |  -0.0158 |    0.0082 |
| logit lens | query_item | 5-14     | main_minus_random_label        |    -0.0002 |  -0.0009 |    0.0005 |
| logit lens | query_item | 5-14     | explicit_minus_random_label    |     0.0023 |  -0.0054 |    0.0095 |
| logit lens | query_item | 5-14     | auroc_within_cell_main         |     0.5543 |   0.5108 |    0.5924 |
| logit lens | query_item | 5-14     | auroc_within_cell_random_label |     0.512  |   0.4724 |    0.5457 |
| logit lens | decision   | 15-19    | readout_main                   |    -0.003  |  -0.0125 |    0.0069 |
| logit lens | decision   | 15-19    | readout_random_label           |    -0.0018 |  -0.0118 |    0.0076 |
| logit lens | decision   | 15-19    | readout_explicit_rule          |     0.055  |   0.0425 |    0.0674 |
| logit lens | decision   | 15-19    | main_minus_random_label        |    -0.0011 |  -0.0037 |    0.0018 |
| logit lens | decision   | 15-19    | explicit_minus_random_label    |     0.0568 |   0.0498 |    0.0633 |
| logit lens | decision   | 15-19    | auroc_within_cell_main         |     0.5457 |   0.5055 |    0.5818 |
| logit lens | decision   | 15-19    | auroc_within_cell_random_label |     0.4822 |   0.4502 |    0.5161 |

Source runs: `results/20261130-1936_exp3readout_qwen3.5-2b-base_jlens-c183ba`, `results/20261130-1936_exp3readout_qwen3.5-2b-base_logitlens-af6863`

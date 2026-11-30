# Experiment 2, H2: Qwen/Qwen3.5-2B-Base

Source run `results/20261129-2358_exp2_qwen3.5-2b-base_main-val`; grouped by domain, cued_attr, m.

![H2 profile](h2_profile.png)

## Layer windows (D-021)

`h2_delta_snr_cued`: ΔSNR_cued vs the random-label control, mean over the window's layers and over groups. `h2_selectivity`: ΔSNR_cued - ΔSNR_uncued. `jack_ci_*`: jackknife 95% CI over query items, the reported interval (T-036; conservative); `jack90_ci_*`: the 90% version, which must sit inside +/- delta for P4. `ci_*`: item-bootstrap percentile CI, biased upward for these statistics, for comparison (200 draws). `tost_p`: equivalence of the query-item ΔSNR_cued within +/- delta (D-023 P4). `perm_p`: one-sided, each main prompt and its random-label twin swap labels with probability 1/2 (2000 draws, at query_item,decision); `null_95` is the null's 95th percentile. The windows were fixed from the 2B-Base val run, so on val these numbers are exploratory.

| position   | layers   | claim               |   estimate |   ci_low |   ci_high |   jack_se |   jack_ci_low |   jack_ci_high |   jack90_ci_low |   jack90_ci_high |   tost_p |   null_95 |   perm_p | null   |   n_twins |   n_unpaired |   n_boot |   n_perm |   n_jack |   n_layers |
|:-----------|:---------|:--------------------|-----------:|---------:|----------:|----------:|--------------:|---------------:|----------------:|-----------------:|---------:|----------:|---------:|:-------|----------:|-------------:|---------:|---------:|---------:|-----------:|
| query_item | 5-14     | h2_delta_snr_cued   |     0.0001 |  -0.0013 |    0.0014 |    0.0008 |       -0.0015 |         0.0016 |         -0.0012 |           0.0014 |      nan |    0.0011 |   0.4563 | twin   |      2816 |            0 |      200 |     2000 |      113 |         10 |
| query_item | 5-14     | h2_delta_snr_uncued |     0.0005 |  -0.001  |    0.0017 |    0.0008 |       -0.001  |         0.002  |         -0.0008 |           0.0017 |      nan |    0.0011 |   0.2369 | twin   |      2816 |            0 |      200 |     2000 |      113 |         10 |
| query_item | 5-14     | h2_selectivity      |    -0.0004 |  -0.0021 |    0.0014 |    0.001  |       -0.0023 |         0.0015 |         -0.002  |           0.0012 |      nan |    0.0015 |   0.6487 | twin   |      2816 |            0 |      200 |     2000 |      113 |         10 |
| decision   | 15-19    | h2_delta_snr_cued   |     0.0336 |   0.0315 |    0.0451 |    0.0027 |        0.0282 |         0.039  |          0.0291 |           0.0381 |      nan |    0.0033 |   0.0005 | twin   |      2816 |            0 |      200 |     2000 |      113 |          5 |
| decision   | 15-19    | h2_delta_snr_uncued |     0.0175 |   0.0181 |    0.03   |    0.0023 |        0.0131 |         0.022  |          0.0138 |           0.0213 |      nan |    0.0027 |   0.0005 | twin   |      2816 |            0 |      200 |     2000 |      113 |          5 |
| decision   | 15-19    | h2_selectivity      |     0.0161 |   0.0088 |    0.0215 |    0.0027 |        0.0107 |         0.0214 |          0.0116 |           0.0205 |      nan |    0.0035 |   0.0005 | twin   |      2816 |            0 |      200 |     2000 |      113 |          5 |

## Mean over groups

|                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |   acc_cued_main |   acc_uncued_main |   acc_cued_ctrl |   acc_uncued_ctrl |
|:-------------------|-----------------:|-------------------:|-----------------:|-------------------:|----------------:|------------------:|----------------:|------------------:|
| ('decision', 0)    |          nan     |            nan     |            0     |              0     |           0.5   |             0.5   |           0.5   |             0.5   |
| ('decision', 1)    |           -0.002 |             -0.002 |           -0.003 |             -0.006 |           0.495 |             0.467 |           0.498 |             0.474 |
| ('decision', 2)    |           -0.003 |             -0     |           -0.001 |             -0.004 |           0.54  |             0.527 |           0.542 |             0.531 |
| ('decision', 3)    |           -0     |              0.002 |           -0.003 |              0.005 |           0.575 |             0.531 |           0.578 |             0.526 |
| ('decision', 4)    |            0.001 |              0.003 |            0.002 |              0.005 |           0.521 |             0.495 |           0.519 |             0.49  |
| ('decision', 5)    |            0.002 |              0.005 |           -0.005 |             -0.001 |           0.553 |             0.522 |           0.558 |             0.523 |
| ('decision', 6)    |            0.006 |              0.005 |           -0.001 |             -0.005 |           0.727 |             0.7   |           0.728 |             0.704 |
| ('decision', 7)    |            0.003 |              0.004 |           -0.003 |             -0     |           0.781 |             0.745 |           0.783 |             0.746 |
| ('decision', 8)    |            0.002 |              0.002 |           -0.005 |             -0.001 |           0.717 |             0.694 |           0.722 |             0.695 |
| ('decision', 9)    |            0     |              0.002 |           -0.006 |             -0.002 |           0.74  |             0.705 |           0.746 |             0.707 |
| ('decision', 10)   |            0.001 |              0.002 |           -0.002 |             -0.005 |           0.712 |             0.675 |           0.713 |             0.68  |
| ('decision', 11)   |            0.002 |              0.004 |           -0.003 |             -0.009 |           0.713 |             0.673 |           0.716 |             0.683 |
| ('decision', 12)   |            0.009 |              0.007 |            0.004 |              0     |           0.678 |             0.639 |           0.674 |             0.639 |
| ('decision', 13)   |            0.005 |             -0.002 |            0.006 |              0.005 |           0.653 |             0.609 |           0.647 |             0.604 |
| ('decision', 14)   |            0.01  |             -0     |            0.009 |              0.007 |           0.644 |             0.596 |           0.636 |             0.589 |
| ('decision', 15)   |            0.029 |              0.01  |            0.023 |              0.001 |           0.684 |             0.625 |           0.661 |             0.624 |
| ('decision', 16)   |            0.023 |              0.013 |            0.013 |              0.009 |           0.554 |             0.482 |           0.541 |             0.474 |
| ('decision', 17)   |            0.033 |              0.018 |            0.032 |              0.011 |           0.585 |             0.496 |           0.553 |             0.485 |
| ('decision', 18)   |            0.041 |              0.023 |            0.044 |              0.011 |           0.605 |             0.507 |           0.561 |             0.497 |
| ('decision', 19)   |            0.043 |              0.023 |            0.032 |              0.009 |           0.618 |             0.532 |           0.586 |             0.523 |
| ('decision', 20)   |            0.019 |              0.011 |            0.043 |             -0.002 |           0.511 |             0.439 |           0.468 |             0.441 |
| ('decision', 21)   |            0.023 |              0.013 |            0.048 |              0.007 |           0.527 |             0.455 |           0.48  |             0.448 |
| ('decision', 22)   |            0.022 |              0.012 |            0.047 |              0.004 |           0.529 |             0.456 |           0.483 |             0.452 |
| ('decision', 23)   |            0.02  |              0.011 |            0.034 |              0.011 |           0.51  |             0.457 |           0.476 |             0.445 |
| ('decision', 24)   |            0.011 |              0.006 |            0.013 |              0.002 |           0.494 |             0.439 |           0.48  |             0.436 |
| ('query_item', 0)  |            0     |              0     |            0     |              0     |           0.466 |             0.484 |           0.466 |             0.484 |
| ('query_item', 1)  |            0     |             -0     |            0.001 |              0.001 |           0.548 |             0.571 |           0.546 |             0.569 |
| ('query_item', 2)  |           -0     |             -0     |           -0     |              0.001 |           0.627 |             0.64  |           0.627 |             0.639 |
| ('query_item', 3)  |           -0     |              0     |           -0.002 |             -0.003 |           0.744 |             0.739 |           0.746 |             0.741 |
| ('query_item', 4)  |           -0     |              0     |           -0.001 |              0     |           0.804 |             0.788 |           0.805 |             0.788 |
| ('query_item', 5)  |           -0     |              0.001 |           -0.002 |             -0     |           0.808 |             0.807 |           0.811 |             0.808 |
| ('query_item', 6)  |            0     |              0     |            0.002 |              0     |           0.824 |             0.807 |           0.822 |             0.807 |
| ('query_item', 7)  |            0     |              0     |           -0     |             -0.001 |           0.83  |             0.81  |           0.831 |             0.811 |
| ('query_item', 8)  |            0.001 |              0     |           -0.002 |             -0.001 |           0.83  |             0.802 |           0.831 |             0.803 |
| ('query_item', 9)  |           -0     |              0     |           -0     |             -0.001 |           0.812 |             0.779 |           0.812 |             0.78  |
| ('query_item', 10) |            0     |              0     |           -0.002 |             -0.001 |           0.813 |             0.773 |           0.815 |             0.775 |
| ('query_item', 11) |            0     |              0     |           -0.002 |              0     |           0.792 |             0.759 |           0.794 |             0.759 |
| ('query_item', 12) |           -0     |              0.001 |            0.002 |             -0     |           0.795 |             0.76  |           0.793 |             0.76  |
| ('query_item', 13) |           -0.001 |              0.001 |           -0.001 |             -0.002 |           0.779 |             0.746 |           0.779 |             0.748 |
| ('query_item', 14) |            0     |              0.001 |            0.002 |              0.001 |           0.79  |             0.749 |           0.788 |             0.748 |
| ('query_item', 15) |            0     |              0     |            0.003 |             -0.002 |           0.795 |             0.765 |           0.792 |             0.767 |
| ('query_item', 16) |            0.004 |              0.001 |            0.004 |              0.001 |           0.765 |             0.732 |           0.761 |             0.732 |
| ('query_item', 17) |            0.003 |              0.002 |            0.002 |             -0.001 |           0.772 |             0.737 |           0.769 |             0.739 |
| ('query_item', 18) |            0.004 |              0.002 |            0.002 |              0.004 |           0.764 |             0.73  |           0.761 |             0.726 |
| ('query_item', 19) |            0.006 |              0.002 |            0.004 |             -0     |           0.785 |             0.773 |           0.781 |             0.774 |
| ('query_item', 20) |            0.018 |              0.013 |            0.009 |              0.002 |           0.758 |             0.721 |           0.749 |             0.718 |
| ('query_item', 21) |            0.02  |              0.014 |            0.011 |              0.005 |           0.765 |             0.718 |           0.755 |             0.713 |
| ('query_item', 22) |            0.021 |              0.015 |            0.01  |             -0.003 |           0.753 |             0.705 |           0.744 |             0.708 |
| ('query_item', 23) |            0.022 |              0.016 |            0.005 |              0.005 |           0.768 |             0.728 |           0.763 |             0.723 |
| ('query_item', 24) |            0.023 |              0.018 |            0.007 |              0.001 |           0.667 |             0.594 |           0.661 |             0.594 |

## animals

|                                     |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:------------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'class', 0)            |          nan     |            nan     |            0     |              0     |
| ('decision', 'class', 1)            |           -0.002 |             -0.005 |           -0.018 |             -0.003 |
| ('decision', 'class', 2)            |            0.005 |              0     |            0.003 |             -0.016 |
| ('decision', 'class', 3)            |            0.005 |              0.003 |           -0.016 |             -0.008 |
| ('decision', 'class', 4)            |            0.01  |              0.009 |            0.01  |              0.013 |
| ('decision', 'class', 5)            |            0.009 |              0.008 |           -0.003 |              0.003 |
| ('decision', 'class', 6)            |            0.018 |              0.01  |            0.01  |             -0.003 |
| ('decision', 'class', 7)            |            0.02  |              0.008 |            0.003 |             -0.005 |
| ('decision', 'class', 8)            |            0.015 |              0.005 |            0.003 |             -0.003 |
| ('decision', 'class', 9)            |            0.013 |              0.006 |           -0.01  |             -0.005 |
| ('decision', 'class', 10)           |            0.014 |              0.005 |           -0.003 |             -0.008 |
| ('decision', 'class', 11)           |            0.012 |              0.011 |            0.003 |             -0.013 |
| ('decision', 'class', 12)           |            0.021 |              0.015 |           -0.003 |             -0.005 |
| ('decision', 'class', 13)           |            0.011 |              0.006 |            0.01  |             -0.008 |
| ('decision', 'class', 14)           |            0.017 |              0.011 |            0.008 |             -0.008 |
| ('decision', 'class', 15)           |            0.032 |              0.019 |            0.021 |              0.016 |
| ('decision', 'class', 16)           |            0.024 |              0.015 |            0.01  |              0.005 |
| ('decision', 'class', 17)           |            0.04  |              0.026 |            0.039 |              0.01  |
| ('decision', 'class', 18)           |            0.07  |              0.033 |            0.112 |              0.008 |
| ('decision', 'class', 19)           |            0.07  |              0.031 |            0.115 |              0.013 |
| ('decision', 'class', 20)           |            0.035 |              0.015 |            0.057 |             -0.016 |
| ('decision', 'class', 21)           |            0.042 |              0.018 |            0.06  |              0.003 |
| ('decision', 'class', 22)           |            0.04  |              0.017 |            0.057 |              0.01  |
| ('decision', 'class', 23)           |            0.036 |              0.015 |            0.047 |              0.005 |
| ('decision', 'class', 24)           |            0.015 |              0.008 |            0.005 |             -0.003 |
| ('decision', 'domestication', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'domestication', 1)    |           -0     |             -0.003 |            0.003 |             -0.018 |
| ('decision', 'domestication', 2)    |           -0.005 |             -0.004 |            0.013 |              0.01  |
| ('decision', 'domestication', 3)    |           -0     |             -0.001 |            0     |              0.026 |
| ('decision', 'domestication', 4)    |            0.001 |              0.002 |            0.034 |             -0.005 |
| ('decision', 'domestication', 5)    |            0.001 |              0.003 |            0.003 |              0.01  |
| ('decision', 'domestication', 6)    |           -0.001 |              0     |            0.01  |              0.013 |
| ('decision', 'domestication', 7)    |            0     |              0.001 |            0.003 |              0.005 |
| ('decision', 'domestication', 8)    |           -0.002 |             -0.002 |            0.005 |              0.016 |
| ('decision', 'domestication', 9)    |           -0.001 |             -0.002 |           -0.008 |              0.008 |
| ('decision', 'domestication', 10)   |           -0     |             -0.002 |            0.003 |              0     |
| ('decision', 'domestication', 11)   |           -0     |              0.002 |           -0.008 |             -0.013 |
| ('decision', 'domestication', 12)   |            0.004 |              0.012 |            0.031 |              0.018 |
| ('decision', 'domestication', 13)   |           -0.003 |              0.003 |            0.005 |              0.026 |
| ('decision', 'domestication', 14)   |           -0.004 |             -0     |            0     |              0.029 |
| ('decision', 'domestication', 15)   |            0.002 |              0.006 |            0.021 |              0.023 |
| ('decision', 'domestication', 16)   |            0.006 |              0.009 |            0.013 |              0.023 |
| ('decision', 'domestication', 17)   |            0.01  |              0.013 |            0.021 |              0.039 |
| ('decision', 'domestication', 18)   |            0.013 |              0.025 |            0.016 |              0.023 |
| ('decision', 'domestication', 19)   |            0.011 |              0.024 |            0.021 |              0.029 |
| ('decision', 'domestication', 20)   |            0.004 |              0.009 |            0.01  |             -0.003 |
| ('decision', 'domestication', 21)   |            0.005 |              0.011 |            0     |              0.023 |
| ('decision', 'domestication', 22)   |            0.005 |              0.011 |           -0.003 |              0.018 |
| ('decision', 'domestication', 23)   |            0.004 |              0.009 |            0.003 |              0.026 |
| ('decision', 'domestication', 24)   |            0.001 |              0.001 |            0.021 |             -0.005 |
| ('query_item', 'class', 0)          |            0     |              0     |            0     |              0     |
| ('query_item', 'class', 1)          |            0     |             -0     |            0.003 |              0     |
| ('query_item', 'class', 2)          |            0     |             -0     |            0.005 |             -0.003 |
| ('query_item', 'class', 3)          |            0.001 |             -0     |            0.005 |             -0.005 |
| ('query_item', 'class', 4)          |            0.001 |             -0.001 |            0     |              0.003 |
| ('query_item', 'class', 5)          |            0.002 |             -0     |           -0.003 |             -0.005 |
| ('query_item', 'class', 6)          |            0.005 |              0     |            0.005 |              0.003 |
| ('query_item', 'class', 7)          |            0.005 |             -0     |            0.003 |              0     |
| ('query_item', 'class', 8)          |            0.004 |              0     |            0     |             -0.003 |
| ('query_item', 'class', 9)          |            0.001 |              0.001 |           -0.005 |              0.003 |
| ('query_item', 'class', 10)         |            0.002 |              0.001 |            0     |              0.013 |
| ('query_item', 'class', 11)         |            0     |              0.002 |            0.003 |              0.005 |
| ('query_item', 'class', 12)         |           -0.001 |              0.002 |            0.003 |              0.005 |
| ('query_item', 'class', 13)         |           -0     |              0.002 |            0.005 |              0.01  |
| ('query_item', 'class', 14)         |            0.003 |              0.005 |            0.01  |              0     |
| ('query_item', 'class', 15)         |            0.001 |              0.001 |           -0.003 |             -0.005 |
| ('query_item', 'class', 16)         |            0.007 |              0.004 |            0.005 |             -0.005 |
| ('query_item', 'class', 17)         |            0.005 |              0.006 |            0     |             -0.003 |
| ('query_item', 'class', 18)         |            0.007 |              0.006 |            0     |              0.013 |
| ('query_item', 'class', 19)         |            0.01  |              0.005 |            0.013 |              0.008 |
| ('query_item', 'class', 20)         |            0.018 |              0.013 |            0.003 |             -0.003 |
| ('query_item', 'class', 21)         |            0.023 |              0.013 |            0.01  |              0     |
| ('query_item', 'class', 22)         |            0.024 |              0.016 |            0.003 |              0     |
| ('query_item', 'class', 23)         |            0.027 |              0.017 |            0.005 |              0.008 |
| ('query_item', 'class', 24)         |            0.026 |              0.024 |            0.01  |             -0.008 |
| ('query_item', 'domestication', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'domestication', 1)  |           -0.001 |             -0     |            0     |             -0.008 |
| ('query_item', 'domestication', 2)  |            0     |             -0.001 |           -0.003 |              0     |
| ('query_item', 'domestication', 3)  |            0     |             -0     |           -0.003 |              0.003 |
| ('query_item', 'domestication', 4)  |           -0.001 |              0     |            0     |              0.003 |
| ('query_item', 'domestication', 5)  |           -0.001 |              0.002 |           -0.003 |              0     |
| ('query_item', 'domestication', 6)  |           -0.001 |              0.003 |            0     |              0     |
| ('query_item', 'domestication', 7)  |           -0     |              0.004 |           -0.008 |              0     |
| ('query_item', 'domestication', 8)  |           -0.001 |              0.005 |            0     |              0     |
| ('query_item', 'domestication', 9)  |           -0.001 |              0.003 |            0     |              0.003 |
| ('query_item', 'domestication', 10) |           -0.001 |              0.003 |            0     |              0.008 |
| ('query_item', 'domestication', 11) |           -0.002 |              0.003 |            0.003 |              0.005 |
| ('query_item', 'domestication', 12) |           -0.002 |              0.006 |            0.01  |             -0.003 |
| ('query_item', 'domestication', 13) |           -0.001 |              0.006 |            0.005 |             -0.005 |
| ('query_item', 'domestication', 14) |           -0.001 |              0.006 |            0     |              0.013 |
| ('query_item', 'domestication', 15) |           -0.002 |              0.003 |           -0.005 |             -0.005 |
| ('query_item', 'domestication', 16) |           -0.001 |              0.001 |           -0.013 |              0     |
| ('query_item', 'domestication', 17) |           -0.001 |              0.001 |            0.008 |              0.005 |
| ('query_item', 'domestication', 18) |            0     |              0.003 |           -0.003 |              0.005 |
| ('query_item', 'domestication', 19) |           -0.001 |              0.004 |           -0.005 |             -0.005 |
| ('query_item', 'domestication', 20) |            0.004 |              0.009 |            0     |              0.008 |
| ('query_item', 'domestication', 21) |            0.003 |              0.011 |            0.005 |              0.018 |
| ('query_item', 'domestication', 22) |            0.004 |              0.012 |            0.01  |              0     |
| ('query_item', 'domestication', 23) |            0.005 |              0.014 |            0.003 |              0     |
| ('query_item', 'domestication', 24) |            0.005 |              0.016 |            0.021 |             -0.003 |

## countries

|                                 |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:--------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'coast', 0)        |          nan     |            nan     |            0     |              0     |
| ('decision', 'coast', 1)        |           -0.004 |             -0.003 |            0.012 |              0.008 |
| ('decision', 'coast', 2)        |           -0     |              0     |           -0.004 |              0     |
| ('decision', 'coast', 3)        |            0.001 |              0.006 |            0.012 |             -0.023 |
| ('decision', 'coast', 4)        |            0.003 |              0.006 |            0.004 |              0.004 |
| ('decision', 'coast', 5)        |            0.005 |              0.012 |           -0.008 |              0.023 |
| ('decision', 'coast', 6)        |            0.002 |              0.005 |            0.008 |             -0.012 |
| ('decision', 'coast', 7)        |            0.001 |              0.006 |            0.004 |              0.004 |
| ('decision', 'coast', 8)        |           -0.001 |              0.003 |           -0.023 |              0.004 |
| ('decision', 'coast', 9)        |            0.001 |              0.004 |           -0.008 |              0.023 |
| ('decision', 'coast', 10)       |           -0.001 |              0.003 |           -0.027 |             -0.016 |
| ('decision', 'coast', 11)       |            0.003 |              0.008 |           -0.004 |             -0.008 |
| ('decision', 'coast', 12)       |           -0     |             -0.001 |            0.027 |             -0.02  |
| ('decision', 'coast', 13)       |            0.001 |              0     |            0.016 |             -0.008 |
| ('decision', 'coast', 14)       |           -0.001 |             -0.001 |            0.039 |             -0.008 |
| ('decision', 'coast', 15)       |           -0     |             -0.001 |            0.008 |             -0.012 |
| ('decision', 'coast', 16)       |            0     |              0.001 |            0.02  |             -0.008 |
| ('decision', 'coast', 17)       |            0.001 |              0.003 |            0.008 |              0.023 |
| ('decision', 'coast', 18)       |            0.002 |              0.003 |           -0.004 |              0.016 |
| ('decision', 'coast', 19)       |            0.002 |              0.002 |           -0.016 |              0.004 |
| ('decision', 'coast', 20)       |            0.001 |              0.002 |            0.008 |              0.004 |
| ('decision', 'coast', 21)       |            0.003 |              0.004 |           -0.004 |              0.016 |
| ('decision', 'coast', 22)       |            0.002 |              0.004 |            0     |             -0.004 |
| ('decision', 'coast', 23)       |            0.002 |              0.005 |           -0.02  |              0.031 |
| ('decision', 'coast', 24)       |            0.002 |              0.004 |           -0.016 |              0.035 |
| ('decision', 'continent', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'continent', 1)    |           -0.003 |             -0.005 |           -0.023 |             -0.004 |
| ('decision', 'continent', 2)    |            0.001 |              0.004 |           -0.004 |              0.008 |
| ('decision', 'continent', 3)    |            0.004 |              0.004 |           -0.02  |              0.031 |
| ('decision', 'continent', 4)    |            0.007 |              0.005 |            0.016 |              0     |
| ('decision', 'continent', 5)    |            0.003 |              0.001 |            0.012 |              0     |
| ('decision', 'continent', 6)    |           -0.004 |             -0.002 |           -0.027 |             -0.016 |
| ('decision', 'continent', 7)    |           -0.008 |             -0.004 |           -0.027 |             -0.004 |
| ('decision', 'continent', 8)    |           -0.004 |             -0.004 |           -0.016 |             -0.023 |
| ('decision', 'continent', 9)    |           -0.003 |             -0.002 |           -0.016 |             -0.012 |
| ('decision', 'continent', 10)   |            0.001 |             -0     |            0.012 |              0.008 |
| ('decision', 'continent', 11)   |           -0.001 |             -0.001 |           -0.008 |             -0.02  |
| ('decision', 'continent', 12)   |            0.001 |             -0.001 |           -0.031 |             -0.031 |
| ('decision', 'continent', 13)   |            0.007 |              0.004 |            0.02  |             -0.012 |
| ('decision', 'continent', 14)   |            0.018 |              0.011 |            0.027 |              0.004 |
| ('decision', 'continent', 15)   |            0.065 |              0.033 |            0.102 |              0.004 |
| ('decision', 'continent', 16)   |            0.026 |              0.016 |            0.016 |              0.027 |
| ('decision', 'continent', 17)   |            0.049 |              0.028 |            0.078 |             -0.004 |
| ('decision', 'continent', 18)   |            0.055 |              0.031 |            0.082 |              0.008 |
| ('decision', 'continent', 19)   |            0.054 |              0.027 |            0.062 |             -0.008 |
| ('decision', 'continent', 20)   |            0.02  |              0.01  |            0.016 |             -0.004 |
| ('decision', 'continent', 21)   |            0.03  |              0.015 |            0.074 |             -0.012 |
| ('decision', 'continent', 22)   |            0.028 |              0.013 |            0.066 |             -0.012 |
| ('decision', 'continent', 23)   |            0.025 |              0.011 |            0.059 |              0.004 |
| ('decision', 'continent', 24)   |            0.02  |              0.007 |            0     |              0.008 |
| ('query_item', 'coast', 0)      |            0     |              0     |            0     |              0     |
| ('query_item', 'coast', 1)      |           -0     |             -0     |            0     |              0     |
| ('query_item', 'coast', 2)      |           -0     |             -0     |            0.012 |              0     |
| ('query_item', 'coast', 3)      |           -0     |             -0     |            0     |             -0.008 |
| ('query_item', 'coast', 4)      |           -0     |              0.001 |           -0.008 |              0.004 |
| ('query_item', 'coast', 5)      |            0     |             -0     |            0     |              0     |
| ('query_item', 'coast', 6)      |           -0.001 |              0     |            0     |              0     |
| ('query_item', 'coast', 7)      |           -0     |             -0.001 |            0.004 |              0     |
| ('query_item', 'coast', 8)      |           -0     |             -0.001 |           -0.004 |             -0.004 |
| ('query_item', 'coast', 9)      |           -0.001 |             -0     |            0     |              0.004 |
| ('query_item', 'coast', 10)     |            0     |              0     |            0.004 |              0.008 |
| ('query_item', 'coast', 11)     |            0.001 |              0     |           -0.004 |              0     |
| ('query_item', 'coast', 12)     |            0.001 |             -0.001 |            0.008 |              0.008 |
| ('query_item', 'coast', 13)     |            0.002 |              0.001 |           -0.004 |             -0.004 |
| ('query_item', 'coast', 14)     |            0.002 |              0.004 |            0     |              0     |
| ('query_item', 'coast', 15)     |            0     |              0.002 |            0.02  |              0     |
| ('query_item', 'coast', 16)     |            0.003 |              0.003 |            0.012 |              0.004 |
| ('query_item', 'coast', 17)     |            0.001 |              0.001 |            0.02  |              0.012 |
| ('query_item', 'coast', 18)     |            0.001 |              0     |            0.02  |              0.008 |
| ('query_item', 'coast', 19)     |            0.003 |              0.002 |            0.023 |              0.008 |
| ('query_item', 'coast', 20)     |            0.007 |              0.007 |            0.016 |              0.004 |
| ('query_item', 'coast', 21)     |            0.006 |              0.009 |            0.035 |              0.004 |
| ('query_item', 'coast', 22)     |            0.006 |              0.009 |            0.02  |             -0.02  |
| ('query_item', 'coast', 23)     |            0.005 |              0.01  |            0.008 |             -0.012 |
| ('query_item', 'coast', 24)     |            0     |              0.011 |            0.02  |              0.004 |
| ('query_item', 'continent', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'continent', 1)  |           -0.001 |             -0     |            0     |              0.023 |
| ('query_item', 'continent', 2)  |           -0     |              0     |            0     |              0     |
| ('query_item', 'continent', 3)  |            0.001 |              0.001 |            0     |              0.004 |
| ('query_item', 'continent', 4)  |            0     |              0     |            0     |              0.008 |
| ('query_item', 'continent', 5)  |           -0     |              0     |           -0.004 |              0.004 |
| ('query_item', 'continent', 6)  |           -0     |              0.001 |            0.008 |             -0.004 |
| ('query_item', 'continent', 7)  |           -0     |             -0     |           -0.008 |              0     |
| ('query_item', 'continent', 8)  |           -0.001 |             -0.001 |           -0.004 |              0     |
| ('query_item', 'continent', 9)  |           -0.004 |             -0     |            0.008 |              0.004 |
| ('query_item', 'continent', 10) |           -0.002 |             -0.001 |            0     |             -0.008 |
| ('query_item', 'continent', 11) |           -0.001 |             -0.002 |           -0.004 |             -0.008 |
| ('query_item', 'continent', 12) |           -0.002 |             -0.004 |           -0.016 |             -0.008 |
| ('query_item', 'continent', 13) |           -0.003 |             -0.005 |           -0.012 |             -0.012 |
| ('query_item', 'continent', 14) |           -0.001 |             -0.003 |           -0.008 |              0.008 |
| ('query_item', 'continent', 15) |            0.001 |             -0.001 |            0.004 |              0     |
| ('query_item', 'continent', 16) |            0.006 |              0.001 |            0.012 |              0.004 |
| ('query_item', 'continent', 17) |            0.015 |              0.002 |            0.02  |             -0.008 |
| ('query_item', 'continent', 18) |            0.016 |              0.002 |            0.02  |             -0.004 |
| ('query_item', 'continent', 19) |            0.016 |              0.004 |            0.012 |              0.008 |
| ('query_item', 'continent', 20) |            0.039 |              0.025 |            0.031 |              0     |
| ('query_item', 'continent', 21) |            0.049 |              0.025 |            0.016 |             -0.008 |
| ('query_item', 'continent', 22) |            0.052 |              0.027 |            0.039 |             -0.004 |
| ('query_item', 'continent', 23) |            0.051 |              0.028 |            0.035 |              0     |
| ('query_item', 'continent', 24) |            0.057 |              0.024 |            0.02  |             -0.008 |

## numbers

|                                 |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:--------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'magnitude', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'magnitude', 1)    |           -0.001 |             -0     |           -0.01  |             -0.01  |
| ('decision', 'magnitude', 2)    |           -0.007 |             -0.001 |           -0.008 |             -0.005 |
| ('decision', 'magnitude', 3)    |            0.003 |              0.002 |            0.008 |             -0.005 |
| ('decision', 'magnitude', 4)    |           -0     |              0     |           -0.026 |              0.005 |
| ('decision', 'magnitude', 5)    |           -0.001 |              0     |           -0.005 |              0     |
| ('decision', 'magnitude', 6)    |            0.004 |              0.017 |           -0.003 |             -0.005 |
| ('decision', 'magnitude', 7)    |           -0.004 |              0.015 |            0.003 |              0.013 |
| ('decision', 'magnitude', 8)    |           -0.008 |              0.012 |           -0.003 |              0     |
| ('decision', 'magnitude', 9)    |           -0.016 |              0.008 |           -0.003 |              0.003 |
| ('decision', 'magnitude', 10)   |           -0.014 |              0.008 |           -0.003 |             -0.016 |
| ('decision', 'magnitude', 11)   |           -0.013 |              0.01  |           -0.003 |             -0.013 |
| ('decision', 'magnitude', 12)   |            0.008 |              0.013 |           -0.013 |              0     |
| ('decision', 'magnitude', 13)   |            0.016 |              0.013 |           -0.005 |              0.018 |
| ('decision', 'magnitude', 14)   |            0.033 |              0.014 |            0.003 |              0.013 |
| ('decision', 'magnitude', 15)   |            0.088 |              0.039 |            0.031 |              0.018 |
| ('decision', 'magnitude', 16)   |            0.063 |              0.023 |            0.049 |              0.055 |
| ('decision', 'magnitude', 17)   |            0.067 |              0.023 |            0.052 |              0.036 |
| ('decision', 'magnitude', 18)   |            0.06  |              0.02  |            0.062 |              0.026 |
| ('decision', 'magnitude', 19)   |            0.065 |              0.024 |            0.031 |              0.036 |
| ('decision', 'magnitude', 20)   |            0.021 |              0.008 |            0.143 |             -0.021 |
| ('decision', 'magnitude', 21)   |            0.02  |              0.01  |            0.135 |             -0.008 |
| ('decision', 'magnitude', 22)   |            0.018 |              0.009 |            0.141 |             -0.01  |
| ('decision', 'magnitude', 23)   |            0.016 |              0.007 |            0.076 |              0.005 |
| ('decision', 'magnitude', 24)   |            0.007 |              0.004 |            0.042 |             -0.016 |
| ('decision', 'parity', 0)       |          nan     |            nan     |            0     |              0     |
| ('decision', 'parity', 1)       |            0     |              0.001 |            0.005 |             -0.003 |
| ('decision', 'parity', 2)       |           -0     |              0.002 |            0.003 |              0.005 |
| ('decision', 'parity', 3)       |           -0     |              0.001 |           -0.016 |              0.008 |
| ('decision', 'parity', 4)       |           -0     |             -0.001 |           -0.005 |              0.003 |
| ('decision', 'parity', 5)       |            0     |              0.002 |           -0.005 |             -0.008 |
| ('decision', 'parity', 6)       |            0.009 |              0.003 |           -0.003 |              0.003 |
| ('decision', 'parity', 7)       |            0.007 |             -0.002 |           -0.008 |              0     |
| ('decision', 'parity', 8)       |            0.011 |             -0.001 |            0.008 |              0     |
| ('decision', 'parity', 9)       |            0.008 |             -0.007 |            0.01  |             -0.01  |
| ('decision', 'parity', 10)      |            0.006 |             -0.008 |           -0.005 |              0     |
| ('decision', 'parity', 11)      |            0.009 |             -0.003 |           -0.003 |              0.005 |
| ('decision', 'parity', 12)      |            0.013 |             -0.001 |           -0.005 |              0.01  |
| ('decision', 'parity', 13)      |           -0.006 |             -0.043 |           -0.005 |              0.008 |
| ('decision', 'parity', 14)      |           -0.005 |             -0.04  |           -0.021 |             -0.003 |
| ('decision', 'parity', 15)      |           -0.014 |             -0.041 |           -0.013 |             -0.023 |
| ('decision', 'parity', 16)      |            0.003 |             -0.002 |           -0.026 |             -0.031 |
| ('decision', 'parity', 17)      |            0.003 |             -0.002 |            0.016 |             -0.047 |
| ('decision', 'parity', 18)      |            0.002 |             -0.002 |            0.003 |             -0.034 |
| ('decision', 'parity', 19)      |            0.002 |             -0.003 |           -0.018 |             -0.023 |
| ('decision', 'parity', 20)      |            0.001 |             -0     |            0.005 |             -0.01  |
| ('decision', 'parity', 21)      |            0.001 |             -0.001 |            0.005 |             -0.003 |
| ('decision', 'parity', 22)      |            0.001 |             -0.001 |            0     |             -0.01  |
| ('decision', 'parity', 23)      |            0.001 |             -0.001 |            0.013 |             -0.005 |
| ('decision', 'parity', 24)      |            0     |             -0.003 |            0.005 |             -0.021 |
| ('query_item', 'magnitude', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'magnitude', 1)  |            0.001 |             -0     |            0     |              0     |
| ('query_item', 'magnitude', 2)  |           -0     |              0     |            0     |              0     |
| ('query_item', 'magnitude', 3)  |           -0.002 |              0.001 |           -0.003 |              0     |
| ('query_item', 'magnitude', 4)  |           -0.003 |              0.001 |            0     |             -0.003 |
| ('query_item', 'magnitude', 5)  |           -0.006 |              0.002 |            0     |              0     |
| ('query_item', 'magnitude', 6)  |           -0.007 |              0.002 |           -0.003 |              0.005 |
| ('query_item', 'magnitude', 7)  |           -0.005 |              0.002 |            0     |              0.005 |
| ('query_item', 'magnitude', 8)  |           -0.006 |              0.003 |           -0.008 |              0     |
| ('query_item', 'magnitude', 9)  |           -0.004 |              0.003 |           -0.003 |             -0.013 |
| ('query_item', 'magnitude', 10) |           -0.007 |              0.003 |           -0.005 |             -0.003 |
| ('query_item', 'magnitude', 11) |           -0.004 |              0.003 |           -0.016 |             -0.003 |
| ('query_item', 'magnitude', 12) |           -0.003 |              0.004 |           -0.008 |             -0.008 |
| ('query_item', 'magnitude', 13) |           -0.005 |              0.005 |            0     |             -0.003 |
| ('query_item', 'magnitude', 14) |           -0.001 |              0.004 |           -0.003 |              0.01  |
| ('query_item', 'magnitude', 15) |            0.004 |             -0     |            0.003 |             -0.005 |
| ('query_item', 'magnitude', 16) |            0.008 |              0.002 |            0.016 |              0     |
| ('query_item', 'magnitude', 17) |            0.006 |              0.003 |           -0.003 |             -0.013 |
| ('query_item', 'magnitude', 18) |            0.005 |              0.002 |            0.003 |              0.003 |
| ('query_item', 'magnitude', 19) |            0.005 |             -0.003 |           -0.003 |             -0.01  |
| ('query_item', 'magnitude', 20) |            0.038 |              0.027 |            0.013 |             -0.005 |
| ('query_item', 'magnitude', 21) |            0.037 |              0.026 |            0.008 |              0.003 |
| ('query_item', 'magnitude', 22) |            0.038 |              0.027 |            0.013 |             -0.01  |
| ('query_item', 'magnitude', 23) |            0.036 |              0.025 |            0.008 |              0     |
| ('query_item', 'magnitude', 24) |            0.037 |              0.015 |           -0.005 |             -0.018 |
| ('query_item', 'parity', 0)     |            0     |              0     |            0     |              0     |
| ('query_item', 'parity', 1)     |            0     |              0     |            0.005 |              0     |
| ('query_item', 'parity', 2)     |           -0.001 |             -0.001 |           -0.005 |              0     |
| ('query_item', 'parity', 3)     |           -0.003 |             -0     |            0     |             -0.005 |
| ('query_item', 'parity', 4)     |           -0     |              0.002 |           -0.003 |              0     |
| ('query_item', 'parity', 5)     |            0.003 |              0.002 |           -0.003 |             -0.003 |
| ('query_item', 'parity', 6)     |            0.002 |              0.001 |            0.005 |             -0.003 |
| ('query_item', 'parity', 7)     |            0.003 |              0.001 |            0.003 |             -0.013 |
| ('query_item', 'parity', 8)     |            0.007 |             -0.002 |           -0.01  |              0.003 |
| ('query_item', 'parity', 9)     |            0.005 |             -0.002 |           -0.003 |             -0.005 |
| ('query_item', 'parity', 10)    |            0.007 |             -0.002 |           -0.01  |             -0.003 |
| ('query_item', 'parity', 11)    |            0.006 |             -0.004 |            0.01  |              0.008 |
| ('query_item', 'parity', 12)    |            0.006 |             -0.003 |            0.008 |              0.008 |
| ('query_item', 'parity', 13)    |            0.005 |             -0.004 |           -0.003 |             -0.008 |
| ('query_item', 'parity', 14)    |            0.002 |             -0.005 |            0.013 |             -0.005 |
| ('query_item', 'parity', 15)    |            0.001 |             -0.001 |            0.013 |             -0.003 |
| ('query_item', 'parity', 16)    |           -0     |             -0.005 |            0     |             -0.005 |
| ('query_item', 'parity', 17)    |           -0.008 |             -0.009 |           -0.01  |             -0.003 |
| ('query_item', 'parity', 18)    |           -0.009 |             -0.007 |           -0.01  |              0     |
| ('query_item', 'parity', 19)    |           -0.005 |             -0.003 |           -0.005 |              0     |
| ('query_item', 'parity', 20)    |            0.007 |              0.007 |            0.005 |              0     |
| ('query_item', 'parity', 21)    |            0.006 |              0.004 |            0.003 |             -0.003 |
| ('query_item', 'parity', 22)    |            0.007 |              0.005 |           -0.005 |              0.005 |
| ('query_item', 'parity', 23)    |            0.008 |              0.007 |           -0.01  |              0.005 |
| ('query_item', 'parity', 24)    |            0.006 |              0.01  |           -0.01  |              0.003 |

## words

|                                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:-----------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'category', 0)        |          nan     |            nan     |            0     |              0     |
| ('decision', 'category', 1)        |           -0.001 |              0     |            0     |             -0.005 |
| ('decision', 'category', 2)        |           -0.002 |              0     |           -0.003 |             -0.018 |
| ('decision', 'category', 3)        |           -0.003 |              0.002 |            0.003 |              0.021 |
| ('decision', 'category', 4)        |           -0.003 |              0.003 |            0     |              0.031 |
| ('decision', 'category', 5)        |           -0.002 |              0.001 |           -0.021 |             -0.013 |
| ('decision', 'category', 6)        |           -0.001 |             -0.005 |           -0.008 |             -0.01  |
| ('decision', 'category', 7)        |           -0.001 |             -0.005 |            0     |             -0.013 |
| ('decision', 'category', 8)        |           -0.003 |             -0.005 |           -0.021 |             -0.005 |
| ('decision', 'category', 9)        |           -0.002 |             -0.001 |           -0.01  |             -0.003 |
| ('decision', 'category', 10)       |            0.002 |              0.002 |            0.005 |              0     |
| ('decision', 'category', 11)       |            0.004 |              0.002 |            0.003 |             -0.013 |
| ('decision', 'category', 12)       |            0.016 |              0.008 |            0.013 |              0.018 |
| ('decision', 'category', 13)       |            0.01  |              0.001 |            0.003 |             -0.005 |
| ('decision', 'category', 14)       |            0.015 |              0.003 |            0.016 |              0.005 |
| ('decision', 'category', 15)       |            0.042 |              0.012 |            0.023 |             -0.023 |
| ('decision', 'category', 16)       |            0.044 |              0.023 |            0.044 |              0.003 |
| ('decision', 'category', 17)       |            0.074 |              0.032 |            0.052 |              0.005 |
| ('decision', 'category', 18)       |            0.097 |              0.043 |            0.073 |              0.023 |
| ('decision', 'category', 19)       |            0.11  |              0.041 |            0.039 |              0.003 |
| ('decision', 'category', 20)       |            0.058 |              0.023 |            0.089 |              0.003 |
| ('decision', 'category', 21)       |            0.067 |              0.025 |            0.112 |              0.021 |
| ('decision', 'category', 22)       |            0.069 |              0.025 |            0.115 |              0.003 |
| ('decision', 'category', 23)       |            0.063 |              0.023 |            0.096 |             -0.003 |
| ('decision', 'category', 24)       |            0.035 |              0.017 |            0.052 |              0.016 |
| ('decision', 'first_letter', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'first_letter', 1)    |           -0.005 |             -0.003 |            0.008 |             -0.01  |
| ('decision', 'first_letter', 2)    |           -0.01  |             -0.003 |           -0.013 |             -0.008 |
| ('decision', 'first_letter', 3)    |           -0.009 |             -0.001 |            0.003 |             -0.013 |
| ('decision', 'first_letter', 4)    |           -0.005 |              0.001 |           -0.01  |             -0.01  |
| ('decision', 'first_letter', 5)    |            0     |              0.012 |           -0.008 |             -0.016 |
| ('decision', 'first_letter', 6)    |            0.017 |              0.009 |           -0.003 |             -0.013 |
| ('decision', 'first_letter', 7)    |            0.005 |              0.007 |           -0.005 |             -0.003 |
| ('decision', 'first_letter', 8)    |            0.006 |              0.005 |            0     |             -0.003 |
| ('decision', 'first_letter', 9)    |            0.003 |              0.006 |           -0.01  |             -0.016 |
| ('decision', 'first_letter', 10)   |            0.001 |              0.006 |            0     |             -0.008 |
| ('decision', 'first_letter', 11)   |            0     |              0.002 |           -0.005 |             -0.003 |
| ('decision', 'first_letter', 12)   |            0.006 |              0.002 |            0.005 |             -0.008 |
| ('decision', 'first_letter', 13)   |            0.004 |              0.003 |            0.013 |              0.013 |
| ('decision', 'first_letter', 14)   |            0.005 |              0.004 |            0.013 |              0.016 |
| ('decision', 'first_letter', 15)   |            0.018 |              0.018 |            0.013 |              0     |
| ('decision', 'first_letter', 16)   |            0.011 |              0.013 |           -0.016 |             -0.005 |
| ('decision', 'first_letter', 17)   |            0.014 |              0.023 |           -0.005 |              0.026 |
| ('decision', 'first_letter', 18)   |            0.018 |              0.029 |            0.008 |              0.016 |
| ('decision', 'first_letter', 19)   |            0.018 |              0.034 |            0.013 |              0.01  |
| ('decision', 'first_letter', 20)   |            0.008 |              0.014 |           -0.008 |              0.031 |
| ('decision', 'first_letter', 21)   |            0.01  |              0.016 |           -0.01  |              0.013 |
| ('decision', 'first_letter', 22)   |            0.01  |              0.017 |           -0.01  |              0.031 |
| ('decision', 'first_letter', 23)   |            0.01  |              0.016 |           -0.008 |              0.031 |
| ('decision', 'first_letter', 24)   |            0.009 |              0.01  |           -0.016 |              0.018 |
| ('query_item', 'category', 0)      |            0     |              0     |            0     |              0     |
| ('query_item', 'category', 1)      |           -0     |             -0     |            0     |              0     |
| ('query_item', 'category', 2)      |           -0.001 |             -0.001 |            0.003 |              0     |
| ('query_item', 'category', 3)      |           -0     |             -0.001 |           -0.003 |             -0.013 |
| ('query_item', 'category', 4)      |            0     |             -0     |           -0.003 |             -0.01  |
| ('query_item', 'category', 5)      |            0.003 |             -0.001 |           -0.005 |              0.003 |
| ('query_item', 'category', 6)      |            0.003 |             -0.001 |            0.005 |             -0.003 |
| ('query_item', 'category', 7)      |            0.002 |             -0.001 |            0     |             -0.003 |
| ('query_item', 'category', 8)      |            0.001 |             -0     |            0.008 |             -0.003 |
| ('query_item', 'category', 9)      |           -0     |             -0.001 |            0     |              0.005 |
| ('query_item', 'category', 10)     |            0     |             -0     |            0.008 |             -0.008 |
| ('query_item', 'category', 11)     |            0.001 |             -0.001 |           -0.008 |              0.003 |
| ('query_item', 'category', 12)     |           -0.002 |              0.001 |            0.005 |             -0.003 |
| ('query_item', 'category', 13)     |           -0.002 |              0.001 |            0.003 |              0.003 |
| ('query_item', 'category', 14)     |            0     |              0.001 |            0     |             -0.016 |
| ('query_item', 'category', 15)     |           -0.001 |              0.002 |            0.003 |              0     |
| ('query_item', 'category', 16)     |            0.006 |              0.002 |            0.005 |             -0.003 |
| ('query_item', 'category', 17)     |            0.008 |              0.005 |            0.003 |             -0.005 |
| ('query_item', 'category', 18)     |            0.014 |              0.005 |            0.003 |             -0.003 |
| ('query_item', 'category', 19)     |            0.02  |              0.004 |            0.008 |             -0.008 |
| ('query_item', 'category', 20)     |            0.028 |              0.011 |            0.005 |              0.003 |
| ('query_item', 'category', 21)     |            0.033 |              0.01  |            0.01  |              0.013 |
| ('query_item', 'category', 22)     |            0.035 |              0.012 |            0.005 |             -0.003 |
| ('query_item', 'category', 23)     |            0.036 |              0.01  |            0     |              0.008 |
| ('query_item', 'category', 24)     |            0.048 |              0.015 |            0.01  |              0     |
| ('query_item', 'first_letter', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'first_letter', 1)  |            0.001 |             -0     |            0.003 |              0.003 |
| ('query_item', 'first_letter', 2)  |           -0.001 |             -0.001 |           -0.01  |              0.008 |
| ('query_item', 'first_letter', 3)  |           -0.001 |             -0     |           -0.01  |              0.003 |
| ('query_item', 'first_letter', 4)  |           -0     |             -0.001 |            0     |              0     |
| ('query_item', 'first_letter', 5)  |           -0     |             -0.002 |           -0.003 |              0     |
| ('query_item', 'first_letter', 6)  |           -0     |             -0.001 |           -0.005 |              0     |
| ('query_item', 'first_letter', 7)  |           -0     |             -0.001 |            0.003 |              0.003 |
| ('query_item', 'first_letter', 8)  |            0     |             -0.002 |            0.003 |              0     |
| ('query_item', 'first_letter', 9)  |            0     |             -0.002 |            0.003 |             -0.005 |
| ('query_item', 'first_letter', 10) |           -0     |             -0.002 |           -0.008 |             -0.018 |
| ('query_item', 'first_letter', 11) |           -0     |             -0.002 |           -0.003 |             -0.013 |
| ('query_item', 'first_letter', 12) |           -0     |             -0.002 |            0.005 |             -0.003 |
| ('query_item', 'first_letter', 13) |           -0     |             -0.002 |           -0.005 |             -0.005 |
| ('query_item', 'first_letter', 14) |           -0.001 |             -0.003 |           -0.003 |              0     |
| ('query_item', 'first_letter', 15) |           -0.002 |             -0.002 |           -0.003 |              0     |
| ('query_item', 'first_letter', 16) |            0.001 |              0.002 |           -0.003 |              0.013 |
| ('query_item', 'first_letter', 17) |            0.004 |              0.005 |           -0.005 |              0.005 |
| ('query_item', 'first_letter', 18) |            0.003 |              0.007 |            0     |              0.008 |
| ('query_item', 'first_letter', 19) |            0.003 |              0.007 |           -0.005 |              0.003 |
| ('query_item', 'first_letter', 20) |            0.008 |              0.011 |            0.008 |              0.01  |
| ('query_item', 'first_letter', 21) |            0.007 |              0.013 |            0.008 |              0.008 |
| ('query_item', 'first_letter', 22) |            0.009 |              0.016 |            0.005 |              0.003 |
| ('query_item', 'first_letter', 23) |            0.01  |              0.016 |            0.005 |              0.023 |
| ('query_item', 'first_letter', 24) |            0.009 |              0.027 |           -0.003 |              0.034 |

# Experiment 2, H2: Qwen/Qwen3.5-2B-Base

Source run `results/20261130-1652_exp2_qwen3.5-2b-base_main-test-bef3ae`; grouped by domain, cued_attr, m.

![H2 profile](h2_profile.png)

## Layer windows (D-021)

`h2_delta_snr_cued`: ΔSNR_cued vs the random-label control, mean over the window's layers and over groups. `h2_selectivity`: ΔSNR_cued - ΔSNR_uncued. `jack_ci_*`: jackknife 95% CI over query items, the reported interval (T-036; conservative); `jack90_ci_*`: the 90% version, which must sit inside +/- delta for P4. `ci_*`: item-bootstrap percentile CI, biased upward for these statistics, for comparison (0 draws). `tost_p`: equivalence of the query-item ΔSNR_cued within +/- delta (D-023 P4). `perm_p`: one-sided, each main prompt and its random-label twin swap labels with probability 1/2 (2000 draws, at decision); `null_95` is the null's 95th percentile. The windows were fixed from the 2B-Base val run, so on val these numbers are exploratory.

| position   | layers   | claim               |   estimate |   ci_low |   ci_high |   jack_se |   jack_ci_low |   jack_ci_high |   jack90_ci_low |   jack90_ci_high |   tost_p |   null_95 |   perm_p | null   |   n_twins |   n_unpaired |   n_boot |   n_perm |   n_jack |   n_layers |
|:-----------|:---------|:--------------------|-----------:|---------:|----------:|----------:|--------------:|---------------:|----------------:|-----------------:|---------:|----------:|---------:|:-------|----------:|-------------:|---------:|---------:|---------:|-----------:|
| query_item | 5-14     | h2_delta_snr_cued   |    -0.0015 |      nan |       nan |    0.0008 |       -0.0031 |         0.0001 |         -0.0029 |          -0.0001 |        0 |  nan      | nan      | none   |         0 |            0 |        0 |        0 |      159 |         10 |
| query_item | 5-14     | h2_delta_snr_uncued |     0.0002 |      nan |       nan |    0.0008 |       -0.0013 |         0.0017 |         -0.0011 |           0.0015 |      nan |  nan      | nan      | none   |         0 |            0 |        0 |        0 |      159 |         10 |
| query_item | 5-14     | h2_selectivity      |    -0.0017 |      nan |       nan |    0.0011 |       -0.0039 |         0.0005 |         -0.0035 |           0.0001 |      nan |  nan      | nan      | none   |         0 |            0 |        0 |        0 |      159 |         10 |
| decision   | 15-19    | h2_delta_snr_cued   |     0.0305 |      nan |       nan |    0.0026 |        0.0254 |         0.0356 |          0.0263 |           0.0348 |      nan |    0.0033 |   0.0005 | twin   |      2816 |            0 |        0 |     2000 |      159 |          5 |
| decision   | 15-19    | h2_delta_snr_uncued |     0.0174 |      nan |       nan |    0.0018 |        0.0138 |         0.0211 |          0.0144 |           0.0205 |      nan |    0.0028 |   0.0005 | twin   |      2816 |            0 |        0 |     2000 |      159 |          5 |
| decision   | 15-19    | h2_selectivity      |     0.0131 |      nan |       nan |    0.0028 |        0.0076 |         0.0185 |          0.0085 |           0.0177 |      nan |    0.0034 |   0.0005 | twin   |      2816 |            0 |        0 |     2000 |      159 |          5 |

## Mean over groups

|                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |   acc_cued_main |   acc_uncued_main |   acc_cued_ctrl |   acc_uncued_ctrl |
|:-------------------|-----------------:|-------------------:|-----------------:|-------------------:|----------------:|------------------:|----------------:|------------------:|
| ('decision', 0)    |          nan     |            nan     |            0     |              0     |           0.5   |             0.5   |           0.5   |             0.5   |
| ('decision', 1)    |            0.001 |              0.001 |           -0.005 |              0     |           0.497 |             0.468 |           0.501 |             0.468 |
| ('decision', 2)    |           -0.001 |             -0     |           -0.002 |             -0.001 |           0.541 |             0.523 |           0.543 |             0.525 |
| ('decision', 3)    |           -0.003 |             -0.002 |           -0.004 |              0.003 |           0.559 |             0.545 |           0.562 |             0.542 |
| ('decision', 4)    |           -0.004 |             -0.004 |           -0.002 |             -0.001 |           0.506 |             0.487 |           0.509 |             0.488 |
| ('decision', 5)    |           -0.006 |             -0.006 |           -0.006 |             -0.004 |           0.553 |             0.527 |           0.56  |             0.531 |
| ('decision', 6)    |           -0.011 |             -0.008 |           -0.001 |             -0.003 |           0.75  |             0.746 |           0.751 |             0.749 |
| ('decision', 7)    |           -0.008 |             -0.006 |           -0.002 |              0.003 |           0.806 |             0.81  |           0.808 |             0.807 |
| ('decision', 8)    |           -0.005 |             -0.004 |            0.003 |              0     |           0.764 |             0.774 |           0.761 |             0.774 |
| ('decision', 9)    |           -0.006 |             -0.006 |            0.003 |              0.006 |           0.783 |             0.789 |           0.78  |             0.782 |
| ('decision', 10)   |           -0.005 |             -0.004 |            0     |             -0.001 |           0.754 |             0.772 |           0.753 |             0.772 |
| ('decision', 11)   |           -0.006 |             -0.003 |           -0.005 |             -0.001 |           0.759 |             0.769 |           0.763 |             0.77  |
| ('decision', 12)   |           -0.005 |             -0.005 |            0.003 |             -0.004 |           0.718 |             0.722 |           0.714 |             0.726 |
| ('decision', 13)   |            0.004 |              0.005 |            0.009 |              0.01  |           0.687 |             0.688 |           0.678 |             0.677 |
| ('decision', 14)   |            0.01  |              0.008 |            0.007 |              0.011 |           0.679 |             0.677 |           0.672 |             0.666 |
| ('decision', 15)   |            0.033 |              0.023 |            0.031 |              0.016 |           0.724 |             0.695 |           0.693 |             0.679 |
| ('decision', 16)   |            0.02  |              0.011 |            0.027 |              0.029 |           0.551 |             0.516 |           0.525 |             0.487 |
| ('decision', 17)   |            0.029 |              0.016 |            0.031 |              0.02  |           0.578 |             0.517 |           0.547 |             0.497 |
| ('decision', 18)   |            0.035 |              0.019 |            0.039 |              0.027 |           0.591 |             0.534 |           0.552 |             0.507 |
| ('decision', 19)   |            0.036 |              0.018 |            0.047 |              0.021 |           0.612 |             0.547 |           0.565 |             0.526 |
| ('decision', 20)   |            0.015 |              0.008 |            0.019 |              0.011 |           0.482 |             0.444 |           0.463 |             0.433 |
| ('decision', 21)   |            0.018 |              0.009 |            0.026 |              0.014 |           0.498 |             0.45  |           0.472 |             0.436 |
| ('decision', 22)   |            0.017 |              0.008 |            0.022 |              0.014 |           0.494 |             0.45  |           0.472 |             0.436 |
| ('decision', 23)   |            0.015 |              0.007 |            0.009 |              0.01  |           0.483 |             0.444 |           0.474 |             0.434 |
| ('decision', 24)   |            0.011 |              0.004 |            0.026 |              0.003 |           0.483 |             0.439 |           0.457 |             0.436 |
| ('query_item', 0)  |            0     |              0     |            0     |              0     |           0.545 |             0.489 |           0.545 |             0.489 |
| ('query_item', 1)  |            0.001 |             -0     |            0.001 |             -0.002 |           0.653 |             0.6   |           0.652 |             0.602 |
| ('query_item', 2)  |            0     |              0     |            0     |             -0.001 |           0.708 |             0.668 |           0.708 |             0.669 |
| ('query_item', 3)  |           -0.001 |             -0     |           -0.001 |             -0.002 |           0.849 |             0.837 |           0.85  |             0.839 |
| ('query_item', 4)  |           -0     |              0     |            0.002 |              0.001 |           0.867 |             0.843 |           0.865 |             0.842 |
| ('query_item', 5)  |           -0.001 |              0.001 |            0.002 |              0.002 |           0.874 |             0.843 |           0.871 |             0.841 |
| ('query_item', 6)  |           -0.001 |              0.001 |           -0.001 |              0.001 |           0.88  |             0.859 |           0.881 |             0.858 |
| ('query_item', 7)  |           -0.001 |              0.001 |           -0     |             -0.001 |           0.877 |             0.887 |           0.877 |             0.888 |
| ('query_item', 8)  |           -0.001 |              0     |           -0.001 |              0.002 |           0.876 |             0.882 |           0.877 |             0.88  |
| ('query_item', 9)  |           -0.002 |              0     |            0.001 |             -0.002 |           0.865 |             0.866 |           0.863 |             0.868 |
| ('query_item', 10) |           -0.002 |              0     |            0     |             -0.001 |           0.863 |             0.868 |           0.862 |             0.869 |
| ('query_item', 11) |           -0.002 |             -0     |           -0.001 |              0     |           0.865 |             0.86  |           0.866 |             0.86  |
| ('query_item', 12) |           -0.002 |              0     |           -0.003 |              0.004 |           0.859 |             0.854 |           0.862 |             0.85  |
| ('query_item', 13) |           -0.002 |             -0     |           -0.001 |              0.001 |           0.85  |             0.851 |           0.852 |             0.85  |
| ('query_item', 14) |           -0.001 |             -0.001 |           -0.001 |              0.003 |           0.848 |             0.843 |           0.849 |             0.841 |
| ('query_item', 15) |           -0.001 |             -0.001 |            0.001 |              0     |           0.874 |             0.864 |           0.873 |             0.864 |
| ('query_item', 16) |            0.003 |             -0.001 |            0.003 |              0.001 |           0.84  |             0.83  |           0.837 |             0.828 |
| ('query_item', 17) |            0.003 |              0     |            0.001 |              0.006 |           0.842 |             0.842 |           0.841 |             0.836 |
| ('query_item', 18) |            0.005 |              0.001 |            0.003 |              0.004 |           0.839 |             0.837 |           0.837 |             0.833 |
| ('query_item', 19) |            0.006 |              0     |            0.002 |              0.005 |           0.857 |             0.838 |           0.854 |             0.834 |
| ('query_item', 20) |            0.015 |              0.008 |            0.001 |              0.007 |           0.786 |             0.776 |           0.785 |             0.768 |
| ('query_item', 21) |            0.015 |              0.008 |            0.006 |             -0.001 |           0.786 |             0.769 |           0.779 |             0.77  |
| ('query_item', 22) |            0.016 |              0.009 |            0.007 |              0.008 |           0.77  |             0.765 |           0.763 |             0.757 |
| ('query_item', 23) |            0.016 |              0.008 |            0.005 |              0.009 |           0.794 |             0.786 |           0.789 |             0.777 |
| ('query_item', 24) |            0.017 |              0.007 |            0.008 |              0.002 |           0.67  |             0.663 |           0.662 |             0.661 |

## animals

|                                     |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:------------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'class', 0)            |          nan     |            nan     |            0     |              0     |
| ('decision', 'class', 1)            |            0.007 |              0     |            0.003 |              0.01  |
| ('decision', 'class', 2)            |            0.005 |             -0.001 |            0.005 |              0.003 |
| ('decision', 'class', 3)            |            0.001 |             -0.003 |            0.016 |             -0.026 |
| ('decision', 'class', 4)            |           -0.003 |             -0.008 |           -0.018 |              0     |
| ('decision', 'class', 5)            |           -0.004 |             -0.007 |           -0.023 |              0.008 |
| ('decision', 'class', 6)            |           -0.007 |             -0.008 |            0.01  |             -0.008 |
| ('decision', 'class', 7)            |           -0.003 |             -0.003 |           -0.013 |              0.01  |
| ('decision', 'class', 8)            |           -0.002 |             -0.002 |           -0.003 |              0.005 |
| ('decision', 'class', 9)            |           -0.006 |             -0.002 |           -0.01  |              0.01  |
| ('decision', 'class', 10)           |           -0.002 |             -0.001 |           -0.005 |             -0.005 |
| ('decision', 'class', 11)           |           -0.005 |             -0.001 |           -0.01  |              0.008 |
| ('decision', 'class', 12)           |           -0.003 |              0.002 |           -0.016 |             -0.003 |
| ('decision', 'class', 13)           |            0.005 |              0.012 |           -0.005 |              0.01  |
| ('decision', 'class', 14)           |            0.016 |              0.02  |           -0.013 |              0.031 |
| ('decision', 'class', 15)           |            0.042 |              0.037 |            0.034 |              0.042 |
| ('decision', 'class', 16)           |            0.019 |              0.016 |            0.031 |              0.065 |
| ('decision', 'class', 17)           |            0.027 |              0.023 |            0.031 |              0.047 |
| ('decision', 'class', 18)           |            0.049 |              0.031 |            0.073 |              0.047 |
| ('decision', 'class', 19)           |            0.049 |              0.029 |            0.081 |              0.036 |
| ('decision', 'class', 20)           |            0.017 |              0.011 |            0.008 |              0.021 |
| ('decision', 'class', 21)           |            0.021 |              0.012 |            0.026 |              0.016 |
| ('decision', 'class', 22)           |            0.02  |              0.011 |            0.026 |              0.016 |
| ('decision', 'class', 23)           |            0.018 |              0.01  |            0.01  |              0.013 |
| ('decision', 'class', 24)           |            0.008 |              0.004 |           -0.008 |              0.01  |
| ('decision', 'domestication', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'domestication', 1)    |           -0.001 |              0.002 |           -0.023 |             -0.003 |
| ('decision', 'domestication', 2)    |            0.003 |              0     |           -0.016 |             -0.01  |
| ('decision', 'domestication', 3)    |            0     |             -0.002 |           -0.008 |              0.008 |
| ('decision', 'domestication', 4)    |           -0.001 |             -0.002 |            0.005 |              0.01  |
| ('decision', 'domestication', 5)    |            0.006 |              0.001 |            0.003 |             -0.003 |
| ('decision', 'domestication', 6)    |            0.003 |              0.001 |           -0.01  |             -0.003 |
| ('decision', 'domestication', 7)    |            0.001 |              0.001 |           -0.008 |              0.01  |
| ('decision', 'domestication', 8)    |            0.005 |             -0     |           -0.01  |              0     |
| ('decision', 'domestication', 9)    |            0.005 |              0.001 |            0.005 |              0.005 |
| ('decision', 'domestication', 10)   |            0.003 |              0.003 |            0.01  |              0.005 |
| ('decision', 'domestication', 11)   |           -0.001 |              0.003 |            0.008 |             -0.005 |
| ('decision', 'domestication', 12)   |           -0.008 |             -0.001 |            0     |             -0.026 |
| ('decision', 'domestication', 13)   |           -0.006 |              0.003 |            0.003 |             -0.013 |
| ('decision', 'domestication', 14)   |           -0.007 |              0.004 |            0.005 |             -0.005 |
| ('decision', 'domestication', 15)   |            0.001 |              0.012 |           -0.005 |             -0.003 |
| ('decision', 'domestication', 16)   |            0     |              0.003 |            0     |             -0.005 |
| ('decision', 'domestication', 17)   |            0.003 |              0.005 |           -0.005 |             -0.005 |
| ('decision', 'domestication', 18)   |            0.007 |              0.013 |           -0.008 |              0.016 |
| ('decision', 'domestication', 19)   |            0.005 |              0.013 |            0.018 |              0.021 |
| ('decision', 'domestication', 20)   |            0.005 |              0.007 |           -0.01  |              0     |
| ('decision', 'domestication', 21)   |            0.006 |              0.008 |            0.008 |              0.013 |
| ('decision', 'domestication', 22)   |            0.005 |              0.008 |            0.008 |              0.013 |
| ('decision', 'domestication', 23)   |            0.005 |              0.006 |            0     |              0.018 |
| ('decision', 'domestication', 24)   |            0.004 |              0.004 |            0.021 |             -0.003 |
| ('query_item', 'class', 0)          |            0     |              0     |            0     |              0     |
| ('query_item', 'class', 1)          |           -0     |              0     |            0     |              0.003 |
| ('query_item', 'class', 2)          |            0     |              0     |            0.003 |              0     |
| ('query_item', 'class', 3)          |            0     |             -0     |            0.003 |             -0.005 |
| ('query_item', 'class', 4)          |           -0     |              0.001 |           -0.005 |              0.003 |
| ('query_item', 'class', 5)          |           -0     |              0.001 |           -0.005 |              0.005 |
| ('query_item', 'class', 6)          |            0.001 |              0.001 |            0     |              0.003 |
| ('query_item', 'class', 7)          |            0.001 |              0.002 |           -0.003 |             -0.005 |
| ('query_item', 'class', 8)          |            0     |              0.001 |            0.003 |              0     |
| ('query_item', 'class', 9)          |           -0.003 |              0.001 |            0     |             -0.005 |
| ('query_item', 'class', 10)         |           -0.003 |              0     |            0     |             -0.005 |
| ('query_item', 'class', 11)         |           -0.004 |              0     |           -0.008 |             -0.005 |
| ('query_item', 'class', 12)         |           -0.007 |              0.001 |           -0.008 |              0.005 |
| ('query_item', 'class', 13)         |           -0.007 |              0.003 |           -0.01  |              0.01  |
| ('query_item', 'class', 14)         |           -0.005 |              0.005 |           -0.013 |              0.018 |
| ('query_item', 'class', 15)         |           -0.004 |              0.002 |           -0.003 |              0.008 |
| ('query_item', 'class', 16)         |            0.001 |              0.005 |           -0.005 |              0.005 |
| ('query_item', 'class', 17)         |            0.002 |              0.006 |           -0.003 |              0.026 |
| ('query_item', 'class', 18)         |            0.002 |              0.007 |            0.003 |              0.01  |
| ('query_item', 'class', 19)         |            0.003 |              0.006 |            0     |              0.008 |
| ('query_item', 'class', 20)         |            0.007 |              0.01  |           -0.01  |              0.003 |
| ('query_item', 'class', 21)         |            0.008 |              0.011 |            0.005 |              0.003 |
| ('query_item', 'class', 22)         |            0.009 |              0.012 |            0.003 |              0.013 |
| ('query_item', 'class', 23)         |            0.009 |              0.012 |           -0.003 |              0.018 |
| ('query_item', 'class', 24)         |            0.012 |              0.01  |           -0.005 |              0.013 |
| ('query_item', 'domestication', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'domestication', 1)  |            0     |              0     |            0     |              0     |
| ('query_item', 'domestication', 2)  |            0.001 |              0.001 |            0.003 |             -0.003 |
| ('query_item', 'domestication', 3)  |            0.001 |              0     |            0     |              0     |
| ('query_item', 'domestication', 4)  |            0.002 |              0.001 |           -0.003 |              0.003 |
| ('query_item', 'domestication', 5)  |            0.003 |              0.003 |            0     |              0.005 |
| ('query_item', 'domestication', 6)  |            0.003 |              0.003 |            0     |              0.003 |
| ('query_item', 'domestication', 7)  |            0.003 |              0.003 |            0.003 |              0.003 |
| ('query_item', 'domestication', 8)  |            0.002 |              0.002 |            0     |              0.005 |
| ('query_item', 'domestication', 9)  |            0.001 |              0.003 |            0     |              0     |
| ('query_item', 'domestication', 10) |            0.002 |              0.002 |           -0.003 |             -0.003 |
| ('query_item', 'domestication', 11) |            0.001 |              0.003 |            0.003 |              0.005 |
| ('query_item', 'domestication', 12) |            0     |              0.003 |            0.003 |              0.008 |
| ('query_item', 'domestication', 13) |            0     |              0.004 |            0.008 |              0     |
| ('query_item', 'domestication', 14) |           -0.002 |              0.003 |           -0.005 |              0.003 |
| ('query_item', 'domestication', 15) |           -0     |              0.003 |            0.008 |              0.005 |
| ('query_item', 'domestication', 16) |           -0.002 |              0.002 |            0     |              0.005 |
| ('query_item', 'domestication', 17) |           -0.002 |              0.002 |           -0.008 |              0.003 |
| ('query_item', 'domestication', 18) |           -0.001 |              0.003 |            0     |             -0.005 |
| ('query_item', 'domestication', 19) |           -0.002 |              0.003 |            0     |              0.021 |
| ('query_item', 'domestication', 20) |           -0.002 |              0.004 |           -0.008 |              0.01  |
| ('query_item', 'domestication', 21) |           -0.002 |              0.004 |           -0.013 |             -0.013 |
| ('query_item', 'domestication', 22) |           -0.002 |              0.004 |           -0.01  |             -0.005 |
| ('query_item', 'domestication', 23) |           -0.002 |              0.002 |           -0.003 |              0.003 |
| ('query_item', 'domestication', 24) |           -0.001 |              0.005 |            0.008 |              0.003 |

## countries

|                                 |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:--------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'coast', 0)        |          nan     |            nan     |            0     |              0     |
| ('decision', 'coast', 1)        |            0.008 |              0.006 |            0.023 |             -0.004 |
| ('decision', 'coast', 2)        |            0.003 |             -0     |            0.008 |              0.016 |
| ('decision', 'coast', 3)        |           -0.001 |             -0.002 |           -0.012 |              0.02  |
| ('decision', 'coast', 4)        |           -0.005 |             -0.005 |           -0.035 |              0     |
| ('decision', 'coast', 5)        |           -0.011 |             -0.011 |           -0.012 |             -0.035 |
| ('decision', 'coast', 6)        |           -0.011 |             -0.014 |           -0.023 |             -0.016 |
| ('decision', 'coast', 7)        |           -0.01  |             -0.019 |           -0.012 |             -0.004 |
| ('decision', 'coast', 8)        |           -0.01  |             -0.012 |           -0.004 |              0.004 |
| ('decision', 'coast', 9)        |           -0.011 |             -0.013 |           -0.008 |              0.02  |
| ('decision', 'coast', 10)       |           -0.009 |             -0.015 |           -0.031 |             -0.012 |
| ('decision', 'coast', 11)       |           -0.01  |             -0.016 |           -0.02  |              0.012 |
| ('decision', 'coast', 12)       |           -0.012 |             -0.024 |            0.012 |             -0.023 |
| ('decision', 'coast', 13)       |            0     |             -0.004 |            0.012 |              0.02  |
| ('decision', 'coast', 14)       |            0.002 |             -0     |            0.031 |              0     |
| ('decision', 'coast', 15)       |            0.007 |              0.016 |            0.059 |              0.02  |
| ('decision', 'coast', 16)       |            0.003 |              0.005 |            0.008 |              0.004 |
| ('decision', 'coast', 17)       |            0.005 |              0.011 |            0.031 |             -0.004 |
| ('decision', 'coast', 18)       |            0.006 |              0.013 |            0.039 |             -0.004 |
| ('decision', 'coast', 19)       |            0.006 |              0.015 |            0.016 |             -0.004 |
| ('decision', 'coast', 20)       |            0.003 |              0.007 |            0.008 |              0.008 |
| ('decision', 'coast', 21)       |            0.005 |              0.011 |            0.016 |              0.035 |
| ('decision', 'coast', 22)       |            0.005 |              0.011 |            0     |              0.023 |
| ('decision', 'coast', 23)       |            0.004 |              0.009 |           -0.02  |              0.008 |
| ('decision', 'coast', 24)       |            0.002 |              0.008 |            0.004 |             -0.02  |
| ('decision', 'continent', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'continent', 1)    |            0.002 |              0.002 |           -0.035 |             -0.008 |
| ('decision', 'continent', 2)    |           -0.001 |              0.002 |           -0.031 |              0     |
| ('decision', 'continent', 3)    |            0.002 |              0.004 |           -0.02  |              0.008 |
| ('decision', 'continent', 4)    |            0     |             -0.001 |            0.004 |             -0.012 |
| ('decision', 'continent', 5)    |           -0.004 |             -0.01  |            0.012 |              0.016 |
| ('decision', 'continent', 6)    |           -0.01  |             -0.015 |           -0.02  |             -0.02  |
| ('decision', 'continent', 7)    |           -0.016 |             -0.016 |            0     |             -0.023 |
| ('decision', 'continent', 8)    |           -0.014 |             -0.016 |            0.023 |             -0.027 |
| ('decision', 'continent', 9)    |           -0.016 |             -0.019 |            0.02  |             -0.008 |
| ('decision', 'continent', 10)   |           -0.015 |             -0.019 |            0.027 |              0.008 |
| ('decision', 'continent', 11)   |           -0.015 |             -0.016 |            0.004 |             -0.012 |
| ('decision', 'continent', 12)   |           -0.003 |             -0.011 |            0.039 |             -0.016 |
| ('decision', 'continent', 13)   |            0.008 |             -0     |            0.051 |              0.023 |
| ('decision', 'continent', 14)   |            0.015 |              0.005 |            0.031 |              0.031 |
| ('decision', 'continent', 15)   |            0.045 |              0.016 |            0.086 |              0.035 |
| ('decision', 'continent', 16)   |            0.02  |              0.011 |            0.051 |              0.039 |
| ('decision', 'continent', 17)   |            0.039 |              0.021 |            0.082 |              0.023 |
| ('decision', 'continent', 18)   |            0.041 |              0.022 |            0.109 |              0.043 |
| ('decision', 'continent', 19)   |            0.038 |              0.019 |            0.07  |              0.07  |
| ('decision', 'continent', 20)   |            0.013 |              0.007 |            0.035 |              0.027 |
| ('decision', 'continent', 21)   |            0.02  |              0.01  |            0.023 |              0.043 |
| ('decision', 'continent', 22)   |            0.019 |              0.009 |            0.027 |              0.051 |
| ('decision', 'continent', 23)   |            0.017 |              0.008 |            0.031 |              0.031 |
| ('decision', 'continent', 24)   |            0.015 |              0.005 |            0.035 |             -0.02  |
| ('query_item', 'coast', 0)      |            0     |              0     |            0     |              0     |
| ('query_item', 'coast', 1)      |            0     |              0     |            0     |             -0.008 |
| ('query_item', 'coast', 2)      |            0.001 |              0     |            0     |              0     |
| ('query_item', 'coast', 3)      |           -0     |              0     |            0     |              0     |
| ('query_item', 'coast', 4)      |           -0.002 |             -0.001 |            0     |              0     |
| ('query_item', 'coast', 5)      |           -0     |             -0.001 |            0.012 |              0     |
| ('query_item', 'coast', 6)      |           -0     |             -0.001 |            0     |             -0.012 |
| ('query_item', 'coast', 7)      |           -0.001 |             -0.001 |           -0.004 |              0     |
| ('query_item', 'coast', 8)      |           -0.001 |             -0.001 |           -0.004 |              0     |
| ('query_item', 'coast', 9)      |           -0.001 |             -0.002 |            0     |             -0.012 |
| ('query_item', 'coast', 10)     |           -0.001 |             -0.005 |            0     |             -0.004 |
| ('query_item', 'coast', 11)     |           -0.002 |             -0.001 |           -0.004 |              0.008 |
| ('query_item', 'coast', 12)     |           -0.002 |             -0.002 |            0.008 |             -0.004 |
| ('query_item', 'coast', 13)     |           -0.004 |             -0.004 |            0.004 |             -0.016 |
| ('query_item', 'coast', 14)     |           -0.003 |             -0.005 |            0.004 |             -0.02  |
| ('query_item', 'coast', 15)     |           -0.002 |             -0.003 |           -0.004 |             -0.012 |
| ('query_item', 'coast', 16)     |           -0.002 |             -0.003 |           -0.004 |             -0.004 |
| ('query_item', 'coast', 17)     |           -0.002 |             -0.004 |            0     |             -0.004 |
| ('query_item', 'coast', 18)     |           -0     |             -0.004 |            0     |             -0.008 |
| ('query_item', 'coast', 19)     |            0.001 |             -0     |            0     |             -0.008 |
| ('query_item', 'coast', 20)     |            0.006 |              0.005 |            0.004 |             -0.016 |
| ('query_item', 'coast', 21)     |            0.007 |              0.007 |           -0.012 |             -0.008 |
| ('query_item', 'coast', 22)     |            0.009 |              0.009 |            0     |             -0.012 |
| ('query_item', 'coast', 23)     |            0.008 |              0.009 |            0.004 |             -0.016 |
| ('query_item', 'coast', 24)     |            0.007 |              0.01  |           -0.008 |             -0.02  |
| ('query_item', 'continent', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'continent', 1)  |            0     |             -0.001 |            0.012 |             -0.004 |
| ('query_item', 'continent', 2)  |            0     |             -0.001 |            0     |              0     |
| ('query_item', 'continent', 3)  |            0.001 |             -0     |           -0.004 |             -0.004 |
| ('query_item', 'continent', 4)  |            0     |             -0.001 |            0.004 |             -0.004 |
| ('query_item', 'continent', 5)  |           -0     |             -0.001 |           -0.004 |              0     |
| ('query_item', 'continent', 6)  |           -0.003 |             -0     |            0     |              0     |
| ('query_item', 'continent', 7)  |           -0.005 |              0     |           -0.004 |             -0.004 |
| ('query_item', 'continent', 8)  |           -0.004 |             -0     |           -0.004 |              0     |
| ('query_item', 'continent', 9)  |           -0.006 |              0     |            0     |             -0.004 |
| ('query_item', 'continent', 10) |           -0.004 |             -0     |            0     |              0.004 |
| ('query_item', 'continent', 11) |           -0.005 |             -0     |            0     |              0     |
| ('query_item', 'continent', 12) |           -0.008 |             -0.001 |            0     |              0     |
| ('query_item', 'continent', 13) |           -0.01  |             -0.004 |            0     |              0.004 |
| ('query_item', 'continent', 14) |           -0.007 |             -0.004 |            0     |              0.004 |
| ('query_item', 'continent', 15) |           -0.004 |             -0.001 |            0     |              0.004 |
| ('query_item', 'continent', 16) |           -0.002 |             -0.001 |            0.004 |             -0.004 |
| ('query_item', 'continent', 17) |            0.003 |              0.001 |            0     |              0.012 |
| ('query_item', 'continent', 18) |            0.005 |              0.001 |            0.012 |              0.008 |
| ('query_item', 'continent', 19) |            0.004 |              0.001 |            0.004 |              0.008 |
| ('query_item', 'continent', 20) |            0.01  |              0.006 |            0.012 |              0.023 |
| ('query_item', 'continent', 21) |            0.018 |              0.008 |            0.016 |              0.016 |
| ('query_item', 'continent', 22) |            0.019 |              0.008 |            0.02  |              0.023 |
| ('query_item', 'continent', 23) |            0.018 |              0.008 |            0.008 |              0.035 |
| ('query_item', 'continent', 24) |            0.026 |              0.014 |            0.004 |              0.008 |

## numbers

|                                 |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:--------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'magnitude', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'magnitude', 1)    |           -0     |             -0     |            0.01  |             -0.01  |
| ('decision', 'magnitude', 2)    |           -0.012 |             -0.002 |           -0.003 |              0.018 |
| ('decision', 'magnitude', 3)    |           -0.014 |             -0.001 |            0     |              0.003 |
| ('decision', 'magnitude', 4)    |           -0.005 |             -0     |           -0.013 |             -0.005 |
| ('decision', 'magnitude', 5)    |           -0.009 |             -0     |           -0.021 |             -0.018 |
| ('decision', 'magnitude', 6)    |            0     |              0.008 |            0.003 |              0.013 |
| ('decision', 'magnitude', 7)    |            0.002 |              0.008 |            0     |              0.005 |
| ('decision', 'magnitude', 8)    |            0.01  |              0.01  |            0.008 |             -0.003 |
| ('decision', 'magnitude', 9)    |            0.003 |              0.006 |            0.003 |              0.013 |
| ('decision', 'magnitude', 10)   |           -0.004 |              0.003 |            0.01  |              0.005 |
| ('decision', 'magnitude', 11)   |           -0.008 |              0.004 |           -0.01  |             -0.01  |
| ('decision', 'magnitude', 12)   |            0.005 |              0.01  |            0     |              0.005 |
| ('decision', 'magnitude', 13)   |            0.021 |              0.017 |            0.005 |              0.029 |
| ('decision', 'magnitude', 14)   |            0.034 |              0.016 |            0.008 |              0.005 |
| ('decision', 'magnitude', 15)   |            0.094 |              0.042 |            0.042 |              0.031 |
| ('decision', 'magnitude', 16)   |            0.061 |              0.027 |            0.065 |              0.052 |
| ('decision', 'magnitude', 17)   |            0.066 |              0.027 |            0.076 |              0.049 |
| ('decision', 'magnitude', 18)   |            0.06  |              0.023 |            0.052 |              0.036 |
| ('decision', 'magnitude', 19)   |            0.065 |              0.025 |            0.07  |              0.049 |
| ('decision', 'magnitude', 20)   |            0.022 |              0.009 |            0.026 |              0.01  |
| ('decision', 'magnitude', 21)   |            0.022 |              0.01  |            0.021 |              0.005 |
| ('decision', 'magnitude', 22)   |            0.02  |              0.009 |            0.013 |              0.008 |
| ('decision', 'magnitude', 23)   |            0.018 |              0.008 |           -0.008 |              0     |
| ('decision', 'magnitude', 24)   |            0.011 |              0.004 |            0     |              0     |
| ('decision', 'parity', 0)       |          nan     |            nan     |            0     |              0     |
| ('decision', 'parity', 1)       |            0     |              0     |            0.003 |             -0.003 |
| ('decision', 'parity', 2)       |            0.001 |              0.009 |           -0.013 |              0.005 |
| ('decision', 'parity', 3)       |            0.001 |              0.003 |           -0.005 |              0.016 |
| ('decision', 'parity', 4)       |           -0     |             -0.003 |           -0.021 |              0.021 |
| ('decision', 'parity', 5)       |           -0.001 |              0.003 |            0.005 |             -0.003 |
| ('decision', 'parity', 6)       |           -0.001 |              0.006 |            0.013 |              0     |
| ('decision', 'parity', 7)       |            0.001 |              0.013 |            0.013 |              0.01  |
| ('decision', 'parity', 8)       |           -0.001 |              0.009 |            0.023 |              0.01  |
| ('decision', 'parity', 9)       |            0.001 |              0.007 |            0.016 |              0.01  |
| ('decision', 'parity', 10)      |            0.003 |              0.012 |            0.023 |              0.008 |
| ('decision', 'parity', 11)      |            0.002 |              0.013 |            0.008 |             -0.003 |
| ('decision', 'parity', 12)      |           -0.001 |              0.004 |            0.013 |              0.005 |
| ('decision', 'parity', 13)      |           -0.002 |             -0.002 |            0.016 |              0     |
| ('decision', 'parity', 14)      |           -0.001 |              0.003 |            0.005 |              0.008 |
| ('decision', 'parity', 15)      |            0.006 |              0.014 |            0.016 |              0.008 |
| ('decision', 'parity', 16)      |            0.001 |              0.003 |           -0.013 |              0.021 |
| ('decision', 'parity', 17)      |            0.002 |              0.005 |           -0.031 |              0.023 |
| ('decision', 'parity', 18)      |            0.002 |              0.004 |           -0.021 |              0.013 |
| ('decision', 'parity', 19)      |            0.002 |              0.006 |           -0.008 |              0.013 |
| ('decision', 'parity', 20)      |            0     |              0.001 |            0.003 |             -0.005 |
| ('decision', 'parity', 21)      |            0.001 |              0.001 |            0.005 |              0     |
| ('decision', 'parity', 22)      |            0.001 |              0.001 |            0.003 |             -0.003 |
| ('decision', 'parity', 23)      |            0     |              0     |            0.005 |             -0.003 |
| ('decision', 'parity', 24)      |           -0     |             -0.002 |           -0.003 |             -0.01  |
| ('query_item', 'magnitude', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'magnitude', 1)  |            0.003 |             -0.001 |            0     |              0     |
| ('query_item', 'magnitude', 2)  |           -0     |              0.001 |            0.003 |              0.005 |
| ('query_item', 'magnitude', 3)  |           -0.004 |              0.001 |           -0.003 |              0     |
| ('query_item', 'magnitude', 4)  |           -0.006 |              0.002 |           -0.003 |              0.005 |
| ('query_item', 'magnitude', 5)  |           -0.007 |              0.001 |            0     |              0     |
| ('query_item', 'magnitude', 6)  |           -0.007 |              0.001 |            0     |              0     |
| ('query_item', 'magnitude', 7)  |           -0.004 |             -0.002 |            0     |              0     |
| ('query_item', 'magnitude', 8)  |           -0.006 |             -0.002 |            0.008 |              0.003 |
| ('query_item', 'magnitude', 9)  |           -0.003 |             -0.003 |            0     |              0.003 |
| ('query_item', 'magnitude', 10) |           -0.005 |             -0.003 |            0.003 |              0.003 |
| ('query_item', 'magnitude', 11) |           -0.002 |             -0.003 |            0     |             -0.005 |
| ('query_item', 'magnitude', 12) |           -0.003 |             -0.003 |           -0.003 |              0.005 |
| ('query_item', 'magnitude', 13) |           -0.003 |             -0.005 |           -0.003 |              0.005 |
| ('query_item', 'magnitude', 14) |           -0.001 |             -0.008 |            0.013 |              0     |
| ('query_item', 'magnitude', 15) |            0.004 |             -0.008 |            0     |             -0.005 |
| ('query_item', 'magnitude', 16) |            0.011 |             -0.004 |            0.013 |             -0.005 |
| ('query_item', 'magnitude', 17) |            0.008 |             -0.003 |            0.008 |             -0.008 |
| ('query_item', 'magnitude', 18) |            0.01  |             -0.002 |           -0.003 |              0.005 |
| ('query_item', 'magnitude', 19) |            0.01  |             -0.004 |            0.016 |             -0.003 |
| ('query_item', 'magnitude', 20) |            0.05  |              0.033 |            0.016 |              0.016 |
| ('query_item', 'magnitude', 21) |            0.047 |              0.032 |            0.023 |              0.01  |
| ('query_item', 'magnitude', 22) |            0.047 |              0.033 |            0.034 |              0.029 |
| ('query_item', 'magnitude', 23) |            0.045 |              0.03  |            0.023 |              0.036 |
| ('query_item', 'magnitude', 24) |            0.046 |              0.014 |            0.042 |             -0.008 |
| ('query_item', 'parity', 0)     |            0     |              0     |            0     |              0     |
| ('query_item', 'parity', 1)     |            0.001 |             -0.002 |            0     |             -0.003 |
| ('query_item', 'parity', 2)     |            0.001 |             -0     |            0.003 |              0     |
| ('query_item', 'parity', 3)     |           -0.001 |             -0.001 |            0     |             -0.003 |
| ('query_item', 'parity', 4)     |           -0.001 |              0.002 |            0.005 |              0     |
| ('query_item', 'parity', 5)     |           -0     |              0.005 |            0     |              0.005 |
| ('query_item', 'parity', 6)     |           -0.001 |              0.006 |            0.003 |              0.005 |
| ('query_item', 'parity', 7)     |           -0.001 |              0.005 |            0.003 |              0     |
| ('query_item', 'parity', 8)     |            0.003 |              0.004 |            0     |             -0.003 |
| ('query_item', 'parity', 9)     |            0.002 |              0.004 |           -0.003 |             -0.003 |
| ('query_item', 'parity', 10)    |            0.001 |              0.005 |            0     |             -0.008 |
| ('query_item', 'parity', 11)    |            0.002 |              0.004 |            0.005 |             -0.003 |
| ('query_item', 'parity', 12)    |            0.002 |              0.006 |            0     |              0.005 |
| ('query_item', 'parity', 13)    |            0.002 |              0.004 |            0.005 |             -0.005 |
| ('query_item', 'parity', 14)    |            0.002 |              0     |            0     |              0.005 |
| ('query_item', 'parity', 15)    |            0.001 |             -0     |            0.003 |             -0.005 |
| ('query_item', 'parity', 16)    |            0.003 |             -0.006 |            0.008 |             -0.005 |
| ('query_item', 'parity', 17)    |            0.001 |             -0.007 |            0.003 |             -0.003 |
| ('query_item', 'parity', 18)    |            0.001 |             -0.004 |            0.005 |              0.01  |
| ('query_item', 'parity', 19)    |            0     |             -0.004 |           -0.003 |             -0.008 |
| ('query_item', 'parity', 20)    |            0.007 |             -0.001 |           -0.008 |              0     |
| ('query_item', 'parity', 21)    |            0.01  |             -0.001 |            0     |             -0.021 |
| ('query_item', 'parity', 22)    |            0.01  |             -0.001 |            0     |             -0.003 |
| ('query_item', 'parity', 23)    |            0.01  |             -0.001 |           -0.003 |             -0.005 |
| ('query_item', 'parity', 24)    |            0.005 |             -0.002 |            0.008 |             -0.013 |

## words

|                                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:-----------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'category', 0)        |          nan     |            nan     |            0     |              0     |
| ('decision', 'category', 1)        |            0.001 |             -0.001 |           -0.005 |              0.013 |
| ('decision', 'category', 2)        |           -0.003 |             -0.006 |            0.023 |             -0.023 |
| ('decision', 'category', 3)        |           -0.002 |             -0.004 |           -0.008 |              0.003 |
| ('decision', 'category', 4)        |           -0.005 |             -0.007 |            0.029 |             -0.031 |
| ('decision', 'category', 5)        |           -0.014 |             -0.004 |           -0.008 |              0.003 |
| ('decision', 'category', 6)        |           -0.011 |             -0.024 |           -0.003 |             -0.003 |
| ('decision', 'category', 7)        |           -0.014 |             -0.016 |            0     |              0.003 |
| ('decision', 'category', 8)        |           -0.01  |             -0.02  |           -0.008 |             -0.003 |
| ('decision', 'category', 9)        |           -0.013 |             -0.015 |           -0.003 |             -0.005 |
| ('decision', 'category', 10)       |           -0.006 |             -0.007 |           -0.021 |             -0.008 |
| ('decision', 'category', 11)       |           -0.004 |             -0.006 |           -0.018 |             -0.008 |
| ('decision', 'category', 12)       |           -0.001 |             -0.006 |           -0.003 |              0.003 |
| ('decision', 'category', 13)       |            0.002 |             -0.003 |            0.008 |              0.021 |
| ('decision', 'category', 14)       |            0.01  |             -0.004 |            0.013 |             -0.008 |
| ('decision', 'category', 15)       |            0.042 |              0.005 |            0.036 |             -0.01  |
| ('decision', 'category', 16)       |            0.038 |              0.012 |            0.047 |              0.005 |
| ('decision', 'category', 17)       |            0.064 |              0.015 |            0.055 |             -0.029 |
| ('decision', 'category', 18)       |            0.083 |              0.02  |            0.049 |             -0.008 |
| ('decision', 'category', 19)       |            0.092 |              0.018 |            0.078 |             -0.036 |
| ('decision', 'category', 20)       |            0.045 |              0.01  |            0.073 |             -0.008 |
| ('decision', 'category', 21)       |            0.05  |              0.01  |            0.086 |             -0.018 |
| ('decision', 'category', 22)       |            0.048 |              0.01  |            0.078 |             -0.021 |
| ('decision', 'category', 23)       |            0.044 |              0.009 |            0.049 |             -0.018 |
| ('decision', 'category', 24)       |            0.028 |              0.006 |            0.109 |              0.029 |
| ('decision', 'first_letter', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'first_letter', 1)    |           -0.004 |             -0.002 |           -0.013 |              0     |
| ('decision', 'first_letter', 2)    |           -0.005 |             -0.004 |            0.003 |             -0.01  |
| ('decision', 'first_letter', 3)    |           -0.009 |             -0.007 |            0     |              0     |
| ('decision', 'first_letter', 4)    |           -0.01  |             -0.008 |            0.021 |              0.003 |
| ('decision', 'first_letter', 5)    |           -0.009 |             -0.022 |           -0.003 |             -0.005 |
| ('decision', 'first_letter', 6)    |           -0.047 |             -0.02  |            0.008 |              0     |
| ('decision', 'first_letter', 7)    |           -0.03  |             -0.024 |            0     |              0     |
| ('decision', 'first_letter', 8)    |           -0.021 |             -0.01  |           -0.003 |              0.005 |
| ('decision', 'first_letter', 9)    |           -0.02  |             -0.018 |            0.003 |              0.005 |
| ('decision', 'first_letter', 10)   |           -0.014 |             -0.016 |           -0.013 |             -0.008 |
| ('decision', 'first_letter', 11)   |           -0.014 |             -0.014 |            0     |              0.008 |
| ('decision', 'first_letter', 12)   |           -0.021 |             -0.025 |           -0.005 |              0.013 |
| ('decision', 'first_letter', 13)   |            0.007 |              0.015 |           -0.005 |              0     |
| ('decision', 'first_letter', 14)   |            0.013 |              0.02  |           -0.008 |              0.026 |
| ('decision', 'first_letter', 15)   |            0.026 |              0.037 |            0.01  |              0.016 |
| ('decision', 'first_letter', 16)   |            0.011 |              0.012 |            0.026 |              0.047 |
| ('decision', 'first_letter', 17)   |            0.021 |              0.022 |            0.029 |              0.047 |
| ('decision', 'first_letter', 18)   |            0.022 |              0.021 |            0.042 |              0.065 |
| ('decision', 'first_letter', 19)   |            0.019 |              0.02  |            0.049 |              0.029 |
| ('decision', 'first_letter', 20)   |            0.012 |              0.011 |            0.013 |              0.039 |
| ('decision', 'first_letter', 21)   |            0.012 |              0.011 |            0.021 |              0.034 |
| ('decision', 'first_letter', 22)   |            0.012 |              0.01  |            0.018 |              0.039 |
| ('decision', 'first_letter', 23)   |            0.012 |              0.008 |            0.003 |              0.034 |
| ('decision', 'first_letter', 24)   |            0.02  |              0.005 |            0.042 |              0.021 |
| ('query_item', 'category', 0)      |            0     |              0     |            0     |              0     |
| ('query_item', 'category', 1)      |            0.001 |             -0     |            0.003 |              0.003 |
| ('query_item', 'category', 2)      |           -0     |             -0.001 |           -0.01  |             -0.005 |
| ('query_item', 'category', 3)      |           -0.001 |             -0     |           -0.005 |             -0.005 |
| ('query_item', 'category', 4)      |            0.002 |              0.001 |            0     |             -0.003 |
| ('query_item', 'category', 5)      |            0.001 |              0     |            0     |             -0.003 |
| ('query_item', 'category', 6)      |           -0.001 |              0.001 |            0     |              0.008 |
| ('query_item', 'category', 7)      |           -0.002 |              0.001 |           -0.003 |              0     |
| ('query_item', 'category', 8)      |           -0.001 |             -0     |            0.003 |              0.008 |
| ('query_item', 'category', 9)      |           -0.004 |             -0     |            0.003 |              0     |
| ('query_item', 'category', 10)     |           -0.003 |             -0.001 |            0     |              0.005 |
| ('query_item', 'category', 11)     |           -0.003 |             -0.001 |           -0.003 |              0.003 |
| ('query_item', 'category', 12)     |           -0.003 |             -0.002 |           -0.003 |              0.005 |
| ('query_item', 'category', 13)     |           -0.002 |             -0.002 |           -0.005 |              0.005 |
| ('query_item', 'category', 14)     |            0.002 |             -0.003 |           -0.005 |             -0.003 |
| ('query_item', 'category', 15)     |           -0.001 |             -0.001 |            0.005 |              0.003 |
| ('query_item', 'category', 16)     |            0.01  |              0     |            0.013 |              0.008 |
| ('query_item', 'category', 17)     |            0.013 |              0.003 |            0.013 |              0.013 |
| ('query_item', 'category', 18)     |            0.022 |              0.002 |            0.01  |             -0.003 |
| ('query_item', 'category', 19)     |            0.027 |              0.001 |            0.01  |              0.008 |
| ('query_item', 'category', 20)     |            0.033 |              0.007 |            0.021 |              0.003 |
| ('query_item', 'category', 21)     |            0.032 |              0.004 |            0.013 |              0.003 |
| ('query_item', 'category', 22)     |            0.035 |              0.005 |            0.003 |              0.01  |
| ('query_item', 'category', 23)     |            0.037 |              0.005 |            0.013 |              0.005 |
| ('query_item', 'category', 24)     |            0.034 |              0.009 |            0.016 |              0.031 |
| ('query_item', 'first_letter', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'first_letter', 1)  |            0     |             -0     |            0     |             -0.008 |
| ('query_item', 'first_letter', 2)  |           -0.001 |             -0     |            0     |             -0.003 |
| ('query_item', 'first_letter', 3)  |           -0.001 |             -0.001 |           -0.003 |              0     |
| ('query_item', 'first_letter', 4)  |            0.001 |             -0.002 |            0.016 |              0     |
| ('query_item', 'first_letter', 5)  |           -0     |              0     |            0.016 |              0     |
| ('query_item', 'first_letter', 6)  |           -0.001 |             -0.002 |           -0.01  |              0     |
| ('query_item', 'first_letter', 7)  |           -0.001 |             -0.002 |            0.003 |              0     |
| ('query_item', 'first_letter', 8)  |           -0.001 |             -0.003 |           -0.016 |              0     |
| ('query_item', 'first_letter', 9)  |           -0     |             -0.002 |            0.01  |              0     |
| ('query_item', 'first_letter', 10) |           -0.002 |             -0     |            0.003 |              0     |
| ('query_item', 'first_letter', 11) |           -0.001 |             -0.002 |           -0.003 |              0     |
| ('query_item', 'first_letter', 12) |           -0.001 |             -0.001 |           -0.018 |              0.003 |
| ('query_item', 'first_letter', 13) |            0     |             -0.001 |           -0.008 |              0.003 |
| ('query_item', 'first_letter', 14) |           -0.001 |              0     |            0     |              0.008 |
| ('query_item', 'first_letter', 15) |           -0.003 |             -0.002 |           -0.005 |              0     |
| ('query_item', 'first_letter', 16) |           -0.001 |             -0.001 |           -0.008 |              0.005 |
| ('query_item', 'first_letter', 17) |           -0     |              0.001 |           -0.008 |              0.008 |
| ('query_item', 'first_letter', 18) |            0.001 |              0.001 |           -0.003 |              0.008 |
| ('query_item', 'first_letter', 19) |           -0     |              0     |           -0.008 |              0.008 |
| ('query_item', 'first_letter', 20) |            0.002 |             -0     |           -0.016 |              0.018 |
| ('query_item', 'first_letter', 21) |            0.002 |              0     |            0.016 |              0.005 |
| ('query_item', 'first_letter', 22) |            0.004 |              0.001 |            0.008 |              0.008 |
| ('query_item', 'first_letter', 23) |            0.002 |             -0.003 |            0     |             -0.003 |
| ('query_item', 'first_letter', 24) |            0.005 |              0     |           -0.008 |             -0.003 |

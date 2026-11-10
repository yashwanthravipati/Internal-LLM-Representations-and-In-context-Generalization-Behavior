# Experiment 2, H2: Qwen/Qwen3.5-0.8B

Source run `results/20261026-0209_smoke_qwen3.5-0.8b_smoke-exp2-val`; grouped by domain, cued_attr, m.

![H2 profile](h2_profile.png)

## Mean over groups

|                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |   acc_cued_main |   acc_uncued_main |   acc_cued_ctrl |   acc_uncued_ctrl |
|:-------------------|-----------------:|-------------------:|-----------------:|-------------------:|----------------:|------------------:|----------------:|------------------:|
| ('decision', 0)    |          nan     |            nan     |            0     |              0     |           0.5   |             0.5   |           0.5   |             0.5   |
| ('decision', 4)    |            0.006 |             -0.004 |            0.023 |              0.031 |           0.516 |             0.352 |           0.492 |             0.32  |
| ('decision', 8)    |            0.011 |              0.004 |           -0.016 |              0.008 |           0.773 |             0.641 |           0.789 |             0.633 |
| ('decision', 12)   |            0.026 |              0.007 |           -0.039 |              0.031 |           0.727 |             0.602 |           0.766 |             0.57  |
| ('decision', 16)   |            0.026 |             -0.015 |            0.016 |              0.023 |           0.656 |             0.477 |           0.641 |             0.453 |
| ('decision', 20)   |            0.05  |             -0.008 |            0.023 |             -0.008 |           0.586 |             0.484 |           0.562 |             0.492 |
| ('decision', 24)   |            0.04  |              0.026 |           -0.008 |              0.047 |           0.562 |             0.492 |           0.57  |             0.445 |
| ('query_item', 0)  |            0     |              0     |            0     |              0     |           0.562 |             0.492 |           0.562 |             0.492 |
| ('query_item', 4)  |           -0.001 |             -0.003 |            0.008 |             -0.023 |           0.766 |             0.656 |           0.758 |             0.68  |
| ('query_item', 8)  |           -0.001 |             -0.004 |           -0.008 |             -0.008 |           0.773 |             0.633 |           0.781 |             0.641 |
| ('query_item', 12) |            0.006 |             -0.001 |            0.016 |              0     |           0.781 |             0.625 |           0.766 |             0.625 |
| ('query_item', 16) |            0.001 |             -0     |            0     |              0.008 |           0.711 |             0.625 |           0.711 |             0.617 |
| ('query_item', 20) |            0.001 |             -0.001 |            0.008 |              0.016 |           0.773 |             0.75  |           0.766 |             0.734 |
| ('query_item', 24) |            0.015 |             -0.001 |           -0.016 |              0.023 |           0.727 |             0.625 |           0.742 |             0.602 |

## numbers

|                                 |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:--------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'magnitude', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'magnitude', 4)    |            0.086 |              0.013 |            0.031 |              0.062 |
| ('decision', 'magnitude', 8)    |            0.012 |             -0.013 |           -0.031 |              0     |
| ('decision', 'magnitude', 12)   |            0.03  |              0.017 |           -0.062 |              0.062 |
| ('decision', 'magnitude', 16)   |            0.032 |             -0.006 |            0.031 |              0.062 |
| ('decision', 'magnitude', 20)   |            0.083 |              0.018 |            0.062 |              0     |
| ('decision', 'magnitude', 24)   |            0.05  |              0.023 |            0.094 |              0.031 |
| ('decision', 'parity', 0)       |          nan     |            nan     |            0     |              0     |
| ('decision', 'parity', 4)       |           -0.014 |             -0.044 |            0.031 |              0.031 |
| ('decision', 'parity', 8)       |            0.015 |              0.003 |           -0.031 |              0.031 |
| ('decision', 'parity', 12)      |            0.019 |              0.018 |           -0.062 |             -0.031 |
| ('decision', 'parity', 16)      |           -0.022 |             -0.069 |           -0.062 |              0     |
| ('decision', 'parity', 20)      |           -0.081 |             -0.102 |           -0.031 |             -0.062 |
| ('decision', 'parity', 24)      |           -0.111 |             -0.118 |           -0.219 |             -0.031 |
| ('query_item', 'magnitude', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'magnitude', 4)  |           -0.009 |             -0.004 |            0     |             -0.062 |
| ('query_item', 'magnitude', 8)  |           -0.019 |             -0     |            0     |              0.031 |
| ('query_item', 'magnitude', 12) |            0.004 |              0.007 |            0.031 |              0     |
| ('query_item', 'magnitude', 16) |           -0.003 |              0.001 |            0     |              0     |
| ('query_item', 'magnitude', 20) |           -0.005 |             -0.004 |            0     |             -0.031 |
| ('query_item', 'magnitude', 24) |            0.051 |              0.015 |            0     |              0.094 |
| ('query_item', 'parity', 0)     |            0     |              0     |            0     |              0     |
| ('query_item', 'parity', 4)     |            0.002 |             -0.004 |            0     |              0     |
| ('query_item', 'parity', 8)     |            0.011 |             -0.007 |            0     |             -0.031 |
| ('query_item', 'parity', 12)    |            0.017 |              0.004 |            0.062 |             -0.031 |
| ('query_item', 'parity', 16)    |            0.007 |              0.004 |            0     |              0     |
| ('query_item', 'parity', 20)    |            0     |              0.005 |            0     |              0.031 |
| ('query_item', 'parity', 24)    |            0     |             -0.007 |           -0.031 |              0     |

## words

|                                    |   delta_snr_cued |   delta_snr_uncued |   delta_acc_cued |   delta_acc_uncued |
|:-----------------------------------|-----------------:|-------------------:|-----------------:|-------------------:|
| ('decision', 'category', 0)        |          nan     |            nan     |            0     |              0     |
| ('decision', 'category', 4)        |           -0.01  |              0.022 |            0     |              0     |
| ('decision', 'category', 8)        |           -0.001 |              0.002 |            0     |             -0.031 |
| ('decision', 'category', 12)       |            0.035 |             -0.026 |            0     |             -0.031 |
| ('decision', 'category', 16)       |            0.058 |             -0.016 |            0.094 |              0.031 |
| ('decision', 'category', 20)       |            0.181 |              0.01  |            0     |             -0.031 |
| ('decision', 'category', 24)       |            0.161 |              0.034 |            0.062 |              0.062 |
| ('decision', 'first_letter', 0)    |          nan     |            nan     |            0     |              0     |
| ('decision', 'first_letter', 4)    |           -0.04  |             -0.005 |            0.031 |              0.031 |
| ('decision', 'first_letter', 8)    |            0.019 |              0.024 |            0     |              0.031 |
| ('decision', 'first_letter', 12)   |            0.02  |              0.021 |           -0.031 |              0.125 |
| ('decision', 'first_letter', 16)   |            0.037 |              0.034 |            0     |              0     |
| ('decision', 'first_letter', 20)   |            0.018 |              0.044 |            0.062 |              0.062 |
| ('decision', 'first_letter', 24)   |            0.061 |              0.166 |            0.031 |              0.125 |
| ('query_item', 'category', 0)      |            0     |              0     |            0     |              0     |
| ('query_item', 'category', 4)      |            0.001 |              0     |            0     |              0     |
| ('query_item', 'category', 8)      |            0.003 |             -0.001 |            0     |              0     |
| ('query_item', 'category', 12)     |            0.001 |             -0.003 |            0     |              0.031 |
| ('query_item', 'category', 16)     |            0     |             -0.004 |            0     |              0.031 |
| ('query_item', 'category', 20)     |            0.008 |             -0.007 |            0.031 |              0     |
| ('query_item', 'category', 24)     |            0.005 |             -0.005 |            0     |              0     |
| ('query_item', 'first_letter', 0)  |            0     |              0     |            0     |              0     |
| ('query_item', 'first_letter', 4)  |            0     |             -0.004 |            0.031 |             -0.031 |
| ('query_item', 'first_letter', 8)  |            0.001 |             -0.008 |           -0.031 |             -0.031 |
| ('query_item', 'first_letter', 12) |            0.001 |             -0.01  |           -0.031 |              0     |
| ('query_item', 'first_letter', 16) |           -0     |             -0.001 |            0     |              0     |
| ('query_item', 'first_letter', 20) |            0.002 |              0.003 |            0     |              0.062 |
| ('query_item', 'first_letter', 24) |            0.002 |             -0.006 |           -0.031 |              0     |

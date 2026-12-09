# The model's sequence-expectation parameters (DBM, D-039 part C)

**EXPLORATORY.** Grid 0.02-1.00 (step 0.02); intervals: category bootstrap (200 draws) of the best alphas. Memory = 1 / (1 - alpha) labels.

| fit                                | target       | m      |   n_sequences |   alpha_t | alpha_t_ci   |   alpha_l | alpha_l_ci   |       r2 |   memory_t |   memory_l | variance_share                                                              |
|:-----------------------------------|:-------------|:-------|--------------:|----------:|:-------------|----------:|:-------------|---------:|-----------:|-----------:|:----------------------------------------------------------------------------|
| 2B val, 12 orders (N/A prior)      | cf_first     | [2, 4] |            12 |      1    | [1.0, 1.0]   |      0.02 | [0.02, 0.02] | 0.573351 |  inf       |    1.02041 | {'transitions': 0.830403597154961, 'label identity': 0.16959640284503902}   |
| 2B 70 orders, set 1 (model's lean) | margin_first | [4]    |            70 |      1    | [0.98, 1.0]  |      0.02 | [0.02, 0.02] | 0.129334 |  inf       |    1.02041 | {'transitions': 0.9620808133565685, 'label identity': 0.0379191866434315}   |
| 2B 70 orders, set 2 (model's lean) | margin_first | [4]    |            70 |      1    | [1.0, 1.0]   |      0.02 | [0.02, 0.92] | 0.136233 |  inf       |    1.02041 | {'transitions': 0.9927701668609547, 'label identity': 0.007229833139045345} |
| 2B 70 orders, set 1 (N/A prior)    | cf_first     | [4]    |            70 |      1    | [1.0, 1.0]   |      0.02 | [0.02, 0.96] | 0.155066 |  inf       |    1.02041 | {'transitions': 0.94446319178738, 'label identity': 0.055536808212620005}   |
| 9B val, 12 orders (N/A prior)      | cf_first     | [2, 4] |            12 |      0.88 | [0.8, 0.94]  |      0.98 | [0.98, 0.98] | 0.23507  |    8.33333 |   50       | {'transitions': 0.22889894364574634, 'label identity': 0.7711010563542536}  |

![dbm](dbm_params.png)


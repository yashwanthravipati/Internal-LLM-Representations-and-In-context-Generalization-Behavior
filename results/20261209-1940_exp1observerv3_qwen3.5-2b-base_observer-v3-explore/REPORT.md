# Candidate improvements to the observer (val, D-041)

Gain in mean out-of-fold log-likelihood per prompt (5 folds over category pairs) over the D-037 Bayesian design refitted the same way (-0.40079; foo/bar prompts -0.38860).

| family                                | param          |   oof_gain | prompts   |
|:--------------------------------------|:---------------|-----------:|:----------|
| leaky prototype evidence (replaces E) | 0.25           |   -0.00767 | all       |
| leaky prototype evidence (replaces E) | 0.5            |   -0.00569 | all       |
| leaky prototype evidence (replaces E) | 0.7            |   -0.00303 | all       |
| leaky prototype evidence (replaces E) | 0.85           |   -0.00099 | all       |
| leaky prototype evidence (replaces E) | 1.0            |    4e-05   | all       |
| leaky prototype evidence (replaces E) | 1.2            |   -0.00044 | all       |
| leaky prototype evidence (replaces E) | 1.5            |   -0.00264 | all       |
| exemplar evidence (replaces E)        | 0.5            |   -0.00398 | all       |
| exemplar evidence (replaces E)        | 1              |   -0.0038  | all       |
| exemplar evidence (replaces E)        | 2              |   -0.00349 | all       |
| exemplar evidence (replaces E)        | 4              |   -0.0031  | all       |
| exemplar evidence (replaces E)        | 8              |   -0.00289 | all       |
| evidence x |prior|                    |                |   -3e-05   | all       |
| second prior timescale                | (0.44, 0.6)    |    0.00059 | all       |
| second prior timescale                | (0.5, 0.5)     |    0.00059 | all       |
| second prior timescale                | (0.7, 0.3)     |    0.00059 | all       |
| second prior timescale                | (0.3, 0.9)     |    0.00059 | all       |
| extra layers of neutral evidence      | (5,)           |    0.0001  | all       |
| extra layers of neutral evidence      | (9,)           |    4e-05   | all       |
| extra layers of neutral evidence      | (11,)          |    0.00012 | all       |
| extra layers of neutral evidence      | (13,)          |    6e-05   | all       |
| extra layers of neutral evidence      | (5, 9, 11, 13) |    0.0005  | all       |
| Eq. 1 SNR                             |                |   -1e-05   | all       |
| item lean: query                      |                |    0.00731 | foo_bar   |
| item lean: query + demos (v3)         |                |    0.00816 | foo_bar   |


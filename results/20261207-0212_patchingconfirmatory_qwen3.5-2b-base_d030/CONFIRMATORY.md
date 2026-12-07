# Patching family on the test split (D-030)

**Confirmatory (D-030):** every check passed.

Runs: `results/20261207-0547_patching_qwen3.5-2b-base_exp1-order-5f1811`, `results/20261207-0547_patching_qwen3.5-2b-base_exp2-4dd0ff`. Holm-Bonferroni over four tests at alpha = 0.05; bootstrap (2000 draws) over query_item (Exp 1) and demo_context (Exp 2). A test is decided by its Holm-adjusted p, so for C2/C4 an interval inside the margin can still leave H0 standing after Holm.

| test   | claim                                                                                            |   estimate |   ci_low |   ci_high |   ci_level |      p |   p_holm | reject_h0   |
|:-------|:-------------------------------------------------------------------------------------------------|-----------:|---------:|----------:|-----------:|-------:|---------:|:------------|
| C1     | Exp 1: patching decision state 17 restores more than 0.5 of the accuracy gap                     |     0.9958 |   0.942  |    1.0503 |       0.95 | 0.0005 |    0.002 | True        |
| C2     | Exp 1: patching query_item window 5-14 restores less than +/- 0.23504 of the gap (equivalence)   |     0.0266 |   0.013  |    0.041  |       0.9  | 0.0005 |    0.002 | True        |
| C3     | Exp 2: accuracy(decision <- other cue) - accuracy(decision <- shuffled) < 0                      |    -0.1158 |  -0.1771 |   -0.0562 |       0.95 | 0.0005 |    0.002 | True        |
| C4     | Exp 2: accuracy(item <- other cue) - accuracy(item <- shuffled) within +/- 0.02917 (equivalence) |    -0.0018 |  -0.0129 |    0.0089 |       0.9  | 0.0005 |    0.002 | True        |


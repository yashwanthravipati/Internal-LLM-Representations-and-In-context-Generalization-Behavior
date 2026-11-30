# Confirmatory family (D-023)

Holm-Bonferroni over all six tests (a missing test counts as p = 1), familywise alpha = 0.05; H0 rejected when the adjusted p <= alpha. One-sided p-values; P4 is the equivalence test (larger of the two one-sided p-values) and its interval is the 90% jackknife CI that must lie inside +/- delta. Other CIs are 95%: jackknife for P3 (T-036), category or item bootstrap otherwise. Frozen choices: `configs/confirmatory.yaml` at the runs' commit.

| test   | claim                                                      |   estimate |   ci_low |   ci_high |   ci_level |      p |   p_holm | reject_h0   |
|:-------|:-----------------------------------------------------------|-----------:|---------:|----------:|-----------:|-------:|---------:|:------------|
| P1     | H1: Eq. 1 error predicts LLM soft error (rho within m) > 0 |     0.3843 |   0.2211 |    0.5083 |       0.95 | 0.001  |   0.002  | True        |
| P2     | Demo order: accuracy continues - breaks at m = 2 > 0       |     0.5452 |   0.5216 |    0.5691 |       0.95 | 0.0001 |   0.0005 | True        |
| P3     | H2b: decision window, ΔSNR_cued - ΔSNR_uncued > 0          |     0.0131 |   0.0076 |    0.0185 |       0.95 | 0.0005 |   0.002  | True        |
| P4     | H2a null: query window, ΔSNR_cued within ±δ (equivalence)  |    -0.0015 |  -0.0029 |   -0.0001 |       0.9  | 0      |   0      | True        |
| P5     | H3: shift score's AUROC gain over the full baseline > 0    |     0.0009 |  -0.0002 |    0.002  |       0.95 | 0.0625 |   0.0625 | False       |
| P6     | New predictor beats its baseline                           |     0.0119 |   0.0077 |    0.0156 |       0.95 | 0.0005 |   0.002  | True        |

Sources: P1 `results/20261130-1726_exp1_qwen3.5-2b-base_analysis-c2be3d`; P2 `results/20261130-1726_exp1p2_qwen3.5-2b-base_p2-1a8a17`; P3 `results/20261130-1916_exp2h2_qwen3.5-2b-base_h2-95e231`; P4 `results/20261130-1916_exp2h2_qwen3.5-2b-base_h2-95e231`; P5 `results/20261130-1658_exp2h3_qwen3.5-2b-base_h3-f49b0b`; P6 `results/20261130-1759_exp1seqtheory_qwen3.5-2b-base_seqtheory-full-f9b215`


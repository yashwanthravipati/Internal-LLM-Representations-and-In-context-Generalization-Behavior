# Experiment 1: Sorscher theory with a sequence prior (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method B).** P(correct) = Phi(alpha SNR + order terms + label intercepts). Behavior: `results/20261130-0339_exp1_qwen3.5-2b-base_main-val` (val, 83616 prompts). SNR: `results/20261130-0422_exp1lensgeom_qwen3.5-2b-base_lens-geometry`, representation jspace, layer 11.

## Out-of-fold prediction of the LLM's answers (folds = category pairs)

| model          |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:---------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| theory         |  -1.125  |  0.2434 |             0.7343 |  0.5684 |     -1.5875 |     -0.5953 |
| theory_alpha   |  -0.5309 |  0.1767 |             0.7356 |  0.6971 |     -0.6552 |     -0.3885 |
| order          |  -0.4424 |  0.1416 |             0.8042 |  0.8045 |     -0.5305 |     -0.3414 |
| theory + order |  -0.4393 |  0.1406 |             0.8034 |  0.8107 |     -0.5279 |     -0.3378 |

Log-likelihood gain per prompt, theory + order over order alone (D-023 P6-B): +0.0031 [+0.0010, +0.0052], p = 0.0030. Theory + order over theory_alpha (secondary): +0.0917 [+0.0854, +0.0979].

Converged (largest gradient below 1e-6 per prompt): {'theory_alpha': True, 'theory + order': True}; failed parameter-bootstrap refits, dropped from the CIs: {'theory_alpha': 0, 'theory + order': 0}; failed fold fits: {'theory': 0, 'theory_alpha': 0, 'order': 0, 'theory + order': 0}.

## Parameters (full-data fit, category-bootstrap 95% CI)

| model          | parameter             |   estimate |   ci_low |   ci_high |
|:---------------|:----------------------|-----------:|---------:|----------:|
| theory_alpha   | alpha                 |      0.202 |    0.145 |     0.276 |
| theory_alpha   | beta_bar              |      0.526 |    0.327 |     0.686 |
| theory_alpha   | beta_foo              |     -0.53  |   -0.73  |    -0.321 |
| theory_alpha   | beta_zap              |      0.219 |    0.081 |     0.36  |
| theory_alpha   | beta_zip              |     -0.803 |   -0.923 |    -0.67  |
| theory + order | alpha                 |      0.158 |    0.107 |     0.222 |
| theory + order | gamma_alt_continues   |      0.205 |    0.119 |     0.302 |
| theory + order | gamma_alt_breaks      |     -1.572 |   -1.708 |    -1.459 |
| theory + order | gamma_block_continues |      0.401 |    0.3   |     0.504 |
| theory + order | gamma_block_breaks    |     -1.298 |   -1.416 |    -1.169 |
| theory + order | gamma_last_correct    |     -0.128 |   -0.177 |    -0.072 |
| theory + order | beta_bar              |      0.963 |    0.787 |     1.167 |
| theory + order | beta_foo              |     -0.655 |   -0.918 |    -0.389 |
| theory + order | beta_zap              |      0.291 |    0.101 |     0.48  |
| theory + order | beta_zip              |     -0.969 |   -1.133 |    -0.795 |

## Calibration: observed vs predicted error

|   m | pattern_answer   |     n |   observed_error |   predicted_error_theory |   predicted_error_theory_alpha |   predicted_error_order |   predicted_error_theory + order |
|----:|:-----------------|------:|-----------------:|-------------------------:|-------------------------------:|------------------------:|---------------------------------:|
|   2 | breaks           | 14880 |            0.661 |                    0.056 |                          0.277 |                   0.663 |                            0.663 |
|   2 | continues        | 14880 |            0.137 |                    0.056 |                          0.277 |                   0.135 |                            0.135 |
|   2 | none             | 14880 |            0.378 |                    0.056 |                          0.277 |                   0.193 |                            0.204 |
|   4 | none             | 38976 |            0.121 |                    0.025 |                          0.253 |                   0.193 |                            0.188 |

## Task level

| model          |   rho_within_m_soft_error |   mae_error |
|:---------------|--------------------------:|------------:|
| theory         |                     0.131 |       0.226 |
| theory_alpha   |                     0.129 |       0.127 |
| order          |                    -0.064 |       0.081 |
| theory + order |                     0.127 |       0.078 |

![calibration](exp1_sequence_theory.png)


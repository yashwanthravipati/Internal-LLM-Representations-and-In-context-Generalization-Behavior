# Experiment 1: Sorscher theory with a sequence prior (Qwen/Qwen3.5-2B-Base)

**EXPLORATORY (D-024, method B).** P(correct) = Phi(alpha SNR + order terms + label intercepts). Behavior: `results/20261130-1652_exp1_qwen3.5-2b-base_main-test-8faa7d` (test, 89280 prompts). SNR: `results/20261205-1644_exp1_qwen3.5-2b-base_analysis-eq1fix`, representation full, layer 9.

## Prediction of the LLM's answers (fitted on val, evaluated on test)

| model          |   loglik |   brier |   answer_agreement |   auroc |   loglik_m2 |   loglik_m4 |
|:---------------|---------:|--------:|-------------------:|--------:|------------:|------------:|
| theory         |  -0.851  |  0.2251 |             0.745  |  0.6373 |     -1.2051 |     -0.497  |
| theory_alpha   |  -0.5068 |  0.1668 |             0.7548 |  0.726  |     -0.6504 |     -0.3633 |
| order          |  -0.4329 |  0.1375 |             0.8136 |  0.8049 |     -0.5206 |     -0.3452 |
| theory + order |  -0.42   |  0.1333 |             0.8129 |  0.8249 |     -0.511  |     -0.329  |

Log-likelihood gain per prompt, theory + order over order alone (D-023 P6-B): +0.0129 [+0.0093, +0.0163], p = 0.0005. Theory + order over theory_alpha (secondary): +0.0869 [+0.0800, +0.0940].

Converged (largest gradient below 1e-6 per prompt): {'theory': True, 'theory_alpha': True, 'order': True, 'theory + order': True}; failed parameter-bootstrap refits, dropped from the CIs: {'theory_alpha': 0, 'theory + order': 0}.

## Parameters (full-data fit, category-bootstrap 95% CI)

| model          | parameter             |   estimate |   ci_low |   ci_high |
|:---------------|:----------------------|-----------:|---------:|----------:|
| theory_alpha   | alpha                 |      0.49  |    0.374 |     0.656 |
| theory_alpha   | beta_bar              |      0.093 |   -0.148 |     0.29  |
| theory_alpha   | beta_foo              |     -0.548 |   -0.753 |    -0.333 |
| theory_alpha   | beta_zap              |      0.223 |    0.081 |     0.366 |
| theory_alpha   | beta_zip              |     -0.826 |   -0.952 |    -0.687 |
| theory + order | alpha                 |      0.413 |    0.339 |     0.553 |
| theory + order | gamma_alt_continues   |      0.299 |    0.207 |     0.418 |
| theory + order | gamma_alt_breaks      |     -1.491 |   -1.581 |    -1.4   |
| theory + order | gamma_block_continues |      0.506 |    0.393 |     0.616 |
| theory + order | gamma_block_breaks    |     -1.22  |   -1.345 |    -1.092 |
| theory + order | gamma_last_correct    |     -0.134 |   -0.182 |    -0.074 |
| theory + order | beta_bar              |      0.543 |    0.31  |     0.74  |
| theory + order | beta_foo              |     -0.673 |   -0.938 |    -0.404 |
| theory + order | beta_zap              |      0.292 |    0.101 |     0.481 |
| theory + order | beta_zip              |     -0.99  |   -1.155 |    -0.808 |

## Calibration: observed vs predicted error

|   m | pattern_answer   |     n |   observed_error |   predicted_error_theory |   predicted_error_theory_alpha |   predicted_error_order |   predicted_error_theory + order |
|----:|:-----------------|------:|-----------------:|-------------------------:|-------------------------------:|------------------------:|---------------------------------:|
|   2 | breaks           | 14880 |            0.672 |                    0.075 |                          0.3   |                   0.663 |                            0.663 |
|   2 | continues        | 14880 |            0.126 |                    0.075 |                          0.3   |                   0.135 |                            0.136 |
|   2 | none             | 14880 |            0.378 |                    0.075 |                          0.3   |                   0.193 |                            0.23  |
|   4 | none             | 44640 |            0.118 |                    0.03  |                          0.218 |                   0.193 |                            0.172 |

## Task level

| model          |   rho_within_m_soft_error |   mae_error |
|:---------------|--------------------------:|------------:|
| theory         |                     0.419 |       0.203 |
| theory_alpha   |                     0.419 |       0.105 |
| order          |                   nan     |       0.083 |
| theory + order |                     0.419 |       0.071 |

![calibration](exp1_sequence_theory.png)

